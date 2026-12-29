//! 50 Hz 3D gyro-fingerprint matcher for single-video auto-discovery and
//! globally optimal 1-to-1 batch refinement via Hungarian assignment.
//!
//! Shares the exact 3-stage mathematical model of `align.rs` (magnitude coarse
//! cross-correlation -> SVD Procrustes / `lstsq_3x3` attitude fit -> 3D vector
//! FFT cross-correlation + coverage gate) at 50 Hz so candidate scoring takes
//! `< 5 ms` without polluting `PipelineEngine.bbl_cache`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

use crate::bbl_parser::{BblData, BblQuickMeta, parse_bbl};
use crate::dsp::{
    compute_valid_coverage_s, fft_xcorr_channels, interp_nd, lstsq_3x3, mat_mul_row,
    resample_antialiased_3d, smooth_3d_same, svd_procrustes_rotation,
};
use crate::error::{FpvError, Result};
use crate::flylog::{FlylogData, FlylogQuickMeta, parse_flylog};
use crate::pairing::{
    BatchPair, hungarian_min_cost, same_dir_ci, scan_bbls_in_dir, scan_logs_in_dir,
};
use crate::pipeline::{PipelineEngine, RouteMode, normalize_mp4_paths};

pub const FINGERPRINT_FS: f64 = 50.0;
pub const BBL_FINGERPRINT_R_MIN: f64 = 0.50;
pub const BBL_FINGERPRINT_R_HIGH: f64 = 0.60;
pub const BBL_UNIQUE_MARGIN: f64 = 0.12;
pub const LOG_FINGERPRINT_R_MIN: f64 = 0.40;
pub const LOG_FINGERPRINT_R_HIGH: f64 = 0.45;
pub const LOG_UNIQUE_MARGIN: f64 = 0.10;
pub const MIN_COVERAGE_RATIO: f64 = 0.50;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GyroMatchScore {
    pub correlation: f64,
    pub offset_s: f64,
    pub valid_coverage: f64,
    pub passed_gate: bool,
    pub reject_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleGyroCandidate<T> {
    pub meta: T,
    pub score: GyroMatchScore,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleGyroMatchResult<T> {
    pub dir: String,
    pub total_scanned: usize,
    pub best_idx: Option<usize>,
    pub auto_fill: bool,
    pub ambiguous_warning: Option<String>,
    pub candidates: Vec<SingleGyroCandidate<T>>,
    pub cancelled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchGyroPairUpdate {
    pub pair_idx: usize,
    pub bbl_updated: bool,
    pub bbl: Option<BblQuickMeta>,
    pub bbl_corr: Option<f64>,
    pub bbl_offset_ms: Option<f64>,
    pub bbl_note: Option<String>,
    pub log_updated: bool,
    pub log: Option<FlylogQuickMeta>,
    pub log_corr: Option<f64>,
    pub log_offset_ms: Option<f64>,
    pub log_note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchGyroRefineResult {
    pub updates: Vec<BatchGyroPairUpdate>,
    pub processed_videos: usize,
    pub locked_count: usize,
    pub still_unmatched_count: usize,
    pub cancelled: bool,
}

#[derive(Debug, Clone)]
pub struct PreparedO4 {
    pub w_dps: Vec<[f64; 3]>,
    pub w_cols: Vec<Vec<f64>>,
    pub w_norm: Vec<f64>,
    pub t_last: f64,
    pub total_video_duration_s: f64,
}

#[derive(Debug, Clone)]
pub struct PreparedBbl {
    pub meta: BblQuickMeta,
    pub wb: Vec<[f64; 3]>,
    pub wb_norm: Vec<f64>,
    pub valid_mask: Vec<bool>,
    pub mask_f64: Option<Vec<f64>>,
    pub gap_intervals: Vec<(f64, f64)>,
    pub t_last: f64,
}

#[derive(Debug, Clone)]
pub struct PreparedLog {
    pub meta: FlylogQuickMeta,
    pub ws: Vec<[f64; 3]>,
    pub ws_norm: Vec<f64>,
    pub valid_mask: Vec<bool>,
    pub mask_f64: Option<Vec<f64>>,
    pub gap_intervals: Vec<(f64, f64)>,
    pub t_last: f64,
}

fn build_uniform_grid(t_end: f64, dt: f64) -> Vec<f64> {
    if t_end <= 0.0 {
        return Vec::new();
    }
    let n = (t_end / dt).ceil() as usize;
    let mut g = Vec::with_capacity(n);
    for k in 0..n {
        let t = k as f64 * dt;
        if t >= t_end {
            break;
        }
        g.push(t);
    }
    g
}

fn to_3cols(arr: &[[f64; 3]]) -> Vec<Vec<f64>> {
    let n = arr.len();
    let mut c0 = Vec::with_capacity(n);
    let mut c1 = Vec::with_capacity(n);
    let mut c2 = Vec::with_capacity(n);
    for v in arr {
        c0.push(v[0]);
        c1.push(v[1]);
        c2.push(v[2]);
    }
    vec![c0, c1, c2]
}

fn vec3_norms(arr: &[[f64; 3]]) -> Vec<f64> {
    arr.iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .collect()
}

fn compute_max_search_s(dur_a: f64, dur_b: f64) -> f64 {
    let upper = (dur_a.max(dur_b) - 2.0).max(1.0);
    let desired = ((dur_a - dur_b).abs() + 15.0).max(30.0);
    upper.min(desired)
}

fn apply_gap_mask(
    arr: &mut [[f64; 3]],
    grid: &[f64],
    gap_intervals: &[(f64, f64)],
) -> (Vec<bool>, Option<Vec<f64>>, usize) {
    let mut valid = vec![true; grid.len()];
    let mut has_gaps = false;
    for &(gs, ge) in gap_intervals {
        if ge - gs > 0.15 {
            has_gaps = true;
            for (i, &t) in grid.iter().enumerate() {
                if t > gs && t < ge {
                    valid[i] = false;
                    arr[i] = [0.0; 3];
                }
            }
        }
    }
    let valid_cnt = valid.iter().filter(|&&v| v).count();
    let mask_f64 = if has_gaps && valid_cnt < grid.len() {
        Some(valid.iter().map(|&v| if v { 1.0 } else { 0.0 }).collect())
    } else {
        None
    };
    (valid, mask_f64, valid_cnt)
}

fn extract_overlap_pairs(
    wo: &[[f64; 3]],
    wb: &[[f64; 3]],
    valid_b: &[bool],
    has_gaps: bool,
    k0: isize,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let mut a_v = Vec::new();
    let mut b_v = Vec::new();
    if k0 >= 0 {
        let k = k0 as usize;
        let len = wo.len().min(wb.len().saturating_sub(k));
        for i in 0..len {
            if !has_gaps || valid_b[k + i] {
                a_v.push(wb[k + i]);
                b_v.push(wo[i]);
            }
        }
    } else {
        let k = (-k0) as usize;
        let len = wo.len().saturating_sub(k).min(wb.len());
        for i in 0..len {
            if !has_gaps || valid_b[i] {
                a_v.push(wb[i]);
                b_v.push(wo[k + i]);
            }
        }
    }
    (a_v, b_v)
}

impl PreparedO4 {
    pub fn from_o4(o4: &crate::o4_imu::O4OmegaData) -> Option<Self> {
        let t_last = *o4.t_s.last()?;
        if !t_last.is_finite() || t_last < 0.5 || o4.w_dps.len() < 25 {
            return None;
        }
        let dt = 1.0 / FINGERPRINT_FS;
        let grid = build_uniform_grid(t_last, dt);
        if grid.len() < 25 {
            return None;
        }
        let res =
            resample_antialiased_3d(&o4.t_s, &o4.w_dps, &grid, FINGERPRINT_FS, Some(20.0), None);
        let w_dps = smooth_3d_same(&res, 3);
        let w_cols = to_3cols(&w_dps);
        let w_norm = vec3_norms(&w_dps);
        Some(Self {
            w_dps,
            w_cols,
            w_norm,
            t_last,
            total_video_duration_s: o4.total_video_duration_s.max(t_last),
        })
    }
}

impl PreparedBbl {
    pub fn from_bbl(meta: BblQuickMeta, bbl: &BblData) -> Option<Self> {
        if !bbl.has_gyro_data || bbl.frame_count < 50 {
            return None;
        }
        let t_last = *bbl.t_s.last()?;
        if !t_last.is_finite() || t_last < 0.5 {
            return None;
        }
        let dt = 1.0 / FINGERPRINT_FS;
        let grid = build_uniform_grid(t_last, dt);
        if grid.len() < 25 {
            return None;
        }
        let res = interp_nd(&grid, &bbl.t_s, &bbl.gyro_dps);
        let mut wb = smooth_3d_same(&res, 3);
        let (valid_mask, mask_f64, valid_cnt) = apply_gap_mask(&mut wb, &grid, &bbl.gap_intervals);
        if valid_cnt < 25 {
            return None;
        }
        let wb_norm = vec3_norms(&wb);
        Some(Self {
            meta,
            wb,
            wb_norm,
            valid_mask,
            mask_f64,
            gap_intervals: bbl.gap_intervals.clone(),
            t_last,
        })
    }
}

impl PreparedLog {
    pub fn from_log(meta: FlylogQuickMeta, log: &FlylogData) -> Option<Self> {
        if log.t_s.len() < 20 {
            return None;
        }
        let t_last = *log.t_s.last()?;
        if !t_last.is_finite() || t_last < 0.5 {
            return None;
        }
        let dt = 1.0 / FINGERPRINT_FS;
        let grid = build_uniform_grid(t_last, dt);
        if grid.len() < 25 {
            return None;
        }
        // Unified Betaflight body frame: [Roll (+right), Pitch (+nose-down), Yaw (+left/CCW)]
        let sticks_body: Vec<[f64; 3]> = log.sticks.iter().map(|s| [s[3], s[2], -s[1]]).collect();
        let res = interp_nd(&grid, &log.t_s, &sticks_body);
        let mut ws = smooth_3d_same(&res, 3);
        let (valid_mask, mask_f64, valid_cnt) = apply_gap_mask(&mut ws, &grid, &log.gap_intervals);
        if valid_cnt < 25 {
            return None;
        }
        let ws_norm = vec3_norms(&ws);
        Some(Self {
            meta,
            ws,
            ws_norm,
            valid_mask,
            mask_f64,
            gap_intervals: log.gap_intervals.clone(),
            t_last,
        })
    }
}

fn round_corr(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn round_offset(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

pub fn score_bbl_fingerprint(o4: &PreparedO4, bbl: &PreparedBbl) -> GyroMatchScore {
    let max_search = compute_max_search_s(o4.t_last, bbl.t_last);
    let mask = bbl.mask_f64.as_deref();
    let has_gaps = mask.is_some();

    let (tau_coarse, _, eff_max_1) = fft_xcorr_channels(
        std::slice::from_ref(&o4.w_norm),
        std::slice::from_ref(&bbl.wb_norm),
        FINGERPRINT_FS,
        max_search,
        mask,
    );
    let k0 = (tau_coarse * FINGERPRINT_FS).round() as isize;
    let (a_ov, b_ov) = extract_overlap_pairs(&o4.w_dps, &bbl.wb, &bbl.valid_mask, has_gaps, k0);
    if a_ov.len() < 15 {
        return GyroMatchScore {
            correlation: 0.0,
            offset_s: 0.0,
            valid_coverage: 0.0,
            passed_gate: false,
            reject_reason: Some("有效重叠时间过短，无法匹配 3D 姿态".into()),
        };
    }

    let r_mat = svd_procrustes_rotation(&a_ov, &b_ov);
    let mut wb_rot: Vec<[f64; 3]> = bbl.wb.iter().map(|&v| mat_mul_row(v, &r_mat)).collect();
    if has_gaps {
        for (i, v) in wb_rot.iter_mut().enumerate() {
            if !bbl.valid_mask[i] {
                *v = [0.0; 3];
            }
        }
    }

    let (tau_3d, r_3d, eff_max_3) = fft_xcorr_channels(
        &o4.w_cols,
        &to_3cols(&wb_rot),
        FINGERPRINT_FS,
        max_search,
        mask,
    );
    let eff_max = eff_max_1.min(eff_max_3);
    let valid_cov_s = compute_valid_coverage_s(
        tau_3d,
        o4.total_video_duration_s,
        bbl.t_last,
        &bbl.gap_intervals,
    );
    let valid_cov_ratio = (valid_cov_s / o4.total_video_duration_s.max(1e-6)).clamp(0.0, 1.0);

    let reject_reason = if r_3d < BBL_FINGERPRINT_R_MIN {
        Some(format!(
            "陀螺仪相关性过低 (r={r_3d:.3} < {BBL_FINGERPRINT_R_MIN:.2})"
        ))
    } else if tau_3d.abs() >= eff_max - 0.05 {
        Some(format!(
            "对齐峰值贴近搜索边界 ({:+.1}s)，疑似非同一趟飞行",
            tau_3d
        ))
    } else if (tau_3d - tau_coarse).abs() > 0.25 {
        Some(format!(
            "粗对齐与 3D 姿态对齐偏差过大 ({:.0}ms)",
            (tau_3d - tau_coarse).abs() * 1000.0
        ))
    } else if valid_cov_ratio < MIN_COVERAGE_RATIO {
        Some(format!(
            "陀螺仪吻合(r={r_3d:.2})但仅覆盖视频 {:.0}%，不足 50%",
            valid_cov_ratio * 100.0
        ))
    } else {
        None
    };

    GyroMatchScore {
        correlation: round_corr(r_3d),
        offset_s: round_offset(tau_3d),
        valid_coverage: round_corr(valid_cov_ratio),
        passed_gate: reject_reason.is_none(),
        reject_reason,
    }
}

pub fn score_log_fingerprint(
    o4: &PreparedO4,
    log: &PreparedLog,
    response_comp_ms: f64,
) -> GyroMatchScore {
    let max_search = compute_max_search_s(o4.t_last, log.t_last);
    let mask = log.mask_f64.as_deref();
    let has_gaps = mask.is_some();

    let (tau_coarse, _, eff_max_1) = fft_xcorr_channels(
        std::slice::from_ref(&o4.w_norm),
        std::slice::from_ref(&log.ws_norm),
        FINGERPRINT_FS,
        max_search,
        mask,
    );
    let k0 = (tau_coarse * FINGERPRINT_FS).round() as isize;
    let (a_ov, b_ov) = extract_overlap_pairs(&o4.w_dps, &log.ws, &log.valid_mask, has_gaps, k0);
    if a_ov.len() < 15 {
        return GyroMatchScore {
            correlation: 0.0,
            offset_s: 0.0,
            valid_coverage: 0.0,
            passed_gate: false,
            reject_reason: Some("有效重叠时间过短，无法匹配摇杆姿态".into()),
        };
    }

    let m_mat = lstsq_3x3(&a_ov, &b_ov);
    let mut ws_mean = [0.0; 3];
    let mut cnt_m = 0usize;
    for (i, v) in log.ws.iter().enumerate() {
        if !has_gaps || log.valid_mask[i] {
            for c in 0..3 {
                ws_mean[c] += v[c];
            }
            cnt_m += 1;
        }
    }
    if cnt_m > 0 {
        for v in &mut ws_mean {
            *v /= cnt_m as f64;
        }
    }

    let mut ws_pred: Vec<[f64; 3]> = log
        .ws
        .iter()
        .map(|v| {
            mat_mul_row(
                [v[0] - ws_mean[0], v[1] - ws_mean[1], v[2] - ws_mean[2]],
                &m_mat,
            )
        })
        .collect();
    if has_gaps {
        for (i, v) in ws_pred.iter_mut().enumerate() {
            if !log.valid_mask[i] {
                *v = [0.0; 3];
            }
        }
    }

    let (tau_raw, r_3d, eff_max_3) = fft_xcorr_channels(
        &o4.w_cols,
        &to_3cols(&ws_pred),
        FINGERPRINT_FS,
        max_search,
        mask,
    );
    let eff_max = eff_max_1.min(eff_max_3);
    let tau_final = tau_raw + response_comp_ms / 1000.0;

    let valid_cov_s = compute_valid_coverage_s(
        tau_final,
        o4.total_video_duration_s,
        log.t_last,
        &log.gap_intervals,
    );
    let valid_cov_ratio = (valid_cov_s / o4.total_video_duration_s.max(1e-6)).clamp(0.0, 1.0);

    let reject_reason = if r_3d < LOG_FINGERPRINT_R_MIN {
        Some(format!(
            "摇杆相关性过低 (r={r_3d:.3} < {LOG_FINGERPRINT_R_MIN:.2})"
        ))
    } else if tau_raw.abs() >= eff_max - 0.05 {
        Some(format!(
            "对齐峰值贴近搜索边界 ({:+.1}s)，疑似非同一趟飞行",
            tau_raw
        ))
    } else if (tau_raw - tau_coarse).abs() > 0.25 {
        Some(format!(
            "粗对齐与 3D 姿态对齐偏差过大 ({:.0}ms)",
            (tau_raw - tau_coarse).abs() * 1000.0
        ))
    } else if valid_cov_ratio < MIN_COVERAGE_RATIO {
        Some(format!(
            "摇杆轨迹吻合(r={r_3d:.2})但仅覆盖视频 {:.0}%，不足 50%",
            valid_cov_ratio * 100.0
        ))
    } else {
        None
    };

    GyroMatchScore {
        correlation: round_corr(r_3d),
        offset_s: round_offset(tau_final),
        valid_coverage: round_corr(valid_cov_ratio),
        passed_gate: reject_reason.is_none(),
        reject_reason,
    }
}

trait HasDisplayName {
    fn display_name(&self) -> &str;
}

impl HasDisplayName for BblQuickMeta {
    fn display_name(&self) -> &str {
        &self.name
    }
}

impl HasDisplayName for FlylogQuickMeta {
    fn display_name(&self) -> &str {
        &self.name
    }
}

fn resolve_single_candidates<T: HasDisplayName>(
    candidates: &[SingleGyroCandidate<T>],
    r_high: f64,
    unique_margin: f64,
) -> (Option<usize>, bool, Option<String>) {
    let Some(c0) = candidates.first() else {
        return (None, false, None);
    };
    if !c0.score.passed_gate {
        return (None, false, None);
    }
    let r0 = c0.score.correlation;
    if r0 < r_high {
        return (
            Some(0),
            false,
            Some(format!(
                "最佳候选相关性偏低 (r={r0:.3} < {r_high:.2})，请从候选列表人工确认"
            )),
        );
    }

    if let Some(c1) = candidates.get(1)
        && c1.score.passed_gate
    {
        let r1 = c1.score.correlation;
        if (r0 - r1) < unique_margin {
            if r0 >= 0.85 && r1 >= 0.85 {
                return (
                    Some(0),
                    true,
                    Some(format!(
                        "发现高度相似的日志副本（{} r={r0:.3} 与 {} r={r1:.3}），已自动选用第一份，可在下方切换",
                        c0.meta.display_name(),
                        c1.meta.display_name()
                    )),
                );
            }
            return (
                Some(0),
                false,
                Some(format!(
                    "前两名候选相关性接近（{} r={r0:.3} 与 {} r={r1:.3}），请从下方候选列表人工核对",
                    c0.meta.display_name(),
                    c1.meta.display_name()
                )),
            );
        }
    }

    (Some(0), true, None)
}

fn sort_and_trim_candidates<T: HasDisplayName>(candidates: &mut Vec<SingleGyroCandidate<T>>) {
    candidates.sort_by(|a, b| {
        b.score
            .passed_gate
            .cmp(&a.score.passed_gate)
            .then_with(|| b.score.correlation.total_cmp(&a.score.correlation))
            .then_with(|| b.score.valid_coverage.total_cmp(&a.score.valid_coverage))
            .then_with(|| {
                a.meta
                    .display_name()
                    .to_ascii_lowercase()
                    .cmp(&b.meta.display_name().to_ascii_lowercase())
            })
    });
    candidates.truncate(5);
}

fn load_o4_for_matching(
    engine: &PipelineEngine,
    mp4_paths: &[PathBuf],
    cancel: &AtomicBool,
    mut on_o4_progress: impl FnMut(f32),
) -> Result<Option<PreparedO4>> {
    let norm_mp4s = normalize_mp4_paths(mp4_paths);
    if norm_mp4s.is_empty() {
        return Err(FpvError::InvalidArgument(
            "请先选择至少 1 个 DJI O4 天空端原片 (.MP4)".into(),
        ));
    }
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    match engine.get_cached_o4_omega(
        &norm_mp4s,
        Some(cancel),
        |_| {},
        |p| on_o4_progress(p as f32),
    ) {
        Ok(o4) => {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let prep = PreparedO4::from_o4(&o4).ok_or_else(|| {
                FpvError::O4Imu("视频陀螺仪有效采样点过少，无法提取 3D 指纹".into())
            })?;
            Ok(Some(prep))
        }
        Err(e) => {
            if cancel.load(Ordering::Relaxed) || e.to_string().contains("取消") {
                Ok(None)
            } else {
                Err(e)
            }
        }
    }
}

pub fn find_matching_bbl_in_dir(
    engine: &PipelineEngine,
    mp4_paths: &[PathBuf],
    bbl_dir: &Path,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(f32, String),
) -> Result<SingleGyroMatchResult<BblQuickMeta>> {
    let (mut bbls, _) = scan_bbls_in_dir(bbl_dir)?;
    let dir_str = bbl_dir.display().to_string();
    if bbls.is_empty() {
        return Ok(SingleGyroMatchResult {
            dir: dir_str,
            total_scanned: 0,
            best_idx: None,
            auto_fill: false,
            ambiguous_warning: None,
            candidates: Vec::new(),
            cancelled: false,
        });
    }

    let Some(prep_o4) = load_o4_for_matching(engine, mp4_paths, cancel, |p| {
        on_progress(
            0.30 * p.clamp(0.0, 1.0),
            "正在读取视频 2000Hz 机载陀螺仪...".into(),
        );
    })?
    else {
        return Ok(SingleGyroMatchResult {
            dir: dir_str,
            total_scanned: 0,
            best_idx: None,
            auto_fill: false,
            ambiguous_warning: None,
            candidates: Vec::new(),
            cancelled: true,
        });
    };

    let vid_dur = prep_o4.total_video_duration_s;
    bbls.sort_by(|a, b| {
        let da = a
            .duration_s
            .map(|d| (d - vid_dur).abs())
            .unwrap_or(f64::INFINITY);
        let db = b
            .duration_s
            .map(|d| (d - vid_dur).abs())
            .unwrap_or(f64::INFINITY);
        da.total_cmp(&db).then_with(|| a.name.cmp(&b.name))
    });

    let total = bbls.len();
    let mut candidates = Vec::new();
    for (idx, meta) in bbls.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(SingleGyroMatchResult {
                dir: dir_str,
                total_scanned: idx,
                best_idx: None,
                auto_fill: false,
                ambiguous_warning: None,
                candidates: Vec::new(),
                cancelled: true,
            });
        }
        on_progress(
            0.30 + 0.70 * (idx as f32 / total as f32),
            format!("正在比对 BBL ({}/{total}): {}", idx + 1, meta.name),
        );
        // Decode directly via `parse_bbl` so scanning never pollutes `PipelineEngine.bbl_cache`.
        let Ok(parsed) = parse_bbl(Path::new(&meta.path)) else {
            continue;
        };
        let Some(prep_bbl) = PreparedBbl::from_bbl(meta.clone(), &parsed) else {
            continue;
        };
        drop(parsed);
        let score = score_bbl_fingerprint(&prep_o4, &prep_bbl);
        candidates.push(SingleGyroCandidate { meta, score });
    }

    sort_and_trim_candidates(&mut candidates);
    let (best_idx, auto_fill, ambiguous_warning) =
        resolve_single_candidates(&candidates, BBL_FINGERPRINT_R_HIGH, BBL_UNIQUE_MARGIN);
    on_progress(1.0, "BBL 陀螺仪比对完成".into());

    Ok(SingleGyroMatchResult {
        dir: dir_str,
        total_scanned: total,
        best_idx,
        auto_fill,
        ambiguous_warning,
        candidates,
        cancelled: false,
    })
}

pub fn find_matching_log_in_dir(
    engine: &PipelineEngine,
    mp4_paths: &[PathBuf],
    log_dir: &Path,
    response_comp_ms: f64,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(f32, String),
) -> Result<SingleGyroMatchResult<FlylogQuickMeta>> {
    let (mut logs, _) = scan_logs_in_dir(log_dir)?;
    let dir_str = log_dir.display().to_string();
    if logs.is_empty() {
        return Ok(SingleGyroMatchResult {
            dir: dir_str,
            total_scanned: 0,
            best_idx: None,
            auto_fill: false,
            ambiguous_warning: None,
            candidates: Vec::new(),
            cancelled: false,
        });
    }

    let Some(prep_o4) = load_o4_for_matching(engine, mp4_paths, cancel, |p| {
        on_progress(
            0.35 * p.clamp(0.0, 1.0),
            "正在读取视频 2000Hz 机载陀螺仪...".into(),
        );
    })?
    else {
        return Ok(SingleGyroMatchResult {
            dir: dir_str,
            total_scanned: 0,
            best_idx: None,
            auto_fill: false,
            ambiguous_warning: None,
            candidates: Vec::new(),
            cancelled: true,
        });
    };

    let vid_dur = prep_o4.total_video_duration_s;
    logs.sort_by(|a, b| {
        let da = a
            .duration_s
            .map(|d| (d - vid_dur).abs())
            .unwrap_or(f64::INFINITY);
        let db = b
            .duration_s
            .map(|d| (d - vid_dur).abs())
            .unwrap_or(f64::INFINITY);
        da.total_cmp(&db).then_with(|| a.name.cmp(&b.name))
    });

    let total = logs.len();
    let mut candidates = Vec::new();
    for (idx, meta) in logs.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(SingleGyroMatchResult {
                dir: dir_str,
                total_scanned: idx,
                best_idx: None,
                auto_fill: false,
                ambiguous_warning: None,
                candidates: Vec::new(),
                cancelled: true,
            });
        }
        on_progress(
            0.35 + 0.65 * (idx as f32 / total as f32),
            format!("正在比对 LOG ({}/{total}): {}", idx + 1, meta.name),
        );
        let Ok(parsed) = parse_flylog(Path::new(&meta.path)) else {
            continue;
        };
        let Some(prep_log) = PreparedLog::from_log(meta.clone(), &parsed) else {
            continue;
        };
        drop(parsed);
        let score = score_log_fingerprint(&prep_o4, &prep_log, response_comp_ms);
        candidates.push(SingleGyroCandidate { meta, score });
    }

    sort_and_trim_candidates(&mut candidates);
    let (best_idx, auto_fill, ambiguous_warning) =
        resolve_single_candidates(&candidates, LOG_FINGERPRINT_R_HIGH, LOG_UNIQUE_MARGIN);
    on_progress(1.0, "LOG 摇杆比对完成".into());

    Ok(SingleGyroMatchResult {
        dir: dir_str,
        total_scanned: total,
        best_idx,
        auto_fill,
        ambiguous_warning,
        candidates,
        cancelled: false,
    })
}

/// Pure 1-to-1 optimal assignment over pre-scored candidate rows using Hungarian algorithm.
pub fn assign_gyro_scores_hungarian(
    scores: &[Vec<GyroMatchScore>],
) -> Vec<Option<(usize, GyroMatchScore)>> {
    let n_rows = scores.len();
    if n_rows == 0 {
        return Vec::new();
    }
    let n_cols = scores[0].len();
    if n_cols == 0 {
        return vec![None; n_rows];
    }

    const UNMATCHED_COST: f64 = 2_000.0;
    const FORBIDDEN_COST: f64 = 1e8;

    let total_cols = n_cols + n_rows;
    let mut cost_mat = vec![vec![FORBIDDEN_COST; total_cols]; n_rows];
    for (r, row_scores) in scores.iter().enumerate() {
        cost_mat[r][n_cols + r] = UNMATCHED_COST;
        for (c, sc) in row_scores.iter().enumerate() {
            if sc.passed_gate {
                let cost = (1.0 - sc.correlation.clamp(0.0, 1.0)) * 1000.0
                    + (1.0 - sc.valid_coverage.clamp(0.0, 1.0)) * 50.0;
                cost_mat[r][c] = cost;
            }
        }
    }

    let ass = hungarian_min_cost(&cost_mat);
    let mut out = vec![None; n_rows];
    for (r, &col) in ass.iter().enumerate() {
        if col < n_cols && scores[r][col].passed_gate {
            out[r] = Some((col, scores[r][col].clone()));
        }
    }
    out
}

fn best_rejection_note(row_scores: &[GyroMatchScore], prefix: &str) -> String {
    let best = row_scores
        .iter()
        .max_by(|a, b| a.correlation.total_cmp(&b.correlation));
    match best {
        Some(sc) if sc.correlation >= 0.45 => {
            if let Some(ref reason) = sc.reject_reason {
                format!("{prefix} 未锁死: {reason}")
            } else {
                format!("{prefix} 陀螺仪未通过校验")
            }
        }
        _ => format!("{prefix} 陀螺仪未匹配"),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn refine_batch_pairs_with_gyro(
    engine: &PipelineEngine,
    pairs: &[BatchPair],
    all_bbls: &[BblQuickMeta],
    all_logs: &[FlylogQuickMeta],
    route_mode: RouteMode,
    full_verify: bool,
    response_comp_ms: f64,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(f32, String),
) -> Result<BatchGyroRefineResult> {
    let need_bbl = matches!(route_mode, RouteMode::Bbl | RouteMode::Both);
    let need_log = matches!(route_mode, RouteMode::Log | RouteMode::Both);

    let bbl_targets: Vec<usize> = if need_bbl {
        (0..pairs.len())
            .filter(|&i| full_verify || !pairs[i].bbl_confident)
            .collect()
    } else {
        Vec::new()
    };
    let log_targets: Vec<usize> = if need_log {
        (0..pairs.len())
            .filter(|&i| full_verify || !pairs[i].log_confident)
            .collect()
    } else {
        Vec::new()
    };

    if bbl_targets.is_empty() && log_targets.is_empty() {
        return Ok(BatchGyroRefineResult {
            updates: Vec::new(),
            processed_videos: 0,
            locked_count: 0,
            still_unmatched_count: 0,
            cancelled: false,
        });
    }

    let bbl_pool_meta: Vec<BblQuickMeta> = if bbl_targets.is_empty() {
        Vec::new()
    } else if full_verify {
        all_bbls.to_vec()
    } else {
        let locked_paths: Vec<&Path> = pairs
            .iter()
            .filter(|p| p.bbl_confident)
            .filter_map(|p| p.bbl.as_ref().map(|b| Path::new(&b.path)))
            .collect();
        all_bbls
            .iter()
            .filter(|b| {
                !locked_paths
                    .iter()
                    .any(|lp| same_dir_ci(lp, Path::new(&b.path)))
            })
            .cloned()
            .collect()
    };

    let log_pool_meta: Vec<FlylogQuickMeta> = if log_targets.is_empty() {
        Vec::new()
    } else if full_verify {
        all_logs.to_vec()
    } else {
        let locked_paths: Vec<&Path> = pairs
            .iter()
            .filter(|p| p.log_confident)
            .filter_map(|p| p.log.as_ref().map(|l| Path::new(&l.path)))
            .collect();
        all_logs
            .iter()
            .filter(|l| {
                !locked_paths
                    .iter()
                    .any(|lp| same_dir_ci(lp, Path::new(&l.path)))
            })
            .cloned()
            .collect()
    };

    // Decode each candidate log ONCE to avoid M*N repeated decoding.
    let mut prepared_bbls: Vec<PreparedBbl> = Vec::with_capacity(bbl_pool_meta.len());
    let total_bbl = bbl_pool_meta.len().max(1);
    for (idx, bm) in bbl_pool_meta.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(BatchGyroRefineResult {
                updates: Vec::new(),
                processed_videos: 0,
                locked_count: 0,
                still_unmatched_count: 0,
                cancelled: true,
            });
        }
        on_progress(
            0.25 * (idx as f32 / total_bbl as f32),
            format!(
                "正在预处理 BBL 指纹 ({}/{}): {}",
                idx + 1,
                total_bbl,
                bm.name
            ),
        );
        if let Ok(parsed) = parse_bbl(Path::new(&bm.path))
            && let Some(pb) = PreparedBbl::from_bbl(bm.clone(), &parsed)
        {
            prepared_bbls.push(pb);
        }
    }

    let mut prepared_logs: Vec<PreparedLog> = Vec::with_capacity(log_pool_meta.len());
    let total_log = log_pool_meta.len().max(1);
    for (idx, lm) in log_pool_meta.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(BatchGyroRefineResult {
                updates: Vec::new(),
                processed_videos: 0,
                locked_count: 0,
                still_unmatched_count: 0,
                cancelled: true,
            });
        }
        on_progress(
            0.25 + 0.10 * (idx as f32 / total_log as f32),
            format!(
                "正在预处理 LOG 指纹 ({}/{}): {}",
                idx + 1,
                total_log,
                lm.name
            ),
        );
        if let Ok(parsed) = parse_flylog(Path::new(&lm.path))
            && let Some(pl) = PreparedLog::from_log(lm.clone(), &parsed)
        {
            prepared_logs.push(pl);
        }
    }

    let bbl_target_set: HashSet<usize> = bbl_targets.iter().copied().collect();
    let log_target_set: HashSet<usize> = log_targets.iter().copied().collect();
    let mut union_targets: Vec<usize> = bbl_target_set.union(&log_target_set).copied().collect();
    union_targets.sort_unstable();

    let mut bbl_rows_pair_idx: Vec<usize> = Vec::new();
    let mut bbl_score_mat: Vec<Vec<GyroMatchScore>> = Vec::new();
    let mut log_rows_pair_idx: Vec<usize> = Vec::new();
    let mut log_score_mat: Vec<Vec<GyroMatchScore>> = Vec::new();
    let mut video_load_err: HashSet<usize> = HashSet::new();

    let total_v = union_targets.len().max(1);
    for (step, &vi) in union_targets.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Ok(BatchGyroRefineResult {
                updates: Vec::new(),
                processed_videos: 0,
                locked_count: 0,
                still_unmatched_count: 0,
                cancelled: true,
            });
        }
        let pair = &pairs[vi];
        let base_prog = 0.35 + 0.60 * (step as f32 / total_v as f32);
        on_progress(
            base_prog,
            format!(
                "正在提取并比对陀螺仪 ({}/{}): {}",
                step + 1,
                total_v,
                pair.video.name
            ),
        );
        let mp4s: Vec<PathBuf> = pair.video.paths.iter().map(PathBuf::from).collect();
        let prep_o4_opt = match load_o4_for_matching(engine, &mp4s, cancel, |p| {
            on_progress(
                base_prog + (0.60 / total_v as f32) * p.clamp(0.0, 1.0),
                format!(
                    "正在提取 O4 陀螺仪 ({}/{}): {}",
                    step + 1,
                    total_v,
                    pair.video.name
                ),
            );
        }) {
            Ok(Some(p)) => Some(p),
            Ok(None) => {
                return Ok(BatchGyroRefineResult {
                    updates: Vec::new(),
                    processed_videos: 0,
                    locked_count: 0,
                    still_unmatched_count: 0,
                    cancelled: true,
                });
            }
            Err(_) => None,
        };

        let Some(prep_o4) = prep_o4_opt else {
            video_load_err.insert(vi);
            continue;
        };

        if bbl_target_set.contains(&vi) && !prepared_bbls.is_empty() {
            let row: Vec<GyroMatchScore> = prepared_bbls
                .iter()
                .map(|pb| score_bbl_fingerprint(&prep_o4, pb))
                .collect();
            bbl_rows_pair_idx.push(vi);
            bbl_score_mat.push(row);
        }
        if log_target_set.contains(&vi) && !prepared_logs.is_empty() {
            let row: Vec<GyroMatchScore> = prepared_logs
                .iter()
                .map(|pl| score_log_fingerprint(&prep_o4, pl, response_comp_ms))
                .collect();
            log_rows_pair_idx.push(vi);
            log_score_mat.push(row);
        }
    }

    struct AssignedSlot<T> {
        meta: Option<T>,
        corr: Option<f64>,
        offset_ms: Option<f64>,
        note: String,
    }

    fn collect_assigned_slots<T: Clone>(
        rows_pair_idx: &[usize],
        assigned: &[Option<(usize, GyroMatchScore)>],
        score_mat: &[Vec<GyroMatchScore>],
        get_meta: impl Fn(usize) -> T,
        prefix: &str,
    ) -> std::collections::HashMap<usize, AssignedSlot<T>> {
        let mut out = std::collections::HashMap::new();
        for (row_i, &vi) in rows_pair_idx.iter().enumerate() {
            let slot = if let Some((col_i, ref sc)) = assigned[row_i] {
                let off_ms = (sc.offset_s * 1000.0 * 10.0).round() / 10.0;
                AssignedSlot {
                    meta: Some(get_meta(col_i)),
                    corr: Some(sc.correlation),
                    offset_ms: Some(off_ms),
                    note: format!(
                        "{prefix} 陀螺仪锁定 r={:.3} · 偏移 {:+.0}ms",
                        sc.correlation, off_ms
                    ),
                }
            } else {
                AssignedSlot {
                    meta: None,
                    corr: None,
                    offset_ms: None,
                    note: best_rejection_note(&score_mat[row_i], prefix),
                }
            };
            out.insert(vi, slot);
        }
        out
    }

    on_progress(0.96, "正在计算全局 1 对 1 最优分配...".into());
    let bbl_assigned = assign_gyro_scores_hungarian(&bbl_score_mat);
    let log_assigned = assign_gyro_scores_hungarian(&log_score_mat);

    let mut bbl_res_by_vi = collect_assigned_slots(
        &bbl_rows_pair_idx,
        &bbl_assigned,
        &bbl_score_mat,
        |col_i| prepared_bbls[col_i].meta.clone(),
        "BBL",
    );
    let mut log_res_by_vi = collect_assigned_slots(
        &log_rows_pair_idx,
        &log_assigned,
        &log_score_mat,
        |col_i| prepared_logs[col_i].meta.clone(),
        "LOG",
    );

    let mut updates = Vec::with_capacity(union_targets.len());
    let mut locked_count = 0usize;
    let mut still_unmatched_count = 0usize;

    for &vi in &union_targets {
        let mut upd = BatchGyroPairUpdate {
            pair_idx: vi,
            bbl_updated: false,
            bbl: None,
            bbl_corr: None,
            bbl_offset_ms: None,
            bbl_note: None,
            log_updated: false,
            log: None,
            log_corr: None,
            log_offset_ms: None,
            log_note: None,
        };

        if video_load_err.contains(&vi) {
            if bbl_target_set.contains(&vi) {
                upd.bbl_updated = true;
                upd.bbl_note = Some("O4 陀螺仪读取失败".into());
            }
            if log_target_set.contains(&vi) {
                upd.log_updated = true;
                upd.log_note = Some("O4 陀螺仪读取失败".into());
            }
            still_unmatched_count += 1;
            updates.push(upd);
            continue;
        }

        if bbl_target_set.contains(&vi) {
            upd.bbl_updated = true;
            if let Some(slot) = bbl_res_by_vi.remove(&vi) {
                upd.bbl = slot.meta;
                upd.bbl_corr = slot.corr;
                upd.bbl_offset_ms = slot.offset_ms;
                upd.bbl_note = Some(slot.note);
            } else {
                upd.bbl = None;
                upd.bbl_note = Some("目录内无可用 BBL 候选".into());
            }
        }

        if log_target_set.contains(&vi) {
            upd.log_updated = true;
            if let Some(slot) = log_res_by_vi.remove(&vi) {
                upd.log = slot.meta;
                upd.log_corr = slot.corr;
                upd.log_offset_ms = slot.offset_ms;
                upd.log_note = Some(slot.note);
            } else {
                upd.log = None;
                upd.log_note = Some("目录内无可用 LOG 候选".into());
            }
        }

        let got_lock = match route_mode {
            RouteMode::Bbl => upd.bbl.is_some(),
            RouteMode::Log => upd.log.is_some(),
            RouteMode::Both => upd.bbl.is_some() || upd.log.is_some(),
        };
        if got_lock {
            locked_count += 1;
        } else {
            still_unmatched_count += 1;
        }
        updates.push(upd);
    }

    on_progress(1.0, "陀螺仪精配完成".into());
    Ok(BatchGyroRefineResult {
        updates,
        processed_videos: union_targets.len(),
        locked_count,
        still_unmatched_count,
        cancelled: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::DEFAULT_RESPONSE_COMP_MS;
    use crate::flylog::parse_flylog_str;
    use crate::o4_imu::O4OmegaData;
    use std::collections::HashMap;

    fn make_flight_o4_and_bbl(
        seed: f64,
        o4_dur: f64,
        bbl_dur: f64,
        offset_s: f64,
        gap: Option<(f64, f64)>,
        rotate_90: bool,
    ) -> (O4OmegaData, BblData) {
        let o4_fs = 200.0;
        let n_o4 = (o4_dur * o4_fs) as usize;
        let rot = if rotate_90 {
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        } else {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        };
        let eval_gyro = |t: f64| -> [f64; 3] {
            let r = 190.0 * ((1.5 + seed * 0.37) * t + seed).sin()
                + 80.0 * ((3.8 + seed * 0.21) * t).cos();
            let p = 145.0 * ((1.1 + seed * 0.29) * t + 0.4).cos()
                - 65.0 * ((2.9 + seed * 0.33) * t).sin();
            let y = 115.0 * ((0.8 + seed * 0.41) * t + 0.9).sin()
                + 50.0 * ((2.4 + seed * 0.19) * t).cos();
            [r, p, y]
        };

        let mut t_o4 = Vec::with_capacity(n_o4);
        let mut w_o4 = Vec::with_capacity(n_o4);
        for i in 0..n_o4 {
            let t = i as f64 / o4_fs;
            let g = eval_gyro(t + offset_s);
            t_o4.push(t);
            w_o4.push([
                rot[0][0] * g[0] + rot[0][1] * g[1] + rot[0][2] * g[2],
                rot[1][0] * g[0] + rot[1][1] * g[1] + rot[1][2] * g[2],
                rot[2][0] * g[0] + rot[2][1] * g[1] + rot[2][2] * g[2],
            ]);
        }
        let o4 = O4OmegaData {
            t_s: t_o4,
            w_dps: w_o4,
            total_video_duration_s: o4_dur,
            quaternion_count: n_o4 + 1,
            camera_model: "DJI O4P".into(),
        };

        let b_fs = 500.0;
        let n_b = (bbl_dur * b_fs) as usize;
        let mut t_b = Vec::with_capacity(n_b);
        let mut g_b = Vec::with_capacity(n_b);
        let mut m_n = Vec::with_capacity(n_b);
        let mut m_r = Vec::with_capacity(n_b);
        for i in 0..n_b {
            let t = i as f64 / b_fs;
            if let Some((gs, ge)) = gap
                && t > gs
                && t < ge
            {
                continue;
            }
            t_b.push(t);
            g_b.push(eval_gyro(t));
            m_n.push([0.4, 0.4, 0.4, 0.4]);
            m_r.push([1400.0, 1400.0, 1400.0, 1400.0]);
        }
        let bbl = BblData {
            t_s: t_b,
            gyro_dps: g_b,
            motor_norm: m_n,
            motor_raw: m_r,
            erpm: None,
            rc_cmd: None,
            quat: None,
            vbat: None,
            curr: None,
            sample_rate_hz: b_fs,
            duration_s: bbl_dur,
            frame_count: n_b,
            headers: HashMap::new(),
            has_motor_data: true,
            has_gyro_data: true,
            has_valid_rpm: false,
            quat_scale_confident: false,
            dropped_frames: 0,
            resync_count: 0,
            truncated_tail: false,
            gap_intervals: gap.into_iter().collect(),
        };
        (o4, bbl)
    }

    fn dummy_bbl_meta(name: &str, dur: f64) -> BblQuickMeta {
        BblQuickMeta {
            path: format!(r"H:\bbl\{name}"),
            name: name.into(),
            size: 100_000,
            valid: true,
            start_ts: 1000.0,
            has_header_ts: false,
            start_time_str: String::new(),
            duration_s: Some(dur),
            reason: String::new(),
        }
    }

    fn dummy_log_meta(name: &str, dur: f64) -> FlylogQuickMeta {
        FlylogQuickMeta {
            path: format!(r"H:\log\{name}"),
            name: name.into(),
            size: 20_000,
            valid: true,
            start_ts: 1000.0,
            duration_s: Some(dur),
            reason: String::new(),
        }
    }

    #[test]
    fn bbl_and_log_fingerprints_identify_rotated_and_partial_flights() {
        // Flight A (rotated 90 deg + 0.65s offset) vs Flight B (different flight, exact same 32s length!)
        let (o4_a, bbl_a) = make_flight_o4_and_bbl(1.0, 32.0, 33.5, 0.65, None, true);
        let (o4_b, bbl_b) = make_flight_o4_and_bbl(3.7, 32.0, 33.5, 0.30, None, false);

        let prep_o4_a = PreparedO4::from_o4(&o4_a).unwrap();
        let prep_o4_b = PreparedO4::from_o4(&o4_b).unwrap();
        let prep_bbl_a =
            PreparedBbl::from_bbl(dummy_bbl_meta("flight_a.bbl", 33.5), &bbl_a).unwrap();
        let prep_bbl_b =
            PreparedBbl::from_bbl(dummy_bbl_meta("flight_b.bbl", 33.5), &bbl_b).unwrap();

        let score_aa = score_bbl_fingerprint(&prep_o4_a, &prep_bbl_a);
        let score_ab = score_bbl_fingerprint(&prep_o4_a, &prep_bbl_b);
        assert!(score_aa.passed_gate, "aa={score_aa:?}");
        assert!(score_aa.correlation > 0.90, "r={}", score_aa.correlation);
        assert!(
            (score_aa.offset_s - 0.65).abs() < 0.04,
            "off={}",
            score_aa.offset_s
        );
        assert!(!score_ab.passed_gate, "ab should fail: {score_ab:?}");
        assert!(score_ab.correlation < 0.45);

        // Mid-flight SW3 recording: 65% coverage passes; 30% coverage fails with coverage note
        let (_, bbl_65) = make_flight_o4_and_bbl(1.0, 32.0, 33.5, 0.65, Some((0.5, 11.7)), true);
        let (_, bbl_30) = make_flight_o4_and_bbl(1.0, 32.0, 33.5, 0.65, Some((0.5, 22.9)), true);
        let sc65 = score_bbl_fingerprint(
            &prep_o4_a,
            &PreparedBbl::from_bbl(dummy_bbl_meta("cov65.bbl", 33.5), &bbl_65).unwrap(),
        );
        let sc30 = score_bbl_fingerprint(
            &prep_o4_a,
            &PreparedBbl::from_bbl(dummy_bbl_meta("cov30.bbl", 33.5), &bbl_30).unwrap(),
        );
        assert!(sc65.passed_gate, "sc65={sc65:?}");
        assert!(!sc30.passed_gate);
        assert!(
            sc30.reject_reason
                .as_deref()
                .unwrap_or("")
                .contains("不足 50%"),
            "sc30={sc30:?}"
        );

        // Hungarian 1-to-1 batch assignment swaps back two equal-duration flights
        let score_ba = score_bbl_fingerprint(&prep_o4_b, &prep_bbl_a);
        let score_bb = score_bbl_fingerprint(&prep_o4_b, &prep_bbl_b);
        let matrix = vec![
            vec![score_ab.clone(), score_aa.clone()],
            vec![score_bb.clone(), score_ba.clone()],
        ];
        let assigned = assign_gyro_scores_hungarian(&matrix);
        assert_eq!(assigned[0].as_ref().unwrap().0, 1);
        assert_eq!(assigned[1].as_ref().unwrap().0, 0);

        // Flylog 3D stick-to-gyro fingerprint
        let build_log = |seed: f64| -> String {
            let mut lines = Vec::new();
            for k in 0..=670 {
                let t = k as f64 * 0.05;
                let r = 190.0 * ((1.5 + seed * 0.37) * t + seed).sin()
                    + 80.0 * ((3.8 + seed * 0.21) * t).cos();
                let p = 145.0 * ((1.1 + seed * 0.29) * t + 0.4).cos()
                    - 65.0 * ((2.9 + seed * 0.33) * t).sin();
                let y = 115.0 * ((0.8 + seed * 0.41) * t + 0.9).sin()
                    + 50.0 * ((2.4 + seed * 0.19) * t).cos();
                lines.push(format!(
                    "{t:.3},100,{:.2},{:.2},{:.2}",
                    -y * 3.0,
                    p * 3.0,
                    r * 3.0
                ));
            }
            lines.join("\n")
        };
        let log_a = parse_flylog_str(&build_log(1.0)).unwrap();
        let log_b = parse_flylog_str(&build_log(3.7)).unwrap();
        let sc_la = score_log_fingerprint(
            &prep_o4_a,
            &PreparedLog::from_log(dummy_log_meta("a.log", 33.5), &log_a).unwrap(),
            DEFAULT_RESPONSE_COMP_MS,
        );
        let sc_lb = score_log_fingerprint(
            &prep_o4_a,
            &PreparedLog::from_log(dummy_log_meta("b.log", 33.5), &log_b).unwrap(),
            DEFAULT_RESPONSE_COMP_MS,
        );
        assert!(sc_la.passed_gate, "sc_la={sc_la:?}");
        assert!(sc_la.correlation > 0.85);
        assert!(!sc_lb.passed_gate, "sc_lb={sc_lb:?}");

        // Duplicate high-similarity candidate resolution
        let dup_cands = vec![
            SingleGyroCandidate {
                meta: dummy_bbl_meta("copy1.bbl", 33.5),
                score: GyroMatchScore {
                    correlation: 0.985,
                    offset_s: 0.65,
                    valid_coverage: 1.0,
                    passed_gate: true,
                    reject_reason: None,
                },
            },
            SingleGyroCandidate {
                meta: dummy_bbl_meta("copy2.bbl", 33.5),
                score: GyroMatchScore {
                    correlation: 0.980,
                    offset_s: 0.65,
                    valid_coverage: 1.0,
                    passed_gate: true,
                    reject_reason: None,
                },
            },
        ];
        let (best, auto_fill, warn) =
            resolve_single_candidates(&dup_cands, BBL_FINGERPRINT_R_HIGH, BBL_UNIQUE_MARGIN);
        assert_eq!(best, Some(0));
        assert!(auto_fill);
        assert!(warn.unwrap().contains("副本"));
    }

    #[test]
    fn find_matching_bbl_empty_dir_and_cancel_do_not_fail() {
        let dir = std::env::temp_dir().join(format!("fpv_gyro_empty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let engine = PipelineEngine::new();
        let cancel = AtomicBool::new(false);
        // Empty dir short-circuits BEFORE probing mp4_paths
        let res = find_matching_bbl_in_dir(
            &engine,
            &[PathBuf::from("nonexistent_video.mp4")],
            &dir,
            &cancel,
            |_, _| {},
        )
        .unwrap();
        assert_eq!(res.total_scanned, 0);
        assert!(!res.auto_fill);
        assert!(!res.cancelled);

        // Pre-cancelled with non-empty dir returns cancelled=true cleanly
        std::fs::write(dir.join("btfl_001.bbl"), vec![b'P'; 25_000]).unwrap();
        cancel.store(true, Ordering::Relaxed);
        let res_c = find_matching_bbl_in_dir(
            &engine,
            &[PathBuf::from("nonexistent_video.mp4")],
            &dir,
            &cancel,
            |_, _| {},
        )
        .unwrap();
        assert!(res_c.cancelled);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refine_batch_pairs_skips_confident_and_honors_cancel() {
        use crate::pairing::VideoGroup;
        let engine = PipelineEngine::new();
        let cancel = AtomicBool::new(false);
        let conf_pair = BatchPair {
            video: VideoGroup {
                path: "v1.mp4".into(),
                paths: vec!["v1.mp4".into()],
                segments: vec![],
                is_merged: false,
                name: "v1.mp4".into(),
                size: 1000,
                duration_s: 30.0,
                width: 3840,
                height: 2880,
                codec: "hevc".into(),
                fps: 59.94,
                has_djmd: true,
                has_audio: false,
                start_ts: 100.0,
            },
            bbl: Some(dummy_bbl_meta("b1.bbl", 30.0)),
            log: None,
            bbl_confident: true,
            log_confident: false,
            bbl_gyro_corr: None,
            log_gyro_corr: None,
            checked: true,
            note: String::new(),
        };

        // full_verify=false with all confident in BBL mode returns 0 processed immediately
        let res = refine_batch_pairs_with_gyro(
            &engine,
            std::slice::from_ref(&conf_pair),
            &[dummy_bbl_meta("b1.bbl", 30.0)],
            &[],
            RouteMode::Bbl,
            false,
            DEFAULT_RESPONSE_COMP_MS,
            &cancel,
            |_, _| {},
        )
        .unwrap();
        assert_eq!(res.processed_videos, 0);
        assert!(res.updates.is_empty());
        assert!(!res.cancelled);

        // full_verify=true with cancel=true returns cancelled=true with empty updates
        cancel.store(true, Ordering::Relaxed);
        let res_c = refine_batch_pairs_with_gyro(
            &engine,
            &[conf_pair],
            &[dummy_bbl_meta("b1.bbl", 30.0)],
            &[],
            RouteMode::Bbl,
            true,
            DEFAULT_RESPONSE_COMP_MS,
            &cancel,
            |_, _| {},
        )
        .unwrap();
        assert!(res_c.cancelled);
        assert!(res_c.updates.is_empty());
    }
}
