//! Dual-mode 3D automatic audio/video alignment engine:
//! - Method A (`align_bbl_to_o4`): 3D gyro-to-gyro FFT cross-correlation + multi-window drift check
//! - Method B (`align_flylog_to_o4`): 3D stick-to-gyro FFT cross-correlation + response comp
//!   + proper orthogonal O4-to-body rotation fitting for cross-source fusion

use std::path::PathBuf;

use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};

use crate::bbl_parser::{BblData, parse_bbl};
use crate::dsp::{
    compute_valid_coverage_s, fft_xcorr_channels, fit_o4_to_body_rotation, interp_nd, lstsq_3x3,
    mat_mul_row, resample_antialiased_3d, smooth_3d_same, svd_procrustes_rotation,
};
use crate::error::{FpvError, Result};
use crate::flylog::{FlylogData, parse_flylog};
use crate::o4_imu::{O4OmegaData, load_o4_omega_sequence};

pub const DEFAULT_RESPONSE_COMP_MS: f64 = 12.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignResult {
    pub method: String,
    pub offset_s: f64,
    pub offset_ms: f64,
    pub raw_offset_ms: Option<f64>,
    pub response_comp_ms: Option<f64>,
    pub correlation: f64,
    pub rot_confidence: Option<f64>,
    pub drift_ppm: Option<f64>,
    pub max_residual_ms: Option<f64>,
    pub valid_window_count: Option<usize>,
    pub valid_coverage: f64,
    pub gap_intervals: Vec<(f64, f64)>,
    pub o4_duration_s: f64,
    pub log_duration_s: f64,
}

#[derive(Debug, Clone)]
pub struct FlylogAlignOutput {
    pub align: AlignResult,
    pub o4_omega: O4OmegaData,
    pub r_o4_to_body: [[f64; 3]; 3],
    pub rot_confidence: f64,
}

fn compute_max_search_s(dur_a: f64, dur_b: f64) -> f64 {
    let upper = (dur_a.max(dur_b) - 2.0).max(1.0);
    let desired = ((dur_a - dur_b).abs() + 15.0).max(30.0);
    upper.min(desired)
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

fn build_uniform_grid(t_end: f64, dt: f64) -> Vec<f64> {
    if t_end <= 0.0 {
        return Vec::new();
    }
    let n = (t_end / dt).ceil() as usize;
    let mut g = Vec::with_capacity(n);
    let mut k = 0usize;
    loop {
        let t = k as f64 * dt;
        if t >= t_end {
            break;
        }
        g.push(t);
        k += 1;
    }
    g
}

fn linear_fit(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        num += (x - mx) * (y - my);
        den += (x - mx) * (x - mx);
    }
    let slope = if den > 1e-18 { num / den } else { 0.0 };
    let intercept = my - slope * mx;
    (slope, intercept)
}

/// Method A: 3D Gyro-to-Gyro cross-correlation between DJI O4 IMU and Betaflight BBL.
pub fn align_bbl_to_o4_data(
    o4: &O4OmegaData,
    bbl: &BblData,
    mut emit: impl FnMut(&str),
) -> Result<AlignResult> {
    if !bbl.has_gyro_data {
        return Err(FpvError::Alignment(
            "黑匣子 .bbl 文件不包含三轴陀螺仪字段（gyroADC/gyroUnfilt），无法进行 3D 自动对齐"
                .into(),
        ));
    }
    if bbl.frame_count < 50 {
        return Err(FpvError::Alignment(
            "黑匣子 .bbl 文件中没有有效陀螺仪帧（可能是未开启录制开关的 6KB 空日志）".into(),
        ));
    }
    let t_o4_last = *o4.t_s.last().unwrap_or(&0.0);
    let t_bbl_last = *bbl.t_s.last().unwrap_or(&0.0);

    let fs = 500.0;
    let dt = 1.0 / fs;
    let grid_o4 = build_uniform_grid(t_o4_last, dt);
    let grid_bbl = build_uniform_grid(t_bbl_last, dt);

    let wo_res = resample_antialiased_3d(&o4.t_s, &o4.w_dps, &grid_o4, fs, Some(210.0), None);
    let wo = smooth_3d_same(&wo_res, 9);
    let wb_res = interp_nd(&grid_bbl, &bbl.t_s, &bbl.gyro_dps);
    let mut wb = smooth_3d_same(&wb_res, 9);

    let has_gaps = !bbl.gap_intervals.is_empty();
    let mut valid_b = vec![true; grid_bbl.len()];
    if has_gaps {
        for &(gs, ge) in &bbl.gap_intervals {
            if ge - gs > 0.15 {
                for (i, &t) in grid_bbl.iter().enumerate() {
                    if t > gs && t < ge {
                        valid_b[i] = false;
                        wb[i] = [0.0; 3];
                    }
                }
            }
        }
    }
    let mask_b_vec: Option<Vec<f64>> = if has_gaps {
        Some(valid_b.iter().map(|&v| if v { 1.0 } else { 0.0 }).collect())
    } else {
        None
    };

    let max_search = compute_max_search_s(t_o4_last, t_bbl_last);
    // Stage 1: rotation-invariant magnitude correlation
    let (tau_coarse, _, eff_max_1) = fft_xcorr_channels(
        &[vec3_norms(&wo)],
        &[vec3_norms(&wb)],
        fs,
        max_search,
        mask_b_vec.as_deref(),
    );
    let k0 = (tau_coarse * fs).round() as isize;

    // Stage 2: SVD Procrustes rotation fit
    let (a_ov, b_ov) = {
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
    };
    if a_ov.len() < 50 {
        return Err(FpvError::Alignment(
            "黑匣子与视频有效重叠时长过短，无法完成 3D 姿态匹配，疑似配对错误".into(),
        ));
    }
    let r_mat = svd_procrustes_rotation(&a_ov, &b_ov);
    let wb_rot: Vec<[f64; 3]> = wb.iter().map(|&v| mat_mul_row(v, &r_mat)).collect();

    // Stage 3: 3D vector FFT cross-correlation
    let (tau_3d, r_3d, eff_max_3) = fft_xcorr_channels(
        &to_3cols(&wo),
        &to_3cols(&wb_rot),
        fs,
        max_search,
        mask_b_vec.as_deref(),
    );
    let eff_max = eff_max_1.min(eff_max_3);

    const R_MIN: f64 = 0.50;
    if r_3d < R_MIN || tau_3d.abs() >= eff_max - 0.05 || (tau_3d - tau_coarse).abs() > 0.25 {
        return Err(FpvError::Alignment(format!(
            "黑匣子对齐置信度不足（r={r_3d:.3}，粗对齐={:+.0}ms，3D对齐={:+.0}ms，搜索范围=±{eff_max:.1}s），疑似配对错误或非同一趟飞行",
            tau_coarse * 1000.0,
            tau_3d * 1000.0,
        )));
    }

    // Stage 4: Multi-window drift & consistency check
    let overlap_start = 0.0f64.max(-tau_3d);
    let overlap_end = t_o4_last.min(t_bbl_last - tau_3d);
    let dur_overlap = overlap_end - overlap_start;
    let mut win_pts: Vec<(f64, f64)> = Vec::new();

    if dur_overlap >= 24.0 {
        let win_s = (dur_overlap / 4.0).min(12.0);
        let t_start = overlap_start + 2.0;
        let t_end = overlap_end - win_s - 2.0;
        if t_end > t_start + 2.0 {
            let mut planner = RealFftPlanner::<f64>::new();
            for step in 0..5 {
                let t0 = t_start + (t_end - t_start) * (step as f64 / 4.0);
                let i0 = (t0 * fs) as usize;
                let i1 = ((t0 + win_s) * fs) as usize;
                if i1 > wo.len() || i1 <= i0 + 16 {
                    continue;
                }
                let pad = (0.4 * fs) as isize;
                let b0i = (((t0 + tau_3d) * fs) as isize - pad).max(0) as usize;
                let b1i = ((((t0 + tau_3d + win_s) * fs) as isize + pad).max(0) as usize)
                    .min(wb_rot.len());
                if b1i <= b0i + (i1 - i0) + 4 {
                    continue;
                }
                if has_gaps {
                    let v_frac = valid_b[b0i..b1i].iter().filter(|&&v| v).count() as f64
                        / (b1i - b0i) as f64;
                    if v_frac < 0.95 {
                        continue;
                    }
                }
                let len_a = i1 - i0;
                let len_b = b1i - b0i;
                let nn = (len_a + len_b).next_power_of_two();
                let r2c = planner.plan_fft_forward(nn);
                let c2r = planner.plan_fft_inverse(nn);

                let mut ma = [0.0; 3];
                let mut mb = [0.0; 3];
                for v in &wo[i0..i1] {
                    for c in 0..3 {
                        ma[c] += v[c];
                    }
                }
                for v in &wb_rot[b0i..b1i] {
                    for c in 0..3 {
                        mb[c] += v[c];
                    }
                }
                for c in 0..3 {
                    ma[c] /= len_a as f64;
                    mb[c] /= len_b as f64;
                }

                let mut ccc = vec![0.0; nn];
                let mut a_buf = vec![0.0; nn];
                let mut b_buf = vec![0.0; nn];
                let mut fa = r2c.make_output_vec();
                let mut fb = r2c.make_output_vec();
                let mut out_c = c2r.make_output_vec();
                let inv_nn = 1.0 / nn as f64;

                for c in 0..3 {
                    a_buf.fill(0.0);
                    b_buf.fill(0.0);
                    for j in 0..len_a {
                        a_buf[j] = wo[i0 + j][c] - ma[c];
                    }
                    for j in 0..len_b {
                        b_buf[j] = wb_rot[b0i + j][c] - mb[c];
                    }
                    r2c.process(&mut a_buf, &mut fa).expect("fft");
                    r2c.process(&mut b_buf, &mut fb).expect("fft");
                    for (xa, xb) in fa.iter_mut().zip(fb.iter()) {
                        *xa = (xa.conj() * *xb) * inv_nn;
                    }
                    c2r.process(&mut fa, &mut out_c).expect("ifft");
                    for k in 0..nn {
                        ccc[k] += out_c[k];
                    }
                }

                let n_lags = len_b - len_a + 1;
                let vv = &ccc[..n_lags];
                let bii = vv
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                if bii == 0 || bii + 1 >= n_lags {
                    continue;
                }
                // Window Pearson correlation
                let mut m_sb = [0.0; 3];
                for j in 0..len_a {
                    for c in 0..3 {
                        m_sb[c] += wb_rot[b0i + bii + j][c] - mb[c];
                    }
                }
                for v in &mut m_sb {
                    *v /= len_a as f64;
                }
                let mut dot = 0.0;
                let mut na2 = 0.0;
                let mut nb2 = 0.0;
                for j in 0..len_a {
                    for c in 0..3 {
                        let da = wo[i0 + j][c] - ma[c];
                        let db = (wb_rot[b0i + bii + j][c] - mb[c]) - m_sb[c];
                        dot += da * db;
                        na2 += da * da;
                        nb2 += db * db;
                    }
                }
                let denom_norm = na2.sqrt() * nb2.sqrt();
                let r_win = if denom_norm > 1e-12 {
                    dot / denom_norm
                } else {
                    0.0
                };
                if r_win < 0.60 {
                    continue;
                }
                let denom = vv[bii - 1] - 2.0 * vv[bii] + vv[bii + 1];
                let ssub = if denom.abs() > 1e-12 {
                    0.5 * (vv[bii - 1] - vv[bii + 1]) / denom
                } else {
                    0.0
                };
                let ab = ((b0i as isize - i0 as isize + bii as isize) as f64 + ssub) / fs;
                if (ab - tau_3d).abs() > 0.05 {
                    continue;
                }
                win_pts.push((t0 + win_s * 0.5, ab));
            }
        }
    }

    let mut drift_ppm = None;
    let mut max_res_ms = None;
    let tau_final = if win_pts.len() >= 3 {
        let ts_m: Vec<f64> = win_pts.iter().map(|p| p.0).collect();
        let offs: Vec<f64> = win_pts.iter().map(|p| p.1).collect();
        let (sl, ic) = linear_fit(&ts_m, &offs);
        let d_ppm = sl * 1e6;
        let m_res = ts_m
            .iter()
            .zip(offs.iter())
            .map(|(&t, &o)| ((o - (sl * t + ic)) * 1000.0).abs())
            .fold(0.0f64, f64::max);
        drift_ppm = Some((d_ppm * 100.0).round() / 100.0);
        max_res_ms = Some((m_res * 100.0).round() / 100.0);
        if m_res > 10.0 {
            emit(&format!(
                "多窗口漂移拟合残差较大 ({m_res:.2} ms > 10 ms)，自动回退采用全局 3D 偏移 {:+.1} ms",
                tau_3d * 1000.0
            ));
            tau_3d
        } else {
            let mid_t = 0.5 * (overlap_start + overlap_end);
            sl * mid_t + ic
        }
    } else {
        tau_3d
    };

    let valid_cov_s = compute_valid_coverage_s(
        tau_final,
        o4.total_video_duration_s,
        t_bbl_last,
        &bbl.gap_intervals,
    );
    let valid_cov_ratio = valid_cov_s / o4.total_video_duration_s.max(1e-6);
    if valid_cov_ratio < 0.50 {
        return Err(FpvError::Alignment(format!(
            "有效飞行日志覆盖不足：扣除停录缺口后黑匣子仅覆盖视频时长的 {:.1}%（低于 50% 门槛），疑似中途长时间暂停录制或日志配对错误",
            valid_cov_ratio * 100.0
        )));
    }

    let drift_txt = match (drift_ppm, max_res_ms) {
        (Some(d), Some(m)) => format!("{d:+.1} ppm | 最大残差 {m:.2} ms"),
        _ => "数据不足".to_string(),
    };
    emit(&format!(
        "双陀螺仪 3D 对齐完成: 偏移 {:+.1} ms | 相关系数 r={r_3d:.3} | 有效覆盖 {:.1}% | 漂移 {drift_txt}（有效窗口 {}/5）",
        tau_final * 1000.0,
        valid_cov_ratio * 100.0,
        win_pts.len(),
    ));

    Ok(AlignResult {
        method: "bbl_3d_gyro".to_string(),
        offset_s: tau_final,
        offset_ms: (tau_final * 100_000.0).round() / 100.0,
        raw_offset_ms: None,
        response_comp_ms: None,
        correlation: (r_3d * 10_000.0).round() / 10_000.0,
        rot_confidence: None,
        drift_ppm,
        max_residual_ms: max_res_ms,
        valid_window_count: Some(win_pts.len()),
        valid_coverage: (valid_cov_ratio * 10_000.0).round() / 10_000.0,
        gap_intervals: bbl.gap_intervals.clone(),
        o4_duration_s: (o4.total_video_duration_s * 1000.0).round() / 1000.0,
        log_duration_s: (t_bbl_last * 1000.0).round() / 1000.0,
    })
}

pub fn align_bbl_to_o4(
    mp4_paths: &[PathBuf],
    bbl_path: &std::path::Path,
    bbl_opt: Option<&BblData>,
    mut emit: impl FnMut(&str),
) -> Result<AlignResult> {
    let o4 = load_o4_omega_sequence(mp4_paths, &mut emit)?;
    let owned_bbl;
    let bbl = match bbl_opt {
        Some(b) => b,
        None => {
            let name = bbl_path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            emit(&format!("正在原生解码飞控黑匣子 {name}..."));
            owned_bbl = parse_bbl(bbl_path)?;
            &owned_bbl
        }
    };
    align_bbl_to_o4_data(&o4, bbl, emit)
}

/// Method B: 3D Stick-to-Gyro cross-correlation between EdgeTX `.log` and DJI O4 IMU.
pub fn align_flylog_to_o4_data(
    o4: O4OmegaData,
    log: &FlylogData,
    response_comp_ms: f64,
    mut emit: impl FnMut(&str),
) -> Result<FlylogAlignOutput> {
    let t_o4_last = *o4.t_s.last().unwrap_or(&0.0);
    let t_log_last = *log.t_s.last().unwrap_or(&0.0);

    // Unified Betaflight body frame: [Roll (+right), Pitch (+nose-down), Yaw (+left/CCW)]
    let sticks_body: Vec<[f64; 3]> = log.sticks.iter().map(|s| [s[3], s[2], -s[1]]).collect();

    let fs = 100.0;
    let dt = 1.0 / fs;
    let grid_o4 = build_uniform_grid(t_o4_last, dt);
    let grid_log = build_uniform_grid(t_log_last, dt);

    let wo_res = resample_antialiased_3d(&o4.t_s, &o4.w_dps, &grid_o4, fs, Some(40.0), None);
    let wo = smooth_3d_same(&wo_res, 5);
    let ws_res = interp_nd(&grid_log, &log.t_s, &sticks_body);
    let mut ws = smooth_3d_same(&ws_res, 5);

    let has_gaps = !log.gap_intervals.is_empty();
    let mut valid_l = vec![true; grid_log.len()];
    if has_gaps {
        for &(gs, ge) in &log.gap_intervals {
            if ge - gs > 0.15 {
                for (i, &t) in grid_log.iter().enumerate() {
                    if t > gs && t < ge {
                        valid_l[i] = false;
                        ws[i] = [0.0; 3];
                    }
                }
            }
        }
    }
    let mask_l_vec: Option<Vec<f64>> = if has_gaps {
        Some(valid_l.iter().map(|&v| if v { 1.0 } else { 0.0 }).collect())
    } else {
        None
    };

    let max_search = compute_max_search_s(t_o4_last, t_log_last);
    let (tau_coarse, _, eff_max_1) = fft_xcorr_channels(
        &[vec3_norms(&wo)],
        &[vec3_norms(&ws)],
        fs,
        max_search,
        mask_l_vec.as_deref(),
    );
    let k0 = (tau_coarse * fs).round() as isize;

    let (a_ov, b_ov) = {
        let mut a_v = Vec::new();
        let mut b_v = Vec::new();
        if k0 >= 0 {
            let k = k0 as usize;
            let len = wo.len().min(ws.len().saturating_sub(k));
            for i in 0..len {
                if !has_gaps || valid_l[k + i] {
                    a_v.push(ws[k + i]);
                    b_v.push(wo[i]);
                }
            }
        } else {
            let k = (-k0) as usize;
            let len = wo.len().saturating_sub(k).min(ws.len());
            for i in 0..len {
                if !has_gaps || valid_l[i] {
                    a_v.push(ws[i]);
                    b_v.push(wo[k + i]);
                }
            }
        }
        (a_v, b_v)
    };
    if a_ov.len() < 30 {
        return Err(FpvError::Alignment(
            "遥控器日志与视频有效重叠时长过短，无法完成摇杆-陀螺仪匹配，疑似配对错误".into(),
        ));
    }
    let m_mat = lstsq_3x3(&a_ov, &b_ov);

    let mut ws_mean = [0.0; 3];
    let mut cnt_m = 0usize;
    for (i, v) in ws.iter().enumerate() {
        if !has_gaps || valid_l[i] {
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
    let mut ws_pred: Vec<[f64; 3]> = ws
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
            if !valid_l[i] {
                *v = [0.0; 3];
            }
        }
    }

    let (tau_raw, r_3d, eff_max_3) = fft_xcorr_channels(
        &to_3cols(&wo),
        &to_3cols(&ws_pred),
        fs,
        max_search,
        mask_l_vec.as_deref(),
    );
    let eff_max = eff_max_1.min(eff_max_3);

    const R_MIN: f64 = 0.40;
    if r_3d < R_MIN || tau_raw.abs() >= eff_max - 0.05 || (tau_raw - tau_coarse).abs() > 0.25 {
        return Err(FpvError::Alignment(format!(
            "遥控器日志对齐置信度不足（r={r_3d:.3}，粗对齐={:+.0}ms，3D对齐={:+.0}ms，搜索范围=±{eff_max:.1}s），疑似配对错误或非同一趟飞行",
            tau_coarse * 1000.0,
            tau_raw * 1000.0,
        )));
    }

    let tau_final = tau_raw + response_comp_ms / 1000.0;
    let valid_cov_s = compute_valid_coverage_s(
        tau_final,
        o4.total_video_duration_s,
        t_log_last,
        &log.gap_intervals,
    );
    let valid_cov_ratio = valid_cov_s / o4.total_video_duration_s.max(1e-6);
    if valid_cov_ratio < 0.50 {
        return Err(FpvError::Alignment(format!(
            "有效飞行日志覆盖不足：扣除停录缺口后遥控器日志仅覆盖视频时长的 {:.1}%（低于 50% 门槛），疑似中途暂停记录或日志配对错误",
            valid_cov_ratio * 100.0
        )));
    }

    // Fit proper orthogonal O4 -> body rotation on aligned overlap
    let k_rot = (tau_raw * fs).round() as isize;
    let (o4_ov, st_ov) = {
        let mut o_v = Vec::new();
        let mut s_v = Vec::new();
        if k_rot >= 0 {
            let k = k_rot as usize;
            let len = wo.len().min(ws.len().saturating_sub(k));
            for i in 0..len {
                if !has_gaps || valid_l[k + i] {
                    o_v.push(wo[i]);
                    s_v.push(ws[k + i]);
                }
            }
        } else {
            let k = (-k_rot) as usize;
            let len = wo.len().saturating_sub(k).min(ws.len());
            for i in 0..len {
                if !has_gaps || valid_l[i] {
                    o_v.push(wo[k + i]);
                    s_v.push(ws[i]);
                }
            }
        }
        (o_v, s_v)
    };
    let (r_o4_to_body, rot_conf) = fit_o4_to_body_rotation(&o4_ov, &st_ov, true);

    emit(&format!(
        "摇杆-陀螺仪 3D 对齐完成: 原始 {:+.1} ms + 响应补偿 {response_comp_ms:+.0} ms = {:+.1} ms | 相关系数 r={r_3d:.3} | 有效覆盖 {:.1}% | O4坐标系校正置信度 {:.0}%",
        tau_raw * 1000.0,
        tau_final * 1000.0,
        valid_cov_ratio * 100.0,
        rot_conf * 100.0,
    ));

    let o4_dur = o4.total_video_duration_s;
    Ok(FlylogAlignOutput {
        align: AlignResult {
            method: "flylog_3d_stick".to_string(),
            offset_s: tau_final,
            offset_ms: (tau_final * 100_000.0).round() / 100.0,
            raw_offset_ms: Some((tau_raw * 100_000.0).round() / 100.0),
            response_comp_ms: Some(response_comp_ms),
            correlation: (r_3d * 10_000.0).round() / 10_000.0,
            rot_confidence: Some((rot_conf * 1000.0).round() / 1000.0),
            drift_ppm: None,
            max_residual_ms: None,
            valid_window_count: None,
            valid_coverage: (valid_cov_ratio * 10_000.0).round() / 10_000.0,
            gap_intervals: log.gap_intervals.clone(),
            o4_duration_s: (o4_dur * 1000.0).round() / 1000.0,
            log_duration_s: (t_log_last * 1000.0).round() / 1000.0,
        },
        o4_omega: o4,
        r_o4_to_body,
        rot_confidence: rot_conf,
    })
}

pub fn align_flylog_to_o4(
    mp4_paths: &[PathBuf],
    log_path: &std::path::Path,
    log_opt: Option<&FlylogData>,
    response_comp_ms: f64,
    mut emit: impl FnMut(&str),
) -> Result<FlylogAlignOutput> {
    let o4 = load_o4_omega_sequence(mp4_paths, &mut emit)?;
    let owned_log;
    let log = match log_opt {
        Some(l) => l,
        None => {
            owned_log = parse_flylog(log_path)?;
            &owned_log
        }
    };
    align_flylog_to_o4_data(o4, log, response_comp_ms, emit)
}
