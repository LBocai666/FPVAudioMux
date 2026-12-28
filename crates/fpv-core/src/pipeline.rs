//! End-to-end single/batch audio alignment & lossless muxing pipeline,
//! in-memory preview renderer with bounded LRU caching, strict dual-route (`both`)
//! source locking, external WAV injection, atomic render mutex, and cancellation support.

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::{Instant, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::alac::read_wav_pcm16_stereo;
use crate::align::{
    AlignResult, DEFAULT_RESPONSE_COMP_MS, FlylogAlignOutput, align_bbl_to_o4_data,
    align_flylog_to_o4_data,
};
use crate::audio_synth::{
    DronePresetId, O4FusionInput, SoundStyleId, SynthMetrics, TuningParams,
    find_active_flight_start, synthesize_from_bbl, synthesize_from_flylog,
};
use crate::bbl_parser::{BblData, parse_bbl};
use crate::error::{FpvError, Result};
use crate::flylog::{FlylogData, parse_flylog};
use crate::mp4_mux::{MuxResult, mux_pcm16_into_dji_mp4_cancellable};
use crate::mp4_probe::{
    VideoInfo, parse_dji_filename_seq, parse_dji_filename_ts, probe_video_info,
};
use crate::o4_imu::{O4OmegaData, load_o4_omega_sequence_with_progress};

const MAX_MEM_LRU: usize = 4;
const MAX_PREVIEW_LRU: usize = 8;
const ENGINE_PREVIEW_VERSION: &str = "v4.5-rust-1";
const WAVEFORM_BAR_COUNT: usize = 240;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteMode {
    Bbl,
    Log,
    Both,
}

impl RouteMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bbl => "bbl",
            Self::Log => "log",
            Self::Both => "both",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bbl => "黑匣子 (.bbl)",
            Self::Log => "遥控器日志 (.log)",
            Self::Both => "双路线对比 (BBL + LOG)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreviewSource {
    Bbl,
    Log,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FusionStatus {
    NotApplicable,
    Active,
    NoVideo,
    InsufficientOverlap,
    AlignmentFailed,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FileSig {
    norm_path: String,
    size: u64,
    mtime_ns: u128,
}

fn file_sig(path: &Path) -> Result<FileSig> {
    let md = fs::metadata(path)?;
    let abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let norm_path = abs
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .to_ascii_lowercase();
    let mtime_ns = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Ok(FileSig {
        norm_path,
        size: md.len(),
        mtime_ns,
    })
}

struct BoundedLru<K: PartialEq, V: Clone> {
    cap: usize,
    entries: VecDeque<(K, V)>,
}

impl<K: PartialEq, V: Clone> BoundedLru<K, V> {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: VecDeque::with_capacity(cap.max(1)),
        }
    }

    fn get(&mut self, key: &K) -> Option<V> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let item = self.entries.remove(pos)?;
        let val = item.1.clone();
        self.entries.push_back(item);
        Some(val)
    }

    fn put(&mut self, key: K, val: V) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.cap {
            self.entries.pop_front();
        }
        self.entries.push_back((key, val));
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LogAlignCacheKey {
    mp4_sigs: Vec<FileSig>,
    log_sig: FileSig,
    comp_centi_ms: i64,
}

/// Shared thread-safe LRU cache & single atomic render mutex between preview and formal jobs.
pub struct PipelineEngine {
    render_lock: Mutex<()>,
    render_owner: Mutex<String>,
    bbl_cache: Mutex<BoundedLru<FileSig, Arc<BblData>>>,
    log_cache: Mutex<BoundedLru<FileSig, Arc<FlylogData>>>,
    o4_cache: Mutex<BoundedLru<Vec<FileSig>, Arc<O4OmegaData>>>,
    log_align_cache: Mutex<BoundedLru<LogAlignCacheKey, Arc<FlylogAlignOutput>>>,
    preview_cache: Mutex<BoundedLru<String, Arc<PreviewOutput>>>,
}

impl Default for PipelineEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl PipelineEngine {
    pub fn new() -> Self {
        Self {
            render_lock: Mutex::new(()),
            render_owner: Mutex::new(String::new()),
            bbl_cache: Mutex::new(BoundedLru::new(MAX_MEM_LRU)),
            log_cache: Mutex::new(BoundedLru::new(MAX_MEM_LRU)),
            o4_cache: Mutex::new(BoundedLru::new(MAX_MEM_LRU)),
            log_align_cache: Mutex::new(BoundedLru::new(MAX_MEM_LRU)),
            preview_cache: Mutex::new(BoundedLru::new(MAX_PREVIEW_LRU)),
        }
    }

    pub fn clear_caches(&self) {
        self.bbl_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.log_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.o4_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.log_align_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.preview_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub fn active_render_owner(&self) -> String {
        self.render_owner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Acquire the single atomic render lock without blocking; returns an informative error if busy.
    pub fn try_acquire_render(&self, owner: &str) -> Result<RenderLockGuard<'_>> {
        let guard = match self.render_lock.try_lock() {
            Ok(g) => g,
            Err(TryLockError::WouldBlock) => {
                let cur = self.active_render_owner();
                let desc = if cur.is_empty() {
                    "另一个渲染或试听任务正在运行中".to_string()
                } else {
                    format!("当前「{cur}」正在运行中，请等待其结束后再试")
                };
                return Err(FpvError::InvalidArgument(desc));
            }
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
        };
        *self.render_owner.lock().unwrap_or_else(|e| e.into_inner()) = owner.to_string();
        Ok(RenderLockGuard {
            _guard: guard,
            owner_slot: &self.render_owner,
        })
    }

    pub fn get_cached_bbl(&self, path: &Path) -> Result<Arc<BblData>> {
        let sig = file_sig(path)?;
        {
            let mut cache = self.bbl_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = cache.get(&sig) {
                return Ok(hit);
            }
        }
        let parsed = Arc::new(parse_bbl(path)?);
        self.bbl_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(sig, Arc::clone(&parsed));
        Ok(parsed)
    }

    pub fn get_cached_log(&self, path: &Path) -> Result<Arc<FlylogData>> {
        let sig = file_sig(path)?;
        {
            let mut cache = self.log_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = cache.get(&sig) {
                return Ok(hit);
            }
        }
        let parsed = Arc::new(parse_flylog(path)?);
        self.log_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(sig, Arc::clone(&parsed));
        Ok(parsed)
    }

    pub fn get_cached_o4_omega(
        &self,
        mp4_paths: &[PathBuf],
        cancel: Option<&AtomicBool>,
        mut emit: impl FnMut(&str),
        mut progress_cb: impl FnMut(f64),
    ) -> Result<Arc<O4OmegaData>> {
        let mut mp4_sigs = Vec::with_capacity(mp4_paths.len());
        for p in mp4_paths {
            mp4_sigs.push(file_sig(p)?);
        }
        {
            let mut cache = self.o4_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = cache.get(&mp4_sigs) {
                emit("复用内存缓存的 O4 2000Hz 陀螺仪序列（秒出）");
                progress_cb(1.0);
                return Ok(hit);
            }
        }
        let parsed = Arc::new(load_o4_omega_sequence_with_progress(
            mp4_paths,
            cancel,
            emit,
            progress_cb,
        )?);
        self.o4_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(mp4_sigs, Arc::clone(&parsed));
        Ok(parsed)
    }

    #[allow(clippy::too_many_arguments)]
    fn get_cached_log_o4_align(
        &self,
        mp4_paths: &[PathBuf],
        log_path: &Path,
        parsed_log: &FlylogData,
        response_comp_ms: f64,
        cancel: Option<&AtomicBool>,
        mut emit: impl FnMut(&str),
        progress_cb: impl FnMut(f64),
    ) -> Result<Arc<FlylogAlignOutput>> {
        let mut mp4_sigs = Vec::with_capacity(mp4_paths.len());
        for p in mp4_paths {
            mp4_sigs.push(file_sig(p)?);
        }
        let key = LogAlignCacheKey {
            mp4_sigs,
            log_sig: file_sig(log_path)?,
            comp_centi_ms: (response_comp_ms * 100.0).round() as i64,
        };
        {
            let mut cache = self
                .log_align_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = cache.get(&key) {
                emit("复用内存缓存的 LOG-O4 3D 对齐与坐标系矩阵（秒出）");
                return Ok(hit);
            }
        }
        let o4 = self.get_cached_o4_omega(mp4_paths, cancel, &mut emit, progress_cb)?;
        let aligned = Arc::new(align_flylog_to_o4_data(
            (*o4).clone(),
            parsed_log,
            response_comp_ms,
            emit,
        )?);
        self.log_align_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(key, Arc::clone(&aligned));
        Ok(aligned)
    }

    /// Generate (or return instant RAM-cached) 48 kHz Stereo preview PCM + normalized mini waveform.
    pub fn generate_preview(&self, req: &PreviewRequest) -> Result<Arc<PreviewOutput>> {
        let _lock = self.try_acquire_render("音效试听")?;
        self.generate_preview_unlocked(req)
    }

    fn generate_preview_unlocked(&self, req: &PreviewRequest) -> Result<Arc<PreviewOutput>> {
        let t_wall0 = Instant::now();
        let tun = req.tuning.clamped();
        let clip_dur = if req.clip_duration_s.is_finite() {
            req.clip_duration_s.clamp(4.0, 120.0)
        } else {
            20.0
        };
        if let Some(st) = req.start_s
            && (!st.is_finite() || st < 0.0)
        {
            return Err(FpvError::InvalidArgument(
                "试听起点秒数必须是非负有效数字".into(),
            ));
        }
        let resp_comp_ms = if req.response_comp_ms.is_finite() {
            req.response_comp_ms.clamp(-50.0, 100.0)
        } else {
            DEFAULT_RESPONSE_COMP_MS
        };

        // Strict preview source resolution: in `Both` mode, an explicit `preview_source` NEVER cross-falls back.
        let use_kind = match req.mode {
            RouteMode::Bbl => PreviewSource::Bbl,
            RouteMode::Log => PreviewSource::Log,
            RouteMode::Both => match req.preview_source {
                Some(explicit) => explicit,
                None => {
                    if req.bbl_path.as_ref().is_some_and(|p| p.is_file()) {
                        PreviewSource::Bbl
                    } else if req.log_path.as_ref().is_some_and(|p| p.is_file()) {
                        PreviewSource::Log
                    } else {
                        return Err(FpvError::InvalidArgument(
                            "请先选择有效的 .bbl 黑匣子或遥控器 .log 日志后再试听".into(),
                        ));
                    }
                }
            },
        };

        let mut auto_start = false;
        let mut start_clamped = false;

        match use_kind {
            PreviewSource::Bbl => {
                let bbl_path =
                    req.bbl_path
                        .as_deref()
                        .filter(|p| p.is_file())
                        .ok_or_else(|| {
                            FpvError::InvalidArgument("请先选择有效的 .bbl 黑匣子文件".into())
                        })?;
                let bbl_data = self.get_cached_bbl(bbl_path)?;
                let full_dur = bbl_data.duration_s;

                let (eff_start, eff_clip) = if req.full_render {
                    (0.0, None)
                } else {
                    let st = match req.start_s {
                        None => {
                            let thr_scan: Vec<f64> = if bbl_data.has_motor_data {
                                bbl_data
                                    .motor_norm
                                    .iter()
                                    .map(|m| 0.25 * (m[0] + m[1] + m[2] + m[3]))
                                    .collect()
                            } else if let Some(ref erpm) = bbl_data.erpm
                                && bbl_data.has_valid_rpm
                            {
                                let cfg_p = req.preset.config();
                                let span = (cfg_p.rpm_max - cfg_p.rpm_idle).max(1.0);
                                erpm.iter()
                                    .map(|r| {
                                        let avg = 0.25 * (r[0] + r[1] + r[2] + r[3]);
                                        ((avg - cfg_p.rpm_idle) / span).clamp(0.0, 1.0)
                                    })
                                    .collect()
                            } else {
                                bbl_data
                                    .motor_norm
                                    .iter()
                                    .map(|m| 0.25 * (m[0] + m[1] + m[2] + m[3]))
                                    .collect()
                            };
                            auto_start = true;
                            find_active_flight_start(
                                &bbl_data.t_s,
                                &thr_scan,
                                clip_dur,
                                &bbl_data.gap_intervals,
                            )
                        }
                        Some(v) => {
                            let max_st = (full_dur - clip_dur.min(1.0)).max(0.0);
                            if v > max_st {
                                start_clamped = true;
                                (full_dur - clip_dur.min(full_dur)).max(0.0)
                            } else {
                                v
                            }
                        }
                    };
                    (st, Some(clip_dur))
                };

                let src_sig = file_sig(bbl_path)?;
                let token = build_preview_token(
                    PreviewSource::Bbl,
                    &src_sig,
                    &[],
                    req.preset,
                    req.style,
                    &tun,
                    req.full_render,
                    eff_start,
                    eff_clip,
                    FusionStatus::NotApplicable,
                    resp_comp_ms,
                );
                if let Some(hit) = self
                    .preview_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&token)
                {
                    let mut cloned = (*hit).clone();
                    cloned.cache_hit = true;
                    cloned.render_ms = 0;
                    cloned.total_ms = t_wall0.elapsed().as_millis() as u64;
                    return Ok(Arc::new(cloned));
                }

                let synth = synthesize_from_bbl(
                    bbl_path,
                    req.preset,
                    req.style,
                    Some(tun),
                    Some(bbl_data.as_ref()),
                    Some(eff_start),
                    eff_clip,
                    |_| {},
                )?;
                let actual_start = (eff_start * 100.0).round() / 100.0;
                let actual_end =
                    ((actual_start + synth.duration_s).min(full_dur) * 100.0).round() / 100.0;
                let peaks = compute_waveform_peaks(&synth.pcm16, WAVEFORM_BAR_COUNT);
                let out = Arc::new(PreviewOutput {
                    token: token.clone(),
                    source_kind: PreviewSource::Bbl,
                    pcm16: Arc::new(synth.pcm16),
                    waveform_peaks: peaks,
                    sample_rate: synth.sample_rate,
                    start_s: actual_start,
                    end_s: actual_end,
                    auto_start,
                    start_clamped,
                    duration_s: synth.duration_s,
                    full_duration_s: (full_dur * 100.0).round() / 100.0,
                    is_partial: !req.full_render && full_dur > synth.duration_s + 0.25,
                    render_ms: synth.render_ms,
                    total_ms: t_wall0.elapsed().as_millis() as u64,
                    cache_hit: false,
                    o4_fused: synth.o4_fused,
                    fusion_status: FusionStatus::NotApplicable,
                    fusion_message: String::new(),
                    metrics: synth.metrics,
                });
                self.preview_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .put(token, Arc::clone(&out));
                Ok(out)
            }

            PreviewSource::Log => {
                let log_path =
                    req.log_path
                        .as_deref()
                        .filter(|p| p.is_file())
                        .ok_or_else(|| {
                            FpvError::InvalidArgument("请先选择有效的遥控器 .log 日志文件".into())
                        })?;
                let parsed_log = self.get_cached_log(log_path)?;
                let full_dur = *parsed_log.t_s.last().unwrap_or(&0.0);

                let (eff_start, eff_clip) = if req.full_render {
                    (0.0, None)
                } else {
                    let st = match req.start_s {
                        None => {
                            let thr_01: Vec<f64> = parsed_log
                                .sticks
                                .iter()
                                .map(|s| ((s[0] + 1024.0) / 2048.0).clamp(0.0, 1.0))
                                .collect();
                            auto_start = true;
                            find_active_flight_start(
                                &parsed_log.t_s,
                                &thr_01,
                                clip_dur,
                                &parsed_log.gap_intervals,
                            )
                        }
                        Some(v) => {
                            let max_st = (full_dur - clip_dur.min(1.0)).max(0.0);
                            if v > max_st {
                                start_clamped = true;
                                (full_dur - clip_dur.min(full_dur)).max(0.0)
                            } else {
                                v
                            }
                        }
                    };
                    (st, Some(clip_dur))
                };

                let valid_mp4s: Vec<PathBuf> = normalize_mp4_paths(&req.mp4_paths)
                    .into_iter()
                    .filter(|p| p.is_file())
                    .collect();
                let mut mp4_sigs = Vec::with_capacity(valid_mp4s.len());
                for p in &valid_mp4s {
                    if let Ok(s) = file_sig(p) {
                        mp4_sigs.push(s);
                    }
                }

                let mut align_arc: Option<Arc<FlylogAlignOutput>> = None;
                let (fusion_status, fusion_message) = if valid_mp4s.is_empty() {
                    (
                        FusionStatus::NoVideo,
                        "未选 DJI O4 原片，当前为纯遥控器日志试听（选入 O4 原片可自动启用 2000 Hz 陀螺仪融合）".into(),
                    )
                } else {
                    match self.get_cached_log_o4_align(
                        &valid_mp4s,
                        log_path,
                        parsed_log.as_ref(),
                        resp_comp_ms,
                        None,
                        |_| {},
                        |_| {},
                    ) {
                        Ok(al) => {
                            let clip_end = eff_clip
                                .map(|c| (eff_start + c).min(full_dur))
                                .unwrap_or(full_dur);
                            let t0 = *al.o4_omega.t_s.first().unwrap_or(&0.0);
                            let t1 = *al.o4_omega.t_s.last().unwrap_or(&0.0);
                            let ov_lo = (eff_start - al.align.offset_s).max(t0);
                            let ov_hi = (clip_end - al.align.offset_s).min(t1);
                            if (ov_hi - ov_lo) < 0.25 * (clip_end - eff_start).max(0.5) {
                                align_arc = Some(al);
                                (
                                    FusionStatus::InsufficientOverlap,
                                    "当前试听片段与 O4 视频重叠不足，已自动回退为纯遥控器日志试听"
                                        .into(),
                                )
                            } else {
                                let msg = format!(
                                    "已融合 O4 2000Hz 机载陀螺仪（偏移 {:+.1} ms，坐标系置信度 {:.0}%）",
                                    al.align.offset_ms,
                                    al.rot_confidence * 100.0
                                );
                                align_arc = Some(al);
                                (FusionStatus::Active, msg)
                            }
                        }
                        Err(e) => (
                            FusionStatus::AlignmentFailed,
                            format!("O4 陀螺仪对齐失败，已降级为纯遥控器日志试听：{e}"),
                        ),
                    }
                };

                let src_sig = file_sig(log_path)?;
                let token = build_preview_token(
                    PreviewSource::Log,
                    &src_sig,
                    &mp4_sigs,
                    req.preset,
                    req.style,
                    &tun,
                    req.full_render,
                    eff_start,
                    eff_clip,
                    fusion_status,
                    resp_comp_ms,
                );
                if let Some(hit) = self
                    .preview_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&token)
                {
                    let mut cloned = (*hit).clone();
                    cloned.cache_hit = true;
                    cloned.render_ms = 0;
                    cloned.total_ms = t_wall0.elapsed().as_millis() as u64;
                    return Ok(Arc::new(cloned));
                }

                let fusion_in = if fusion_status == FusionStatus::Active
                    && let Some(ref al) = align_arc
                {
                    Some(O4FusionInput {
                        o4: &al.o4_omega,
                        offset_s: al.align.offset_s,
                        r_o4_to_body: Some(al.r_o4_to_body),
                        rot_confidence: al.rot_confidence,
                    })
                } else {
                    None
                };

                let synth = synthesize_from_flylog(
                    log_path,
                    req.preset,
                    req.style,
                    Some(tun),
                    fusion_in,
                    Some(parsed_log.as_ref()),
                    Some(eff_start),
                    eff_clip,
                    |_| {},
                )?;
                let actual_start = (eff_start * 100.0).round() / 100.0;
                let actual_end =
                    ((actual_start + synth.duration_s).min(full_dur) * 100.0).round() / 100.0;
                let peaks = compute_waveform_peaks(&synth.pcm16, WAVEFORM_BAR_COUNT);
                let out = Arc::new(PreviewOutput {
                    token: token.clone(),
                    source_kind: PreviewSource::Log,
                    pcm16: Arc::new(synth.pcm16),
                    waveform_peaks: peaks,
                    sample_rate: synth.sample_rate,
                    start_s: actual_start,
                    end_s: actual_end,
                    auto_start,
                    start_clamped,
                    duration_s: synth.duration_s,
                    full_duration_s: (full_dur * 100.0).round() / 100.0,
                    is_partial: !req.full_render && full_dur > synth.duration_s + 0.25,
                    render_ms: synth.render_ms,
                    total_ms: t_wall0.elapsed().as_millis() as u64,
                    cache_hit: false,
                    o4_fused: synth.o4_fused,
                    fusion_status,
                    fusion_message,
                    metrics: synth.metrics,
                });
                self.preview_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .put(token, Arc::clone(&out));
                Ok(out)
            }
        }
    }

    /// Execute single or batch alignment + synthesis + lossless MP4 box injection.
    pub fn run_pipeline(
        &self,
        req: &PipelineRequest,
        cancel: &AtomicBool,
        mut on_event: impl FnMut(PipelineEvent),
    ) -> Result<PipelineSummary> {
        let ev_cell = std::cell::RefCell::new(&mut on_event);
        let emit_ev = |ev: PipelineEvent| {
            (ev_cell.borrow_mut())(ev);
        };
        if req.items.is_empty() {
            return Err(FpvError::InvalidArgument(
                "处理列表为空，请至少添加 1 项视频任务".into(),
            ));
        }
        let _lock = self.try_acquire_render("视频注音任务")?;

        let tun = req.tuning.clamped();
        let resp_comp_ms = if req.response_comp_ms.is_finite() {
            req.response_comp_ms.clamp(-50.0, 100.0)
        } else {
            DEFAULT_RESPONSE_COMP_MS
        };
        let manual_offset_s = if req.manual_offset_ms.is_finite() {
            req.manual_offset_ms.clamp(-60_000.0, 60_000.0) / 1000.0
        } else {
            0.0
        };

        let mut completed = Vec::new();
        let mut failed = Vec::new();
        let mut cancelled = false;
        let total = req.items.len();

        for (idx, item) in req.items.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                emit_ev(PipelineEvent::Log(
                    "收到取消信号，已安全停止后续任务".into(),
                ));
                break;
            }

            let mp4_paths = normalize_mp4_paths(&item.mp4_paths);
            let display_name = if let Some(first) = mp4_paths.first() {
                let n0 = first
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| format!("第 {} 项", idx + 1));
                if mp4_paths.len() > 1 {
                    format!("{n0} (+{}段合并)", mp4_paths.len() - 1)
                } else {
                    n0
                }
            } else {
                format!("第 {} 项", idx + 1)
            };

            if let Err(e) = validate_source_videos(&mp4_paths, idx) {
                let msg = e.to_string();
                emit_ev(PipelineEvent::Log(format!(
                    "[跳过] ({}/{}) {}: {msg}",
                    idx + 1,
                    total,
                    display_name
                )));
                let fail = PipelineItemError {
                    item_name: display_name,
                    mode_tag: req.mode.as_str().to_string(),
                    error: msg,
                };
                emit_ev(PipelineEvent::ItemFailed(fail.clone()));
                failed.push(fail);
                continue;
            }

            let primary_mp4 = &mp4_paths[0];
            let out_video_dir = if let Some(ref custom_dir) = req.output_dir_override {
                custom_dir.clone()
            } else {
                primary_mp4
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("output_video")
            };
            if let Err(e) = fs::create_dir_all(&out_video_dir) {
                let msg = format!("创建输出目录失败 ({}): {e}", out_video_dir.display());
                let fail = PipelineItemError {
                    item_name: display_name,
                    mode_tag: req.mode.as_str().to_string(),
                    error: msg,
                };
                emit_ev(PipelineEvent::ItemFailed(fail.clone()));
                failed.push(fail);
                continue;
            }

            let mut stem = primary_mp4
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "flight".to_string());
            if mp4_paths.len() > 1 {
                stem.push_str("_merged");
            }

            // Build per-item sub-tasks: external WAV takes precedence when explicitly supplied;
            // otherwise Bbl / Log / Both (strictly non-cross-sourcing).
            enum SubTask {
                Bbl,
                Log,
                ExternalWav,
            }

            let mut tasks: Vec<SubTask> = Vec::new();
            if item.external_wav_path.is_some() {
                tasks.push(SubTask::ExternalWav);
            } else {
                match req.mode {
                    RouteMode::Bbl => tasks.push(SubTask::Bbl),
                    RouteMode::Log => tasks.push(SubTask::Log),
                    RouteMode::Both => {
                        if item.bbl_path.is_some() {
                            tasks.push(SubTask::Bbl);
                        }
                        if item.log_path.is_some() {
                            tasks.push(SubTask::Log);
                        }
                        if tasks.is_empty() {
                            let msg = format!("{display_name} 未提供 .bbl 或 .log 文件");
                            let fail = PipelineItemError {
                                item_name: display_name,
                                mode_tag: "both".into(),
                                error: msg,
                            };
                            emit_ev(PipelineEvent::ItemFailed(fail.clone()));
                            failed.push(fail);
                            continue;
                        }
                    }
                }
            }

            let n_sub = tasks.len().max(1);
            for (sub_i, task) in tasks.into_iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    cancelled = true;
                    emit_ev(PipelineEvent::Log("收到取消信号，已停止当前批次".into()));
                    break;
                }
                let base_frac = (idx as f32 + sub_i as f32 / n_sub as f32) / total as f32;
                let span_frac = (1.0 / n_sub as f32) / total as f32;

                match task {
                    SubTask::Bbl => {
                        let tag = "bbl";
                        emit_ev(PipelineEvent::Progress {
                            fraction: base_frac,
                            stage: format!(
                                "({}/{total}) {display_name} [BBL · 解码与 3D 对齐]",
                                idx + 1
                            ),
                            item_index: idx,
                            total_items: total,
                        });
                        let res = (|| -> Result<PipelineItemResult> {
                            let bbl_path = item
                                .bbl_path
                                .as_deref()
                                .filter(|p| p.is_file())
                                .ok_or_else(|| {
                                    FpvError::InvalidArgument(format!(
                                        "缺少有效的 .bbl 黑匣子文件: {display_name}"
                                    ))
                                })?;
                            let out_mp4 = out_video_dir.join(format!("{stem}_bbl_audio.mp4"));
                            let bbl_data = self.get_cached_bbl(bbl_path)?;
                            let o4 = self.get_cached_o4_omega(
                                &mp4_paths,
                                Some(cancel),
                                |m| emit_ev(PipelineEvent::Log(m.to_string())),
                                |p| {
                                    emit_ev(PipelineEvent::Progress {
                                        fraction: base_frac + span_frac * (0.20 * p as f32),
                                        stage: format!(
                                            "({}/{total}) {display_name} [BBL · 读取 O4 陀螺仪 {:.0}%]",
                                            idx + 1,
                                            p * 100.0
                                        ),
                                        item_index: idx,
                                        total_items: total,
                                    });
                                },
                            )?;
                            emit_ev(PipelineEvent::Progress {
                                fraction: base_frac + span_frac * 0.22,
                                stage: format!(
                                    "({}/{total}) {display_name} [BBL · 3D 陀螺仪互相关对齐]",
                                    idx + 1
                                ),
                                item_index: idx,
                                total_items: total,
                            });
                            let mut align_res =
                                align_bbl_to_o4_data(o4.as_ref(), bbl_data.as_ref(), |m| {
                                    emit_ev(PipelineEvent::Log(m.to_string()))
                                })?;
                            align_res.offset_s += manual_offset_s;
                            align_res.offset_ms =
                                (align_res.offset_s * 1000.0 * 100.0).round() / 100.0;

                            if cancel.load(Ordering::Relaxed) {
                                return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
                            }
                            emit_ev(PipelineEvent::Progress {
                                fraction: base_frac + span_frac * 0.28,
                                stage: format!(
                                    "({}/{total}) {display_name} [BBL · 物理合成音频]",
                                    idx + 1
                                ),
                                item_index: idx,
                                total_items: total,
                            });

                            let synth = synthesize_from_bbl(
                                bbl_path,
                                req.preset,
                                req.style,
                                Some(tun),
                                Some(bbl_data.as_ref()),
                                None,
                                None,
                                |m| emit_ev(PipelineEvent::Log(m.to_string())),
                            )?;

                            if cancel.load(Ordering::Relaxed) {
                                return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
                            }
                            emit_ev(PipelineEvent::Progress {
                                fraction: base_frac + span_frac * 0.55,
                                stage: format!(
                                    "({}/{total}) {display_name} [BBL · 无损写入 MP4]",
                                    idx + 1
                                ),
                                item_index: idx,
                                total_items: total,
                            });

                            let mux = mux_pcm16_into_dji_mp4_cancellable(
                                &mp4_paths,
                                &synth.pcm16,
                                synth.sample_rate,
                                &out_mp4,
                                align_res.offset_s,
                                0.50,
                                req.keep_versions,
                                &bbl_data.gap_intervals,
                                Some(cancel),
                                |m| emit_ev(PipelineEvent::Log(m.to_string())),
                                |p| {
                                    emit_ev(PipelineEvent::Progress {
                                        fraction: base_frac + span_frac * (0.55 + 0.45 * p as f32),
                                        stage: format!(
                                            "({}/{total}) {display_name} [BBL · 无损写入 {:.0}%]",
                                            idx + 1,
                                            p * 100.0
                                        ),
                                        item_index: idx,
                                        total_items: total,
                                    });
                                },
                            )?;

                            Ok(PipelineItemResult {
                                source_videos: mp4_paths.clone(),
                                mode_tag: tag.into(),
                                mux,
                                align: Some(align_res),
                                o4_fused: false,
                                render_ms: Some(synth.render_ms),
                                metrics: Some(synth.metrics),
                            })
                        })();

                        match res {
                            Ok(ok) => {
                                emit_ev(PipelineEvent::ItemCompleted(Box::new(ok.clone())));
                                completed.push(ok);
                            }
                            Err(e) => {
                                if cancel.load(Ordering::Relaxed) {
                                    cancelled = true;
                                    break;
                                }
                                let fail = PipelineItemError {
                                    item_name: display_name.clone(),
                                    mode_tag: tag.into(),
                                    error: e.to_string(),
                                };
                                emit_ev(PipelineEvent::Log(format!(
                                    "[失败] {display_name} [BBL]: {e}"
                                )));
                                emit_ev(PipelineEvent::ItemFailed(fail.clone()));
                                failed.push(fail);
                            }
                        }
                    }

                    SubTask::Log => {
                        let tag = "log";
                        emit_ev(PipelineEvent::Progress {
                            fraction: base_frac,
                            stage: format!(
                                "({}/{total}) {display_name} [LOG · 3D 对齐与坐标系校正]",
                                idx + 1
                            ),
                            item_index: idx,
                            total_items: total,
                        });
                        let res = (|| -> Result<PipelineItemResult> {
                            let log_path = item
                                .log_path
                                .as_deref()
                                .filter(|p| p.is_file())
                                .ok_or_else(|| {
                                    FpvError::InvalidArgument(format!(
                                        "缺少有效的遥控器 .log 文件: {display_name}"
                                    ))
                                })?;
                            let out_mp4 = out_video_dir.join(format!("{stem}_log_audio.mp4"));
                            let parsed_log = self.get_cached_log(log_path)?;
                            let al_out = self.get_cached_log_o4_align(
                                &mp4_paths,
                                log_path,
                                parsed_log.as_ref(),
                                resp_comp_ms,
                                Some(cancel),
                                |m| emit_ev(PipelineEvent::Log(m.to_string())),
                                |p| {
                                    emit_ev(PipelineEvent::Progress {
                                        fraction: base_frac + span_frac * (0.20 * p as f32),
                                        stage: format!(
                                            "({}/{total}) {display_name} [LOG · 读取 O4 陀螺仪 {:.0}%]",
                                            idx + 1,
                                            p * 100.0
                                        ),
                                        item_index: idx,
                                        total_items: total,
                                    });
                                },
                            )?;
                            let mut align_res = al_out.align.clone();
                            align_res.offset_s += manual_offset_s;
                            align_res.offset_ms =
                                (align_res.offset_s * 1000.0 * 100.0).round() / 100.0;

                            if cancel.load(Ordering::Relaxed) {
                                return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
                            }
                            emit_ev(PipelineEvent::Progress {
                                fraction: base_frac + span_frac * 0.28,
                                stage: format!(
                                    "({}/{total}) {display_name} [LOG · O4 融合合成音频]",
                                    idx + 1
                                ),
                                item_index: idx,
                                total_items: total,
                            });

                            let fusion = O4FusionInput {
                                o4: &al_out.o4_omega,
                                offset_s: al_out.align.offset_s,
                                r_o4_to_body: Some(al_out.r_o4_to_body),
                                rot_confidence: al_out.rot_confidence,
                            };
                            let synth = synthesize_from_flylog(
                                log_path,
                                req.preset,
                                req.style,
                                Some(tun),
                                Some(fusion),
                                Some(parsed_log.as_ref()),
                                None,
                                None,
                                |m| emit_ev(PipelineEvent::Log(m.to_string())),
                            )?;

                            if cancel.load(Ordering::Relaxed) {
                                return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
                            }
                            emit_ev(PipelineEvent::Progress {
                                fraction: base_frac + span_frac * 0.55,
                                stage: format!(
                                    "({}/{total}) {display_name} [LOG · 无损写入 MP4]",
                                    idx + 1
                                ),
                                item_index: idx,
                                total_items: total,
                            });

                            let mux = mux_pcm16_into_dji_mp4_cancellable(
                                &mp4_paths,
                                &synth.pcm16,
                                synth.sample_rate,
                                &out_mp4,
                                align_res.offset_s,
                                0.50,
                                req.keep_versions,
                                &parsed_log.gap_intervals,
                                Some(cancel),
                                |m| emit_ev(PipelineEvent::Log(m.to_string())),
                                |p| {
                                    emit_ev(PipelineEvent::Progress {
                                        fraction: base_frac + span_frac * (0.55 + 0.45 * p as f32),
                                        stage: format!(
                                            "({}/{total}) {display_name} [LOG · 无损写入 {:.0}%]",
                                            idx + 1,
                                            p * 100.0
                                        ),
                                        item_index: idx,
                                        total_items: total,
                                    });
                                },
                            )?;

                            Ok(PipelineItemResult {
                                source_videos: mp4_paths.clone(),
                                mode_tag: tag.into(),
                                mux,
                                align: Some(align_res),
                                o4_fused: synth.o4_fused,
                                render_ms: Some(synth.render_ms),
                                metrics: Some(synth.metrics),
                            })
                        })();

                        match res {
                            Ok(ok) => {
                                emit_ev(PipelineEvent::ItemCompleted(Box::new(ok.clone())));
                                completed.push(ok);
                            }
                            Err(e) => {
                                if cancel.load(Ordering::Relaxed) {
                                    cancelled = true;
                                    break;
                                }
                                let fail = PipelineItemError {
                                    item_name: display_name.clone(),
                                    mode_tag: tag.into(),
                                    error: e.to_string(),
                                };
                                emit_ev(PipelineEvent::Log(format!(
                                    "[失败] {display_name} [LOG]: {e}"
                                )));
                                emit_ev(PipelineEvent::ItemFailed(fail.clone()));
                                failed.push(fail);
                            }
                        }
                    }

                    SubTask::ExternalWav => {
                        let tag = "wav";
                        emit_ev(PipelineEvent::Progress {
                            fraction: base_frac,
                            stage: format!(
                                "({}/{total}) {display_name} [外部 WAV · 读取与对齐]",
                                idx + 1
                            ),
                            item_index: idx,
                            total_items: total,
                        });
                        let res = (|| -> Result<PipelineItemResult> {
                            let wav_path = item
                                .external_wav_path
                                .as_deref()
                                .filter(|p| p.is_file())
                                .ok_or_else(|| {
                                    FpvError::InvalidArgument(format!(
                                        "缺少有效的外部 WAV 音频文件: {display_name}"
                                    ))
                                })?;
                            let out_mp4 = out_video_dir.join(format!("{stem}_wav_audio.mp4"));
                            let (sr, pcm16) = read_wav_pcm16_stereo(wav_path)?;

                            let (align_opt, eff_offset_s, gaps) = if let Some(bbl_p) =
                                item.bbl_path.as_deref().filter(|p| p.is_file())
                            {
                                let bbl_data = self.get_cached_bbl(bbl_p)?;
                                let o4 = self.get_cached_o4_omega(
                                    &mp4_paths,
                                    Some(cancel),
                                    |m| emit_ev(PipelineEvent::Log(m.to_string())),
                                    |p| {
                                        emit_ev(PipelineEvent::Progress {
                                            fraction: base_frac + span_frac * (0.30 * p as f32),
                                            stage: format!(
                                                "({}/{total}) {display_name} [外部 WAV · 读取 O4 陀螺仪 {:.0}%]",
                                                idx + 1,
                                                p * 100.0
                                            ),
                                            item_index: idx,
                                            total_items: total,
                                        });
                                    },
                                )?;
                                let mut al =
                                    align_bbl_to_o4_data(o4.as_ref(), bbl_data.as_ref(), |m| {
                                        emit_ev(PipelineEvent::Log(m.to_string()))
                                    })?;
                                al.offset_s += manual_offset_s;
                                al.offset_ms = (al.offset_s * 1000.0 * 100.0).round() / 100.0;
                                let off = al.offset_s;
                                (Some(al), off, bbl_data.gap_intervals.clone())
                            } else if let Some(log_p) =
                                item.log_path.as_deref().filter(|p| p.is_file())
                            {
                                let parsed_log = self.get_cached_log(log_p)?;
                                let al_out = self.get_cached_log_o4_align(
                                    &mp4_paths,
                                    log_p,
                                    parsed_log.as_ref(),
                                    resp_comp_ms,
                                    Some(cancel),
                                    |m| emit_ev(PipelineEvent::Log(m.to_string())),
                                    |p| {
                                        emit_ev(PipelineEvent::Progress {
                                            fraction: base_frac + span_frac * (0.30 * p as f32),
                                            stage: format!(
                                                "({}/{total}) {display_name} [外部 WAV · 读取 O4 陀螺仪 {:.0}%]",
                                                idx + 1,
                                                p * 100.0
                                            ),
                                            item_index: idx,
                                            total_items: total,
                                        });
                                    },
                                )?;
                                let mut al = al_out.align.clone();
                                al.offset_s += manual_offset_s;
                                al.offset_ms = (al.offset_s * 1000.0 * 100.0).round() / 100.0;
                                let off = al.offset_s;
                                (Some(al), off, parsed_log.gap_intervals.clone())
                            } else {
                                emit_ev(PipelineEvent::Log(format!(
                                    "未附带飞行日志，按手动偏移 {:+.1} ms 直接无损注入外部 WAV",
                                    manual_offset_s * 1000.0
                                )));
                                (None, manual_offset_s, Vec::new())
                            };

                            if cancel.load(Ordering::Relaxed) {
                                return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
                            }
                            emit_ev(PipelineEvent::Progress {
                                fraction: base_frac + span_frac * 0.40,
                                stage: format!(
                                    "({}/{total}) {display_name} [外部 WAV · 无损写入 MP4]",
                                    idx + 1
                                ),
                                item_index: idx,
                                total_items: total,
                            });

                            let mux = mux_pcm16_into_dji_mp4_cancellable(
                                &mp4_paths,
                                &pcm16,
                                sr,
                                &out_mp4,
                                eff_offset_s,
                                0.50,
                                req.keep_versions,
                                &gaps,
                                Some(cancel),
                                |m| emit_ev(PipelineEvent::Log(m.to_string())),
                                |p| {
                                    emit_ev(PipelineEvent::Progress {
                                        fraction: base_frac + span_frac * (0.40 + 0.60 * p as f32),
                                        stage: format!(
                                            "({}/{total}) {display_name} [外部 WAV · 无损写入 {:.0}%]",
                                            idx + 1,
                                            p * 100.0
                                        ),
                                        item_index: idx,
                                        total_items: total,
                                    });
                                },
                            )?;

                            Ok(PipelineItemResult {
                                source_videos: mp4_paths.clone(),
                                mode_tag: tag.into(),
                                mux,
                                align: align_opt,
                                o4_fused: false,
                                render_ms: None,
                                metrics: None,
                            })
                        })();

                        match res {
                            Ok(ok) => {
                                emit_ev(PipelineEvent::ItemCompleted(Box::new(ok.clone())));
                                completed.push(ok);
                            }
                            Err(e) => {
                                if cancel.load(Ordering::Relaxed) {
                                    cancelled = true;
                                    break;
                                }
                                let fail = PipelineItemError {
                                    item_name: display_name.clone(),
                                    mode_tag: tag.into(),
                                    error: e.to_string(),
                                };
                                emit_ev(PipelineEvent::Log(format!(
                                    "[失败] {display_name} [WAV]: {e}"
                                )));
                                emit_ev(PipelineEvent::ItemFailed(fail.clone()));
                                failed.push(fail);
                            }
                        }
                    }
                }
            }
        }

        if !cancelled {
            emit_ev(PipelineEvent::Progress {
                fraction: 1.0,
                stage: format!(
                    "全部处理完成（成功 {}，失败 {}）",
                    completed.len(),
                    failed.len()
                ),
                item_index: total,
                total_items: total,
            });
        }

        Ok(PipelineSummary {
            completed,
            failed,
            cancelled,
        })
    }
}

pub struct RenderLockGuard<'a> {
    _guard: std::sync::MutexGuard<'a, ()>,
    owner_slot: &'a Mutex<String>,
}

impl Drop for RenderLockGuard<'_> {
    fn drop(&mut self) {
        self.owner_slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

#[derive(Debug, Clone)]
pub struct PreviewRequest {
    pub mode: RouteMode,
    pub preview_source: Option<PreviewSource>,
    pub bbl_path: Option<PathBuf>,
    pub log_path: Option<PathBuf>,
    pub mp4_paths: Vec<PathBuf>,
    pub preset: DronePresetId,
    pub style: SoundStyleId,
    pub tuning: TuningParams,
    pub start_s: Option<f64>,
    pub clip_duration_s: f64,
    pub full_render: bool,
    pub response_comp_ms: f64,
}

impl Default for PreviewRequest {
    fn default() -> Self {
        Self {
            mode: RouteMode::Bbl,
            preview_source: None,
            bbl_path: None,
            log_path: None,
            mp4_paths: Vec::new(),
            preset: DronePresetId::Cinewhoop,
            style: SoundStyleId::Cinematic,
            tuning: SoundStyleId::Cinematic.profile().defaults,
            start_s: None,
            clip_duration_s: 20.0,
            full_render: false,
            response_comp_ms: DEFAULT_RESPONSE_COMP_MS,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PreviewOutput {
    pub token: String,
    pub source_kind: PreviewSource,
    pub pcm16: Arc<Vec<[i16; 2]>>,
    pub waveform_peaks: Vec<f32>,
    pub sample_rate: u32,
    pub start_s: f64,
    pub end_s: f64,
    pub auto_start: bool,
    pub start_clamped: bool,
    pub duration_s: f64,
    pub full_duration_s: f64,
    pub is_partial: bool,
    pub render_ms: u64,
    pub total_ms: u64,
    pub cache_hit: bool,
    pub o4_fused: bool,
    pub fusion_status: FusionStatus,
    pub fusion_message: String,
    pub metrics: SynthMetrics,
}

#[derive(Debug, Clone)]
pub struct PipelineItem {
    pub mp4_paths: Vec<PathBuf>,
    pub bbl_path: Option<PathBuf>,
    pub log_path: Option<PathBuf>,
    pub external_wav_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct PipelineRequest {
    pub items: Vec<PipelineItem>,
    pub mode: RouteMode,
    pub preset: DronePresetId,
    pub style: SoundStyleId,
    pub tuning: TuningParams,
    pub keep_versions: bool,
    pub response_comp_ms: f64,
    pub manual_offset_ms: f64,
    pub output_dir_override: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineItemResult {
    pub source_videos: Vec<PathBuf>,
    pub mode_tag: String,
    pub mux: MuxResult,
    pub align: Option<AlignResult>,
    pub o4_fused: bool,
    pub render_ms: Option<u64>,
    pub metrics: Option<SynthMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineItemError {
    pub item_name: String,
    pub mode_tag: String,
    pub error: String,
}

#[derive(Debug, Clone)]
pub enum PipelineEvent {
    Progress {
        fraction: f32,
        stage: String,
        item_index: usize,
        total_items: usize,
    },
    Log(String),
    ItemCompleted(Box<PipelineItemResult>),
    ItemFailed(PipelineItemError),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineSummary {
    pub completed: Vec<PipelineItemResult>,
    pub failed: Vec<PipelineItemError>,
    pub cancelled: bool,
}

/// Deduplicate and sort DJI split segments by filename timestamp & sequence index.
pub fn normalize_mp4_paths(raw: &[PathBuf]) -> Vec<PathBuf> {
    let mut seen = std::collections::HashSet::new();
    let mut unique = Vec::new();
    for p in raw {
        if p.as_os_str().is_empty() {
            continue;
        }
        let key = fs::canonicalize(p)
            .unwrap_or_else(|_| p.clone())
            .to_string_lossy()
            .to_ascii_lowercase();
        if seen.insert(key) {
            unique.push(p.clone());
        }
    }
    if unique.len() > 1 {
        let all_have_ts = unique.iter().all(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .and_then(parse_dji_filename_ts)
                .is_some()
        });
        if all_have_ts {
            unique.sort_by(|a, b| {
                let na = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let nb = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let ta = parse_dji_filename_ts(na).unwrap_or(0.0);
                let tb = parse_dji_filename_ts(nb).unwrap_or(0.0);
                let sa = parse_dji_filename_seq(na).unwrap_or(0);
                let sb = parse_dji_filename_seq(nb).unwrap_or(0);
                ta.total_cmp(&tb)
                    .then_with(|| sa.cmp(&sb))
                    .then_with(|| na.to_ascii_lowercase().cmp(&nb.to_ascii_lowercase()))
            });
        }
    }
    unique
}

/// Validate source DJI O4 videos before alignment or muxing (rejects DVR without `djmd` or already-muxed audio).
pub fn validate_source_videos(mp4_paths: &[PathBuf], item_idx: usize) -> Result<Vec<VideoInfo>> {
    if mp4_paths.is_empty() {
        return Err(FpvError::InvalidArgument(format!(
            "第 {} 项未指定视频文件",
            item_idx + 1
        )));
    }
    let mut metas = Vec::with_capacity(mp4_paths.len());
    for p in mp4_paths {
        if !p.is_file() {
            return Err(FpvError::InvalidArgument(format!(
                "第 {} 项视频文件不存在: {}",
                item_idx + 1,
                p.display()
            )));
        }
        let vi = probe_video_info(p)?;
        let fname = p
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        if !vi.has_djmd {
            return Err(FpvError::InvalidArgument(format!(
                "源视频不含 DJI djmd 陀螺仪轨（非未增稳天空端原片，如眼镜录屏）: {fname}"
            )));
        }
        if vi.has_audio {
            return Err(FpvError::InvalidArgument(format!(
                "源视频已含音轨，请使用大疆天空端无声原片（勿重复选择已合成文件）: {fname}"
            )));
        }
        if vi.duration_s <= 0.2 {
            return Err(FpvError::InvalidArgument(format!(
                "源视频时长无效或文件损坏: {fname}"
            )));
        }
        metas.push(vi);
    }
    if metas.len() > 1 {
        let m0 = &metas[0];
        for (k, m) in metas.iter().enumerate().skip(1) {
            if m.width != m0.width
                || m.height != m0.height
                || m.codec != m0.codec
                || (m.fps - m0.fps).abs() > 0.25
            {
                return Err(FpvError::InvalidArgument(format!(
                    "第 {} 段视频参数与首段不一致（{}x{} {} {:.2}fps），无法无损直出合并",
                    k + 1,
                    m.width,
                    m.height,
                    m.codec,
                    m.fps
                )));
            }
        }
    }
    Ok(metas)
}

/// Compute `bars` normalized peak/RMS amplitudes in `[0.0, 1.0]` for the draggable mini waveform bar.
pub fn compute_waveform_peaks(pcm16: &[[i16; 2]], bars: usize) -> Vec<f32> {
    let n_bars = bars.max(16);
    if pcm16.is_empty() {
        return vec![0.0; n_bars];
    }
    let mut raw = vec![0.0f32; n_bars];
    let n = pcm16.len();
    for (b, slot) in raw.iter_mut().enumerate() {
        let lo = b * n / n_bars;
        let hi = ((b + 1) * n / n_bars).max(lo + 1).min(n);
        let step = ((hi - lo) / 256).max(1);
        let mut peak = 0.0f32;
        let mut sum_sq = 0.0f32;
        let mut cnt = 0usize;
        let mut i = lo;
        while i < hi {
            let m = 0.5 * (f32::from(pcm16[i][0]).abs() + f32::from(pcm16[i][1]).abs()) / 32768.0;
            if m > peak {
                peak = m;
            }
            sum_sq += m * m;
            cnt += 1;
            i += step;
        }
        let rms = if cnt > 0 {
            (sum_sq / cnt as f32).sqrt()
        } else {
            0.0
        };
        // Blend RMS and peak so quiet idle still reads visibly while punches pop clearly
        *slot = (0.65 * rms + 0.35 * peak).clamp(0.0, 1.0);
    }
    let max_v = raw.iter().copied().fold(0.0f32, f32::max);
    if max_v > 1e-5 {
        for v in &mut raw {
            *v = (*v / max_v).powf(0.75).clamp(0.0, 1.0);
        }
    }
    raw
}

#[allow(clippy::too_many_arguments)]
fn build_preview_token(
    kind: PreviewSource,
    src_sig: &FileSig,
    mp4_sigs: &[FileSig],
    preset: DronePresetId,
    style: SoundStyleId,
    tun: &TuningParams,
    full_render: bool,
    eff_start: f64,
    eff_clip: Option<f64>,
    fusion_status: FusionStatus,
    response_comp_ms: f64,
) -> String {
    let mut h = Sha256::new();
    h.update(ENGINE_PREVIEW_VERSION.as_bytes());
    h.update([match kind {
        PreviewSource::Bbl => 1u8,
        PreviewSource::Log => 2u8,
    }]);
    h.update(src_sig.norm_path.as_bytes());
    h.update(src_sig.size.to_le_bytes());
    h.update(src_sig.mtime_ns.to_le_bytes());
    for ms in mp4_sigs {
        h.update(ms.norm_path.as_bytes());
        h.update(ms.size.to_le_bytes());
        h.update(ms.mtime_ns.to_le_bytes());
    }
    h.update(preset.as_str().as_bytes());
    h.update(style.as_str().as_bytes());
    for v in [
        tun.pitch_scale,
        tun.motor_crispness,
        tun.body_thickness,
        tun.air_whoosh,
        tun.propwash_rip,
        tun.deharsh,
        tun.dynamic_breath,
        tun.stereo_width,
        tun.loudness_db,
    ] {
        h.update(((v * 10_000.0).round() as i64).to_le_bytes());
    }
    h.update([u8::from(full_render)]);
    h.update(((eff_start * 1000.0).round() as i64).to_le_bytes());
    h.update(
        eff_clip
            .map(|c| (c * 1000.0).round() as i64)
            .unwrap_or(-1)
            .to_le_bytes(),
    );
    h.update([match fusion_status {
        FusionStatus::NotApplicable => 0,
        FusionStatus::Active => 1,
        FusionStatus::NoVideo => 2,
        FusionStatus::InsufficientOverlap => 3,
        FusionStatus::AlignmentFailed => 4,
    }]);
    h.update(((response_comp_ms * 100.0).round() as i64).to_le_bytes());
    let dig = h.finalize();
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(16);
    for &b in &dig[..8] {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn fresh_dir(tag: &str) -> PathBuf {
        static CNT: AtomicUsize = AtomicUsize::new(1);
        let d = std::env::temp_dir().join(format!(
            "fpv_pipe_test_{}_{}_{}",
            tag,
            std::process::id(),
            CNT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_synthetic_flylog(path: &Path, duration_s: f64) {
        let mut lines = Vec::new();
        let n = (duration_s * 20.0).round() as usize;
        for k in 0..=n {
            let t = k as f64 * 0.05;
            let thr = (-200.0 + 450.0 * (0.4 * t).sin()).round() as i32;
            let yaw = (180.0 * (0.9 * t).cos()).round() as i32;
            let pitch = (150.0 * (0.7 * t).sin()).round() as i32;
            let roll = (260.0 * (1.1 * t).sin()).round() as i32;
            lines.push(format!("{t:.2},{thr},{yaw},{pitch},{roll}"));
        }
        fs::write(path, lines.join("\n")).unwrap();
    }

    #[test]
    fn both_mode_preview_strictly_honors_explicit_source_and_caches() {
        let dir = fresh_dir("both_preview");
        let log_path = dir.join("20261227_162110_FLY.log");
        write_synthetic_flylog(&log_path, 25.0);

        let engine = PipelineEngine::new();

        // Explicit BBL source in `Both` mode when BBL is missing -> MUST error (never cross-source to LOG!)
        let err_bbl = engine
            .generate_preview(&PreviewRequest {
                mode: RouteMode::Both,
                preview_source: Some(PreviewSource::Bbl),
                bbl_path: None,
                log_path: Some(log_path.clone()),
                clip_duration_s: 6.0,
                ..Default::default()
            })
            .unwrap_err();
        assert!(err_bbl.to_string().contains(".bbl"));

        // Explicit LOG source succeeds, reports NoVideo fusion status, and hits RAM LRU cache on repeat
        let req_log = PreviewRequest {
            mode: RouteMode::Both,
            preview_source: Some(PreviewSource::Log),
            bbl_path: None,
            log_path: Some(log_path.clone()),
            clip_duration_s: 6.0,
            ..Default::default()
        };
        let p1 = engine.generate_preview(&req_log).unwrap();
        assert_eq!(p1.source_kind, PreviewSource::Log);
        assert_eq!(p1.fusion_status, FusionStatus::NoVideo);
        assert!(!p1.cache_hit);
        assert_eq!(p1.waveform_peaks.len(), WAVEFORM_BAR_COUNT);
        assert!(p1.waveform_peaks.iter().all(|&v| (0.0..=1.0).contains(&v)));

        let p2 = engine.generate_preview(&req_log).unwrap();
        assert!(p2.cache_hit);
        assert_eq!(p1.token, p2.token);
        assert_eq!(p1.pcm16.len(), p2.pcm16.len());

        // Tweaking one slider invalidates token cleanly
        let mut req_tweaked = req_log.clone();
        req_tweaked.tuning.deharsh = 0.90;
        let p3 = engine.generate_preview(&req_tweaked).unwrap();
        assert!(!p3.cache_hit);
        assert_ne!(p1.token, p3.token);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn render_lock_is_atomic_and_cancellation_stops_pipeline() {
        let engine = PipelineEngine::new();
        {
            let _guard = engine.try_acquire_render("测试占用").unwrap();
            assert_eq!(engine.active_render_owner(), "测试占用");
            let err = engine
                .generate_preview(&PreviewRequest::default())
                .unwrap_err();
            assert!(err.to_string().contains("测试占用"));
        }
        assert!(engine.active_render_owner().is_empty());

        // Pre-set cancellation flag aborts cleanly before processing any item
        let cancel = AtomicBool::new(true);
        let summary = engine
            .run_pipeline(
                &PipelineRequest {
                    items: vec![PipelineItem {
                        mp4_paths: vec![PathBuf::from("nonexistent.mp4")],
                        bbl_path: None,
                        log_path: None,
                        external_wav_path: None,
                    }],
                    mode: RouteMode::Bbl,
                    preset: DronePresetId::Cinewhoop,
                    style: SoundStyleId::Cinematic,
                    tuning: TuningParams::default(),
                    keep_versions: false,
                    response_comp_ms: DEFAULT_RESPONSE_COMP_MS,
                    manual_offset_ms: 0.0,
                    output_dir_override: None,
                },
                &cancel,
                |_| {},
            )
            .unwrap();
        assert!(summary.cancelled);
        assert!(summary.completed.is_empty());
        assert!(summary.failed.is_empty());
    }
}
