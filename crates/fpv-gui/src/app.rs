//! Main `eframe::App` implementation for FPV Audio Mux (native Rust desktop edition).

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;

use eframe::egui::{
    self, Align, Color32, CornerRadius, Frame, Layout, Margin, Pos2, Rect, RichText, Sense, Stroke,
    Vec2,
};
use fpv_core::audio_synth::{DronePresetId, SoundStyleId, TUNING_META};
use fpv_core::bbl_parser::{BblQuickMeta, read_bbl_quick_meta};
use fpv_core::config::AppConfig;
use fpv_core::flylog::{FlylogQuickMeta, read_flylog_quick_meta};
use fpv_core::gyro_match::{
    BatchGyroRefineResult, SingleGyroCandidate, SingleGyroMatchResult, find_matching_bbl_in_dir,
    find_matching_log_in_dir, refine_batch_pairs_with_gyro,
};
use fpv_core::mp4_probe::{VideoInfo, probe_video_info};
use fpv_core::pairing::{
    BatchPair, DirContentKind, FolderScanResult, build_video_group, inspect_dir_content_kind,
    is_dji_split_continuation, same_dir_ci, scan_dirs_and_pair,
};
use fpv_core::pipeline::{
    FusionStatus, PipelineEngine, PipelineEvent, PipelineItem, PipelineItemError,
    PipelineItemResult, PipelineRequest, PipelineSummary, PreviewOutput, PreviewRequest,
    PreviewSource, RouteMode, normalize_mp4_paths,
};

use crate::audio_player::PreviewAudioPlayer;
use crate::fc_modal::FcModalState;
use crate::theme::{
    ACCENT_AMBER, ACCENT_AMBER_BG, ACCENT_GREEN, ACCENT_GREEN_BG, ACCENT_RED, ACCENT_RED_BG,
    ACCENT_SKY, ACCENT_SKY_DIM, BG_CANVAS, BG_CARD, BG_CARD_ALT, BG_HEADER, BG_INPUT,
    BORDER_ACTIVE, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, badge, card_frame,
    configure_fonts_and_style, format_bytes, format_duration, paint_dashed_rect, step_header,
    subcard_frame,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppMode {
    Single,
    Batch,
}

enum ScanBgMsg {
    Done {
        req_id: u64,
        result: Result<FolderScanResult, String>,
    },
}

enum BatchGyroBgMsg {
    Progress {
        req_id: u64,
        scan_gen: u64,
        progress: f32,
        stage: String,
    },
    Done {
        req_id: u64,
        scan_gen: u64,
        full_verify: bool,
        result: Result<BatchGyroRefineResult, String>,
    },
}

enum SingleMatchBgMsg {
    Progress {
        req_id: u64,
        progress: f32,
        stage: String,
    },
    DoneBbl {
        req_id: u64,
        result: Result<SingleGyroMatchResult<BblQuickMeta>, String>,
    },
    DoneLog {
        req_id: u64,
        result: Result<SingleGyroMatchResult<FlylogQuickMeta>, String>,
    },
    Finished {
        req_id: u64,
    },
}

enum PreviewBgMsg {
    Done {
        req_id: u64,
        result: Result<Arc<PreviewOutput>, String>,
    },
}

enum JobBgMsg {
    Event(PipelineEvent),
    Finished(Result<PipelineSummary, String>),
}

pub struct FpvAudioMuxApp {
    config: AppConfig,
    persist_config: bool,
    engine: Arc<PipelineEngine>,
    player: PreviewAudioPlayer,
    fc_modal: FcModalState,
    brand_icon: Option<egui::TextureHandle>,
    gyroflow_exe: Option<PathBuf>,

    mode: AppMode,

    // Step 1 — Single mode (single source of truth)
    single_videos: Vec<VideoInfo>,
    single_bbl: Option<BblQuickMeta>,
    single_log: Option<FlylogQuickMeta>,
    single_external_wav: Option<PathBuf>,
    single_match_id: u64,
    single_match_running: bool,
    single_match_cancel: Arc<AtomicBool>,
    single_match_rx: Option<Receiver<SingleMatchBgMsg>>,
    single_match_progress: f32,
    single_match_stage: String,
    single_bbl_candidates: Vec<SingleGyroCandidate<BblQuickMeta>>,
    single_log_candidates: Vec<SingleGyroCandidate<FlylogQuickMeta>>,
    single_bbl_match_badge: Option<String>,
    single_log_match_badge: Option<String>,
    single_bbl_candidates_open: bool,
    single_log_candidates_open: bool,

    // Step 1 — Batch mode (single source of truth)
    batch_folder: String,
    batch_bbl_folder: String,
    batch_log_folder: String,
    batch_scan: Option<FolderScanResult>,
    batch_scan_id: u64,
    batch_scanning: bool,
    batch_scan_rx: Option<Receiver<ScanBgMsg>>,
    batch_preview_idx: usize,
    batch_gyro_id: u64,
    batch_gyro_scan_gen: u64,
    batch_gyro_running: bool,
    batch_gyro_cancel: Arc<AtomicBool>,
    batch_gyro_rx: Option<Receiver<BatchGyroBgMsg>>,
    batch_gyro_progress: f32,
    batch_gyro_stage: String,

    // Step 2 — Preview & tuning drawers
    preview_req_id: u64,
    preview_in_flight: bool,
    preview_rx: Option<Receiver<PreviewBgMsg>>,
    preview_output: Option<Arc<PreviewOutput>>,
    preview_error: Option<String>,
    preview_stale: bool,
    preview_source_both: PreviewSource,
    preview_full_mode: bool,
    preview_use_custom_start: bool,
    preview_custom_start_s: f64,

    pro_drawer_open: bool,
    adv_drawer_open: bool,
    new_preset_name: String,
    manual_offset_ms: f64,
    custom_output_dir: String,

    // Step 3 — Pipeline job execution
    job_running: bool,
    job_cancel: Arc<AtomicBool>,
    job_rx: Option<Receiver<JobBgMsg>>,
    job_progress: f32,
    job_stage: String,
    job_logs: Vec<String>,
    job_logs_open: bool,
    job_results: Vec<PipelineItemResult>,
    job_errors: Vec<PipelineItemError>,
    job_summary_banner: Option<(Color32, String)>,

    // Global transient toast / notice
    toast: Option<(Color32, String)>,
}

impl FpvAudioMuxApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        configure_fonts_and_style(&cc.egui_ctx);
        let config = AppConfig::load_default();
        let batch_folder = config.last_folder.clone().unwrap_or_default();
        let batch_bbl_folder = config.last_bbl_dir.clone().unwrap_or_default();
        let batch_log_folder = config.last_log_dir.clone().unwrap_or_default();
        let custom_output_dir = config.last_output_dir.clone().unwrap_or_default();
        let icon_img = egui::ColorImage::from_rgba_unmultiplied([64, 64], crate::ICON_64_RGBA);
        let brand_icon = Some(cc.egui_ctx.load_texture(
            "fpv_brand_icon",
            icon_img,
            egui::TextureOptions::LINEAR,
        ));
        let gyroflow_exe = detect_gyroflow_exe();

        Self {
            config,
            persist_config: true,
            engine: Arc::new(PipelineEngine::new()),
            player: PreviewAudioPlayer::new(),
            fc_modal: FcModalState::default(),
            brand_icon,
            gyroflow_exe,
            mode: AppMode::Single,
            single_videos: Vec::new(),
            single_bbl: None,
            single_log: None,
            single_external_wav: None,
            single_match_id: 0,
            single_match_running: false,
            single_match_cancel: Arc::new(AtomicBool::new(false)),
            single_match_rx: None,
            single_match_progress: 0.0,
            single_match_stage: String::new(),
            single_bbl_candidates: Vec::new(),
            single_log_candidates: Vec::new(),
            single_bbl_match_badge: None,
            single_log_match_badge: None,
            single_bbl_candidates_open: false,
            single_log_candidates_open: false,
            batch_folder,
            batch_bbl_folder,
            batch_log_folder,
            batch_scan: None,
            batch_scan_id: 0,
            batch_scanning: false,
            batch_scan_rx: None,
            batch_preview_idx: 0,
            batch_gyro_id: 0,
            batch_gyro_scan_gen: 0,
            batch_gyro_running: false,
            batch_gyro_cancel: Arc::new(AtomicBool::new(false)),
            batch_gyro_rx: None,
            batch_gyro_progress: 0.0,
            batch_gyro_stage: String::new(),
            preview_req_id: 0,
            preview_in_flight: false,
            preview_rx: None,
            preview_output: None,
            preview_error: None,
            preview_stale: false,
            preview_source_both: PreviewSource::Bbl,
            preview_full_mode: false,
            preview_use_custom_start: false,
            preview_custom_start_s: 0.0,
            pro_drawer_open: false,
            adv_drawer_open: false,
            new_preset_name: String::new(),
            manual_offset_ms: 0.0,
            custom_output_dir,
            job_running: false,
            job_cancel: Arc::new(AtomicBool::new(false)),
            job_rx: None,
            job_progress: 0.0,
            job_stage: String::new(),
            job_logs: Vec::new(),
            job_logs_open: false,
            job_results: Vec::new(),
            job_errors: Vec::new(),
            job_summary_banner: None,
            toast: None,
        }
    }

    fn save_config_quietly(&self) {
        if self.persist_config {
            let _ = self.config.save_default();
        }
    }

    fn mark_audio_params_changed(&mut self) {
        if self.preview_output.is_some() {
            self.preview_stale = true;
        }
        self.config.sync_active_style_memory();
        self.save_config_quietly();
    }

    fn non_empty_trimmed(s: &str) -> Option<String> {
        let tr = s.trim();
        if tr.is_empty() {
            None
        } else {
            Some(tr.to_string())
        }
    }

    fn first_existing_dir<'a>(
        candidates: impl IntoIterator<Item = Option<&'a str>>,
    ) -> Option<PathBuf> {
        for cand in candidates.into_iter().flatten() {
            let tr = cand.trim();
            if !tr.is_empty() {
                let p = PathBuf::from(tr);
                if p.is_dir() {
                    return Some(p);
                }
            }
        }
        None
    }

    fn single_video_parent_dir(&self) -> Option<String> {
        self.single_videos
            .first()
            .and_then(|v| Path::new(&v.path).parent())
            .map(|p| p.to_string_lossy().to_string())
    }

    fn best_dir_for_bbl_dialog(&self) -> Option<PathBuf> {
        let vid_parent = self.single_video_parent_dir();
        Self::first_existing_dir([
            Some(self.batch_bbl_folder.as_str()),
            self.config.last_bbl_dir.as_deref(),
            self.config.last_fc_export_dir.as_deref(),
            vid_parent.as_deref(),
            Some(self.batch_folder.as_str()),
            self.config.last_folder.as_deref(),
        ])
    }

    fn best_dir_for_log_dialog(&self) -> Option<PathBuf> {
        let vid_parent = self.single_video_parent_dir();
        Self::first_existing_dir([
            Some(self.batch_log_folder.as_str()),
            self.config.last_log_dir.as_deref(),
            vid_parent.as_deref(),
            Some(self.batch_folder.as_str()),
            self.config.last_folder.as_deref(),
        ])
    }

    fn best_dir_for_video_dialog(&self) -> Option<PathBuf> {
        Self::first_existing_dir([
            Some(self.batch_folder.as_str()),
            self.config.last_folder.as_deref(),
        ])
    }

    fn invalidate_batch_scan(&mut self) {
        self.batch_scan_id = self.batch_scan_id.wrapping_add(1);
        self.batch_scanning = false;
        self.batch_gyro_id = self.batch_gyro_id.wrapping_add(1);
        self.batch_gyro_cancel.store(true, Ordering::Relaxed);
        self.batch_gyro_running = false;
        self.batch_gyro_progress = 0.0;
        self.batch_gyro_stage.clear();
        self.batch_scan = None;
        self.batch_preview_idx = 0;
        if self.preview_output.is_some() {
            self.preview_stale = true;
        }
    }

    fn invalidate_single_matches(&mut self) {
        self.single_match_id = self.single_match_id.wrapping_add(1);
        self.single_match_cancel.store(true, Ordering::Relaxed);
        self.single_match_running = false;
        self.single_match_progress = 0.0;
        self.single_match_stage.clear();
        self.single_bbl_candidates.clear();
        self.single_log_candidates.clear();
        self.single_bbl_match_badge = None;
        self.single_log_match_badge = None;
        self.single_bbl_candidates_open = false;
        self.single_log_candidates_open = false;
    }

    fn effective_batch_log_dirs(&self) -> (Option<PathBuf>, Option<PathBuf>) {
        let bbl_dir = if matches!(self.config.route_mode, RouteMode::Bbl | RouteMode::Both) {
            Self::non_empty_trimmed(&self.batch_bbl_folder).map(PathBuf::from)
        } else {
            None
        };
        let log_dir = if matches!(self.config.route_mode, RouteMode::Log | RouteMode::Both) {
            Self::non_empty_trimmed(&self.batch_log_folder).map(PathBuf::from)
        } else {
            None
        };
        (bbl_dir, log_dir)
    }

    fn on_batch_route_mode_changed(&mut self, ctx: &egui::Context) {
        let need_rescan = if let Some(ref scan) = self.batch_scan {
            let vid_dir = Path::new(&scan.folder);
            let (want_bbl, want_log) = self.effective_batch_log_dirs();
            let norm_opt = |opt: Option<&Path>| -> Option<PathBuf> {
                opt.filter(|p| !same_dir_ci(p, vid_dir))
                    .map(Path::to_path_buf)
            };
            let w_bbl = norm_opt(want_bbl.as_deref());
            let w_log = norm_opt(want_log.as_deref());
            let cur_bbl = scan.bbl_folder.as_deref().map(Path::new);
            let cur_log = scan.log_folder.as_deref().map(Path::new);
            let bbl_changed = match (w_bbl.as_deref(), cur_bbl) {
                (Some(a), Some(b)) => !same_dir_ci(a, b),
                (None, None) => false,
                _ => true,
            };
            let log_changed = match (w_log.as_deref(), cur_log) {
                (Some(a), Some(b)) => !same_dir_ci(a, b),
                (None, None) => false,
                _ => true,
            };
            bbl_changed || log_changed
        } else {
            false
        };

        if need_rescan && Path::new(self.batch_folder.trim()).is_dir() {
            self.start_batch_scan(ctx);
        } else if let Some(ref mut scan) = self.batch_scan {
            for p in &mut scan.pairs {
                sync_pair_checked_for_route(p, self.config.route_mode);
            }
        }
    }

    // -----------------------------------------------------------------------
    // File Drop & Selection Ingestion (Smart folder classification)
    // -----------------------------------------------------------------------

    fn ingest_dropped_dirs(&mut self, dirs: &[PathBuf], ctx: &egui::Context) {
        let mut classified: Vec<(PathBuf, DirContentKind)> = Vec::with_capacity(dirs.len());
        for d in dirs {
            let kind = inspect_dir_content_kind(d).unwrap_or_default();
            classified.push((d.clone(), kind));
        }

        // Case 1: Single mode already has O4 video(s) and user drops 1 pure log folder
        if self.mode == AppMode::Single
            && !self.single_videos.is_empty()
            && classified.len() == 1
            && !classified[0].1.has_o4_videos
        {
            let (dir, kind) = &classified[0];
            if kind.valid_bbl_count == 0 && kind.valid_log_count == 0 {
                self.toast = Some((
                    ACCENT_AMBER,
                    "该文件夹中未发现 DJI 原片、有效 .bbl 或 .log 日志".into(),
                ));
                return;
            }
            let dir_str = dir.to_string_lossy().to_string();
            let (find_bbl, find_log) = match self.config.route_mode {
                RouteMode::Bbl => {
                    if kind.valid_bbl_count > 0 {
                        self.config.last_bbl_dir = Some(dir_str.clone());
                        (Some(dir.clone()), None)
                    } else {
                        self.config.route_mode = RouteMode::Log;
                        self.config.last_log_dir = Some(dir_str.clone());
                        (None, Some(dir.clone()))
                    }
                }
                RouteMode::Log => {
                    if kind.valid_log_count > 0 {
                        self.config.last_log_dir = Some(dir_str.clone());
                        (None, Some(dir.clone()))
                    } else {
                        self.config.route_mode = RouteMode::Bbl;
                        self.config.last_bbl_dir = Some(dir_str.clone());
                        (Some(dir.clone()), None)
                    }
                }
                RouteMode::Both => {
                    let b = if kind.valid_bbl_count > 0 {
                        self.config.last_bbl_dir = Some(dir_str.clone());
                        Some(dir.clone())
                    } else {
                        None
                    };
                    let l = if kind.valid_log_count > 0 {
                        self.config.last_log_dir = Some(dir_str.clone());
                        Some(dir.clone())
                    } else {
                        None
                    };
                    (b, l)
                }
            };
            self.save_config_quietly();
            self.start_single_auto_match(find_bbl, find_log, ctx);
            return;
        }

        // Case 2: Batch mode (or Single mode with no video yet, or video folders dropped)
        self.mode = AppMode::Batch;
        let vid_entry = classified.iter().find(|(_, k)| k.has_o4_videos).cloned();
        let pure_bbl_entry = classified
            .iter()
            .find(|(_, k)| !k.has_o4_videos && k.valid_bbl_count > 0)
            .cloned();
        let pure_log_entry = classified
            .iter()
            .find(|(_, k)| !k.has_o4_videos && k.valid_log_count > 0)
            .cloned();

        let mut actions = Vec::new();
        if let Some((vdir, vkind)) = &vid_entry {
            self.batch_folder = vdir.to_string_lossy().to_string();
            self.config.last_folder = Some(self.batch_folder.clone());
            actions.push(format!("视频目录: {}", vdir.display()));
            if vkind.valid_bbl_count > 0 && pure_bbl_entry.is_none() {
                self.batch_bbl_folder.clear();
                self.config.last_bbl_dir = None;
            }
            if vkind.valid_log_count > 0 && pure_log_entry.is_none() {
                self.batch_log_folder.clear();
                self.config.last_log_dir = None;
            }
        }

        if let Some((bdir, _)) = &pure_bbl_entry {
            self.batch_bbl_folder = bdir.to_string_lossy().to_string();
            self.config.last_bbl_dir = Some(self.batch_bbl_folder.clone());
            actions.push(format!("BBL 目录: {}", bdir.display()));
            if vid_entry.is_none()
                && self.config.route_mode == RouteMode::Log
                && pure_log_entry.is_none()
            {
                self.config.route_mode = RouteMode::Bbl;
            }
        }

        if let Some((ldir, _)) = &pure_log_entry {
            self.batch_log_folder = ldir.to_string_lossy().to_string();
            self.config.last_log_dir = Some(self.batch_log_folder.clone());
            actions.push(format!("LOG 目录: {}", ldir.display()));
            if vid_entry.is_none()
                && self.config.route_mode == RouteMode::Bbl
                && pure_bbl_entry.is_none()
            {
                self.config.route_mode = RouteMode::Log;
            }
        }

        if actions.is_empty() {
            if self.batch_folder.trim().is_empty() {
                self.batch_folder = dirs[0].to_string_lossy().to_string();
                self.config.last_folder = Some(self.batch_folder.clone());
                self.save_config_quietly();
                self.start_batch_scan(ctx);
            } else {
                self.toast = Some((
                    ACCENT_AMBER,
                    "拖入的文件夹未发现有效 O4 原片或飞行日志，已保留当前视频目录".into(),
                ));
            }
            return;
        }

        self.save_config_quietly();
        if !self.batch_folder.trim().is_empty() && Path::new(self.batch_folder.trim()).is_dir() {
            self.start_batch_scan(ctx);
            self.toast = Some((
                ACCENT_SKY,
                format!("已识别并更新 {}，正在扫描配对...", actions.join(" · ")),
            ));
        } else {
            self.invalidate_batch_scan();
            self.toast = Some((
                ACCENT_SKY,
                format!("已设置 {}，请再选择或拖入视频目录", actions.join(" · ")),
            ));
        }
    }

    fn ingest_dropped_paths(&mut self, paths: &[PathBuf], ctx: &egui::Context) {
        if paths.is_empty() {
            return;
        }
        let dirs: Vec<PathBuf> = paths.iter().filter(|p| p.is_dir()).cloned().collect();
        if !dirs.is_empty() {
            self.ingest_dropped_dirs(&dirs, ctx);
            return;
        }

        self.mode = AppMode::Single;
        let mut added_videos = Vec::new();
        let mut notes = Vec::new();
        let mut warnings = Vec::new();

        for p in paths {
            if !p.is_file() {
                continue;
            }
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            match ext.as_str() {
                "mp4" | "mov" => added_videos.push(p.clone()),
                "bbl" | "bfl" => {
                    let meta = read_bbl_quick_meta(p);
                    if meta.valid {
                        notes.push(format!("已载入黑匣子 {}", meta.name));
                        self.single_bbl = Some(meta);
                        self.single_bbl_candidates.clear();
                        self.single_bbl_match_badge = None;
                        self.single_bbl_candidates_open = false;
                        if self.config.route_mode == RouteMode::Log && self.single_log.is_none() {
                            self.config.route_mode = RouteMode::Bbl;
                        }
                        self.preview_stale = self.preview_output.is_some();
                    } else {
                        warnings.push(format!("忽略无效黑匣子 {}: {}", meta.name, meta.reason));
                    }
                }
                "log" => {
                    let meta = read_flylog_quick_meta(p);
                    if meta.valid {
                        notes.push(format!("已载入遥控日志 {}", meta.name));
                        self.single_log = Some(meta);
                        self.single_log_candidates.clear();
                        self.single_log_match_badge = None;
                        self.single_log_candidates_open = false;
                        if self.config.route_mode == RouteMode::Bbl && self.single_bbl.is_none() {
                            self.config.route_mode = RouteMode::Log;
                        }
                        self.preview_stale = self.preview_output.is_some();
                    } else {
                        warnings.push(format!("忽略无效遥控日志 {}: {}", meta.name, meta.reason));
                    }
                }
                "wav" => {
                    notes.push(format!(
                        "已载入外部音频 {}",
                        p.file_name()
                            .map(|s| s.to_string_lossy())
                            .unwrap_or_default()
                    ));
                    self.single_external_wav = Some(p.clone());
                }
                _ => {
                    warnings.push(format!(
                        "跳过不支持的文件格式: {}",
                        p.file_name()
                            .map(|s| s.to_string_lossy())
                            .unwrap_or_default()
                    ));
                }
            }
        }

        if !added_videos.is_empty() {
            let (accepted_new, vid_warnings) = self.add_single_videos(&added_videos);
            if accepted_new > 0 {
                notes.push(format!("已载入 {accepted_new} 个有效原片"));
            } else if vid_warnings.is_empty() {
                notes.push("所选视频已在列表中".to_string());
            }
            warnings.extend(vid_warnings);
        }

        match (notes.is_empty(), warnings.is_empty()) {
            (false, true) => {
                self.toast = Some((ACCENT_SKY, notes.join(" · ")));
            }
            (true, false) => {
                self.toast = Some((ACCENT_AMBER, warnings.join("；")));
            }
            (false, false) => {
                self.toast = Some((
                    ACCENT_AMBER,
                    format!("{}（注意：{}）", notes.join(" · "), warnings.join("；")),
                ));
            }
            (true, true) => {}
        }
        self.save_config_quietly();
    }

    fn add_single_videos(&mut self, new_paths: &[PathBuf]) -> (usize, Vec<String>) {
        let prev_keys: std::collections::HashSet<String> = self
            .single_videos
            .iter()
            .map(|v| {
                std::fs::canonicalize(&v.path)
                    .unwrap_or_else(|_| PathBuf::from(&v.path))
                    .to_string_lossy()
                    .trim_start_matches(r"\\?\")
                    .to_ascii_lowercase()
            })
            .collect();
        let mut combined: Vec<PathBuf> = self
            .single_videos
            .iter()
            .map(|v| PathBuf::from(&v.path))
            .collect();
        combined.extend(new_paths.iter().cloned());
        let sorted = normalize_mp4_paths(&combined);

        let mut probed = Vec::new();
        let mut warnings = Vec::new();
        let mut accepted_new = 0usize;
        for p in sorted {
            match probe_video_info(&p) {
                Ok(vi) => {
                    if !vi.has_djmd {
                        warnings.push(format!(
                            "已拦截 {}: 不含 DJI djmd 陀螺仪轨（如眼镜录屏，请改选天空端原片）",
                            vi.name
                        ));
                        continue;
                    }
                    if vi.has_audio {
                        warnings.push(format!(
                            "已拦截 {}: 已包含音轨，请使用天空端无声原片",
                            vi.name
                        ));
                        continue;
                    }
                    let key = std::fs::canonicalize(&vi.path)
                        .unwrap_or_else(|_| PathBuf::from(&vi.path))
                        .to_string_lossy()
                        .trim_start_matches(r"\\?\")
                        .to_ascii_lowercase();
                    if !prev_keys.contains(&key) {
                        accepted_new += 1;
                    }
                    probed.push(vi);
                }
                Err(e) => {
                    let fname = p
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| p.display().to_string());
                    warnings.push(format!("探测 {fname} 失败: {e}"));
                }
            }
        }
        self.single_videos = probed;
        if accepted_new > 0 {
            self.invalidate_single_matches();
            if self.preview_output.is_some() {
                self.preview_stale = true;
            }
        }
        (accepted_new, warnings)
    }

    fn add_single_videos_with_toast(&mut self, new_paths: &[PathBuf]) {
        let (accepted_new, warnings) = self.add_single_videos(new_paths);
        if !warnings.is_empty() {
            let msg = if accepted_new > 0 {
                format!(
                    "已载入 {accepted_new} 个有效原片（注意：{}）",
                    warnings.join("；")
                )
            } else {
                warnings.join("；")
            };
            self.toast = Some((ACCENT_AMBER, msg));
        } else if accepted_new > 0 {
            self.toast = Some((ACCENT_SKY, format!("已载入 {accepted_new} 个有效原片")));
        }
    }

    // -----------------------------------------------------------------------
    // Single-Video 3D Gyro Auto-Match
    // -----------------------------------------------------------------------

    fn start_single_auto_match(
        &mut self,
        bbl_dir: Option<PathBuf>,
        log_dir: Option<PathBuf>,
        ctx: &egui::Context,
    ) {
        if self.single_videos.is_empty() {
            self.toast = Some((ACCENT_AMBER, "请先放入至少 1 个 DJI O4 天空端原片".into()));
            return;
        }
        if self.job_running
            || self.preview_in_flight
            || self.batch_gyro_running
            || self.single_match_running
        {
            self.toast = Some((
                ACCENT_AMBER,
                "另一个匹配或渲染任务正在运行，请稍候或先取消当前任务".into(),
            ));
            return;
        }
        if bbl_dir.is_none() && log_dir.is_none() {
            return;
        }

        self.single_match_id = self.single_match_id.wrapping_add(1);
        let req_id = self.single_match_id;
        self.single_match_cancel = Arc::new(AtomicBool::new(false));
        self.single_match_running = true;
        self.single_match_progress = 0.0;
        self.single_match_stage = "正在准备查找对应日志...".into();

        if bbl_dir.is_some() {
            self.single_bbl_candidates.clear();
            self.single_bbl_match_badge = None;
            self.single_bbl_candidates_open = false;
        }
        if log_dir.is_some() {
            self.single_log_candidates.clear();
            self.single_log_match_badge = None;
            self.single_log_candidates_open = false;
        }

        let mp4_paths: Vec<PathBuf> = self
            .single_videos
            .iter()
            .map(|v| PathBuf::from(&v.path))
            .collect();
        let comp_ms = self.config.response_comp_ms;
        let engine = Arc::clone(&self.engine);
        let cancel = Arc::clone(&self.single_match_cancel);
        let (tx, rx) = mpsc::channel();
        self.single_match_rx = Some(rx);
        let ctx_c = ctx.clone();

        thread::spawn(move || {
            let two_steps = bbl_dir.is_some() && log_dir.is_some();
            if let Some(bd) = bbl_dir {
                let tx_p = tx.clone();
                let ctx_p = ctx_c.clone();
                let res = find_matching_bbl_in_dir(&engine, &mp4_paths, &bd, &cancel, |p, s| {
                    let prog = if two_steps { p * 0.5 } else { p };
                    let _ = tx_p.send(SingleMatchBgMsg::Progress {
                        req_id,
                        progress: prog,
                        stage: s,
                    });
                    ctx_p.request_repaint();
                })
                .map_err(|e| e.to_string());
                let _ = tx.send(SingleMatchBgMsg::DoneBbl {
                    req_id,
                    result: res,
                });
                ctx_c.request_repaint();
            }

            if !cancel.load(Ordering::Relaxed)
                && let Some(ld) = log_dir
            {
                let tx_p = tx.clone();
                let ctx_p = ctx_c.clone();
                let res =
                    find_matching_log_in_dir(&engine, &mp4_paths, &ld, comp_ms, &cancel, |p, s| {
                        let prog = if two_steps { 0.5 + p * 0.5 } else { p };
                        let _ = tx_p.send(SingleMatchBgMsg::Progress {
                            req_id,
                            progress: prog,
                            stage: s,
                        });
                        ctx_p.request_repaint();
                    })
                    .map_err(|e| e.to_string());
                let _ = tx.send(SingleMatchBgMsg::DoneLog {
                    req_id,
                    result: res,
                });
                ctx_c.request_repaint();
            }

            let _ = tx.send(SingleMatchBgMsg::Finished { req_id });
            ctx_c.request_repaint();
        });
    }

    // -----------------------------------------------------------------------
    // Batch Folder Scanning & Gyro Refinement (monotonic req_id guards)
    // -----------------------------------------------------------------------

    fn start_batch_scan(&mut self, ctx: &egui::Context) {
        let folder = self.batch_folder.trim().to_string();
        if folder.is_empty() {
            self.toast = Some((ACCENT_AMBER, "请先选择要扫描的素材文件夹".into()));
            return;
        }
        self.invalidate_batch_scan();
        let req_id = self.batch_scan_id;
        self.batch_scanning = true;

        let (bbl_dir_opt, log_dir_opt) = self.effective_batch_log_dirs();
        let (tx, rx) = mpsc::channel();
        self.batch_scan_rx = Some(rx);
        let ctx_c = ctx.clone();
        thread::spawn(move || {
            let result = scan_dirs_and_pair(
                Path::new(&folder),
                bbl_dir_opt.as_deref(),
                log_dir_opt.as_deref(),
            )
            .map_err(|e| e.to_string());
            let _ = tx.send(ScanBgMsg::Done { req_id, result });
            ctx_c.request_repaint();
        });
    }

    fn start_batch_gyro_refine(&mut self, full_verify: bool, ctx: &egui::Context) {
        if self.job_running
            || self.preview_in_flight
            || self.batch_scanning
            || self.single_match_running
            || self.batch_gyro_running
        {
            self.toast = Some((
                ACCENT_AMBER,
                "另一个扫描、匹配或渲染任务正在运行，请稍候再试".into(),
            ));
            return;
        }
        let Some(ref scan) = self.batch_scan else {
            return;
        };
        if scan.pairs.is_empty() {
            return;
        }

        self.batch_gyro_id = self.batch_gyro_id.wrapping_add(1);
        let req_id = self.batch_gyro_id;
        let scan_gen = self.batch_scan_id;
        self.batch_gyro_scan_gen = scan_gen;
        self.batch_gyro_running = true;
        self.batch_gyro_progress = 0.0;
        self.batch_gyro_stage = if full_verify {
            "正在全量核验 3D 陀螺仪指纹...".into()
        } else {
            "正在用 3D 陀螺仪精配未确定项...".into()
        };
        self.batch_gyro_cancel = Arc::new(AtomicBool::new(false));

        let pairs = scan.pairs.clone();
        let all_bbls = scan.all_bbls.clone();
        let all_logs = scan.all_logs.clone();
        let route_mode = self.config.route_mode;
        let comp_ms = self.config.response_comp_ms;
        let engine = Arc::clone(&self.engine);
        let cancel = Arc::clone(&self.batch_gyro_cancel);
        let (tx, rx) = mpsc::channel();
        self.batch_gyro_rx = Some(rx);
        let ctx_c = ctx.clone();

        thread::spawn(move || {
            let tx_p = tx.clone();
            let ctx_p = ctx_c.clone();
            let res = refine_batch_pairs_with_gyro(
                &engine,
                &pairs,
                &all_bbls,
                &all_logs,
                route_mode,
                full_verify,
                comp_ms,
                &cancel,
                move |progress, stage| {
                    let _ = tx_p.send(BatchGyroBgMsg::Progress {
                        req_id,
                        scan_gen,
                        progress,
                        stage,
                    });
                    ctx_p.request_repaint();
                },
            )
            .map_err(|e| e.to_string());
            let _ = tx.send(BatchGyroBgMsg::Done {
                req_id,
                scan_gen,
                full_verify,
                result: res,
            });
            ctx_c.request_repaint();
        });
    }

    fn split_batch_pair(&mut self, pair_idx: usize) {
        let Some(ref mut scan) = self.batch_scan else {
            return;
        };
        if pair_idx >= scan.pairs.len() || scan.pairs[pair_idx].video.segments.len() <= 1 {
            return;
        }
        let old_pair = scan.pairs.remove(pair_idx);
        let segs = old_pair.video.segments;
        let added_rows = segs.len().saturating_sub(1);
        let mut inserted = Vec::with_capacity(segs.len());
        for (k, seg) in segs.into_iter().enumerate() {
            let vg = build_video_group(vec![seg]);
            inserted.push(BatchPair {
                video: vg,
                bbl: if k == 0 { old_pair.bbl.clone() } else { None },
                log: if k == 0 { old_pair.log.clone() } else { None },
                bbl_confident: k == 0 && old_pair.bbl_confident,
                log_confident: k == 0 && old_pair.log_confident,
                bbl_gyro_corr: if k == 0 { old_pair.bbl_gyro_corr } else { None },
                log_gyro_corr: if k == 0 { old_pair.log_gyro_corr } else { None },
                checked: k == 0 && old_pair.checked,
                note: "已手动拆分为独立分段".into(),
            });
        }
        for (offset, p) in inserted.into_iter().enumerate() {
            scan.pairs.insert(pair_idx + offset, p);
        }
        if pair_idx < self.batch_preview_idx {
            self.batch_preview_idx += added_rows;
        } else if pair_idx == self.batch_preview_idx && self.preview_output.is_some() {
            self.preview_stale = true;
        }
        self.toast = Some((
            ACCENT_SKY,
            "已将合并分段拆分为独立条目，其余条目配对保持不变".into(),
        ));
    }

    // -----------------------------------------------------------------------
    // Preview Trigger & Background Polling
    // -----------------------------------------------------------------------

    fn active_preview_sources(&self) -> (Vec<PathBuf>, Option<PathBuf>, Option<PathBuf>) {
        match self.mode {
            AppMode::Single => (
                self.single_videos
                    .iter()
                    .map(|v| PathBuf::from(&v.path))
                    .collect(),
                self.single_bbl.as_ref().map(|b| PathBuf::from(&b.path)),
                self.single_log.as_ref().map(|l| PathBuf::from(&l.path)),
            ),
            AppMode::Batch => {
                if let Some(ref scan) = self.batch_scan
                    && !scan.pairs.is_empty()
                {
                    let idx = self.batch_preview_idx.min(scan.pairs.len() - 1);
                    let pair = &scan.pairs[idx];
                    (
                        pair.video.paths.iter().map(PathBuf::from).collect(),
                        pair.bbl.as_ref().map(|b| PathBuf::from(&b.path)),
                        pair.log.as_ref().map(|l| PathBuf::from(&l.path)),
                    )
                } else {
                    (Vec::new(), None, None)
                }
            }
        }
    }

    fn trigger_preview(&mut self, full_render: bool, ctx: &egui::Context) {
        if self.job_running {
            self.toast = Some((
                ACCENT_AMBER,
                "正式视频注音任务正在运行，完成后即可试听".into(),
            ));
            return;
        }
        if self.single_match_running || self.batch_gyro_running {
            self.toast = Some((
                ACCENT_AMBER,
                "陀螺仪指纹匹配正在运行，请等待或取消后再试听".into(),
            ));
            return;
        }
        let (mp4_paths, bbl_path, log_path) = self.active_preview_sources();
        let req = PreviewRequest {
            mode: self.config.route_mode,
            preview_source: if self.config.route_mode == RouteMode::Both {
                Some(self.preview_source_both)
            } else {
                None
            },
            bbl_path,
            log_path,
            mp4_paths,
            preset: self.config.preset,
            style: self.config.style,
            tuning: self.config.tuning.clamped(),
            start_s: if !full_render && self.preview_use_custom_start {
                Some(self.preview_custom_start_s.max(0.0))
            } else {
                None
            },
            clip_duration_s: 20.0,
            full_render,
            response_comp_ms: self.config.response_comp_ms,
        };

        self.preview_req_id = self.preview_req_id.wrapping_add(1);
        let req_id = self.preview_req_id;
        self.preview_in_flight = true;
        self.preview_full_mode = full_render;
        self.preview_error = None;
        self.player.pause();

        let (tx, rx) = mpsc::channel();
        self.preview_rx = Some(rx);
        let engine = Arc::clone(&self.engine);
        let ctx_c = ctx.clone();
        thread::spawn(move || {
            let result = engine.generate_preview(&req).map_err(|e| e.to_string());
            let _ = tx.send(PreviewBgMsg::Done { req_id, result });
            ctx_c.request_repaint();
        });
    }

    // -----------------------------------------------------------------------
    // Formal Render Trigger
    // -----------------------------------------------------------------------

    fn build_pipeline_items(&self) -> Result<Vec<PipelineItem>, String> {
        match self.mode {
            AppMode::Single => {
                if self.single_videos.is_empty() {
                    return Err("请先拖入或选择至少 1 个 DJI O4 天空端原片 (.MP4)".into());
                }
                let has_wav = self.single_external_wav.is_some();
                if !has_wav {
                    match self.config.route_mode {
                        RouteMode::Bbl if self.single_bbl.is_none() => {
                            return Err(
                                "当前为「黑匣子」路线，请先选择 .bbl 文件（或切换路线）".into()
                            );
                        }
                        RouteMode::Log if self.single_log.is_none() => {
                            return Err(
                                "当前为「遥控器日志」路线，请先选择 .log 文件（或切换路线）".into(),
                            );
                        }
                        RouteMode::Both
                            if self.single_bbl.is_none() && self.single_log.is_none() =>
                        {
                            return Err("请至少选择 .bbl 黑匣子或 .log 遥控器日志之一".into());
                        }
                        _ => {}
                    }
                }
                Ok(vec![PipelineItem {
                    mp4_paths: self
                        .single_videos
                        .iter()
                        .map(|v| PathBuf::from(&v.path))
                        .collect(),
                    bbl_path: self.single_bbl.as_ref().map(|b| PathBuf::from(&b.path)),
                    log_path: self.single_log.as_ref().map(|l| PathBuf::from(&l.path)),
                    external_wav_path: self.single_external_wav.clone(),
                }])
            }
            AppMode::Batch => {
                let Some(ref scan) = self.batch_scan else {
                    return Err("请先选择并扫描素材文件夹".into());
                };
                let items: Vec<PipelineItem> = scan
                    .pairs
                    .iter()
                    .filter(|p| p.checked)
                    .map(|p| PipelineItem {
                        mp4_paths: p.video.paths.iter().map(PathBuf::from).collect(),
                        bbl_path: p.bbl.as_ref().map(|b| PathBuf::from(&b.path)),
                        log_path: p.log.as_ref().map(|l| PathBuf::from(&l.path)),
                        external_wav_path: None,
                    })
                    .collect();
                if items.is_empty() {
                    return Err("请至少勾选 1 个待处理的配对任务".into());
                }
                Ok(items)
            }
        }
    }

    fn start_pipeline_job(&mut self, ctx: &egui::Context) {
        if self.job_running {
            return;
        }
        if self.preview_in_flight {
            self.toast = Some((
                ACCENT_AMBER,
                "试听正在渲染中，请稍候 0.2 秒待试听结束后再开始生成".into(),
            ));
            return;
        }
        if self.single_match_running || self.batch_gyro_running {
            self.toast = Some((
                ACCENT_AMBER,
                "陀螺仪指纹匹配正在运行，请等待或先取消后再开始生成".into(),
            ));
            return;
        }
        let items = match self.build_pipeline_items() {
            Ok(v) => v,
            Err(msg) => {
                self.toast = Some((ACCENT_AMBER, msg));
                return;
            }
        };

        let out_override = {
            let trimmed = self.custom_output_dir.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        };

        let req = PipelineRequest {
            items,
            mode: self.config.route_mode,
            preset: self.config.preset,
            style: self.config.style,
            tuning: self.config.tuning.clamped(),
            keep_versions: self.config.keep_versions,
            response_comp_ms: self.config.response_comp_ms,
            manual_offset_ms: self.manual_offset_ms,
            output_dir_override: out_override,
        };

        self.player.stop();
        self.job_running = true;
        self.job_progress = 0.0;
        self.job_stage = "正在准备任务...".into();
        self.job_logs.clear();
        self.job_results.clear();
        self.job_errors.clear();
        self.job_summary_banner = None;
        self.job_cancel = Arc::new(AtomicBool::new(false));

        let (tx, rx) = mpsc::channel();
        self.job_rx = Some(rx);
        let engine = Arc::clone(&self.engine);
        let cancel = Arc::clone(&self.job_cancel);
        let ctx_c = ctx.clone();

        thread::spawn(move || {
            let tx_ev = tx.clone();
            let ctx_ev = ctx_c.clone();
            let res = engine
                .run_pipeline(&req, &cancel, move |ev| {
                    let _ = tx_ev.send(JobBgMsg::Event(ev));
                    ctx_ev.request_repaint();
                })
                .map_err(|e| e.to_string());
            let _ = tx.send(JobBgMsg::Finished(res));
            ctx_c.request_repaint();
        });
    }

    // -----------------------------------------------------------------------
    // Drain Background Channels Each Frame
    // -----------------------------------------------------------------------

    fn poll_background_workers(&mut self) {
        if let Some(ref rx) = self.batch_scan_rx {
            while let Ok(ScanBgMsg::Done { req_id, result }) = rx.try_recv() {
                if req_id != self.batch_scan_id {
                    continue; // Drop stale out-of-order scan
                }
                self.batch_scanning = false;
                match result {
                    Ok(mut scan) => {
                        // Auto-align route_mode only in same-folder mode when folder has 1 log kind
                        let same_dir_scan = scan.bbl_folder.is_none() && scan.log_folder.is_none();
                        if same_dir_scan
                            && scan.all_bbls.is_empty()
                            && !scan.all_logs.is_empty()
                            && self.config.route_mode == RouteMode::Bbl
                        {
                            self.config.route_mode = RouteMode::Log;
                            self.save_config_quietly();
                        } else if same_dir_scan
                            && scan.all_logs.is_empty()
                            && !scan.all_bbls.is_empty()
                            && self.config.route_mode == RouteMode::Log
                        {
                            self.config.route_mode = RouteMode::Bbl;
                            self.save_config_quietly();
                        }
                        // Ensure default checked state matches active route_mode
                        for p in &mut scan.pairs {
                            sync_pair_checked_for_route(p, self.config.route_mode);
                        }
                        let checked_n = scan.pairs.iter().filter(|p| p.checked).count();
                        let merged_n = scan.pairs.iter().filter(|p| p.video.is_merged).count();
                        let first_prev = scan
                            .pairs
                            .iter()
                            .position(|p| p.checked || p.bbl.is_some() || p.log.is_some())
                            .unwrap_or(0);
                        let mut msg = format!(
                            "扫描完成：发现 {} 组 O4 视频（默认勾选 {} 组高置信度配对）",
                            scan.pairs.len(),
                            checked_n
                        );
                        if merged_n > 0 {
                            msg.push_str(&format!("，其中自动合并 {} 组 >4GB 分段", merged_n));
                        }
                        if scan.bbl_folder.is_some() || scan.log_folder.is_some() {
                            msg.push_str("（已启用跨目录扫描）");
                        }
                        self.toast = Some((ACCENT_GREEN, msg));
                        self.batch_scan = Some(scan);
                        self.batch_preview_idx = first_prev;
                        if self.preview_output.is_some() {
                            self.preview_stale = true;
                        }
                    }
                    Err(e) => {
                        self.toast = Some((ACCENT_RED, format!("扫描文件夹失败: {e}")));
                    }
                }
            }
        }

        if let Some(ref rx) = self.batch_gyro_rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    BatchGyroBgMsg::Progress {
                        req_id,
                        scan_gen,
                        progress,
                        stage,
                    } => {
                        if req_id != self.batch_gyro_id || scan_gen != self.batch_scan_id {
                            continue;
                        }
                        self.batch_gyro_progress = progress.clamp(0.0, 1.0);
                        self.batch_gyro_stage = stage;
                    }
                    BatchGyroBgMsg::Done {
                        req_id,
                        scan_gen,
                        full_verify,
                        result,
                    } => {
                        if req_id != self.batch_gyro_id || scan_gen != self.batch_scan_id {
                            continue;
                        }
                        self.batch_gyro_running = false;
                        match result {
                            Ok(res) => {
                                if res.cancelled {
                                    self.toast = Some((
                                        ACCENT_AMBER,
                                        "已取消陀螺仪精配，原有列表配对保持不变".into(),
                                    ));
                                    continue;
                                }
                                if res.processed_videos == 0 {
                                    self.toast = Some((
                                        ACCENT_SKY,
                                        "当前路线下所有视频均已确定配对，无需额外精配".into(),
                                    ));
                                    continue;
                                }
                                let mut preview_touched = false;
                                if let Some(ref mut scan) = self.batch_scan {
                                    for upd in &res.updates {
                                        if let Some(pair) = scan.pairs.get_mut(upd.pair_idx) {
                                            if upd.bbl_updated {
                                                pair.bbl = upd.bbl.clone();
                                                pair.bbl_confident = pair.bbl.is_some();
                                                pair.bbl_gyro_corr = upd.bbl_corr;
                                            }
                                            if upd.log_updated {
                                                pair.log = upd.log.clone();
                                                pair.log_confident = pair.log.is_some();
                                                pair.log_gyro_corr = upd.log_corr;
                                            }
                                            sync_pair_checked_for_route(
                                                pair,
                                                self.config.route_mode,
                                            );
                                            rebuild_batch_pair_note(
                                                pair,
                                                upd.bbl_note.as_deref(),
                                                upd.log_note.as_deref(),
                                            );
                                            if upd.pair_idx == self.batch_preview_idx {
                                                preview_touched = true;
                                            }
                                        }
                                    }
                                }
                                if preview_touched && self.preview_output.is_some() {
                                    self.preview_stale = true;
                                }
                                let tone = if res.still_unmatched_count == 0 {
                                    ACCENT_GREEN
                                } else {
                                    ACCENT_AMBER
                                };
                                let prefix = if full_verify {
                                    "全量陀螺仪核验完成"
                                } else {
                                    "陀螺仪精配完成"
                                };
                                self.toast = Some((
                                    tone,
                                    format!(
                                        "{prefix}：处理 {} 组，锁定 {} 组，未匹配 {} 组",
                                        res.processed_videos,
                                        res.locked_count,
                                        res.still_unmatched_count
                                    ),
                                ));
                            }
                            Err(e) => {
                                self.toast = Some((ACCENT_RED, format!("陀螺仪精配失败: {e}")));
                            }
                        }
                    }
                }
            }
        }

        if let Some(ref rx) = self.single_match_rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    SingleMatchBgMsg::Progress {
                        req_id,
                        progress,
                        stage,
                    } => {
                        if req_id != self.single_match_id {
                            continue;
                        }
                        self.single_match_progress = progress.clamp(0.0, 1.0);
                        self.single_match_stage = stage;
                    }
                    SingleMatchBgMsg::DoneBbl { req_id, result } => {
                        if req_id != self.single_match_id {
                            continue;
                        }
                        let has_preview = self.preview_output.is_some();
                        apply_single_match_result(
                            "BBL",
                            ".bbl",
                            result,
                            SingleMatchSlot {
                                target: &mut self.single_bbl,
                                candidates: &mut self.single_bbl_candidates,
                                badge: &mut self.single_bbl_match_badge,
                                open: &mut self.single_bbl_candidates_open,
                                preview_stale: &mut self.preview_stale,
                                has_preview,
                                toast: &mut self.toast,
                            },
                            |m| &m.name,
                        );
                    }
                    SingleMatchBgMsg::DoneLog { req_id, result } => {
                        if req_id != self.single_match_id {
                            continue;
                        }
                        let has_preview = self.preview_output.is_some();
                        apply_single_match_result(
                            "LOG",
                            ".log",
                            result,
                            SingleMatchSlot {
                                target: &mut self.single_log,
                                candidates: &mut self.single_log_candidates,
                                badge: &mut self.single_log_match_badge,
                                open: &mut self.single_log_candidates_open,
                                preview_stale: &mut self.preview_stale,
                                has_preview,
                                toast: &mut self.toast,
                            },
                            |m| &m.name,
                        );
                    }
                    SingleMatchBgMsg::Finished { req_id } => {
                        if req_id != self.single_match_id {
                            continue;
                        }
                        self.single_match_running = false;
                    }
                }
            }
        }

        if let Some(ref rx) = self.preview_rx {
            while let Ok(PreviewBgMsg::Done { req_id, result }) = rx.try_recv() {
                if req_id != self.preview_req_id {
                    continue; // Drop stale preview
                }
                self.preview_in_flight = false;
                match result {
                    Ok(out) => {
                        self.preview_error = None;
                        self.preview_stale = false;
                        if !self.job_running
                            && let Err(e) = self.player.load_and_play(
                                Arc::clone(&out.pcm16),
                                out.sample_rate,
                                true,
                            )
                        {
                            self.preview_error = Some(e);
                        }
                        self.preview_output = Some(out);
                    }
                    Err(e) => {
                        self.preview_error = Some(e);
                    }
                }
            }
        }

        if let Some(ref rx) = self.job_rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    JobBgMsg::Event(ev) => match ev {
                        PipelineEvent::Progress {
                            fraction, stage, ..
                        } => {
                            self.job_progress = fraction.clamp(0.0, 1.0);
                            self.job_stage = stage;
                        }
                        PipelineEvent::Log(line) => {
                            self.job_logs.push(line);
                        }
                        PipelineEvent::ItemCompleted(res) => {
                            self.job_results.push(*res);
                        }
                        PipelineEvent::ItemFailed(err) => {
                            self.job_errors.push(err);
                        }
                    },
                    JobBgMsg::Finished(res) => {
                        self.job_running = false;
                        if self.gyroflow_exe.as_ref().is_none_or(|p| !p.is_file()) {
                            self.gyroflow_exe = detect_gyroflow_exe();
                        }
                        match res {
                            Ok(summary) => {
                                if summary.cancelled {
                                    self.job_summary_banner = Some((
                                        ACCENT_AMBER,
                                        format!(
                                            "任务已取消（已完成 {} 项，失败 {} 项）",
                                            summary.completed.len(),
                                            summary.failed.len()
                                        ),
                                    ));
                                } else if summary.failed.is_empty() {
                                    self.job_progress = 1.0;
                                    self.job_summary_banner = Some((
                                        ACCENT_GREEN,
                                        format!(
                                            "全部完成！已生成 {} 个无损母版（Gyroflow O4P 原生 100% 兼容）",
                                            summary.completed.len()
                                        ),
                                    ));
                                } else {
                                    self.job_summary_banner = Some((
                                        ACCENT_AMBER,
                                        format!(
                                            "处理结束：成功 {} 项，失败 {} 项（详情见下方记录）",
                                            summary.completed.len(),
                                            summary.failed.len()
                                        ),
                                    ));
                                }
                            }
                            Err(e) => {
                                self.job_summary_banner =
                                    Some((ACCENT_RED, format!("任务启动失败: {e}")));
                            }
                        }
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // UI Rendering
    // -----------------------------------------------------------------------

    fn render_header(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        Frame::new()
            .fill(BG_HEADER)
            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
            .inner_margin(Margin::symmetric(18, 12))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    // Embedded crisp brand icon
                    if let Some(ref tex) = self.brand_icon {
                        ui.add(
                            egui::Image::new((tex.id(), Vec2::splat(34.0)))
                                .corner_radius(CornerRadius::same(7)),
                        );
                        ui.add_space(4.0);
                    }
                    // Brand title
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("FPV Audio Mux")
                                    .size(18.0)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                            badge(
                                ui,
                                concat!(
                                    "v",
                                    env!("CARGO_PKG_VERSION_MAJOR"),
                                    ".",
                                    env!("CARGO_PKG_VERSION_MINOR"),
                                    " 原生引擎",
                                ),
                                ACCENT_SKY,
                                ACCENT_SKY_DIM,
                            );
                        });
                        ui.label(
                            RichText::new(
                                "DJI O4 无损物理声学配音 · 零依赖纯本地 · Gyroflow 100% 兼容",
                            )
                            .size(11.5)
                            .color(TEXT_MUTED),
                        );
                    });

                    ui.add_space(18.0);

                    // Mode segmented switcher
                    Frame::new()
                        .fill(BG_INPUT)
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(3))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                for (m, lbl) in [
                                    (AppMode::Single, "单个飞行配音"),
                                    (AppMode::Batch, "整目录批量配音"),
                                ] {
                                    let active = self.mode == m;
                                    let btn = egui::Button::new(
                                        RichText::new(lbl)
                                            .color(if active {
                                                Color32::WHITE
                                            } else {
                                                TEXT_SECONDARY
                                            })
                                            .strong(),
                                    )
                                    .fill(if active {
                                        ACCENT_SKY_DIM
                                    } else {
                                        Color32::TRANSPARENT
                                    })
                                    .stroke(if active {
                                        Stroke::new(1.0, ACCENT_SKY)
                                    } else {
                                        Stroke::NONE
                                    })
                                    .corner_radius(CornerRadius::same(6));
                                    if ui.add(btn).clicked() && self.mode != m {
                                        self.mode = m;
                                        if self.preview_output.is_some() {
                                            self.preview_stale = true;
                                        }
                                    }
                                }
                            });
                        });

                    // Right-aligned FC Blackbox tool button
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let fc_btn = egui::Button::new(
                            RichText::new("飞控黑匣子导出 / 擦除")
                                .color(TEXT_PRIMARY)
                                .strong(),
                        )
                        .fill(BG_CARD_ALT)
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE));
                        if ui
                            .add(fc_btn)
                            .on_hover_text(
                                "连接 Betaflight 飞控 USB，安全导出 .bbl 日志或清空板载闪存",
                            )
                            .clicked()
                        {
                            let def_dir = self.best_dir_for_bbl_dialog();
                            self.fc_modal.open_with_default_dir(
                                def_dir.as_deref().and_then(|p| p.to_str()),
                                ctx,
                            );
                        }
                    });
                });
            });
    }

    fn render_step1_single(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        card_frame().show(ui, |ui| {
            step_header(
                ui,
                "第 1 步",
                "放入大疆原片与飞行日志",
                "支持直接把文件或整目录拖进窗口，系统自动识别",
            );
            ui.add_space(10.0);

            let is_empty = self.single_videos.is_empty()
                && self.single_bbl.is_none()
                && self.single_log.is_none()
                && self.single_external_wav.is_none();

            let single_ready = !self.single_videos.is_empty()
                && (self.single_external_wav.is_some()
                    || match self.config.route_mode {
                        RouteMode::Bbl => self.single_bbl.is_some(),
                        RouteMode::Log => self.single_log.is_some(),
                        RouteMode::Both => self.single_bbl.is_some() || self.single_log.is_some(),
                    });

            if !is_empty {
                ui.horizontal(|ui| {
                    if single_ready {
                        badge(ui, "素材已就绪", ACCENT_GREEN, ACCENT_GREEN_BG);
                    } else {
                        badge(ui, "还差一项即可生成", ACCENT_AMBER, ACCENT_AMBER_BG);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("重置全部素材").clicked() {
                            self.single_videos.clear();
                            self.single_bbl = None;
                            self.single_log = None;
                            self.single_external_wav = None;
                            self.invalidate_single_matches();
                            self.preview_req_id = self.preview_req_id.wrapping_add(1);
                            self.preview_in_flight = false;
                            self.preview_output = None;
                            self.preview_error = None;
                            self.preview_stale = false;
                            self.player.stop();
                        }
                    });
                });
                ui.add_space(6.0);
            }

            if is_empty {
                // Beginner-friendly unified dashed onboarding empty state
                let drop_resp = Frame::new()
                    .fill(BG_INPUT)
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(22, 24))
                    .show(ui, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.label(
                                RichText::new(
                                    "把 DJI O4 原片 (.MP4) 和黑匣子 (.bbl) / 遥控日志 (.log) 一起拖到这里",
                                )
                                .size(14.5)
                                .strong()
                                .color(TEXT_PRIMARY),
                            );
                            ui.add_space(5.0);
                            ui.label(
                                RichText::new(
                                    "超过 4 GB 的大疆分段视频同时拖入自动合并 · 拖入整个素材目录自动切换批量智能配对",
                                )
                                .size(12.0)
                                .color(TEXT_MUTED),
                            );
                            ui.add_space(14.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("选择 DJI 原片 (.MP4)").strong(),
                                        )
                                        .fill(ACCENT_SKY_DIM)
                                        .stroke(Stroke::new(1.0, ACCENT_SKY)),
                                    )
                                    .clicked()
                                    && let Some(files) = rfd::FileDialog::new()
                                        .set_title("选择 DJI O3/O4 天空端原片（可多选 >4GB 分段）")
                                        .add_filter("DJI 视频", &["mp4", "mov"])
                                        .pick_files()
                                {
                                    self.add_single_videos_with_toast(&files);
                                }
                                if ui.button("选择黑匣子 (.bbl)").clicked()
                                    && let Some(f) = rfd::FileDialog::new()
                                        .set_title("选择 Betaflight 黑匣子日志")
                                        .add_filter("Betaflight Blackbox", &["bbl", "bfl"])
                                        .pick_file()
                                {
                                    self.ingest_dropped_paths(&[f], ctx);
                                }
                                if ui.button("选择遥控日志 (.log)").clicked()
                                    && let Some(f) = rfd::FileDialog::new()
                                        .set_title("选择 EdgeTX 遥控器飞行日志")
                                        .add_filter("EdgeTX Flylog", &["log"])
                                        .pick_file()
                                {
                                    self.ingest_dropped_paths(&[f], ctx);
                                }
                                if ui
                                    .button(
                                        RichText::new("或者直接选整个文件夹（批量）")
                                            .color(TEXT_SECONDARY),
                                    )
                                    .clicked()
                                    && let Some(dir) = rfd::FileDialog::new()
                                        .set_title("选择飞行素材文件夹")
                                        .pick_folder()
                                {
                                    self.mode = AppMode::Batch;
                                    self.batch_folder = dir.to_string_lossy().to_string();
                                    self.config.last_folder = Some(self.batch_folder.clone());
                                    self.save_config_quietly();
                                    self.start_batch_scan(ctx);
                                }
                            });
                        });
                    });
                paint_dashed_rect(
                    ui.painter(),
                    drop_resp.response.rect,
                    8.0,
                    5.0,
                    Stroke::new(1.2, ACCENT_SKY.linear_multiply(0.45)),
                );
            } else {
                // Populated clean two-column file slots
                ui.columns(2, |cols| {
                    // Left column: DJI O4 Video(s)
                    subcard_frame().show(&mut cols[0], |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("DJI 天空端原片").strong().color(TEXT_PRIMARY));
                            if self.single_videos.len() > 1 {
                                let is_auto_cont = self
                                    .single_videos
                                    .windows(2)
                                    .all(|w| is_dji_split_continuation(&w[0], &w[1]));
                                badge(
                                    ui,
                                    if is_auto_cont {
                                        "自动识别 >4GB 连续分段合并"
                                    } else {
                                        "多段按时间顺序拼接"
                                    },
                                    ACCENT_SKY,
                                    ACCENT_SKY_DIM,
                                );
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if !self.single_videos.is_empty() && ui.small_button("清空").clicked()
                                {
                                    self.single_videos.clear();
                                    self.invalidate_single_matches();
                                    self.preview_stale = self.preview_output.is_some();
                                }
                                if ui.small_button("+ 添加视频").clicked()
                                    && let Some(files) = rfd::FileDialog::new()
                                        .set_title("选择 DJI O3/O4 原片")
                                        .add_filter("DJI 视频", &["mp4", "mov"])
                                        .pick_files()
                                {
                                    self.add_single_videos_with_toast(&files);
                                }
                            });
                        });
                        ui.add_space(6.0);
                        if self.single_videos.is_empty() {
                            ui.label(
                                RichText::new("未选择原片 — 拖入 .MP4 或点右上角添加")
                                    .color(TEXT_MUTED)
                                    .size(12.5),
                            );
                        } else {
                            let mut remove_idx = None;
                            let total_dur: f64 =
                                self.single_videos.iter().map(|v| v.duration_s).sum();
                            let total_sz: u64 = self.single_videos.iter().map(|v| v.size).sum();
                            for (i, v) in self.single_videos.iter().enumerate() {
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&v.name).monospace().size(12.5),
                                        )
                                        .truncate(),
                                    );
                                    ui.label(
                                        RichText::new(format!(
                                            "{} · {}",
                                            format_duration(v.duration_s),
                                            format_bytes(v.size)
                                        ))
                                        .color(TEXT_MUTED)
                                        .size(11.5),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if ui.small_button("×").clicked() {
                                            remove_idx = Some(i);
                                        }
                                    });
                                });
                            }
                            if let Some(rm) = remove_idx {
                                self.single_videos.remove(rm);
                                self.invalidate_single_matches();
                                self.preview_stale = self.preview_output.is_some();
                            }
                            if let Some(v0) = self.single_videos.first() {
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(format!(
                                        "{}×{} · {} {:.2}fps · 总时长 {} ({}) · 含 djmd 陀螺仪",
                                        v0.width,
                                        v0.height,
                                        v0.codec.to_uppercase(),
                                        v0.fps,
                                        format_duration(total_dur),
                                        format_bytes(total_sz)
                                    ))
                                    .color(ACCENT_GREEN)
                                    .size(11.5),
                                );
                            }
                        }
                    });

                    // Right column: Flight log & route selector
                    subcard_frame().show(&mut cols[1], |ui| {
                        let busy_single = self.job_running
                            || self.preview_in_flight
                            || self.single_match_running
                            || self.batch_gyro_running;

                        ui.horizontal(|ui| {
                            ui.label(RichText::new("声音来源与日志").strong().color(TEXT_PRIMARY));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                for r in [RouteMode::Bbl, RouteMode::Log, RouteMode::Both] {
                                    let sel = self.config.route_mode == r;
                                    let short = match r {
                                        RouteMode::Bbl => "黑匣子",
                                        RouteMode::Log => "遥控日志",
                                        RouteMode::Both => "双路线",
                                    };
                                    if ui.selectable_label(sel, short).clicked() {
                                        self.config.route_mode = r;
                                        self.mark_audio_params_changed();
                                    }
                                }
                            });
                        });
                        ui.add_space(6.0);

                        // BBL row (buttons placed right-to-left first so 840px layout never clips)
                        if matches!(self.config.route_mode, RouteMode::Bbl | RouteMode::Both) {
                            let mut pick_bbl_dir: Option<PathBuf> = None;
                            ui.horizontal(|ui| {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if self.single_bbl.is_some()
                                        && ui.add_enabled(!busy_single, egui::Button::new("×").small()).clicked()
                                    {
                                        self.single_bbl = None;
                                        self.single_bbl_match_badge = None;
                                        self.preview_stale = self.preview_output.is_some();
                                    }
                                    if ui
                                        .add_enabled(!busy_single, egui::Button::new("选择").small())
                                        .clicked()
                                        && let Some(f) = rfd::FileDialog::new()
                                            .set_title("选择黑匣子日志 (.bbl)")
                                            .add_filter("Betaflight Blackbox", &["bbl", "bfl"])
                                            .pick_file()
                                    {
                                        self.ingest_dropped_paths(&[f], ctx);
                                    }
                                    let can_auto = !self.single_videos.is_empty() && !busy_single;
                                    let hover_txt = if self.single_videos.is_empty() {
                                        "请先放入至少 1 个 DJI 原片后再自动查找"
                                    } else {
                                        "选择一个黑匣子文件夹，用 3D 陀螺仪指纹自动找出对应 .bbl"
                                    };
                                    if ui
                                        .add_enabled(can_auto, egui::Button::new("从目录自动找").small())
                                        .on_hover_text(hover_txt)
                                        .on_disabled_hover_text(hover_txt)
                                        .clicked()
                                    {
                                        let mut dlg = rfd::FileDialog::new()
                                            .set_title("选择包含黑匣子日志 (.bbl) 的文件夹");
                                        if let Some(d) = self.best_dir_for_bbl_dialog() {
                                            dlg = dlg.set_directory(d);
                                        }
                                        pick_bbl_dir = dlg.pick_folder();
                                    }

                                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                        badge(ui, "BBL", ACCENT_SKY, ACCENT_SKY_DIM);
                                        if let Some(ref b_tag) = self.single_bbl_match_badge {
                                            badge(ui, b_tag, ACCENT_GREEN, ACCENT_GREEN_BG);
                                        }
                                        if let Some(ref b) = self.single_bbl {
                                            let dur_s = b
                                                .duration_s
                                                .map(format_duration)
                                                .unwrap_or_else(|| "时长待解码".into());
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!(
                                                        "{} ({} · {})",
                                                        b.name,
                                                        dur_s,
                                                        format_bytes(b.size)
                                                    ))
                                                    .size(12.5),
                                                )
                                                .truncate(),
                                            )
                                            .on_hover_text(&b.path);
                                        } else {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new("未选择黑匣子 .bbl 文件")
                                                        .color(TEXT_MUTED)
                                                        .size(12.5),
                                                )
                                                .truncate(),
                                            );
                                        }
                                    });
                                });
                            });
                            if let Some(dir) = pick_bbl_dir {
                                self.config.last_bbl_dir =
                                    Some(dir.to_string_lossy().to_string());
                                self.save_config_quietly();
                                self.start_single_auto_match(Some(dir), None, ctx);
                            }

                            if !self.single_bbl_candidates.is_empty() {
                                let sel_idx = render_single_candidate_picker(
                                    ui,
                                    "BBL 候选结果",
                                    &mut self.single_bbl_candidates_open,
                                    &self.single_bbl_candidates,
                                    self.single_bbl.as_ref().map(|b| b.path.as_str()),
                                    |m| (m.name.as_str(), m.duration_s, m.path.as_str()),
                                );
                                if let Some(ci) = sel_idx
                                    && let Some(cand) = self.single_bbl_candidates.get(ci)
                                {
                                    self.single_bbl = Some(cand.meta.clone());
                                    self.single_bbl_match_badge = Some(format!(
                                        "陀螺仪 r={:.3}",
                                        cand.score.correlation
                                    ));
                                    if self.preview_output.is_some() {
                                        self.preview_stale = true;
                                    }
                                }
                            }
                        }

                        // LOG row
                        if matches!(self.config.route_mode, RouteMode::Log | RouteMode::Both) {
                            ui.add_space(4.0);
                            let mut pick_log_dir: Option<PathBuf> = None;
                            ui.horizontal(|ui| {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if self.single_log.is_some()
                                        && ui.add_enabled(!busy_single, egui::Button::new("×").small()).clicked()
                                    {
                                        self.single_log = None;
                                        self.single_log_match_badge = None;
                                        self.preview_stale = self.preview_output.is_some();
                                    }
                                    if ui
                                        .add_enabled(!busy_single, egui::Button::new("选择").small())
                                        .clicked()
                                        && let Some(f) = rfd::FileDialog::new()
                                            .set_title("选择 EdgeTX 遥控日志 (.log)")
                                            .add_filter("EdgeTX Flylog", &["log"])
                                            .pick_file()
                                    {
                                        self.ingest_dropped_paths(&[f], ctx);
                                    }
                                    let can_auto = !self.single_videos.is_empty() && !busy_single;
                                    let hover_txt = if self.single_videos.is_empty() {
                                        "请先放入至少 1 个 DJI 原片后再自动查找"
                                    } else {
                                        "选择一个遥控日志文件夹，用摇杆-陀螺仪 3D 指纹自动找出对应 .log"
                                    };
                                    if ui
                                        .add_enabled(can_auto, egui::Button::new("从目录自动找").small())
                                        .on_hover_text(hover_txt)
                                        .on_disabled_hover_text(hover_txt)
                                        .clicked()
                                    {
                                        let mut dlg = rfd::FileDialog::new()
                                            .set_title("选择包含遥控日志 (.log) 的文件夹");
                                        if let Some(d) = self.best_dir_for_log_dialog() {
                                            dlg = dlg.set_directory(d);
                                        }
                                        pick_log_dir = dlg.pick_folder();
                                    }

                                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                        badge(ui, "LOG", ACCENT_AMBER, ACCENT_AMBER_BG);
                                        if let Some(ref l_tag) = self.single_log_match_badge {
                                            badge(ui, l_tag, ACCENT_GREEN, ACCENT_GREEN_BG);
                                        }
                                        if let Some(ref l) = self.single_log {
                                            let dur_s = l
                                                .duration_s
                                                .map(format_duration)
                                                .unwrap_or_else(|| "未知".into());
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!(
                                                        "{} ({} · {})",
                                                        l.name,
                                                        dur_s,
                                                        format_bytes(l.size)
                                                    ))
                                                    .size(12.5),
                                                )
                                                .truncate(),
                                            )
                                            .on_hover_text(&l.path);
                                        } else {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new("未选择遥控器 .log 文件")
                                                        .color(TEXT_MUTED)
                                                        .size(12.5),
                                                )
                                                .truncate(),
                                            );
                                        }
                                    });
                                });
                            });
                            if let Some(dir) = pick_log_dir {
                                self.config.last_log_dir =
                                    Some(dir.to_string_lossy().to_string());
                                self.save_config_quietly();
                                self.start_single_auto_match(None, Some(dir), ctx);
                            }

                            if !self.single_log_candidates.is_empty() {
                                let sel_idx = render_single_candidate_picker(
                                    ui,
                                    "LOG 候选结果",
                                    &mut self.single_log_candidates_open,
                                    &self.single_log_candidates,
                                    self.single_log.as_ref().map(|l| l.path.as_str()),
                                    |m| (m.name.as_str(), m.duration_s, m.path.as_str()),
                                );
                                if let Some(ci) = sel_idx
                                    && let Some(cand) = self.single_log_candidates.get(ci)
                                {
                                    self.single_log = Some(cand.meta.clone());
                                    self.single_log_match_badge = Some(format!(
                                        "陀螺仪 r={:.3}",
                                        cand.score.correlation
                                    ));
                                    if self.preview_output.is_some() {
                                        self.preview_stale = true;
                                    }
                                }
                            }
                        }

                        if self.single_match_running {
                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.spinner();
                                ui.add(
                                    egui::ProgressBar::new(self.single_match_progress)
                                        .desired_width(110.0)
                                        .desired_height(8.0)
                                        .fill(ACCENT_SKY),
                                );
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&self.single_match_stage)
                                            .color(ACCENT_SKY)
                                            .size(11.5),
                                    )
                                    .truncate(),
                                );
                                if ui.small_button("取消").clicked() {
                                    self.single_match_cancel.store(true, Ordering::Relaxed);
                                    self.single_match_stage = "正在安全取消查找...".into();
                                }
                            });
                        }

                        if let Some(ref wav_p) = self.single_external_wav.clone() {
                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                badge(ui, "外部 WAV 覆盖", ACCENT_GREEN, ACCENT_GREEN_BG);
                                ui.label(
                                    RichText::new(
                                        wav_p
                                            .file_name()
                                            .map(|s| s.to_string_lossy().to_string())
                                            .unwrap_or_default(),
                                    )
                                    .size(12.0),
                                );
                                if ui.small_button("移除").clicked() {
                                    self.single_external_wav = None;
                                }
                            });
                        }
                    });
                });
            }
        });
    }

    fn render_step1_batch(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        card_frame().show(ui, |ui| {
            step_header(
                ui,
                "第 1 步",
                "扫描素材文件夹并智能配对",
                "支持视频与日志分离目录，自动合并 >4GB 分段并可一键 3D 陀螺仪精配",
            );
            ui.add_space(10.0);

            let busy_batch = self.batch_scanning
                || self.batch_gyro_running
                || self.job_running
                || self.preview_in_flight
                || self.single_match_running;

            // Route selector row placed at top so log directory rows dynamically match route
            let mut route_changed = false;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("批量路线：").color(TEXT_SECONDARY).size(12.5));
                ui.add_enabled_ui(!busy_batch, |ui| {
                    for r in [RouteMode::Bbl, RouteMode::Log, RouteMode::Both] {
                        if ui
                            .selectable_label(self.config.route_mode == r, r.label())
                            .clicked()
                            && self.config.route_mode != r
                        {
                            self.config.route_mode = r;
                            route_changed = true;
                        }
                    }
                });
            });
            if route_changed {
                self.mark_audio_params_changed();
                self.on_batch_route_mode_changed(ctx);
            }

            ui.add_space(8.0);

            // Row 1: Video Directory
            ui.horizontal(|ui| {
                ui.label(RichText::new("视频目录：").color(TEXT_SECONDARY));
                let mut te_changed = false;
                let mut browse_clicked = false;
                let mut scan_clicked = false;
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let scan_btn = egui::Button::new(RichText::new("扫描并配对").strong())
                        .fill(ACCENT_SKY_DIM)
                        .stroke(Stroke::new(1.0, ACCENT_SKY));
                    if ui.add_enabled(!busy_batch, scan_btn).clicked() {
                        scan_clicked = true;
                    }
                    if ui
                        .add_enabled(!busy_batch, egui::Button::new("浏览目录..."))
                        .clicked()
                    {
                        browse_clicked = true;
                    }
                    let te = ui.add_enabled(
                        !busy_batch,
                        egui::TextEdit::singleline(&mut self.batch_folder)
                            .desired_width(ui.available_width().max(120.0))
                            .hint_text("可直接拖入飞行视频目录或整目录（最多向下扫 2 层）..."),
                    );
                    te_changed = te.changed();
                });

                if te_changed {
                    self.invalidate_batch_scan();
                    self.config.last_folder = Self::non_empty_trimmed(&self.batch_folder);
                    self.save_config_quietly();
                }
                if browse_clicked {
                    let mut dlg = rfd::FileDialog::new()
                        .set_title("选择包含 DJI O4 原片的视频目录");
                    if let Some(d) = self.best_dir_for_video_dialog() {
                        dlg = dlg.set_directory(d);
                    }
                    if let Some(dir) = dlg.pick_folder() {
                        self.batch_folder = dir.to_string_lossy().to_string();
                        self.config.last_folder = Some(self.batch_folder.clone());
                        self.save_config_quietly();
                        self.start_batch_scan(ctx);
                    }
                }
                if scan_clicked {
                    self.config.last_folder = Self::non_empty_trimmed(&self.batch_folder);
                    self.save_config_quietly();
                    self.start_batch_scan(ctx);
                }
            });

            // Row 2 (optional): BBL Directory when Bbl | Both
            if matches!(self.config.route_mode, RouteMode::Bbl | RouteMode::Both) {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("BBL 目录：").color(TEXT_SECONDARY));
                    let mut te_changed = false;
                    let mut clear_clicked = false;
                    let mut browse_clicked = false;
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if !self.batch_bbl_folder.trim().is_empty()
                            && ui
                                .add_enabled(!busy_batch, egui::Button::new("清空"))
                                .on_hover_text("清空后恢复从视频目录加载 .bbl")
                                .clicked()
                        {
                            clear_clicked = true;
                        }
                        if ui
                            .add_enabled(!busy_batch, egui::Button::new("浏览目录..."))
                            .clicked()
                        {
                            browse_clicked = true;
                        }
                        let te = ui.add_enabled(
                            !busy_batch,
                            egui::TextEdit::singleline(&mut self.batch_bbl_folder)
                                .desired_width(ui.available_width().max(120.0))
                                .hint_text("留空则同视频目录（也可单独指定黑匣子文件夹）"),
                        );
                        te_changed = te.changed();
                    });

                    if te_changed {
                        self.invalidate_batch_scan();
                        self.config.last_bbl_dir = Self::non_empty_trimmed(&self.batch_bbl_folder);
                        self.save_config_quietly();
                    }
                    if clear_clicked {
                        self.batch_bbl_folder.clear();
                        self.config.last_bbl_dir = None;
                        self.save_config_quietly();
                        if Path::new(self.batch_folder.trim()).is_dir() {
                            self.start_batch_scan(ctx);
                        } else {
                            self.invalidate_batch_scan();
                        }
                    }
                    if browse_clicked {
                        let mut dlg = rfd::FileDialog::new()
                            .set_title("选择独立黑匣子 (.bbl) 文件夹");
                        if let Some(d) = self.best_dir_for_bbl_dialog() {
                            dlg = dlg.set_directory(d);
                        }
                        if let Some(dir) = dlg.pick_folder() {
                            self.batch_bbl_folder = dir.to_string_lossy().to_string();
                            self.config.last_bbl_dir = Some(self.batch_bbl_folder.clone());
                            self.save_config_quietly();
                            if Path::new(self.batch_folder.trim()).is_dir() {
                                self.start_batch_scan(ctx);
                            } else {
                                self.invalidate_batch_scan();
                            }
                        }
                    }
                });
            }

            // Row 3 (optional): LOG Directory when Log | Both
            if matches!(self.config.route_mode, RouteMode::Log | RouteMode::Both) {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("LOG 目录：").color(TEXT_SECONDARY));
                    let mut te_changed = false;
                    let mut clear_clicked = false;
                    let mut browse_clicked = false;
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if !self.batch_log_folder.trim().is_empty()
                            && ui
                                .add_enabled(!busy_batch, egui::Button::new("清空"))
                                .on_hover_text("清空后恢复从视频目录加载 .log")
                                .clicked()
                        {
                            clear_clicked = true;
                        }
                        if ui
                            .add_enabled(!busy_batch, egui::Button::new("浏览目录..."))
                            .clicked()
                        {
                            browse_clicked = true;
                        }
                        let te = ui.add_enabled(
                            !busy_batch,
                            egui::TextEdit::singleline(&mut self.batch_log_folder)
                                .desired_width(ui.available_width().max(120.0))
                                .hint_text("留空则同视频目录（也可单独指定遥控日志文件夹）"),
                        );
                        te_changed = te.changed();
                    });

                    if te_changed {
                        self.invalidate_batch_scan();
                        self.config.last_log_dir = Self::non_empty_trimmed(&self.batch_log_folder);
                        self.save_config_quietly();
                    }
                    if clear_clicked {
                        self.batch_log_folder.clear();
                        self.config.last_log_dir = None;
                        self.save_config_quietly();
                        if Path::new(self.batch_folder.trim()).is_dir() {
                            self.start_batch_scan(ctx);
                        } else {
                            self.invalidate_batch_scan();
                        }
                    }
                    if browse_clicked {
                        let mut dlg = rfd::FileDialog::new()
                            .set_title("选择独立遥控日志 (.log) 文件夹");
                        if let Some(d) = self.best_dir_for_log_dialog() {
                            dlg = dlg.set_directory(d);
                        }
                        if let Some(dir) = dlg.pick_folder() {
                            self.batch_log_folder = dir.to_string_lossy().to_string();
                            self.config.last_log_dir = Some(self.batch_log_folder.clone());
                            self.save_config_quietly();
                            if Path::new(self.batch_folder.trim()).is_dir() {
                                self.start_batch_scan(ctx);
                            } else {
                                self.invalidate_batch_scan();
                            }
                        }
                    }
                });
            }

            if self.batch_scanning {
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(
                        RichText::new("正在探测视频陀螺仪并计算最优配对...").color(ACCENT_SKY),
                    );
                });
                return;
            }

            let Some(ref scan_snapshot) = self.batch_scan else {
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(
                            "点击「浏览目录」或把素材文件夹直接拖入窗口即可开始自动配对。",
                        )
                        .color(TEXT_MUTED)
                        .size(12.5),
                    );
                    if !self.batch_folder.trim().is_empty()
                        && Path::new(self.batch_folder.trim()).is_dir()
                        && ui.small_button("扫描上次目录").clicked()
                    {
                        self.start_batch_scan(ctx);
                    }
                });
                return;
            };

            ui.add_space(8.0);
            let all_bbls = scan_snapshot.all_bbls.clone();
            let all_logs = scan_snapshot.all_logs.clone();
            let skipped_v = scan_snapshot.skipped.videos.len();
            let skipped_b = scan_snapshot.skipped.bbls.len();
            let skipped_l = scan_snapshot.skipped.logs.len();
            let uncertain_n = scan_snapshot
                .pairs
                .iter()
                .filter(|p| match self.config.route_mode {
                    RouteMode::Bbl => !p.bbl_confident,
                    RouteMode::Log => !p.log_confident,
                    RouteMode::Both => !p.bbl_confident || !p.log_confident,
                })
                .count();
            let pair_count = scan_snapshot.pairs.len();

            // Action toolbar + 3D gyro refinement controls (wraps cleanly at 840px)
            let mut select_all = false;
            let mut select_none = false;
            let mut refine_req: Option<bool> = None;
            ui.horizontal_wrapped(|ui| {
                if ui.small_button("全选已匹配").clicked() {
                    select_all = true;
                }
                if ui.small_button("全部取消").clicked() {
                    select_none = true;
                }
                ui.label(
                    RichText::new(format!(
                        "共 {} 组视频 · {} 个有效 BBL · {} 个有效 LOG",
                        pair_count,
                        all_bbls.len(),
                        all_logs.len()
                    ))
                    .color(TEXT_MUTED)
                    .size(12.0),
                );

                if self.batch_gyro_running {
                    ui.separator();
                    ui.spinner();
                    ui.add(
                        egui::ProgressBar::new(self.batch_gyro_progress)
                            .desired_width(90.0)
                            .desired_height(8.0)
                            .fill(ACCENT_SKY),
                    );
                    ui.label(
                        RichText::new(&self.batch_gyro_stage)
                            .color(ACCENT_SKY)
                            .size(11.5),
                    );
                    if ui.small_button("取消精配").clicked() {
                        self.batch_gyro_cancel.store(true, Ordering::Relaxed);
                        self.batch_gyro_stage = "正在安全停止精配...".into();
                    }
                } else if pair_count > 0 {
                    ui.separator();
                    let can_gyro = !busy_batch;
                    if uncertain_n > 0 {
                        let refine_btn = egui::Button::new(
                            RichText::new(format!("陀螺仪精配未确定项 ({uncertain_n})"))
                                .strong()
                                .size(12.0),
                        )
                        .fill(ACCENT_AMBER_BG)
                        .stroke(Stroke::new(1.0, ACCENT_AMBER))
                        .small();
                        if ui
                            .add_enabled(can_gyro, refine_btn)
                            .on_hover_text(
                                "对未匹配或待核对视频读取 O4 陀螺仪并做 3D 指纹精配（1 对 1 全局最优）",
                            )
                            .clicked()
                        {
                            refine_req = Some(false);
                        }
                    }
                    if ui
                        .add_enabled(can_gyro, egui::Button::new("全量陀螺仪核验").small())
                        .on_hover_text("用 3D 陀螺仪指纹重新核验列表内全部视频与日志配对")
                        .clicked()
                    {
                        refine_req = Some(true);
                    }
                }
            });

            if let Some(full_verify) = refine_req {
                self.start_batch_gyro_refine(full_verify, ctx);
            }

            let mut split_request: Option<usize> = None;

            if let Some(ref mut scan) = self.batch_scan {
                if select_all {
                    for p in &mut scan.pairs {
                        p.checked = match self.config.route_mode {
                            RouteMode::Bbl => p.bbl.is_some(),
                            RouteMode::Log => p.log.is_some(),
                            RouteMode::Both => p.bbl.is_some() || p.log.is_some(),
                        };
                    }
                }
                if select_none {
                    for p in &mut scan.pairs {
                        p.checked = false;
                    }
                }

                ui.add_space(6.0);
                if scan.pairs.is_empty() {
                    subcard_frame().show(ui, |ui| {
                        ui.label(
                            RichText::new(
                                "该目录下未发现含 DJI djmd 陀螺仪轨的无声天空端原片（眼镜录屏与已合成文件已自动过滤）。",
                            )
                            .color(TEXT_SECONDARY)
                            .size(12.5),
                        );
                    });
                } else {
                    egui::ScrollArea::vertical()
                        .max_height(210.0)
                        .show(ui, |ui| {
                            for (idx, pair) in scan.pairs.iter_mut().enumerate() {
                                let is_preview_sel = self.batch_preview_idx == idx;
                                Frame::new()
                                    .fill(if is_preview_sel {
                                        Color32::from_rgb(28, 38, 52)
                                    } else {
                                        BG_CARD_ALT
                                    })
                                    .stroke(Stroke::new(
                                        1.0,
                                        if is_preview_sel {
                                            BORDER_ACTIVE
                                        } else {
                                            BORDER_SUBTLE
                                        },
                                    ))
                                    .corner_radius(CornerRadius::same(7))
                                    .inner_margin(Margin::symmetric(10, 7))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.checkbox(&mut pair.checked, "");
                                            ui.vertical(|ui| {
                                                ui.horizontal(|ui| {
                                                    let has_any_log = match self.config.route_mode
                                                    {
                                                        RouteMode::Bbl => pair.bbl.is_some(),
                                                        RouteMode::Log => pair.log.is_some(),
                                                        RouteMode::Both => {
                                                            pair.bbl.is_some()
                                                                || pair.log.is_some()
                                                        }
                                                    };
                                                    let is_conf = match self.config.route_mode {
                                                        RouteMode::Bbl => pair.bbl_confident,
                                                        RouteMode::Log => pair.log_confident,
                                                        RouteMode::Both => {
                                                            pair.bbl_confident
                                                                || pair.log_confident
                                                        }
                                                    };
                                                    let has_gyro_lock = match self.config.route_mode
                                                    {
                                                        RouteMode::Bbl => {
                                                            pair.bbl_gyro_corr.is_some()
                                                        }
                                                        RouteMode::Log => {
                                                            pair.log_gyro_corr.is_some()
                                                        }
                                                        RouteMode::Both => {
                                                            pair.bbl_gyro_corr.is_some()
                                                                || pair.log_gyro_corr.is_some()
                                                        }
                                                    };
                                                    if has_gyro_lock {
                                                        badge(
                                                            ui,
                                                            "陀螺仪锁定",
                                                            ACCENT_GREEN,
                                                            ACCENT_GREEN_BG,
                                                        );
                                                    } else if is_conf {
                                                        badge(
                                                            ui,
                                                            "已匹配",
                                                            ACCENT_GREEN,
                                                            ACCENT_GREEN_BG,
                                                        );
                                                    } else if has_any_log {
                                                        badge(
                                                            ui,
                                                            "待核对",
                                                            ACCENT_AMBER,
                                                            ACCENT_AMBER_BG,
                                                        );
                                                    } else {
                                                        badge(ui, "未匹配", TEXT_MUTED, BG_INPUT);
                                                    }
                                                    ui.label(
                                                        RichText::new(&pair.video.name)
                                                            .strong()
                                                            .size(12.5),
                                                    );
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "{} · {}",
                                                            format_duration(pair.video.duration_s),
                                                            format_bytes(pair.video.size)
                                                        ))
                                                        .color(TEXT_MUTED)
                                                        .size(11.5),
                                                    );
                                                    if pair.video.is_merged
                                                        && ui
                                                            .small_button("拆分为独立段")
                                                            .on_hover_text(
                                                                "将自动合并的分段拆开单独处理",
                                                            )
                                                            .clicked()
                                                    {
                                                        split_request = Some(idx);
                                                    }
                                                    if ui
                                                        .selectable_label(
                                                            is_preview_sel,
                                                            "设为试听样本",
                                                        )
                                                        .clicked()
                                                    {
                                                        self.batch_preview_idx = idx;
                                                        self.preview_stale =
                                                            self.preview_output.is_some();
                                                    }
                                                });
                                                ui.horizontal(|ui| {
                                                    // BBL picker
                                                    let cur_bbl = pair
                                                        .bbl
                                                        .as_ref()
                                                        .map(|b| b.name.clone())
                                                        .unwrap_or_else(|| "（未配对 BBL）".into());
                                                    egui::ComboBox::from_id_salt(("batch_bbl", idx))
                                                        .selected_text(format!("BBL: {cur_bbl}"))
                                                        .width(190.0)
                                                        .show_ui(ui, |ui| {
                                                            if ui
                                                                .selectable_label(
                                                                    pair.bbl.is_none(),
                                                                    "（不选 BBL）",
                                                                )
                                                                .clicked()
                                                            {
                                                                pair.bbl = None;
                                                                pair.bbl_confident = false;
                                                                pair.bbl_gyro_corr = None;
                                                                sync_pair_checked_for_route(
                                                                    pair,
                                                                    self.config.route_mode,
                                                                );
                                                                if is_preview_sel
                                                                    && self.preview_output.is_some()
                                                                {
                                                                    self.preview_stale = true;
                                                                }
                                                            }
                                                            for b in &all_bbls {
                                                                let sel = pair
                                                                    .bbl
                                                                    .as_ref()
                                                                    .is_some_and(|x| {
                                                                        x.path == b.path
                                                                    });
                                                                let lbl = format!(
                                                                    "{} ({})",
                                                                    b.name,
                                                                    b.duration_s
                                                                        .map(format_duration)
                                                                        .unwrap_or_else(|| {
                                                                            "?".into()
                                                                        })
                                                                );
                                                                if ui
                                                                    .selectable_label(sel, lbl)
                                                                    .clicked()
                                                                {
                                                                    pair.bbl = Some(b.clone());
                                                                    pair.bbl_confident = true;
                                                                    pair.bbl_gyro_corr = None;
                                                                    sync_pair_checked_for_route(
                                                                        pair,
                                                                        self.config.route_mode,
                                                                    );
                                                                    if is_preview_sel
                                                                        && self
                                                                            .preview_output
                                                                            .is_some()
                                                                    {
                                                                        self.preview_stale = true;
                                                                    }
                                                                }
                                                            }
                                                        });

                                                    // LOG picker
                                                    let cur_log = pair
                                                        .log
                                                        .as_ref()
                                                        .map(|l| l.name.clone())
                                                        .unwrap_or_else(|| "（未配对 LOG）".into());
                                                    egui::ComboBox::from_id_salt(("batch_log", idx))
                                                        .selected_text(format!("LOG: {cur_log}"))
                                                        .width(190.0)
                                                        .show_ui(ui, |ui| {
                                                            if ui
                                                                .selectable_label(
                                                                    pair.log.is_none(),
                                                                    "（不选 LOG）",
                                                                )
                                                                .clicked()
                                                            {
                                                                pair.log = None;
                                                                pair.log_confident = false;
                                                                pair.log_gyro_corr = None;
                                                                sync_pair_checked_for_route(
                                                                    pair,
                                                                    self.config.route_mode,
                                                                );
                                                                if is_preview_sel
                                                                    && self.preview_output.is_some()
                                                                {
                                                                    self.preview_stale = true;
                                                                }
                                                            }
                                                            for l in &all_logs {
                                                                let sel = pair
                                                                    .log
                                                                    .as_ref()
                                                                    .is_some_and(|x| {
                                                                        x.path == l.path
                                                                    });
                                                                let lbl = format!(
                                                                    "{} ({})",
                                                                    l.name,
                                                                    l.duration_s
                                                                        .map(format_duration)
                                                                        .unwrap_or_else(|| {
                                                                            "?".into()
                                                                        })
                                                                );
                                                                if ui
                                                                    .selectable_label(sel, lbl)
                                                                    .clicked()
                                                                {
                                                                    pair.log = Some(l.clone());
                                                                    pair.log_confident = true;
                                                                    pair.log_gyro_corr = None;
                                                                    sync_pair_checked_for_route(
                                                                        pair,
                                                                        self.config.route_mode,
                                                                    );
                                                                    if is_preview_sel
                                                                        && self
                                                                            .preview_output
                                                                            .is_some()
                                                                    {
                                                                        self.preview_stale = true;
                                                                    }
                                                                }
                                                            }
                                                        });

                                                    ui.label(
                                                        RichText::new(&pair.note)
                                                            .color(TEXT_MUTED)
                                                            .size(11.5),
                                                    );
                                                });
                                            });
                                        });
                                    });
                                ui.add_space(4.0);
                            }
                        });
                }
            }

            if let Some(s_idx) = split_request {
                self.split_batch_pair(s_idx);
            }

            if skipped_v + skipped_b + skipped_l > 0
                && let Some(ref scan) = self.batch_scan
            {
                ui.add_space(4.0);
                egui::CollapsingHeader::new(
                    RichText::new(format!(
                        "已自动过滤 {} 个不参与配对的文件（视频 {} · BBL {} · LOG {}）",
                        skipped_v + skipped_b + skipped_l,
                        skipped_v,
                        skipped_b,
                        skipped_l
                    ))
                    .color(TEXT_MUTED)
                    .size(11.5),
                )
                .show(ui, |ui| {
                    for s in scan
                        .skipped
                        .videos
                        .iter()
                        .chain(&scan.skipped.bbls)
                        .chain(&scan.skipped.logs)
                    {
                        ui.label(
                            RichText::new(format!("• {} — {}", s.name, s.reason))
                                .color(TEXT_MUTED)
                                .size(11.5),
                        );
                    }
                });
            }
        });
    }

    fn render_step2_audio_and_preview(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        card_frame().show(ui, |ui| {
            step_header(
                ui,
                "第 2 步",
                "选机型、选听感，点一下先听效果",
                "v4.5 物理引擎 48kHz 立体声 · 试听与成片响度一致",
            );
            ui.add_space(10.0);

            // Row 1: Drone Preset selector
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("机型预设：").color(TEXT_SECONDARY));
                for p in DronePresetId::ALL {
                    let active = self.config.preset == p;
                    let btn = egui::Button::new(
                        RichText::new(p.config().label)
                            .color(if active { Color32::WHITE } else { TEXT_PRIMARY })
                            .size(12.5),
                    )
                    .fill(if active { ACCENT_SKY_DIM } else { BG_CARD_ALT })
                    .stroke(Stroke::new(
                        1.0,
                        if active { ACCENT_SKY } else { BORDER_SUBTLE },
                    ));
                    if ui.add(btn).clicked() {
                        self.config.preset = p;
                        self.mark_audio_params_changed();
                    }
                }
            });

            ui.add_space(8.0);

            // Row 2: 4 Sound Style cards
            ui.columns(4, |cols| {
                for (i, s) in SoundStyleId::ALL.iter().enumerate() {
                    let prof = s.profile();
                    let active = self.config.style == *s;
                    let has_mem = self.config.style_memory.contains_key(s.as_str());
                    let inner_resp = Frame::new()
                        .fill(if active {
                            Color32::from_rgb(23, 44, 62)
                        } else {
                            BG_CARD_ALT
                        })
                        .stroke(Stroke::new(
                            if active { 1.4 } else { 1.0 },
                            if active { ACCENT_SKY } else { BORDER_SUBTLE },
                        ))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(10, 8))
                        .show(&mut cols[i], |ui| {
                            ui.set_min_height(52.0);
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(prof.label)
                                        .color(if active { ACCENT_SKY } else { TEXT_PRIMARY })
                                        .strong()
                                        .size(13.0),
                                );
                                if has_mem {
                                    ui.label(RichText::new("●").color(ACCENT_AMBER).size(10.0))
                                        .on_hover_text("已记住你对该风格的微调参数");
                                }
                            });
                            ui.label(
                                RichText::new(short_style_tagline(*s))
                                    .color(TEXT_MUTED)
                                    .size(11.5),
                            );
                        });
                    let resp = inner_resp
                        .response
                        .interact(Sense::click())
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .on_hover_text(prof.desc);
                    if resp.hovered() && !active {
                        cols[i].painter().rect_stroke(
                            resp.rect,
                            CornerRadius::same(8),
                            Stroke::new(1.0, ACCENT_SKY.linear_multiply(0.55)),
                            egui::StrokeKind::Inside,
                        );
                    }

                    if resp.clicked() {
                        self.config.switch_style(*s);
                        self.mark_audio_params_changed();
                    }
                }
            });

            // Saved user custom presets chips (only shown if user has saved any)
            if !self.config.custom_presets.is_empty() {
                ui.add_space(8.0);
                let mut apply_id = None;
                let mut del_id = None;
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("我的预设：").color(TEXT_MUTED).size(12.0));
                    for cp in &self.config.custom_presets {
                        Frame::new()
                            .fill(BG_CARD_ALT)
                            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(8, 3))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    if ui
                                        .add(
                                            egui::Button::new(RichText::new(&cp.name).size(12.0))
                                                .frame(false),
                                        )
                                        .on_hover_text(format!(
                                            "{} · {} · 保存于 {}",
                                            cp.preset.config().short,
                                            cp.style.profile().label,
                                            cp.created_at
                                        ))
                                        .clicked()
                                    {
                                        apply_id = Some(cp.id.clone());
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("×").color(TEXT_MUTED).size(11.5),
                                            )
                                            .frame(false),
                                        )
                                        .on_hover_text("删除此自定义预设")
                                        .clicked()
                                    {
                                        del_id = Some(cp.id.clone());
                                    }
                                });
                            });
                    }
                });
                if let Some(id) = apply_id
                    && self.config.apply_custom_preset(&id)
                {
                    self.mark_audio_params_changed();
                    self.toast = Some((ACCENT_SKY, "已加载自定义音效预设".into()));
                }
                if let Some(id) = del_id
                    && self.config.delete_custom_preset(&id)
                {
                    self.save_config_quietly();
                }
            }

            ui.add_space(10.0);

            // Instant Preview Player + Draggable Mini Waveform Bar
            self.render_preview_player(ui, ctx);

            ui.add_space(10.0);

            // Default-collapsed Drawers Row: Pro Tuning + Advanced Options
            let mod_cnt = self
                .config
                .tuning
                .modified_count_vs(&self.config.style.profile().defaults);
            ui.horizontal(|ui| {
                let pro_lbl = if self.pro_drawer_open {
                    "收起专业调音 ▲".to_string()
                } else if mod_cnt > 0 {
                    format!("展开专业调音（已微调 {mod_cnt} 项）▼")
                } else {
                    "展开专业调音（9 项细调，新手可跳过）▼".to_string()
                };
                if ui.button(RichText::new(pro_lbl).size(12.5)).clicked() {
                    self.pro_drawer_open = !self.pro_drawer_open;
                }

                let adv_lbl = if self.adv_drawer_open {
                    "收起高级选项 ▲"
                } else {
                    "高级选项（外部 WAV / 手动偏移 / 保留旧成片）▼"
                };
                if ui
                    .button(RichText::new(adv_lbl).color(TEXT_SECONDARY).size(12.5))
                    .clicked()
                {
                    self.adv_drawer_open = !self.adv_drawer_open;
                }
            });

            if self.pro_drawer_open {
                ui.add_space(8.0);
                self.render_pro_tuning_drawer(ui);
            }
            if self.adv_drawer_open {
                ui.add_space(8.0);
                self.render_advanced_drawer(ui);
            }
        });
    }

    fn render_preview_player(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        subcard_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let can_preview = !self.preview_in_flight
                    && !self.job_running
                    && !self.single_match_running
                    && !self.batch_gyro_running;

                // Play/Pause button when a track is loaded
                if self.player.has_track() {
                    let playing = self.player.is_playing();
                    let pp_btn = egui::Button::new(
                        RichText::new(if playing { "⏸ 暂停" } else { "▶ 播放" })
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(if playing {
                        ACCENT_AMBER_BG
                    } else {
                        ACCENT_SKY_DIM
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if playing { ACCENT_AMBER } else { ACCENT_SKY },
                    ));
                    if ui.add(pp_btn).clicked() {
                        self.player.toggle_play_pause();
                    }
                }

                let synth_label = if self.preview_in_flight {
                    if self.preview_full_mode {
                        "正在合成整片试听..."
                    } else {
                        "正在合成 20s 试听..."
                    }
                } else if self.preview_output.is_some() {
                    "刷新 20s 活跃段试听"
                } else {
                    "▶ 试听 20s 活跃段"
                };
                let prev_btn = egui::Button::new(RichText::new(synth_label).strong().color(
                    if self.preview_stale {
                        ACCENT_AMBER
                    } else {
                        TEXT_PRIMARY
                    },
                ))
                .fill(if self.preview_stale {
                    ACCENT_AMBER_BG
                } else {
                    BG_CARD
                })
                .stroke(Stroke::new(
                    1.0,
                    if self.preview_stale {
                        ACCENT_AMBER
                    } else {
                        BORDER_SUBTLE
                    },
                ));
                if ui.add_enabled(can_preview, prev_btn).clicked() {
                    self.trigger_preview(false, ctx);
                }

                if ui
                    .add_enabled(can_preview, egui::Button::new("试听整片"))
                    .on_hover_text("渲染整段飞行日志的完整音轨用于试听")
                    .clicked()
                {
                    self.trigger_preview(true, ctx);
                }

                // Compact optional custom start time for 20s preview
                if ui
                    .checkbox(&mut self.preview_use_custom_start, "指定起点")
                    .on_hover_text("默认自动挑选最活跃的 20s 飞行片段（并避开停录缺口）；勾选后可指定任意起点秒数")
                    .changed()
                    && self.preview_output.is_some()
                {
                    self.preview_stale = true;
                }
                if self.preview_use_custom_start
                    && ui
                        .add(
                            egui::DragValue::new(&mut self.preview_custom_start_s)
                                .speed(1.0)
                                .range(0.0..=3600.0)
                                .suffix("s"),
                        )
                        .changed()
                    && self.preview_output.is_some()
                {
                    self.preview_stale = true;
                }

                // In Both mode: explicit locked preview source selector
                if self.config.route_mode == RouteMode::Both {
                    ui.separator();
                    ui.label(RichText::new("试听来源：").color(TEXT_MUTED).size(12.0));
                    for (src, lbl) in [
                        (PreviewSource::Bbl, "黑匣子"),
                        (PreviewSource::Log, "遥控日志"),
                    ] {
                        if ui
                            .selectable_label(self.preview_source_both == src, lbl)
                            .clicked()
                        {
                            self.preview_source_both = src;
                            self.preview_stale = self.preview_output.is_some();
                        }
                    }
                }

                if self.preview_in_flight {
                    ui.spinner();
                }

                if self.preview_stale && !self.preview_in_flight {
                    badge(ui, "参数已微调 · 建议刷新", ACCENT_AMBER, ACCENT_AMBER_BG);
                }

                // Right-aligned volume slider
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let mut vol = self.player.volume();
                    if ui
                        .add(
                            egui::Slider::new(&mut vol, 0.0..=1.0)
                                .show_value(false)
                                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
                        )
                        .on_hover_text("试听监控音量（不影响成片响度）")
                        .changed()
                    {
                        self.player.set_volume(vol);
                    }
                    ui.label(RichText::new("音量").color(TEXT_MUTED).size(12.0));
                });
            });

            if let Some(ref err) = self.preview_error {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!("试听提示：{err}"))
                        .color(ACCENT_RED)
                        .size(12.5),
                );
            }

            if let Some(out) = self.preview_output.clone() {
                ui.add_space(8.0);
                self.render_mini_waveform_bar(ui, &out);

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    let src_badge = match out.source_kind {
                        PreviewSource::Bbl => ("BBL 物理合成", ACCENT_SKY, ACCENT_SKY_DIM),
                        PreviewSource::Log if out.o4_fused => {
                            ("LOG + O4 2000Hz 融合", ACCENT_GREEN, ACCENT_GREEN_BG)
                        }
                        PreviewSource::Log => ("LOG 纯遥控器试听", ACCENT_AMBER, ACCENT_AMBER_BG),
                    };
                    badge(ui, src_badge.0, src_badge.1, src_badge.2);

                    let range_txt = if out.is_partial {
                        format!(
                            "片段 {:.1}s–{:.1}s / 全片 {:.1}s{}",
                            out.start_s,
                            out.end_s,
                            out.full_duration_s,
                            if out.auto_start {
                                " (自动避开怠速/停录)"
                            } else {
                                ""
                            }
                        )
                    } else {
                        format!("完整 {:.1}s", out.duration_s)
                    };
                    ui.label(RichText::new(range_txt).color(TEXT_SECONDARY).size(11.5));

                    let speed_txt = if out.cache_hit {
                        format!("缓存秒出 ({} ms)", out.total_ms)
                    } else {
                        format!("合成 {} ms", out.render_ms)
                    };
                    ui.label(
                        RichText::new(format!(
                            "· RMS {:.1} dBFS · 峰值 {:.1} dBFS · {speed_txt}",
                            out.metrics.rms_dbfs, out.metrics.peak_dbfs
                        ))
                        .color(TEXT_MUTED)
                        .size(11.5),
                    );
                });

                if !out.fusion_message.is_empty()
                    && out.fusion_status != FusionStatus::NotApplicable
                {
                    let col = match out.fusion_status {
                        FusionStatus::Active => ACCENT_GREEN,
                        FusionStatus::AlignmentFailed => ACCENT_AMBER,
                        _ => TEXT_MUTED,
                    };
                    ui.label(RichText::new(&out.fusion_message).color(col).size(11.5));
                }
            } else if !self.preview_in_flight {
                ui.add_space(8.0);
                Frame::new()
                    .fill(BG_INPUT)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(
                                    "点击「试听 20s 活跃段」即可生成可拖动试听波形条（原生引擎约 0.1–0.2 秒即出 · 空格键可随时播放/暂停）",
                                )
                                .color(TEXT_MUTED)
                                .size(12.0),
                            );
                        });
                    });
            }
        });
    }

    fn render_mini_waveform_bar(&mut self, ui: &mut egui::Ui, out: &PreviewOutput) {
        let desired_h = 46.0;
        let width = ui.available_width().max(200.0);
        let (rect, resp) =
            ui.allocate_exact_size(Vec2::new(width, desired_h), Sense::click_and_drag());
        let pad_x = 8.0;
        let inner_w = (rect.width() - pad_x * 2.0).max(1.0);

        // Handle click / drag scrubbing aligned pixel-exact with drawn bars and playhead
        if (resp.clicked() || resp.dragged())
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let frac = ((pos.x - (rect.left() + pad_x)) / inner_w).clamp(0.0, 1.0);
            self.player.seek_fraction(frac);
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(7), BG_INPUT);
        painter.rect_stroke(
            rect,
            CornerRadius::same(7),
            Stroke::new(
                1.0,
                if resp.hovered() || resp.dragged() {
                    ACCENT_SKY.linear_multiply(0.75)
                } else {
                    BORDER_SUBTLE
                },
            ),
            egui::StrokeKind::Inside,
        );

        let progress = self.player.progress_01();
        let center_y = rect.center().y;
        let max_half_h = (rect.height() * 0.42).max(4.0);
        let playhead_x = rect.left() + pad_x + inner_w * progress;

        let bars = &out.waveform_peaks;
        if !bars.is_empty() {
            let n = bars.len() as f32;
            let step = inner_w / n;
            let bar_w = (step * 0.68).clamp(1.2, 3.2);
            for (i, &amp) in bars.iter().enumerate() {
                let x = rect.left() + pad_x + (i as f32 + 0.5) * step;
                let h = (amp * max_half_h).max(2.0);
                let col = if x <= playhead_x {
                    ACCENT_SKY
                } else {
                    Color32::from_rgb(72, 86, 108)
                };
                painter.rect_filled(
                    Rect::from_center_size(Pos2::new(x, center_y), Vec2::new(bar_w, h * 2.0)),
                    CornerRadius::same(1),
                    col,
                );
            }
        }

        // Playhead line
        painter.line_segment(
            [
                Pos2::new(playhead_x, rect.top() + 3.0),
                Pos2::new(playhead_x, rect.bottom() - 3.0),
            ],
            Stroke::new(2.0, Color32::WHITE),
        );

        let display_dur = if self.player.has_track() {
            self.player.duration_s()
        } else {
            out.duration_s
        };

        // Hover preview cursor + timestamp tooltip (aligned with inner waveform span)
        if let Some(hpos) = resp.hover_pos() {
            let hf = ((hpos.x - (rect.left() + pad_x)) / inner_w).clamp(0.0, 1.0);
            let hover_x = rect.left() + pad_x + inner_w * hf;
            let hover_s = hf as f64 * display_dur;
            painter.line_segment(
                [
                    Pos2::new(hover_x, rect.top() + 3.0),
                    Pos2::new(hover_x, rect.bottom() - 3.0),
                ],
                Stroke::new(1.0, ACCENT_AMBER.linear_multiply(0.8)),
            );
            resp.on_hover_text(format!("点击或拖动跳转至 {:.1}s", hover_s));
        }

        // Time counter row under waveform
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format_duration(self.player.position_s()))
                    .monospace()
                    .color(ACCENT_SKY)
                    .size(11.5),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format_duration(display_dur))
                        .monospace()
                        .color(TEXT_MUTED)
                        .size(11.5),
                );
            });
        });

        if self.player.is_playing() {
            ui.ctx().request_repaint_after(Duration::from_millis(33));
        }
    }

    fn render_pro_tuning_drawer(&mut self, ui: &mut egui::Ui) {
        let style_defaults = self.config.style.profile().defaults;
        subcard_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("专业声学调音（悬停看大白话说明 · 双击任意滑块单项复位）")
                        .color(TEXT_SECONDARY)
                        .size(12.0),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button("恢复当前风格默认").clicked() {
                        self.config.reset_current_style();
                        self.mark_audio_params_changed();
                        self.toast = Some((ACCENT_SKY, "已重置当前风格的 9 项调音参数".into()));
                    }
                });
            });

            ui.add_space(8.0);

            let mut changed_any = false;
            let mut reset_key: Option<&'static str> = None;

            egui::Grid::new("pro_tuning_grid")
                .num_columns(4)
                .spacing([14.0, 8.0])
                .show(ui, |ui| {
                    for meta in TUNING_META {
                        let def_v = style_defaults.get_by_key(meta.key);
                        let mut val = self.config.tuning.get_by_key(meta.key);
                        let is_mod = (val - def_v).abs() > 1e-4;

                        // Label with hover plain-Chinese explanation + working double-click reset
                        let lbl = ui
                            .add(
                                egui::Label::new(
                                    RichText::new(if is_mod {
                                        format!("● {}", meta.label)
                                    } else {
                                        meta.label.to_string()
                                    })
                                    .color(if is_mod { ACCENT_AMBER } else { TEXT_PRIMARY })
                                    .size(12.5),
                                )
                                .sense(Sense::click()),
                            )
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_ui(|ui| {
                                ui.set_max_width(350.0);
                                ui.label(RichText::new(meta.label).strong().color(ACCENT_SKY));
                                ui.add_space(3.0);
                                ui.label(RichText::new(format!("作用：{}", meta.what)).size(12.0));
                                ui.add_space(2.0);
                                ui.label(
                                    RichText::new(format!("手感：{}", meta.left_right))
                                        .color(TEXT_SECONDARY)
                                        .size(12.0),
                                );
                                ui.add_space(2.0);
                                ui.label(
                                    RichText::new(format!("建议：{}", meta.tip))
                                        .color(ACCENT_GREEN)
                                        .size(12.0),
                                );
                                ui.add_space(3.0);
                                ui.label(
                                    RichText::new("提示：双击名称或右侧滑块可恢复此项默认值")
                                        .color(TEXT_MUTED)
                                        .size(11.0),
                                );
                            });
                        if lbl.double_clicked() {
                            reset_key = Some(meta.key);
                        }

                        // Slider allocates Sense::drag() only in egui; upgrade with Sense::click()
                        // so double-clicking the slider track actually fires and resets the slider!
                        let slider_resp = ui
                            .add(
                                egui::Slider::new(&mut val, meta.min..=meta.max)
                                    .step_by(meta.step)
                                    .show_value(false),
                            )
                            .on_hover_text("拖动调节 · 双击恢复当前风格默认");
                        let slider_changed = slider_resp.changed();
                        let slider_dbl = slider_resp.interact(Sense::click()).double_clicked();

                        if slider_dbl {
                            reset_key = Some(meta.key);
                        } else if slider_changed {
                            self.config.tuning.set_by_key(meta.key, val);
                            changed_any = true;
                        }

                        let formatted = format_slider_val(val, meta.unit);
                        ui.label(
                            RichText::new(formatted)
                                .monospace()
                                .color(if is_mod { ACCENT_AMBER } else { TEXT_SECONDARY })
                                .size(12.0),
                        );

                        ui.label(
                            RichText::new(short_slider_hint(meta.key))
                                .color(TEXT_MUTED)
                                .size(11.5),
                        );
                        ui.end_row();
                    }
                });

            if let Some(k) = reset_key {
                self.config.reset_slider(k);
                changed_any = true;
            }
            if changed_any {
                self.mark_audio_params_changed();
            }

            ui.add_space(10.0);
            ui.separator();
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("保存为我的预设：")
                        .color(TEXT_SECONDARY)
                        .size(12.0),
                );
                let te = ui.add(
                    egui::TextEdit::singleline(&mut self.new_preset_name)
                        .desired_width(220.0)
                        .hint_text("例如：室内涵道轻柔 / 5寸炸街..."),
                );
                let submit_enter = te.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if ui.button("保存当前组合").clicked() || submit_enter {
                    match self.config.save_custom_preset(&self.new_preset_name) {
                        Ok(cp) => {
                            self.new_preset_name.clear();
                            self.save_config_quietly();
                            self.toast =
                                Some((ACCENT_GREEN, format!("已保存自定义预设「{}」", cp.name)));
                        }
                        Err(e) => {
                            self.toast = Some((ACCENT_AMBER, e.to_string()));
                        }
                    }
                }
            });
        });
    }

    fn render_advanced_drawer(&mut self, ui: &mut egui::Ui) {
        subcard_frame().show(ui, |ui| {
            egui::Grid::new("adv_options_grid")
                .num_columns(2)
                .spacing([14.0, 8.0])
                .show(ui, |ui| {
                    // Keep versions
                    ui.label(RichText::new("同名成片策略：").color(TEXT_SECONDARY));
                    if ui
                        .checkbox(
                            &mut self.config.keep_versions,
                            "保留旧成片（存在同名文件时自动追加 _v02 / _v03，不覆盖）",
                        )
                        .changed()
                    {
                        self.save_config_quietly();
                    }
                    ui.end_row();

                    // Manual offset fine-tuning
                    ui.label(RichText::new("手动偏移微调：").color(TEXT_SECONDARY));
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut self.manual_offset_ms)
                                .speed(1.0)
                                .range(-5000.0..=5000.0)
                                .suffix(" ms"),
                        );
                        if self.manual_offset_ms.abs() > 0.01 && ui.small_button("归零").clicked()
                        {
                            self.manual_offset_ms = 0.0;
                        }
                        ui.label(
                            RichText::new("叠加在 3D 自动对齐结果之上（常规请保持 0 ms）")
                                .color(TEXT_MUTED)
                                .size(11.5),
                        );
                    });
                    ui.end_row();

                    // Remote stick response compensation
                    ui.label(RichText::new("遥控器响应补偿：").color(TEXT_SECONDARY));
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::DragValue::new(&mut self.config.response_comp_ms)
                                    .speed(0.5)
                                    .range(-50.0..=100.0)
                                    .suffix(" ms"),
                            )
                            .changed()
                        {
                            self.save_config_quietly();
                        }
                        if (self.config.response_comp_ms - 12.0).abs() > 0.05
                            && ui.small_button("默认 12ms").clicked()
                        {
                            self.config.response_comp_ms = 12.0;
                            self.save_config_quietly();
                        }
                        ui.label(
                            RichText::new("仅用于 .log 摇杆对齐模式（实测默认 12.0 ms）")
                                .color(TEXT_MUTED)
                                .size(11.5),
                        );
                    });
                    ui.end_row();

                    // External WAV (Single mode)
                    ui.label(RichText::new("外部 WAV 替换：").color(TEXT_SECONDARY));
                    ui.horizontal(|ui| {
                        if ui.button("选择 16-bit WAV...").clicked()
                            && let Some(f) = rfd::FileDialog::new()
                                .set_title(
                                    "选择外部 WAV 音频（将跳过本地合成，直接对齐并无损注入）",
                                )
                                .add_filter("WAV 音频", &["wav"])
                                .pick_file()
                        {
                            self.single_external_wav = Some(f);
                        }
                        if let Some(ref p) = self.single_external_wav {
                            ui.label(
                                RichText::new(
                                    p.file_name()
                                        .map(|s| s.to_string_lossy().to_string())
                                        .unwrap_or_default(),
                                )
                                .color(ACCENT_GREEN)
                                .size(12.0),
                            );
                            if ui.small_button("清除").clicked() {
                                self.single_external_wav = None;
                            }
                        } else {
                            ui.label(
                                RichText::new("可选：直接注入外部导出的 WAV（单条模式生效）")
                                    .color(TEXT_MUTED)
                                    .size(11.5),
                            );
                        }
                    });
                    ui.end_row();

                    // Optional custom output directory
                    ui.label(RichText::new("输出目录：").color(TEXT_SECONDARY));
                    ui.horizontal(|ui| {
                        let te = ui.add(
                            egui::TextEdit::singleline(&mut self.custom_output_dir)
                                .desired_width(280.0)
                                .hint_text("留空则默认输出至 <原素材目录>\\output_video"),
                        );
                        if te.changed() {
                            let tr = self.custom_output_dir.trim();
                            self.config.last_output_dir = if tr.is_empty() {
                                None
                            } else {
                                Some(tr.to_string())
                            };
                            self.save_config_quietly();
                        }
                        if ui.small_button("浏览").clicked()
                            && let Some(d) = rfd::FileDialog::new()
                                .set_title("选择输出文件夹")
                                .pick_folder()
                        {
                            self.custom_output_dir = d.to_string_lossy().to_string();
                            self.config.last_output_dir = Some(self.custom_output_dir.clone());
                            self.save_config_quietly();
                        }
                        if !self.custom_output_dir.is_empty()
                            && ui.small_button("恢复默认").clicked()
                        {
                            self.custom_output_dir.clear();
                            self.config.last_output_dir = None;
                            self.save_config_quietly();
                        }
                    });
                    ui.end_row();
                });
        });
    }

    fn render_step3_export(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        card_frame().show(ui, |ui| {
            step_header(
                ui,
                "第 3 步",
                "一键对齐并生成无损母版",
                "原视频与 djmd 陀螺仪逐字节保留，直进 Gyroflow 100% 识别",
            );
            ui.add_space(10.0);

            ui.horizontal(|ui| {
                let btn_text = match self.mode {
                    AppMode::Single => {
                        if self.single_videos.len() > 1 {
                            format!(
                                "一键无损合并 {} 段并注入配音",
                                self.single_videos.len()
                            )
                        } else {
                            "一键对齐并生成无损母版 (.MP4)".to_string()
                        }
                    }
                    AppMode::Batch => {
                        let cnt = self
                            .batch_scan
                            .as_ref()
                            .map(|s| s.pairs.iter().filter(|p| p.checked).count())
                            .unwrap_or(0);
                        format!("一键批量处理已勾选 ({cnt}) 项")
                    }
                };

                let primary_btn = egui::Button::new(
                    RichText::new(if self.job_running {
                        "正在处理中...".to_string()
                    } else {
                        btn_text
                    })
                    .size(15.0)
                    .strong()
                    .color(Color32::WHITE),
                )
                .min_size(Vec2::new(260.0, 40.0))
                .fill(if self.job_running {
                    BG_CARD_ALT
                } else {
                    Color32::from_rgb(14, 116, 168)
                })
                .stroke(Stroke::new(1.2, ACCENT_SKY));

                let can_start_job = !self.job_running
                    && !self.preview_in_flight
                    && !self.single_match_running
                    && !self.batch_gyro_running;
                if ui.add_enabled(can_start_job, primary_btn).clicked() {
                    self.start_pipeline_job(ctx);
                }

                if self.job_running {
                    let cancel_btn = egui::Button::new(
                        RichText::new("取消任务").color(ACCENT_RED).strong(),
                    )
                    .min_size(Vec2::new(92.0, 40.0))
                    .fill(ACCENT_RED_BG)
                    .stroke(Stroke::new(1.0, ACCENT_RED));
                    if ui.add(cancel_btn).clicked() {
                        self.job_cancel.store(true, Ordering::Relaxed);
                        self.job_stage = "正在安全停止当前任务...".into();
                    }
                }

                if !self.job_logs.is_empty() {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let log_lbl = if self.job_logs_open {
                            "隐藏详细日志"
                        } else {
                            "查看详细日志"
                        };
                        if ui.small_button(log_lbl).clicked() {
                            self.job_logs_open = !self.job_logs_open;
                        }
                    });
                }
            });

            if self.job_running || self.job_progress > 0.0 {
                ui.add_space(10.0);
                ui.add(
                    egui::ProgressBar::new(self.job_progress)
                        .desired_height(12.0)
                        .fill(if self.job_running {
                            ACCENT_SKY
                        } else {
                            ACCENT_GREEN
                        })
                        .show_percentage(),
                );
                if !self.job_stage.is_empty() {
                    ui.label(RichText::new(&self.job_stage).color(TEXT_SECONDARY).size(12.0));
                }
            }

            if let Some((col, ref msg)) = self.job_summary_banner {
                ui.add_space(8.0);
                let bg = if col == ACCENT_GREEN {
                    ACCENT_GREEN_BG
                } else if col == ACCENT_RED {
                    ACCENT_RED_BG
                } else {
                    ACCENT_AMBER_BG
                };
                Frame::new()
                    .fill(bg)
                    .stroke(Stroke::new(1.0, col.linear_multiply(0.65)))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(msg).color(col).strong().size(13.0));
                            if let Some(first) = self.job_results.first() {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui.small_button("打开输出目录").clicked() {
                                        reveal_in_explorer(&first.mux.output_path);
                                    }
                                });
                            }
                        });
                    });
            }

            // Completed results list
            if !self.job_results.is_empty() {
                ui.add_space(8.0);
                let mut gyroflow_open_req: Option<String> = None;
                for res in &self.job_results {
                    subcard_frame().show(ui, |ui| {
                        // Reserve right-aligned action buttons first so long filenames truncate
                        // cleanly instead of clipping or overlapping buttons at 840px min width.
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.small_button("打开所在文件夹").clicked() {
                                reveal_in_explorer(&res.mux.output_path);
                            }
                            if let Some(ref gf_exe) = self.gyroflow_exe {
                                let gf_btn = egui::Button::new(
                                    RichText::new("用 Gyroflow 打开")
                                        .size(12.0)
                                        .strong()
                                        .color(Color32::WHITE),
                                )
                                .fill(ACCENT_SKY_DIM)
                                .stroke(Stroke::new(1.0, ACCENT_SKY))
                                .small();
                                if ui
                                    .add(gf_btn)
                                    .on_hover_text(format!(
                                        "以独立窗口启动 {} 并载入此无损母版",
                                        gf_exe.display()
                                    ))
                                    .clicked()
                                {
                                    gyroflow_open_req = Some(res.mux.output_path.clone());
                                }
                            }

                            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                badge(
                                    ui,
                                    &res.mode_tag.to_uppercase(),
                                    ACCENT_GREEN,
                                    ACCENT_GREEN_BG,
                                );
                                ui.label(
                                    RichText::new(format_bytes(res.mux.output_size))
                                        .color(TEXT_MUTED)
                                        .size(12.0),
                                );
                                let fname = Path::new(&res.mux.output_path)
                                    .file_name()
                                    .map(|s| s.to_string_lossy().to_string())
                                    .unwrap_or_else(|| res.mux.output_path.clone());
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(fname).strong().monospace().size(12.5),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(&res.mux.output_path);
                            });
                        });
                        if let Some(ref al) = res.align {
                            ui.label(
                                RichText::new(format!(
                                    "自动对齐偏移 {:+.2} ms · 相关系数 r = {:.4} · 有效覆盖 {:.1}%{}",
                                    al.offset_ms,
                                    al.correlation,
                                    al.valid_coverage * 100.0,
                                    if res.o4_fused { " · O4 陀螺仪融合" } else { "" }
                                ))
                                .color(TEXT_SECONDARY)
                                .size(11.5),
                            );
                        }
                    });
                    ui.add_space(4.0);
                }
                if let Some(target_path) = gyroflow_open_req
                    && let Some(ref gf_exe) = self.gyroflow_exe
                {
                    match launch_gyroflow(gf_exe, &target_path) {
                        Ok(()) => {
                            self.toast =
                                Some((ACCENT_SKY, "已启动 Gyroflow 打开无损母版".into()));
                        }
                        Err(e) => {
                            self.toast = Some((ACCENT_RED, e));
                        }
                    }
                }
                let tip = if self.gyroflow_exe.is_some() {
                    "提示：可点击上方「用 Gyroflow 打开」一键增稳（自动识别 DJI O4P；选择性 Trim 裁切导出推荐 .mp4 + AAC 或 .mov + PCM）。"
                } else {
                    "提示：直接将生成文件拖入 Gyroflow 增稳（自动识别 DJI O4P；选择性 Trim 裁切导出推荐 .mp4 + AAC 或 .mov + PCM）。"
                };
                ui.label(RichText::new(tip).color(TEXT_MUTED).size(11.5));
            }

            if !self.job_errors.is_empty() {
                ui.add_space(6.0);
                for err in &self.job_errors {
                    Frame::new()
                        .fill(ACCENT_RED_BG)
                        .stroke(Stroke::new(1.0, ACCENT_RED.linear_multiply(0.6)))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "× {} [{}]: {}",
                                    err.item_name,
                                    err.mode_tag.to_uppercase(),
                                    err.error
                                ))
                                .color(ACCENT_RED)
                                .size(12.0),
                            );
                        });
                    ui.add_space(4.0);
                }
            }

            if self.job_logs_open && !self.job_logs.is_empty() {
                ui.add_space(8.0);
                Frame::new()
                    .fill(BG_INPUT)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical()
                            .max_height(150.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                for line in &self.job_logs {
                                    ui.label(
                                        RichText::new(line)
                                            .monospace()
                                            .color(TEXT_SECONDARY)
                                            .size(11.5),
                                    );
                                }
                            });
                    });
            }
        });
    }

    fn render_drag_overlay(&self, ctx: &egui::Context) {
        let hovered_files = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if !hovered_files {
            return;
        }
        let screen = ctx.content_rect();
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::unique("drag_drop_overlay"),
        ));
        painter.rect_filled(
            screen,
            0.0,
            Color32::from_rgba_unmultiplied(12, 18, 28, 210),
        );
        let inner = screen.shrink(28.0);
        painter.rect_stroke(
            inner,
            CornerRadius::same(16),
            Stroke::new(2.5, ACCENT_SKY),
            egui::StrokeKind::Inside,
        );
        painter.text(
            screen.center(),
            egui::Align2::CENTER_CENTER,
            "松手即可载入 DJI 原片 / 日志文件 / 视频或纯日志文件夹（智能识别）",
            egui::FontId::proportional(20.0),
            Color32::WHITE,
        );
    }
}

impl eframe::App for FpvAudioMuxApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_background_workers();

        // Spacebar toggles preview play/pause when no text field is focused
        if self.player.has_track()
            && !self.fc_modal.open
            && !ctx.egui_wants_keyboard_input()
            && ctx.input(|i| i.key_pressed(egui::Key::Space))
        {
            self.player.toggle_play_pause();
        }

        // Handle OS file drops anywhere in window (ignored while FC modal is open)
        let dropped: Vec<PathBuf> = if self.fc_modal.open {
            Vec::new()
        } else {
            ctx.input(|i| {
                i.raw
                    .dropped_files
                    .iter()
                    .map(|f| f.path().to_path_buf())
                    .collect()
            })
        };
        if !dropped.is_empty() {
            self.ingest_dropped_paths(&dropped, &ctx);
        }

        // Top fixed header bar
        egui::Panel::top("top_header")
            .frame(Frame::NONE)
            .show(ui, |ui| {
                self.render_header(ui, &ctx);
            });

        // Main scrollable 3-step workspace
        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(BG_CANVAS)
                    .inner_margin(Margin::symmetric(18, 14)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        // Dismissible toast bar
                        if let Some((col, msg)) = self.toast.clone() {
                            let bg = if col == ACCENT_RED {
                                ACCENT_RED_BG
                            } else if col == ACCENT_GREEN {
                                ACCENT_GREEN_BG
                            } else if col == ACCENT_AMBER {
                                ACCENT_AMBER_BG
                            } else {
                                ACCENT_SKY_DIM
                            };
                            Frame::new()
                                .fill(bg)
                                .stroke(Stroke::new(1.0, col.linear_multiply(0.6)))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(12, 7))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(&msg).color(col).size(12.5));
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("×").color(col),
                                                        )
                                                        .frame(false),
                                                    )
                                                    .clicked()
                                                {
                                                    self.toast = None;
                                                }
                                            },
                                        );
                                    });
                                });
                            ui.add_space(10.0);
                        }

                        match self.mode {
                            AppMode::Single => self.render_step1_single(ui, &ctx),
                            AppMode::Batch => self.render_step1_batch(ui, &ctx),
                        }
                        ui.add_space(12.0);
                        self.render_step2_audio_and_preview(ui, &ctx);
                        ui.add_space(12.0);
                        self.render_step3_export(ui, &ctx);
                        ui.add_space(12.0);
                    });
            });

        // On-demand FC Blackbox modal (zero hardware probe unless user opens it)
        let def_dir = self.best_dir_for_bbl_dialog();
        let fc_act = self
            .fc_modal
            .show(&ctx, def_dir.as_deref().and_then(|p| p.to_str()));
        if let Some(dest) = fc_act.exported_dest_dir {
            let dest_str = dest.to_string_lossy().to_string();
            self.config.last_fc_export_dir = Some(dest_str.clone());
            self.save_config_quietly();
            // Automatically refresh batch pairing when exported to the active BBL (or video) folder
            let active_bbl_dir = if !self.batch_bbl_folder.trim().is_empty() {
                Some(Path::new(self.batch_bbl_folder.trim()))
            } else if !self.batch_folder.trim().is_empty() {
                Some(Path::new(self.batch_folder.trim()))
            } else {
                None
            };
            if let Some(eff) = active_bbl_dir
                && paths_equal_ci(eff, &dest)
                && !self.batch_folder.trim().is_empty()
                && Path::new(self.batch_folder.trim()).is_dir()
            {
                self.start_batch_scan(&ctx);
                self.toast = Some((
                    ACCENT_GREEN,
                    "黑匣子导出完成，已自动重新扫描并刷新批量配对！".into(),
                ));
            }
        }

        self.render_drag_overlay(&ctx);
    }
}

struct SingleMatchSlot<'a, T> {
    target: &'a mut Option<T>,
    candidates: &'a mut Vec<SingleGyroCandidate<T>>,
    badge: &'a mut Option<String>,
    open: &'a mut bool,
    preview_stale: &'a mut bool,
    has_preview: bool,
    toast: &'a mut Option<(Color32, String)>,
}

fn apply_single_match_result<T: Clone>(
    kind_label: &str,
    ext_hint: &str,
    result: Result<SingleGyroMatchResult<T>, String>,
    slot: SingleMatchSlot<'_, T>,
    get_name: impl Fn(&T) -> &str,
) {
    match result {
        Ok(res) => {
            if res.cancelled {
                *slot.toast = Some((ACCENT_AMBER, format!("已取消 {kind_label} 自动查找")));
            } else if res.total_scanned == 0 {
                *slot.toast = Some((
                    ACCENT_AMBER,
                    format!("在目录 {} 中未找到有效的 {ext_hint} 文件", res.dir),
                ));
            } else {
                *slot.candidates = res.candidates;
                if slot.candidates.is_empty() {
                    *slot.toast = Some((
                        ACCENT_AMBER,
                        format!(
                            "已扫描 {} 个 {kind_label} 文件，但均无法解析或缺少有效姿态数据",
                            res.total_scanned
                        ),
                    ));
                } else if res.auto_fill
                    && let Some(best) = res.best_idx.and_then(|i| slot.candidates.get(i)).cloned()
                {
                    let name = get_name(&best.meta).to_string();
                    *slot.target = Some(best.meta);
                    *slot.badge = Some(format!("陀螺仪锁定 r={:.3}", best.score.correlation));
                    *slot.open = res.ambiguous_warning.is_some();
                    if slot.has_preview {
                        *slot.preview_stale = true;
                    }
                    if let Some(warn) = res.ambiguous_warning {
                        *slot.toast = Some((ACCENT_AMBER, warn));
                    } else {
                        *slot.toast = Some((
                            ACCENT_GREEN,
                            format!(
                                "已自动匹配 {kind_label}：{name} (相关性 r={:.3}，偏移 {:+.0}ms)",
                                best.score.correlation,
                                best.score.offset_s * 1000.0
                            ),
                        ));
                    }
                } else {
                    *slot.open = true;
                    let msg = res.ambiguous_warning.unwrap_or_else(|| {
                        format!(
                            "未找到达到门槛的 {kind_label} 匹配，请展开下方候选结果查看得分与原因"
                        )
                    });
                    *slot.toast = Some((ACCENT_AMBER, msg));
                }
            }
        }
        Err(e) => {
            *slot.toast = Some((ACCENT_RED, format!("自动查找 {kind_label} 失败: {e}")));
        }
    }
}

fn sync_pair_checked_for_route(pair: &mut BatchPair, mode: RouteMode) {
    pair.checked = match mode {
        RouteMode::Bbl => pair.bbl_confident,
        RouteMode::Log => pair.log_confident,
        RouteMode::Both => pair.bbl_confident || pair.log_confident,
    };
}

fn rebuild_batch_pair_note(
    pair: &mut BatchPair,
    bbl_note_override: Option<&str>,
    log_note_override: Option<&str>,
) {
    let mut parts = Vec::new();
    if pair.video.is_merged {
        parts.push(format!("自动合并 {} 段", pair.video.segments.len()));
    }
    if let Some(bn) = bbl_note_override {
        parts.push(bn.to_string());
    } else if let Some(r) = pair.bbl_gyro_corr {
        parts.push(format!("BBL 陀螺仪锁定 r={r:.3}"));
    } else if let Some(ref b) = pair.bbl {
        parts.push(format!("BBL 已匹配 ({})", b.name));
    }

    if let Some(ln) = log_note_override {
        parts.push(ln.to_string());
    } else if let Some(r) = pair.log_gyro_corr {
        parts.push(format!("LOG 陀螺仪锁定 r={r:.3}"));
    } else if let Some(ref l) = pair.log {
        parts.push(format!("LOG 已匹配 ({})", l.name));
    }

    pair.note = if parts.is_empty() {
        "未匹配到有效日志".to_string()
    } else {
        parts.join(" · ")
    };
}

fn render_single_candidate_picker<'a, T>(
    ui: &mut egui::Ui,
    title: &str,
    open: &mut bool,
    candidates: &'a [SingleGyroCandidate<T>],
    selected_path: Option<&str>,
    item_info: impl Fn(&'a T) -> (&'a str, Option<f64>, &'a str),
) -> Option<usize> {
    let arrow = if *open { "▼" } else { "▶" };
    if ui
        .add(
            egui::Button::new(
                RichText::new(format!("{arrow} {title} ({})", candidates.len()))
                    .color(TEXT_SECONDARY)
                    .size(11.5),
            )
            .frame(false),
        )
        .clicked()
    {
        *open = !*open;
    }
    if !*open {
        return None;
    }
    let mut picked = None;
    Frame::new()
        .fill(BG_INPUT)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            for (idx, c) in candidates.iter().enumerate() {
                let (name, dur_s, path) = item_info(&c.meta);
                let is_sel =
                    selected_path.is_some_and(|sp| paths_equal_ci(Path::new(sp), Path::new(path)));
                let dur_str = dur_s.map(format_duration).unwrap_or_else(|| "?".into());
                let score_txt = if c.score.passed_gate {
                    format!(
                        "r={:.3} · 偏移 {:+.0}ms · 覆盖 {:.0}%",
                        c.score.correlation,
                        c.score.offset_s * 1000.0,
                        c.score.valid_coverage * 100.0
                    )
                } else {
                    c.score
                        .reject_reason
                        .clone()
                        .unwrap_or_else(|| format!("r={:.3} 未过门槛", c.score.correlation))
                };
                let label = format!("{name} ({dur_str}) · {score_txt}");
                let col = if is_sel {
                    ACCENT_SKY
                } else if c.score.passed_gate {
                    ACCENT_GREEN
                } else {
                    TEXT_MUTED
                };
                if ui
                    .selectable_label(is_sel, RichText::new(label).color(col).size(11.5))
                    .clicked()
                {
                    picked = Some(idx);
                }
            }
        });
    picked
}

fn short_style_tagline(style: SoundStyleId) -> &'static str {
    match style {
        SoundStyleId::Cinematic => "温润灵动 · 耐听不刺耳",
        SoundStyleId::BgmBed => "柔化中高频 · 专为配乐打底",
        SoundStyleId::Realistic => "清亮生猛 · 还原机载实拍感",
        SoundStyleId::Pure => "极低风噪 · 纯净跟手线条",
    }
}

fn short_slider_hint(key: &str) -> &'static str {
    match key {
        "pitch_scale" => "左低沉大机 / 右轻盈高亢",
        "motor_crispness" => "左丝滑涡轮 / 右清脆切音",
        "body_thickness" => "左清瘦不闷 / 右厚实推背",
        "air_whoosh" => "左零风噪 / 右高速切风感",
        "propwash_rip" => "左全程顺滑 / 右急弯撕裂",
        "deharsh" => "左生猛直出 / 右温润耐听",
        "dynamic_breath" => "左平稳贴底 / 右推油张力",
        "stereo_width" => "左居中扎实 / 右宽阔声场",
        "loudness_db" => "成片最终输出相对响度",
        _ => "",
    }
}

fn format_slider_val(val: f64, unit: &str) -> String {
    match unit {
        "x" => format!("{val:.2}×"),
        "%" => format!("{:.0}%", val * 100.0),
        "dB" => format!("{val:+.1} dB"),
        _ => format!("{val:.2}"),
    }
}

fn strip_win_extended_prefix(path: &str) -> String {
    let trimmed = path.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 8 && bytes.starts_with(br"\\?\") && bytes[4..8].eq_ignore_ascii_case(br"unc\")
    {
        format!(r"\\{}", &trimmed[8..])
    } else if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        trimmed.to_string()
    }
}

fn paths_equal_ci(a: &Path, b: &Path) -> bool {
    let na = strip_win_extended_prefix(
        &std::fs::canonicalize(a)
            .unwrap_or_else(|_| a.to_path_buf())
            .to_string_lossy(),
    )
    .to_ascii_lowercase();
    let nb = strip_win_extended_prefix(
        &std::fs::canonicalize(b)
            .unwrap_or_else(|_| b.to_path_buf())
            .to_string_lossy(),
    )
    .to_ascii_lowercase();
    na == nb
}

fn default_gyroflow_candidates() -> Vec<PathBuf> {
    vec![
        PathBuf::from(r"D:\Gyroflow\Gyroflow.exe"),
        PathBuf::from(r"D:\Gyroflow-nightly\Gyroflow.exe"),
        PathBuf::from(r"C:\Program Files\Gyroflow\Gyroflow.exe"),
    ]
}

fn find_gyroflow_exe(
    fixed_candidates: &[PathBuf],
    local_appdata: Option<&OsStr>,
    path_env: Option<&OsStr>,
) -> Option<PathBuf> {
    for candidate in fixed_candidates {
        if candidate.is_file() {
            return Some(candidate.clone());
        }
    }
    if let Some(local) = local_appdata
        && !local.is_empty()
    {
        let p = PathBuf::from(local).join("Gyroflow").join("Gyroflow.exe");
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(paths) = path_env {
        for dir in std::env::split_paths(paths) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            for exe_name in ["Gyroflow.exe", "gyroflow.exe"] {
                let p = dir.join(exe_name);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn detect_gyroflow_exe() -> Option<PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA");
    let path_env = std::env::var_os("PATH");
    find_gyroflow_exe(
        &default_gyroflow_candidates(),
        local.as_deref(),
        path_env.as_deref(),
    )
}

fn build_gyroflow_open_args(file_path: &str) -> (&'static str, String) {
    ("--open", strip_win_extended_prefix(file_path))
}

fn launch_gyroflow(gyroflow_exe: &Path, file_path: &str) -> Result<(), String> {
    if !gyroflow_exe.is_file() {
        return Err(format!(
            "未找到 Gyroflow 可执行文件: {}",
            gyroflow_exe.display()
        ));
    }
    let (flag, target) = build_gyroflow_open_args(file_path);
    if target.is_empty() || !Path::new(&target).is_file() {
        return Err(format!(
            "未找到要打开的成片文件（可能已被移动或删除）: {target}"
        ));
    }
    let mut cmd = Command::new(gyroflow_exe);
    cmd.arg(flag)
        .arg(&target)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP);
    }
    cmd.spawn()
        .map(|_| ())
        .map_err(|e| format!("启动 Gyroflow 失败: {e}"))
}

fn build_explorer_select_args(file_path: &str) -> (String, String) {
    ("/select,".to_string(), strip_win_extended_prefix(file_path))
}

fn reveal_in_explorer(file_path: &str) {
    #[cfg(windows)]
    {
        let (flag, target) = build_explorer_select_args(file_path);
        // Pass `/select,` and target path as separate arguments so Windows Explorer handles
        // paths containing spaces cleanly without breaking on `"/select,C:\My Dir\file.mp4"`.
        let _ = Command::new("explorer.exe").arg(flag).arg(target).spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = file_path;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fpv_core::pairing::{BatchPair, FolderScanResult, SkippedSummary, build_video_group};

    fn make_test_app() -> FpvAudioMuxApp {
        FpvAudioMuxApp {
            config: AppConfig::default(),
            persist_config: false,
            engine: Arc::new(PipelineEngine::new()),
            player: PreviewAudioPlayer::new(),
            fc_modal: FcModalState::default(),
            brand_icon: None,
            gyroflow_exe: None,
            mode: AppMode::Single,
            single_videos: Vec::new(),
            single_bbl: None,
            single_log: None,
            single_external_wav: None,
            single_match_id: 0,
            single_match_running: false,
            single_match_cancel: Arc::new(AtomicBool::new(false)),
            single_match_rx: None,
            single_match_progress: 0.0,
            single_match_stage: String::new(),
            single_bbl_candidates: Vec::new(),
            single_log_candidates: Vec::new(),
            single_bbl_match_badge: None,
            single_log_match_badge: None,
            single_bbl_candidates_open: false,
            single_log_candidates_open: false,
            batch_folder: String::new(),
            batch_bbl_folder: String::new(),
            batch_log_folder: String::new(),
            batch_scan: None,
            batch_scan_id: 0,
            batch_scanning: false,
            batch_scan_rx: None,
            batch_preview_idx: 0,
            batch_gyro_id: 0,
            batch_gyro_scan_gen: 0,
            batch_gyro_running: false,
            batch_gyro_cancel: Arc::new(AtomicBool::new(false)),
            batch_gyro_rx: None,
            batch_gyro_progress: 0.0,
            batch_gyro_stage: String::new(),
            preview_req_id: 0,
            preview_in_flight: false,
            preview_rx: None,
            preview_output: None,
            preview_error: None,
            preview_stale: false,
            preview_source_both: PreviewSource::Bbl,
            preview_full_mode: false,
            preview_use_custom_start: false,
            preview_custom_start_s: 0.0,
            pro_drawer_open: true,
            adv_drawer_open: false,
            new_preset_name: String::new(),
            manual_offset_ms: 0.0,
            custom_output_dir: String::new(),
            job_running: false,
            job_cancel: Arc::new(AtomicBool::new(false)),
            job_rx: None,
            job_progress: 0.0,
            job_stage: String::new(),
            job_logs: Vec::new(),
            job_logs_open: false,
            job_results: Vec::new(),
            job_errors: Vec::new(),
            job_summary_banner: None,
            toast: None,
        }
    }

    #[test]
    fn slider_value_and_hint_formatting_cover_all_9_tuning_keys() {
        assert_eq!(format_slider_val(1.0, "x"), "1.00×");
        assert_eq!(format_slider_val(0.62, "%"), "62%");
        assert_eq!(format_slider_val(-4.0, "dB"), "-4.0 dB");
        for m in TUNING_META {
            assert!(
                !short_slider_hint(m.key).is_empty(),
                "missing hint for {}",
                m.key
            );
        }
    }

    #[test]
    fn case_insensitive_path_comparison_and_explorer_args_work() {
        assert!(paths_equal_ci(
            Path::new(r"C:\Temp\Demo"),
            Path::new(r"c:\temp\demo")
        ));
        let (flag, target) = build_explorer_select_args(r"\\?\H:\飞行 测试\out\DJI_001.mp4");
        assert_eq!(flag, "/select,");
        assert_eq!(target, r"H:\飞行 测试\out\DJI_001.mp4");
    }

    #[test]
    fn drop_invalid_video_preserves_warning_toast_without_fake_loaded_message() {
        let dir = std::env::temp_dir().join(format!("fpv_gui_drop_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bad_mov = dir.join("DJI_0013.MOV");
        std::fs::write(&bad_mov, b"not_a_valid_mp4").unwrap();

        let mut app = make_test_app();
        let ctx = egui::Context::default();
        app.ingest_dropped_paths(&[bad_mov], &ctx);

        assert!(app.single_videos.is_empty());
        let (col, msg) = app.toast.expect("warning toast must be shown");
        assert_eq!(col, ACCENT_AMBER);
        assert!(!msg.contains("已载入"), "fake success toast leaked: {msg}");
        assert!(
            msg.contains("DJI_0013.MOV") || msg.contains("探测"),
            "msg={msg}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_batch_pair_keeps_preview_index_aligned() {
        let make_vi = |name: &str| VideoInfo {
            path: format!(r"H:\test\{name}"),
            name: name.to_string(),
            size: 1000,
            duration_s: 30.0,
            width: 3840,
            height: 2880,
            codec: "hevc".into(),
            fps: 59.94,
            has_djmd: true,
            has_audio: false,
            start_ts: 100.0,
        };
        let mut app = make_test_app();
        app.batch_scan = Some(FolderScanResult {
            folder: r"H:\test".into(),
            bbl_folder: None,
            log_folder: None,
            pairs: vec![
                BatchPair {
                    video: build_video_group(vec![make_vi("seg1.MP4"), make_vi("seg2.MP4")]),
                    bbl: None,
                    log: None,
                    bbl_confident: false,
                    log_confident: false,
                    bbl_gyro_corr: None,
                    log_gyro_corr: None,
                    checked: false,
                    note: String::new(),
                },
                BatchPair {
                    video: build_video_group(vec![make_vi("target_preview.MP4")]),
                    bbl: None,
                    log: None,
                    bbl_confident: false,
                    log_confident: false,
                    bbl_gyro_corr: None,
                    log_gyro_corr: None,
                    checked: false,
                    note: String::new(),
                },
            ],
            all_videos: vec![],
            all_bbls: vec![],
            all_logs: vec![],
            skipped: SkippedSummary {
                videos: vec![],
                bbls: vec![],
                logs: vec![],
            },
        });
        app.batch_preview_idx = 1; // pointing at target_preview.MP4
        app.split_batch_pair(0);
        assert_eq!(app.batch_preview_idx, 2);
        assert_eq!(
            app.batch_scan.as_ref().unwrap().pairs[app.batch_preview_idx]
                .video
                .name,
            "target_preview.MP4"
        );
    }

    #[test]
    fn headless_egui_double_click_resets_tuning_slider_and_label() {
        let ctx = egui::Context::default();
        let mut val = 0.90f64;
        let def_val = 0.62f64;
        let mut slider_rect = Rect::NOTHING;
        let mut label_rect = Rect::NOTHING;

        let mut raw_slider_dbl_ever_fired = false;
        let run_frame = |ctx: &egui::Context,
                         input: egui::RawInput,
                         val: &mut f64,
                         s_rect: &mut Rect,
                         l_rect: &mut Rect,
                         raw_dbl: &mut bool| {
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let lbl = ui.add(egui::Label::new("高频去刺耳柔化").sense(Sense::click()));
                    *l_rect = lbl.rect;
                    let s_resp = ui.add(
                        egui::Slider::new(val, 0.0..=1.0)
                            .step_by(0.02)
                            .show_value(false),
                    );
                    *s_rect = s_resp.rect;
                    if s_resp.double_clicked() {
                        *raw_dbl = true;
                    }
                    let s_dbl = s_resp.interact(Sense::click()).double_clicked();
                    if lbl.double_clicked() || s_dbl {
                        *val = def_val;
                    }
                });
            });
            out.textures_delta.clear();
        };

        let click_at = |t: f64, pos: Pos2, pressed: bool| -> egui::RawInput {
            egui::RawInput {
                time: Some(t),
                events: vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            }
        };

        // Frame 0: layout to discover slider & label rects
        run_frame(
            &ctx,
            egui::RawInput {
                time: Some(0.0),
                ..Default::default()
            },
            &mut val,
            &mut slider_rect,
            &mut label_rect,
            &mut raw_slider_dbl_ever_fired,
        );
        assert!(slider_rect.width() > 20.0 && label_rect.width() > 10.0);

        // 1) Simulate double-click on SLIDER at x = 85% of track -> must reset to def_val (0.62)!
        let spos = Pos2::new(
            slider_rect.left() + slider_rect.width() * 0.85,
            slider_rect.center().y,
        );
        run_frame(
            &ctx,
            click_at(0.10, spos, true),
            &mut val,
            &mut slider_rect,
            &mut label_rect,
            &mut raw_slider_dbl_ever_fired,
        );
        run_frame(
            &ctx,
            click_at(0.12, spos, false),
            &mut val,
            &mut slider_rect,
            &mut label_rect,
            &mut raw_slider_dbl_ever_fired,
        );
        run_frame(
            &ctx,
            click_at(0.18, spos, true),
            &mut val,
            &mut slider_rect,
            &mut label_rect,
            &mut raw_slider_dbl_ever_fired,
        );
        run_frame(
            &ctx,
            click_at(0.20, spos, false),
            &mut val,
            &mut slider_rect,
            &mut label_rect,
            &mut raw_slider_dbl_ever_fired,
        );
        assert!(
            !raw_slider_dbl_ever_fired,
            "raw Slider::double_clicked() without Sense::click() does not fire in egui"
        );
        assert!(
            (val - def_val).abs() < 1e-6,
            "double-clicking slider failed to reset value: got {val}, expected {def_val}"
        );

        // 2) Mutate value again and simulate double-click on LABEL -> must reset to def_val (0.62)!
        val = 0.24;
        let lpos = label_rect.center();
        run_frame(
            &ctx,
            click_at(1.10, lpos, true),
            &mut val,
            &mut slider_rect,
            &mut label_rect,
            &mut raw_slider_dbl_ever_fired,
        );
        run_frame(
            &ctx,
            click_at(1.12, lpos, false),
            &mut val,
            &mut slider_rect,
            &mut label_rect,
            &mut raw_slider_dbl_ever_fired,
        );
        run_frame(
            &ctx,
            click_at(1.18, lpos, true),
            &mut val,
            &mut slider_rect,
            &mut label_rect,
            &mut raw_slider_dbl_ever_fired,
        );
        run_frame(
            &ctx,
            click_at(1.20, lpos, false),
            &mut val,
            &mut slider_rect,
            &mut label_rect,
            &mut raw_slider_dbl_ever_fired,
        );
        assert!(
            (val - def_val).abs() < 1e-6,
            "double-clicking label failed to reset value: got {val}, expected {def_val}"
        );
    }

    #[test]
    fn gyroflow_detection_respects_priority_localappdata_path_and_missing() {
        let root =
            std::env::temp_dir().join(format!("fpv_gui_gyroflow_detect_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let cand1 = root.join("d_gyroflow").join("Gyroflow.exe");
        let cand2 = root.join("d_nightly").join("Gyroflow.exe");
        let cand3 = root.join("pf_gyroflow").join("Gyroflow.exe");
        let local_root = root.join("local_appdata");
        let local_exe = local_root.join("Gyroflow").join("Gyroflow.exe");
        let path_dir1 = root.join("path_dir_empty");
        let path_dir2 = root.join("path dir with space");
        let path_exe = path_dir2.join("Gyroflow.exe");
        std::fs::create_dir_all(&path_dir1).unwrap();
        std::fs::create_dir_all(&path_dir2).unwrap();

        let fixed = vec![cand1.clone(), cand2.clone(), cand3.clone()];
        let joined_path = std::env::join_paths([
            PathBuf::new(), // empty PATH segment must not match CWD
            path_dir1.clone(),
            path_dir2.clone(),
        ])
        .unwrap();

        // 1) None installed -> None
        assert_eq!(
            find_gyroflow_exe(&fixed, Some(local_root.as_os_str()), Some(&joined_path)),
            None
        );

        // 2) Directory named Gyroflow.exe must be ignored (is_file() only)
        std::fs::create_dir_all(&cand1).unwrap();
        assert_eq!(
            find_gyroflow_exe(&fixed, Some(local_root.as_os_str()), Some(&joined_path)),
            None
        );
        std::fs::remove_dir_all(&cand1).unwrap();

        // 3) Found in PATH
        std::fs::write(&path_exe, b"stub").unwrap();
        assert_eq!(
            find_gyroflow_exe(&fixed, Some(local_root.as_os_str()), Some(&joined_path)),
            Some(path_exe.clone())
        );

        // 4) LOCALAPPDATA takes precedence over PATH
        std::fs::create_dir_all(local_exe.parent().unwrap()).unwrap();
        std::fs::write(&local_exe, b"stub").unwrap();
        assert_eq!(
            find_gyroflow_exe(&fixed, Some(local_root.as_os_str()), Some(&joined_path)),
            Some(local_exe.clone())
        );

        // 5) Fixed candidates take precedence over LOCALAPPDATA and follow exact order
        std::fs::create_dir_all(cand2.parent().unwrap()).unwrap();
        std::fs::write(&cand2, b"stub").unwrap();
        assert_eq!(
            find_gyroflow_exe(&fixed, Some(local_root.as_os_str()), Some(&joined_path)),
            Some(cand2.clone())
        );

        std::fs::create_dir_all(cand1.parent().unwrap()).unwrap();
        std::fs::write(&cand1, b"stub").unwrap();
        assert_eq!(
            find_gyroflow_exe(&fixed, Some(local_root.as_os_str()), Some(&joined_path)),
            Some(cand1.clone())
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gyroflow_open_args_strips_extended_and_unc_prefix_and_validates_files() {
        let (flag, target) =
            build_gyroflow_open_args(r"  \\?\H:\飞行 测试\out\DJI_0013_bbl_audio.mp4 ");
        assert_eq!(flag, "--open");
        assert_eq!(target, r"H:\飞行 测试\out\DJI_0013_bbl_audio.mp4");

        let (unc_flag, unc_target) =
            build_gyroflow_open_args(r"\\?\UNC\nas\fpv clips\DJI_0013_bbl_audio.mp4");
        assert_eq!(unc_flag, "--open");
        assert_eq!(unc_target, r"\\nas\fpv clips\DJI_0013_bbl_audio.mp4");

        let (exp_flag, exp_unc) =
            build_explorer_select_args(r"\\?\unc\nas\fpv clips\DJI_0013_bbl_audio.mp4");
        assert_eq!(exp_flag, "/select,");
        assert_eq!(exp_unc, r"\\nas\fpv clips\DJI_0013_bbl_audio.mp4");

        let missing_exe = std::env::temp_dir().join("definitely_no_such_gyroflow_exe_999999.exe");
        let err = launch_gyroflow(&missing_exe, &target).unwrap_err();
        assert!(err.contains("未找到 Gyroflow"), "err={err}");

        // Existing exe + missing output mp4 must fail cleanly before spawning
        let root = std::env::temp_dir().join(format!("fpv_gui_gf_missing_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let fake_exe = root.join("Gyroflow.exe");
        std::fs::write(&fake_exe, b"stub").unwrap();
        let missing_mp4 = root.join("deleted_output.mp4");
        let err_missing = launch_gyroflow(&fake_exe, &missing_mp4.to_string_lossy()).unwrap_err();
        assert!(
            err_missing.contains("未找到要打开的成片文件"),
            "err={err_missing}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    fn collect_shape_text_rects(shape: &egui::epaint::Shape, out: &mut Vec<(String, Rect)>) {
        match shape {
            egui::epaint::Shape::Text(t) => {
                out.push((t.galley.text().to_string(), t.visual_bounding_rect()));
            }
            egui::epaint::Shape::Vec(v) => {
                for s in v {
                    collect_shape_text_rects(s, out);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn headless_egui_result_card_hides_or_shows_gyroflow_button_and_fits_840px() {
        use fpv_core::mp4_mux::MuxResult;

        let make_result = || {
            PipelineItemResult {
            source_videos: vec![PathBuf::from(r"H:\飞行测试\o4pro\DJI_0013_D.MP4")],
            mode_tag: "bbl".into(),
            mux: MuxResult {
                output_path:
                    r"H:\飞行测试\o4pro\output_video\20261227_城市夜景穿楼测试_DJI_20261227162110_0011_D_merged_v02_bbl_audio.mp4"
                        .into(),
                overwrote_existing: false,
                output_size: 4_422_352_864,
                orig_size: 4_403_287_872,
                segment_count: 2,
                audio_track_id: Some(4),
                video_duration_s: 260.8,
            },
            align: None,
            o4_fused: false,
            render_ms: Some(250),
            metrics: None,
        }
        };

        let viewport_rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(840.0, 620.0));
        let render_text_rects = |gf_exe: Option<PathBuf>| -> Vec<(String, Rect)> {
            let ctx = egui::Context::default();
            let mut app = make_test_app();
            app.gyroflow_exe = gf_exe;
            app.job_results = vec![make_result()];
            let mut items = Vec::new();
            let raw = egui::RawInput {
                screen_rect: Some(viewport_rect),
                ..Default::default()
            };
            let mut out = ctx.run_ui(raw, |ui| {
                let ui_ctx = ui.ctx().clone();
                egui::CentralPanel::default().show(ui, |ui| {
                    app.render_step3_export(ui, &ui_ctx);
                });
            });
            for clipped in &out.shapes {
                collect_shape_text_rects(&clipped.shape, &mut items);
            }
            out.textures_delta.clear();
            items
        };

        // Hidden when Gyroflow is not detected
        let items_hidden = render_text_rects(None);
        assert!(
            items_hidden
                .iter()
                .any(|(t, _)| t.contains("打开所在文件夹")),
            "expected reveal folder button"
        );
        assert!(
            !items_hidden
                .iter()
                .any(|(t, _)| t.contains("用 Gyroflow 打开")),
            "Gyroflow button must be hidden when not installed"
        );

        // Visible when Gyroflow is detected AND fits cleanly within 840px min window width
        let items_shown = render_text_rects(Some(PathBuf::from(r"D:\Gyroflow\Gyroflow.exe")));
        let folder_rect = items_shown
            .iter()
            .find(|(t, _)| t.contains("打开所在文件夹"))
            .map(|(_, r)| *r)
            .expect("expected reveal folder button");
        let gf_rect = items_shown
            .iter()
            .find(|(t, _)| t.contains("用 Gyroflow 打开"))
            .map(|(_, r)| *r)
            .expect("expected Gyroflow button");

        assert!(
            gf_rect.right() <= folder_rect.left()
                && folder_rect.right() <= viewport_rect.right()
                && gf_rect.left() >= viewport_rect.left(),
            "action buttons overflowed or overlapped at 840px: gf={gf_rect:?}, folder={folder_rect:?}"
        );
    }

    fn make_dummy_video_info(name: &str, dur_s: f64) -> VideoInfo {
        VideoInfo {
            path: format!(r"H:\test\{name}"),
            name: name.to_string(),
            size: 1000,
            duration_s: dur_s,
            width: 3840,
            height: 2880,
            codec: "hevc".into(),
            fps: 59.94,
            has_djmd: true,
            has_audio: false,
            start_ts: 100.0,
        }
    }

    fn make_dummy_bbl_meta(name: &str, dur_s: f64) -> BblQuickMeta {
        BblQuickMeta {
            path: format!(r"H:\bbl\{name}"),
            name: name.to_string(),
            size: 40_000,
            valid: true,
            start_ts: 100.0,
            has_header_ts: false,
            start_time_str: String::new(),
            duration_s: Some(dur_s),
            reason: String::new(),
        }
    }

    fn make_dummy_log_meta(name: &str, dur_s: f64) -> FlylogQuickMeta {
        FlylogQuickMeta {
            path: format!(r"H:\log\{name}"),
            name: name.to_string(),
            size: 15_000,
            valid: true,
            start_ts: 100.0,
            duration_s: Some(dur_s),
            reason: String::new(),
        }
    }

    #[test]
    fn headless_egui_840px_batch_dynamic_dirs_and_single_auto_find_fit() {
        use fpv_core::gyro_match::GyroMatchScore;

        let viewport_rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(840.0, 680.0));

        // 1) Batch mode across Bbl / Log / Both with separated directories & gyro toolbar
        for route in [RouteMode::Bbl, RouteMode::Log, RouteMode::Both] {
            let ctx = egui::Context::default();
            let mut app = make_test_app();
            app.mode = AppMode::Batch;
            app.config.route_mode = route;
            app.batch_folder = r"H:\sd_card\DCIM".into();
            app.batch_bbl_folder = r"H:\fc_bbl".into();
            app.batch_log_folder = r"F:\LOGS".into();
            app.batch_scan = Some(FolderScanResult {
                folder: app.batch_folder.clone(),
                bbl_folder: Some(app.batch_bbl_folder.clone()),
                log_folder: Some(app.batch_log_folder.clone()),
                pairs: vec![BatchPair {
                    video: build_video_group(vec![make_dummy_video_info(
                        "DJI_20261229120000_0001_D_very_long_name_for_840px_check.MP4",
                        45.0,
                    )]),
                    bbl: None,
                    log: None,
                    bbl_confident: false,
                    log_confident: false,
                    bbl_gyro_corr: None,
                    log_gyro_corr: None,
                    checked: false,
                    note: "待核对".into(),
                }],
                all_videos: vec![],
                all_bbls: vec![],
                all_logs: vec![],
                skipped: SkippedSummary {
                    videos: vec![],
                    bbls: vec![],
                    logs: vec![],
                },
            });

            let mut items = Vec::new();
            let raw = egui::RawInput {
                screen_rect: Some(viewport_rect),
                ..Default::default()
            };
            let mut out = ctx.run_ui(raw, |ui| {
                let ui_ctx = ui.ctx().clone();
                egui::CentralPanel::default().show(ui, |ui| {
                    app.render_step1_batch(ui, &ui_ctx);
                });
            });
            for clipped in &out.shapes {
                collect_shape_text_rects(&clipped.shape, &mut items);
            }
            out.textures_delta.clear();

            assert!(
                items.iter().any(|(t, _)| t.contains("视频目录")),
                "missing video dir row for {route:?}"
            );
            let has_bbl_row = items.iter().any(|(t, _)| t.contains("BBL 目录"));
            let has_log_row = items.iter().any(|(t, _)| t.contains("LOG 目录"));
            assert_eq!(
                has_bbl_row,
                matches!(route, RouteMode::Bbl | RouteMode::Both)
            );
            assert_eq!(
                has_log_row,
                matches!(route, RouteMode::Log | RouteMode::Both)
            );

            for (txt, r) in &items {
                if txt.contains("扫描并配对")
                    || txt.contains("浏览目录")
                    || txt.contains("陀螺仪精配未确定项")
                    || txt.contains("全量陀螺仪核验")
                {
                    assert!(
                        r.left() >= viewport_rect.left() && r.right() <= viewport_rect.right(),
                        "batch button '{txt}' overflowed 840px in {route:?}: {r:?}"
                    );
                }
            }
        }

        // 2) Single mode in Both route with long filenames + "从目录自动找" + candidate picker open
        let ctx = egui::Context::default();
        let mut app = make_test_app();
        app.mode = AppMode::Single;
        app.config.route_mode = RouteMode::Both;
        app.single_videos = vec![make_dummy_video_info("DJI_0013.MP4", 45.0)];
        app.single_bbl = Some(make_dummy_bbl_meta(
            "btfl_003_very_long_export_filename_20261229.bbl",
            45.2,
        ));
        app.single_bbl_match_badge = Some("陀螺仪锁定 r=0.996".into());
        app.single_bbl_candidates_open = true;
        app.single_bbl_candidates = vec![SingleGyroCandidate {
            meta: make_dummy_bbl_meta("btfl_003_very_long_export_filename_20261229.bbl", 45.2),
            score: GyroMatchScore {
                correlation: 0.996,
                offset_s: 0.684,
                valid_coverage: 1.0,
                passed_gate: true,
                reject_reason: None,
            },
        }];

        let mut items = Vec::new();
        let raw = egui::RawInput {
            screen_rect: Some(viewport_rect),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            let ui_ctx = ui.ctx().clone();
            egui::CentralPanel::default().show(ui, |ui| {
                app.render_step1_single(ui, &ui_ctx);
            });
        });
        for clipped in &out.shapes {
            collect_shape_text_rects(&clipped.shape, &mut items);
        }
        out.textures_delta.clear();

        let auto_btns: Vec<Rect> = items
            .iter()
            .filter(|(t, _)| t == "从目录自动找")
            .map(|(_, r)| *r)
            .collect();
        assert_eq!(
            auto_btns.len(),
            2,
            "expected 2 auto-find buttons in Both mode"
        );
        for r in auto_btns {
            assert!(
                r.left() >= viewport_rect.left() && r.right() <= viewport_rect.right(),
                "single auto-find button overflowed 840px: {r:?}"
            );
        }
    }

    fn write_min_valid_bbl_for_gui_test(path: &Path) {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).unwrap();
        }
        let mut raw =
            Vec::from("H Product:Blackbox flight data recorder\nH Data version:2\n".as_bytes());
        raw.resize(22_000, b'P');
        std::fs::write(path, raw).unwrap();
    }

    fn write_min_valid_o4_mp4_for_gui_test(path: &Path) {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).unwrap();
        }
        let pack = |typ: &[u8; 4], pl: &[u8]| -> Vec<u8> {
            let sz = (pl.len() + 8) as u32;
            let mut v = Vec::with_capacity(sz as usize);
            v.extend_from_slice(&sz.to_be_bytes());
            v.extend_from_slice(typ);
            v.extend_from_slice(pl);
            v
        };
        let ftyp = pack(b"ftyp", b"isom\0\0\x02\0isommp41");
        let mdat = pack(b"mdat", &[0xA5u8; 32]);
        let mut mvhd = vec![0u8; 100];
        mvhd[12..16].copy_from_slice(&60_000u32.to_be_bytes());
        mvhd[16..20].copy_from_slice(&60_000u32.to_be_bytes());
        mvhd[96..100].copy_from_slice(&3u32.to_be_bytes());

        let make_trak = |tid: u32, hdlr: &[u8; 4], fcc: &[u8; 4]| -> Vec<u8> {
            let mut tkhd = vec![0u8; 84];
            tkhd[12..16].copy_from_slice(&tid.to_be_bytes());
            let mut mdhd = vec![0u8; 24];
            mdhd[12..16].copy_from_slice(&60_000u32.to_be_bytes());
            mdhd[16..20].copy_from_slice(&60_000u32.to_be_bytes());
            let mut hdlr_pl = vec![0u8; 25];
            hdlr_pl[8..12].copy_from_slice(hdlr);
            let elen = if hdlr == b"vide" { 44usize } else { 16usize };
            let mut stsd = vec![0u8; 8 + elen];
            stsd[4..8].copy_from_slice(&1u32.to_be_bytes());
            stsd[8..12].copy_from_slice(&(elen as u32).to_be_bytes());
            stsd[12..16].copy_from_slice(fcc);
            let stts = vec![0u8; 16];
            let stbl = pack(
                b"stbl",
                &[pack(b"stsd", &stsd), pack(b"stts", &stts)].concat(),
            );
            let minf = pack(b"minf", &stbl);
            let mdia = pack(
                b"mdia",
                &[pack(b"mdhd", &mdhd), pack(b"hdlr", &hdlr_pl), minf].concat(),
            );
            pack(b"trak", &[pack(b"tkhd", &tkhd), mdia].concat())
        };
        let moov = pack(
            b"moov",
            &[
                pack(b"mvhd", &mvhd),
                make_trak(1, b"vide", b"hvc1"),
                make_trak(2, b"meta", b"djmd"),
            ]
            .concat(),
        );
        std::fs::write(path, [ftyp, mdat, moov].concat()).unwrap();
    }

    #[test]
    fn smart_drop_routes_pure_log_dir_by_mode_and_dual_dirs() {
        let root = std::env::temp_dir().join(format!("fpv_gui_smart_drop_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let vid_dir = root.join("videos");
        let bbl_dir = root.join("bbls");
        write_min_valid_o4_mp4_for_gui_test(&vid_dir.join("DJI_0001.MP4"));
        write_min_valid_bbl_for_gui_test(&bbl_dir.join("btfl_001.bbl"));

        let ctx = egui::Context::default();

        // 1) Single mode already has a video + drop pure BBL dir -> stays Single & starts match
        let mut app = make_test_app();
        app.mode = AppMode::Single;
        app.config.route_mode = RouteMode::Bbl;
        app.single_videos = vec![make_dummy_video_info("DJI_0001.MP4", 30.0)];
        app.ingest_dropped_paths(std::slice::from_ref(&bbl_dir), &ctx);
        assert_eq!(app.mode, AppMode::Single);
        assert!(app.single_match_running);
        app.single_match_cancel.store(true, Ordering::Relaxed);

        // 2) Batch mode already has video dir + drop pure BBL dir -> keeps batch_folder & sets batch_bbl_folder
        let mut app_b = make_test_app();
        app_b.mode = AppMode::Batch;
        app_b.batch_folder = vid_dir.to_string_lossy().to_string();
        app_b.ingest_dropped_paths(std::slice::from_ref(&bbl_dir), &ctx);
        assert_eq!(app_b.mode, AppMode::Batch);
        assert_eq!(app_b.batch_folder, vid_dir.to_string_lossy().to_string());
        assert_eq!(
            app_b.batch_bbl_folder,
            bbl_dir.to_string_lossy().to_string()
        );

        // 3) Dropping video dir + pure BBL dir together populates BOTH fields
        let mut app_dual = make_test_app();
        app_dual.ingest_dropped_paths(&[vid_dir.clone(), bbl_dir.clone()], &ctx);
        assert_eq!(app_dual.mode, AppMode::Batch);
        assert_eq!(app_dual.batch_folder, vid_dir.to_string_lossy().to_string());
        assert_eq!(
            app_dual.batch_bbl_folder,
            bbl_dir.to_string_lossy().to_string()
        );

        // Drain spawned background workers cleanly before deleting temp directories on Windows
        let drain_app = |a: &mut FpvAudioMuxApp| {
            for _ in 0..100 {
                a.poll_background_workers();
                if !a.single_match_running && !a.batch_scanning {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        drain_app(&mut app);
        drain_app(&mut app_b);
        drain_app(&mut app_dual);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stale_async_scan_gyro_and_single_match_results_are_dropped() {
        use fpv_core::gyro_match::BatchGyroPairUpdate;

        let mut app = make_test_app();
        app.mode = AppMode::Batch;
        app.batch_scan_id = 10;
        app.batch_gyro_id = 20;
        app.batch_gyro_scan_gen = 10;
        app.batch_scan = Some(FolderScanResult {
            folder: r"H:\cur".into(),
            bbl_folder: None,
            log_folder: None,
            pairs: vec![BatchPair {
                video: build_video_group(vec![make_dummy_video_info("cur.MP4", 30.0)]),
                bbl: None,
                log: None,
                bbl_confident: false,
                log_confident: false,
                bbl_gyro_corr: None,
                log_gyro_corr: None,
                checked: false,
                note: "初始".into(),
            }],
            all_videos: vec![],
            all_bbls: vec![],
            all_logs: vec![],
            skipped: SkippedSummary {
                videos: vec![],
                bbls: vec![],
                logs: vec![],
            },
        });

        // Stale scan req_id = 9 != 10 must be ignored
        let (s_tx, s_rx) = mpsc::channel();
        app.batch_scan_rx = Some(s_rx);
        s_tx.send(ScanBgMsg::Done {
            req_id: 9,
            result: Ok(FolderScanResult {
                folder: r"H:\old".into(),
                bbl_folder: None,
                log_folder: None,
                pairs: vec![],
                all_videos: vec![],
                all_bbls: vec![],
                all_logs: vec![],
                skipped: SkippedSummary {
                    videos: vec![],
                    bbls: vec![],
                    logs: vec![],
                },
            }),
        })
        .unwrap();

        // Stale batch gyro with wrong req_id OR wrong scan_gen must be ignored
        let (g_tx, g_rx) = mpsc::channel();
        app.batch_gyro_rx = Some(g_rx);
        g_tx.send(BatchGyroBgMsg::Done {
            req_id: 19,
            scan_gen: 10,
            full_verify: false,
            result: Ok(BatchGyroRefineResult {
                updates: vec![BatchGyroPairUpdate {
                    pair_idx: 0,
                    bbl_updated: true,
                    bbl: Some(make_dummy_bbl_meta("stale.bbl", 30.0)),
                    bbl_corr: Some(0.99),
                    bbl_offset_ms: Some(10.0),
                    bbl_note: Some("stale".into()),
                    log_updated: false,
                    log: None,
                    log_corr: None,
                    log_offset_ms: None,
                    log_note: None,
                }],
                processed_videos: 1,
                locked_count: 1,
                still_unmatched_count: 0,
                cancelled: false,
            }),
        })
        .unwrap();
        g_tx.send(BatchGyroBgMsg::Done {
            req_id: 20,
            scan_gen: 9, // outdated scan generation
            full_verify: false,
            result: Ok(BatchGyroRefineResult {
                updates: vec![BatchGyroPairUpdate {
                    pair_idx: 0,
                    bbl_updated: true,
                    bbl: Some(make_dummy_bbl_meta("stale_gen.bbl", 30.0)),
                    bbl_corr: Some(0.99),
                    bbl_offset_ms: Some(10.0),
                    bbl_note: Some("stale_gen".into()),
                    log_updated: false,
                    log: None,
                    log_corr: None,
                    log_offset_ms: None,
                    log_note: None,
                }],
                processed_videos: 1,
                locked_count: 1,
                still_unmatched_count: 0,
                cancelled: false,
            }),
        })
        .unwrap();

        // Stale single match req_id = 4 != 5 must be ignored
        app.single_match_id = 5;
        let (m_tx, m_rx) = mpsc::channel();
        app.single_match_rx = Some(m_rx);
        m_tx.send(SingleMatchBgMsg::DoneLog {
            req_id: 4,
            result: Ok(SingleGyroMatchResult {
                dir: r"H:\old".into(),
                total_scanned: 1,
                best_idx: Some(0),
                auto_fill: true,
                ambiguous_warning: None,
                candidates: vec![SingleGyroCandidate {
                    meta: make_dummy_log_meta("stale.log", 30.0),
                    score: fpv_core::gyro_match::GyroMatchScore {
                        correlation: 0.99,
                        offset_s: 0.1,
                        valid_coverage: 1.0,
                        passed_gate: true,
                        reject_reason: None,
                    },
                }],
                cancelled: false,
            }),
        })
        .unwrap();

        app.poll_background_workers();

        assert_eq!(app.batch_scan.as_ref().unwrap().folder, r"H:\cur");
        assert!(app.batch_scan.as_ref().unwrap().pairs[0].bbl.is_none());
        assert!(app.single_log.is_none());
    }
}
