//! Main `eframe::App` state, background worker orchestration, smart drag-and-drop ingestion,
//! and 3-zone pro audio workbench layout assembly.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread;

use eframe::egui::{self, Color32, CornerRadius, Frame, Margin, Stroke};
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
};
use fpv_core::pipeline::{
    PipelineEngine, PipelineEvent, PipelineItem, PipelineItemError, PipelineItemResult,
    PipelineRequest, PipelineSummary, PreviewOutput, PreviewRequest, PreviewSource, RouteMode,
    normalize_mp4_paths,
};

use crate::audio_player::PreviewAudioPlayer;
use crate::fc_modal::FcModalState;
use crate::helpers::{
    SingleMatchSlot, ToastMessage, apply_single_match_result, detect_gyroflow_exe, paths_equal_ci,
    rebuild_batch_pair_note, sync_pair_checked_for_route,
};
use crate::theme::{
    ACCENT, BG_0, BG_1, BOTTOM_BAR_H, DROP_BG, ERR, LOG_PANEL_H, OK, TOP_BAR_H, TX_1, WARN,
    configure_fonts_and_style, paint_dashed_rounded_rect,
};
use crate::widgets::toast_overlay;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AppMode {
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
    pub(crate) config: AppConfig,
    pub(crate) persist_config: bool,
    pub(crate) engine: Arc<PipelineEngine>,
    pub(crate) player: PreviewAudioPlayer,
    pub(crate) fc_modal: FcModalState,
    pub(crate) gyroflow_exe: Option<PathBuf>,

    pub(crate) mode: AppMode,

    // Single mode (single source of truth)
    pub(crate) single_videos: Vec<VideoInfo>,
    pub(crate) single_bbl: Option<BblQuickMeta>,
    pub(crate) single_log: Option<FlylogQuickMeta>,
    pub(crate) single_external_wav: Option<PathBuf>,
    pub(crate) single_match_id: u64,
    pub(crate) single_match_running: bool,
    pub(crate) single_match_cancel: Arc<AtomicBool>,
    single_match_rx: Option<Receiver<SingleMatchBgMsg>>,
    pub(crate) single_match_progress: f32,
    pub(crate) single_match_stage: String,
    pub(crate) single_bbl_candidates: Vec<SingleGyroCandidate<BblQuickMeta>>,
    pub(crate) single_log_candidates: Vec<SingleGyroCandidate<FlylogQuickMeta>>,
    pub(crate) single_bbl_match_badge: Option<String>,
    pub(crate) single_log_match_badge: Option<String>,
    pub(crate) single_bbl_candidates_open: bool,
    pub(crate) single_log_candidates_open: bool,

    // Batch mode (single source of truth)
    pub(crate) batch_folder: String,
    pub(crate) batch_bbl_folder: String,
    pub(crate) batch_log_folder: String,
    pub(crate) batch_scan: Option<FolderScanResult>,
    pub(crate) batch_scan_id: u64,
    pub(crate) batch_scanning: bool,
    batch_scan_rx: Option<Receiver<ScanBgMsg>>,
    pub(crate) batch_preview_idx: usize,
    pub(crate) batch_skipped_open: bool,
    pub(crate) batch_gyro_id: u64,
    pub(crate) batch_gyro_scan_gen: u64,
    pub(crate) batch_gyro_running: bool,
    pub(crate) batch_gyro_cancel: Arc<AtomicBool>,
    batch_gyro_rx: Option<Receiver<BatchGyroBgMsg>>,
    pub(crate) batch_gyro_progress: f32,
    pub(crate) batch_gyro_stage: String,

    // Preview & acoustic tuning
    pub(crate) preview_req_id: u64,
    pub(crate) preview_in_flight: bool,
    preview_rx: Option<Receiver<PreviewBgMsg>>,
    pub(crate) preview_output: Option<Arc<PreviewOutput>>,
    pub(crate) preview_error: Option<String>,
    pub(crate) preview_stale: bool,
    pub(crate) preview_source_both: PreviewSource,
    pub(crate) preview_full_mode: bool,
    pub(crate) preview_use_custom_start: bool,
    pub(crate) preview_custom_start_s: f64,

    pub(crate) pro_drawer_open: bool,
    pub(crate) adv_drawer_open: bool,
    pub(crate) new_preset_name: String,
    pub(crate) manual_offset_ms: f64,
    pub(crate) custom_output_dir: String,

    // Pipeline execution & logs
    pub(crate) job_running: bool,
    pub(crate) job_cancel: Arc<AtomicBool>,
    job_rx: Option<Receiver<JobBgMsg>>,
    pub(crate) job_progress: f32,
    pub(crate) job_stage: String,
    pub(crate) job_logs: Vec<String>,
    pub(crate) job_logs_open: bool,
    pub(crate) job_results: Vec<PipelineItemResult>,
    pub(crate) job_errors: Vec<PipelineItemError>,
    pub(crate) job_summary_banner: Option<(Color32, String)>,

    // Global floating toast
    pub(crate) toast: Option<ToastMessage>,
}

impl FpvAudioMuxApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        configure_fonts_and_style(&cc.egui_ctx);
        let config = AppConfig::load_default();
        let batch_folder = config.last_folder.clone().unwrap_or_default();
        let batch_bbl_folder = config.last_bbl_dir.clone().unwrap_or_default();
        let batch_log_folder = config.last_log_dir.clone().unwrap_or_default();
        let custom_output_dir = config.last_output_dir.clone().unwrap_or_default();
        let gyroflow_exe = detect_gyroflow_exe();

        Self {
            config,
            persist_config: true,
            engine: Arc::new(PipelineEngine::new()),
            player: PreviewAudioPlayer::new(),
            fc_modal: FcModalState::default(),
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
            batch_skipped_open: false,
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

    pub(crate) fn save_config_quietly(&self) {
        if self.persist_config {
            let _ = self.config.save_default();
        }
    }

    pub(crate) fn mark_audio_params_changed(&mut self) {
        if self.preview_output.is_some() {
            self.preview_stale = true;
        }
        self.config.sync_active_style_memory();
        self.save_config_quietly();
    }

    pub(crate) fn non_empty_trimmed(s: &str) -> Option<String> {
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

    pub(crate) fn best_dir_for_bbl_dialog(&self) -> Option<PathBuf> {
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

    pub(crate) fn best_dir_for_log_dialog(&self) -> Option<PathBuf> {
        let vid_parent = self.single_video_parent_dir();
        Self::first_existing_dir([
            Some(self.batch_log_folder.as_str()),
            self.config.last_log_dir.as_deref(),
            vid_parent.as_deref(),
            Some(self.batch_folder.as_str()),
            self.config.last_folder.as_deref(),
        ])
    }

    pub(crate) fn best_dir_for_video_dialog(&self) -> Option<PathBuf> {
        Self::first_existing_dir([
            Some(self.batch_folder.as_str()),
            self.config.last_folder.as_deref(),
        ])
    }

    pub(crate) fn invalidate_batch_scan(&mut self) {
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

    pub(crate) fn invalidate_single_matches(&mut self) {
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

    pub(crate) fn on_batch_route_mode_changed(&mut self, ctx: &egui::Context) {
        let need_rescan = if let Some(ref scan) = self.batch_scan {
            let vid_dir = Path::new(&scan.folder);
            let (want_bbl, want_log) = self.effective_batch_log_dirs();
            let norm_opt = |opt: Option<&Path>| -> Option<PathBuf> {
                opt.filter(|p| !fpv_core::pairing::same_dir_ci(p, vid_dir))
                    .map(Path::to_path_buf)
            };
            let w_bbl = norm_opt(want_bbl.as_deref());
            let w_log = norm_opt(want_log.as_deref());
            let cur_bbl = scan.bbl_folder.as_deref().map(Path::new);
            let cur_log = scan.log_folder.as_deref().map(Path::new);
            let bbl_changed = match (w_bbl.as_deref(), cur_bbl) {
                (Some(a), Some(b)) => !fpv_core::pairing::same_dir_ci(a, b),
                (None, None) => false,
                _ => true,
            };
            let log_changed = match (w_log.as_deref(), cur_log) {
                (Some(a), Some(b)) => !fpv_core::pairing::same_dir_ci(a, b),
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
    // File Drop & Selection Ingestion
    // -----------------------------------------------------------------------

    fn ingest_dropped_dirs(&mut self, dirs: &[PathBuf], ctx: &egui::Context) {
        let mut classified: Vec<(PathBuf, DirContentKind)> = Vec::with_capacity(dirs.len());
        for d in dirs {
            let kind = inspect_dir_content_kind(d).unwrap_or_default();
            classified.push((d.clone(), kind));
        }

        if self.mode == AppMode::Single
            && !self.single_videos.is_empty()
            && classified.len() == 1
            && !classified[0].1.has_o4_videos
        {
            let (dir, kind) = &classified[0];
            if kind.valid_bbl_count == 0 && kind.valid_log_count == 0 {
                self.toast = Some(ToastMessage::warn(
                    "该文件夹中未发现 DJI 原片、有效 .bbl 或 .log 日志",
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
                self.toast = Some(ToastMessage::warn(
                    "拖入的文件夹未发现有效 O4 原片或飞行日志，已保留当前视频目录",
                ));
            }
            return;
        }

        self.save_config_quietly();
        if !self.batch_folder.trim().is_empty() && Path::new(self.batch_folder.trim()).is_dir() {
            self.start_batch_scan(ctx);
            self.toast = Some(ToastMessage::info(format!(
                "已识别并更新 {}，正在扫描配对...",
                actions.join(" · ")
            )));
        } else {
            self.invalidate_batch_scan();
            self.toast = Some(ToastMessage::info(format!(
                "已设置 {}，请再选择或拖入视频目录",
                actions.join(" · ")
            )));
        }
    }

    pub(crate) fn ingest_dropped_paths(&mut self, paths: &[PathBuf], ctx: &egui::Context) {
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
                self.toast = Some(ToastMessage::success(notes.join(" · ")));
            }
            (true, false) => {
                self.toast = Some(ToastMessage::warn(warnings.join("；")));
            }
            (false, false) => {
                self.toast = Some(ToastMessage::warn(format!(
                    "{}（注意：{}）",
                    notes.join(" · "),
                    warnings.join("；")
                )));
            }
            (true, true) => {}
        }
        self.save_config_quietly();
    }

    pub(crate) fn add_single_videos(&mut self, new_paths: &[PathBuf]) -> (usize, Vec<String>) {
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

    pub(crate) fn add_single_videos_with_toast(&mut self, new_paths: &[PathBuf]) {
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
            self.toast = Some(ToastMessage::warn(msg));
        } else if accepted_new > 0 {
            self.toast = Some(ToastMessage::success(format!(
                "已载入 {accepted_new} 个有效原片"
            )));
        }
    }

    // -----------------------------------------------------------------------
    // Background Workers
    // -----------------------------------------------------------------------

    pub(crate) fn start_single_auto_match(
        &mut self,
        bbl_dir: Option<PathBuf>,
        log_dir: Option<PathBuf>,
        ctx: &egui::Context,
    ) {
        if self.single_videos.is_empty() {
            self.toast = Some(ToastMessage::warn("请先放入至少 1 个 DJI O4 天空端原片"));
            return;
        }
        if self.job_running
            || self.preview_in_flight
            || self.batch_gyro_running
            || self.single_match_running
        {
            self.toast = Some(ToastMessage::warn(
                "另一个匹配或渲染任务正在运行，请稍候或先取消当前任务",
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

    pub(crate) fn start_batch_scan(&mut self, ctx: &egui::Context) {
        let folder = self.batch_folder.trim().to_string();
        if folder.is_empty() {
            self.toast = Some(ToastMessage::warn("请先选择要扫描的素材文件夹"));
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
            let result = fpv_core::pairing::scan_dirs_and_pair(
                Path::new(&folder),
                bbl_dir_opt.as_deref(),
                log_dir_opt.as_deref(),
            )
            .map_err(|e| e.to_string());
            let _ = tx.send(ScanBgMsg::Done { req_id, result });
            ctx_c.request_repaint();
        });
    }

    pub(crate) fn start_batch_gyro_refine(&mut self, full_verify: bool, ctx: &egui::Context) {
        if self.job_running
            || self.preview_in_flight
            || self.batch_scanning
            || self.single_match_running
            || self.batch_gyro_running
        {
            self.toast = Some(ToastMessage::warn(
                "另一个扫描、匹配或渲染任务正在运行，请稍候再试",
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

    pub(crate) fn split_batch_pair(&mut self, pair_idx: usize) {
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
        self.toast = Some(ToastMessage::info(
            "已将合并分段拆分为独立条目，其余条目配对保持不变",
        ));
    }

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

    pub(crate) fn trigger_preview(&mut self, full_render: bool, ctx: &egui::Context) {
        if self.job_running {
            self.toast = Some(ToastMessage::warn(
                "正式视频注音任务正在运行，完成后即可试听",
            ));
            return;
        }
        if self.single_match_running || self.batch_gyro_running {
            self.toast = Some(ToastMessage::warn(
                "陀螺仪指纹匹配正在运行，请等待或取消后再试听",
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

    pub(crate) fn start_pipeline_job(&mut self, ctx: &egui::Context) {
        if self.job_running {
            return;
        }
        if self.preview_in_flight {
            self.toast = Some(ToastMessage::warn(
                "试听正在渲染中，请稍候 0.2 秒待试听结束后再开始生成",
            ));
            return;
        }
        if self.single_match_running || self.batch_gyro_running {
            self.toast = Some(ToastMessage::warn(
                "陀螺仪指纹匹配正在运行，请等待或先取消后再开始生成",
            ));
            return;
        }
        let items = match self.build_pipeline_items() {
            Ok(v) => v,
            Err(msg) => {
                self.toast = Some(ToastMessage::warn(msg));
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

    pub(crate) fn poll_background_workers(&mut self) {
        if let Some(ref rx) = self.batch_scan_rx {
            while let Ok(ScanBgMsg::Done { req_id, result }) = rx.try_recv() {
                if req_id != self.batch_scan_id {
                    continue;
                }
                self.batch_scanning = false;
                match result {
                    Ok(mut scan) => {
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
                        self.toast = Some(ToastMessage::success(msg));
                        self.batch_scan = Some(scan);
                        self.batch_preview_idx = first_prev;
                        if self.preview_output.is_some() {
                            self.preview_stale = true;
                        }
                    }
                    Err(e) => {
                        self.toast = Some(ToastMessage::error(format!("扫描文件夹失败: {e}")));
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
                                    self.toast = Some(ToastMessage::warn(
                                        "已取消陀螺仪精配，原有列表配对保持不变",
                                    ));
                                    continue;
                                }
                                if res.processed_videos == 0 {
                                    self.toast = Some(ToastMessage::info(
                                        "当前路线下所有视频均已确定配对，无需额外精配",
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
                                let prefix = if full_verify {
                                    "全量陀螺仪核验完成"
                                } else {
                                    "陀螺仪精配完成"
                                };
                                let msg = format!(
                                    "{prefix}：处理 {} 组，锁定 {} 组，未匹配 {} 组",
                                    res.processed_videos,
                                    res.locked_count,
                                    res.still_unmatched_count
                                );
                                self.toast = Some(if res.still_unmatched_count == 0 {
                                    ToastMessage::success(msg)
                                } else {
                                    ToastMessage::warn(msg)
                                });
                            }
                            Err(e) => {
                                self.toast =
                                    Some(ToastMessage::error(format!("陀螺仪精配失败: {e}")));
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
                    continue;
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
                                    self.job_stage = "已取消 · 临时文件已清理".into();
                                    self.job_summary_banner = Some((
                                        WARN,
                                        format!(
                                            "任务已取消（已完成 {} 项，失败 {} 项）",
                                            summary.completed.len(),
                                            summary.failed.len()
                                        ),
                                    ));
                                    self.toast = Some(ToastMessage::warn("已取消导出"));
                                } else if summary.failed.is_empty() {
                                    self.job_progress = 1.0;
                                    self.job_stage = format!(
                                        "完成 · 已生成 {} 个无损母版",
                                        summary.completed.len()
                                    );
                                    self.job_summary_banner = Some((
                                        OK,
                                        format!(
                                            "全部完成！已生成 {} 个无损母版（Gyroflow O4P 原生 100% 兼容）",
                                            summary.completed.len()
                                        ),
                                    ));
                                    self.toast =
                                        Some(ToastMessage::success("导出完成 · 原片未改动"));
                                } else {
                                    self.job_stage = format!(
                                        "处理结束 · 成功 {} · 失败 {}",
                                        summary.completed.len(),
                                        summary.failed.len()
                                    );
                                    self.job_summary_banner = Some((
                                        WARN,
                                        format!(
                                            "处理结束：成功 {} 项，失败 {} 项（详情见下方结果）",
                                            summary.completed.len(),
                                            summary.failed.len()
                                        ),
                                    ));
                                    self.toast = Some(ToastMessage::warn(format!(
                                        "部分失败（成功 {} · 失败 {}）",
                                        summary.completed.len(),
                                        summary.failed.len()
                                    )));
                                }
                            }
                            Err(e) => {
                                self.job_stage = format!("任务启动失败: {e}");
                                self.job_summary_banner = Some((ERR, format!("任务启动失败: {e}")));
                                self.toast =
                                    Some(ToastMessage::error(format!("任务启动失败: {e}")));
                            }
                        }
                    }
                }
            }
        }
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
            Color32::from_rgba_unmultiplied(18, 18, 17, 215),
        );
        let inner = screen.shrink(28.0);
        painter.rect_filled(inner, CornerRadius::same(16), DROP_BG);
        paint_dashed_rounded_rect(&painter, inner, 16.0, 10.0, 7.0, Stroke::new(2.2, ACCENT));
        painter.text(
            screen.center(),
            egui::Align2::CENTER_CENTER,
            "松手即可载入 DJI 原片 / 日志文件 / 视频或纯日志文件夹（智能识别）",
            egui::FontId::proportional(19.0),
            TX_1,
        );
    }

    pub(crate) fn render_app_ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.poll_background_workers();

        if self.player.has_track()
            && !self.fc_modal.open
            && !ctx.egui_wants_keyboard_input()
            && ctx.input(|i| i.key_pressed(egui::Key::Space))
        {
            self.player.toggle_play_pause();
        }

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

        let screen_w = ctx.content_rect().width().max(640.0);
        let is_narrow = screen_w < 940.0;
        let left_w = match self.mode {
            AppMode::Single => {
                if is_narrow {
                    320.0
                } else {
                    380.0
                }
            }
            AppMode::Batch => {
                let ratio = if is_narrow { 0.524 } else { 0.535 };
                (screen_w * ratio).clamp(360.0, 640.0)
            }
        };

        // 1. Top 56px workbench header
        egui::Panel::top("top_header")
            .exact_size(TOP_BAR_H)
            .show_separator_line(false)
            .frame(Frame::NONE)
            .show(ui, |ui| {
                self.render_top_bar(ui, &ctx);
            });

        // 2. Bottom 64px fixed export bar
        egui::Panel::bottom("bottom_bar")
            .exact_size(BOTTOM_BAR_H)
            .show_separator_line(false)
            .frame(Frame::NONE)
            .show(ui, |ui| {
                self.render_bottom_bar(ui, &ctx);
            });

        // 3. Optional 128px collapsible monospace log panel above bottom bar
        if self.job_logs_open {
            egui::Panel::bottom("job_log_panel")
                .exact_size(LOG_PANEL_H)
                .show_separator_line(false)
                .frame(Frame::NONE)
                .show(ui, |ui| {
                    self.render_log_drawer(ui);
                });
        }

        // 4. Left media / batch / results pane (--bg-1)
        let pad_x = if is_narrow { 14 } else { 18 };
        let pad_top = if is_narrow { 14 } else { 16 };
        let pad_bot = if is_narrow { 18 } else { 20 };

        egui::Panel::left("left_pane")
            .resizable(false)
            .show_separator_line(false)
            .exact_size(left_w)
            .frame(Frame::new().fill(BG_1).inner_margin(Margin {
                left: pad_x,
                right: pad_x,
                top: pad_top,
                bottom: pad_bot,
            }))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("left_pane_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        match self.mode {
                            AppMode::Single => self.render_left_single(ui, &ctx),
                            AppMode::Batch => self.render_left_batch(ui, &ctx),
                        }
                        self.render_results_panel(ui);
                    });
            });

        // 5. Right acoustic design & player pane (--bg-0)
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG_0).inner_margin(Margin {
                left: pad_x,
                right: pad_x,
                top: pad_top,
                bottom: pad_bot,
            }))
            .show(ui, |ui| {
                let single_empty = self.mode == AppMode::Single && self.is_single_empty();
                egui::ScrollArea::vertical()
                    .id_salt("right_pane_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.add_enabled_ui(!single_empty, |ui| {
                            self.render_right_acoustic(ui, &ctx);
                        });
                    });
            });

        // 6. On-demand FC Blackbox modal
        let def_dir = self.best_dir_for_bbl_dialog();
        let fc_act = self
            .fc_modal
            .show(&ctx, def_dir.as_deref().and_then(|p| p.to_str()));
        if let Some(dest) = fc_act.exported_dest_dir {
            let dest_str = dest.to_string_lossy().to_string();
            self.config.last_fc_export_dir = Some(dest_str);
            self.save_config_quietly();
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
                self.toast = Some(ToastMessage::success(
                    "黑匣子导出完成，已自动重新扫描并刷新批量配对！",
                ));
            }
        }

        // 7. Floating toast & drag-and-drop overlay
        toast_overlay(&ctx, &mut self.toast);
        self.render_drag_overlay(&ctx);
    }
}

impl eframe::App for FpvAudioMuxApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.render_app_ui(ui);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use eframe::egui::{Pos2, Rect, Sense, Vec2};
    use fpv_core::audio_synth::TUNING_META;
    use fpv_core::pairing::{BatchPair, FolderScanResult, SkippedSummary, build_video_group};

    use super::*;
    use crate::helpers::{
        ToastKind, build_explorer_select_args, build_gyroflow_open_args, find_gyroflow_exe,
        format_slider_val, launch_gyroflow, short_slider_hint,
    };
    use crate::widgets::accent_slider;

    fn make_test_app() -> FpvAudioMuxApp {
        FpvAudioMuxApp {
            config: AppConfig::default(),
            persist_config: false,
            engine: Arc::new(PipelineEngine::new()),
            player: PreviewAudioPlayer::new(),
            fc_modal: FcModalState::default(),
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
            batch_skipped_open: false,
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
        let toast = app.toast.expect("warning toast must be shown");
        assert_eq!(toast.kind, ToastKind::Warn);
        assert!(
            !toast.text.contains("已载入"),
            "fake success toast leaked: {}",
            toast.text
        );
        assert!(
            toast.text.contains("DJI_0013.MOV") || toast.text.contains("探测"),
            "msg={}",
            toast.text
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
        app.batch_preview_idx = 1;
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

        let run_frame = |ctx: &egui::Context,
                         input: egui::RawInput,
                         val: &mut f64,
                         s_rect: &mut Rect,
                         l_rect: &mut Rect| {
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let lbl = ui.add(egui::Label::new("高频去刺耳柔化").sense(Sense::click()));
                    *l_rect = lbl.rect;
                    let s_out = accent_slider(ui, val, 0.0..=1.0, 0.02, 200.0);
                    *s_rect = s_out.response.rect;
                    if lbl.double_clicked() || s_out.double_clicked {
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

        run_frame(
            &ctx,
            egui::RawInput {
                time: Some(0.0),
                ..Default::default()
            },
            &mut val,
            &mut slider_rect,
            &mut label_rect,
        );
        assert!(slider_rect.width() > 60.0 && label_rect.width() > 10.0);

        // 1) Double-click on custom accent_slider track at 85% -> resets cleanly to 0.62
        let spos = Pos2::new(
            slider_rect.left() + slider_rect.width() * 0.85,
            slider_rect.center().y,
        );
        for (t, p) in [(0.10, true), (0.12, false), (0.18, true), (0.20, false)] {
            run_frame(
                &ctx,
                click_at(t, spos, p),
                &mut val,
                &mut slider_rect,
                &mut label_rect,
            );
        }
        assert!(
            (val - def_val).abs() < 1e-6,
            "double-clicking accent_slider failed to reset value: got {val}, expected {def_val}"
        );

        // 2) Mutate value again and double-click on LABEL -> resets to 0.62
        val = 0.24;
        let lpos = label_rect.center();
        for (t, p) in [(1.10, true), (1.12, false), (1.18, true), (1.20, false)] {
            run_frame(
                &ctx,
                click_at(t, lpos, p),
                &mut val,
                &mut slider_rect,
                &mut label_rect,
            );
        }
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
        let joined_path = std::env::join_paths([PathBuf::new(), path_dir1, path_dir2]).unwrap();

        assert_eq!(
            find_gyroflow_exe(&fixed, Some(local_root.as_os_str()), Some(&joined_path)),
            None
        );

        std::fs::create_dir_all(&cand1).unwrap();
        assert_eq!(
            find_gyroflow_exe(&fixed, Some(local_root.as_os_str()), Some(&joined_path)),
            None
        );
        std::fs::remove_dir_all(&cand1).unwrap();

        std::fs::write(&path_exe, b"stub").unwrap();
        assert_eq!(
            find_gyroflow_exe(&fixed, Some(local_root.as_os_str()), Some(&joined_path)),
            Some(path_exe)
        );

        std::fs::create_dir_all(local_exe.parent().unwrap()).unwrap();
        std::fs::write(&local_exe, b"stub").unwrap();
        assert_eq!(
            find_gyroflow_exe(&fixed, Some(local_root.as_os_str()), Some(&joined_path)),
            Some(local_exe)
        );

        std::fs::create_dir_all(cand2.parent().unwrap()).unwrap();
        std::fs::write(&cand2, b"stub").unwrap();
        assert_eq!(
            find_gyroflow_exe(&fixed, Some(local_root.as_os_str()), Some(&joined_path)),
            Some(cand2)
        );

        std::fs::create_dir_all(cand1.parent().unwrap()).unwrap();
        std::fs::write(&cand1, b"stub").unwrap();
        assert_eq!(
            find_gyroflow_exe(&fixed, Some(local_root.as_os_str()), Some(&joined_path)),
            Some(cand1)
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
                if !t.galley.text().is_empty() {
                    out.push((t.galley.text().to_string(), t.visual_bounding_rect()));
                }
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
                output_path: r"H:\飞行测试\o4pro\output_video\20261227_城市夜景穿楼测试_DJI_20261227162110_0011_D_merged_v02_bbl_audio.mp4".into(),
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

        // At 840px window width, left pane in single mode is 320px wide (292px inner).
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
                egui::Panel::left("left_test")
                    .exact_size(320.0)
                    .show(ui, |ui| {
                        app.render_results_panel(ui);
                    });
                egui::CentralPanel::default().show(ui, |_| {});
            });
            for clipped in &out.shapes {
                collect_shape_text_rects(&clipped.shape, &mut items);
            }
            out.textures_delta.clear();
            items
        };

        let items_hidden = render_text_rects(None);
        assert!(
            items_hidden
                .iter()
                .any(|(t, _)| t.contains("打开所在文件夹"))
        );
        assert!(
            !items_hidden
                .iter()
                .any(|(t, _)| t.contains("用 Gyroflow 打开"))
        );

        let items_shown = render_text_rects(Some(PathBuf::from(r"D:\Gyroflow\Gyroflow.exe")));
        let gf_rect = items_shown
            .iter()
            .find(|(t, _)| t.contains("用 Gyroflow 打开"))
            .map(|(_, r)| *r)
            .expect("expected Gyroflow button");
        let folder_rect = items_shown
            .iter()
            .find(|(t, _)| t.contains("打开所在文件夹"))
            .map(|(_, r)| *r)
            .expect("expected reveal folder button");

        assert!(
            gf_rect.right() <= folder_rect.left()
                && folder_rect.right() <= 320.0
                && gf_rect.left() >= 0.0,
            "action buttons overflowed or overlapped in 320px left pane: gf={gf_rect:?}, folder={folder_rect:?}"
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

        let viewport_rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(840.0, 620.0));

        // 1) Batch mode across Bbl / Log / Both in 840px left pane (440px wide)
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
                egui::Panel::left("left_batch_840")
                    .exact_size(440.0)
                    .show(ui, |ui| {
                        app.render_left_batch(ui, &ui_ctx);
                    });
                egui::CentralPanel::default().show(ui, |_| {});
            });
            for clipped in &out.shapes {
                collect_shape_text_rects(&clipped.shape, &mut items);
            }
            out.textures_delta.clear();

            assert!(items.iter().any(|(t, _)| t.contains("视频目录")));
            assert_eq!(
                items.iter().any(|(t, _)| t.contains("BBL 目录")),
                matches!(route, RouteMode::Bbl | RouteMode::Both)
            );
            assert_eq!(
                items.iter().any(|(t, _)| t.contains("LOG 目录")),
                matches!(route, RouteMode::Log | RouteMode::Both)
            );

            for (txt, r) in &items {
                if txt.contains("扫描配对")
                    || txt == "浏览"
                    || txt.contains("陀螺仪精配未确定项")
                    || txt.contains("全量核验")
                {
                    assert!(
                        r.left() >= 0.0 && r.right() <= 440.0,
                        "batch button '{txt}' overflowed 440px left pane at 840px in {route:?}: {r:?}"
                    );
                }
            }
        }

        // 2) Single mode in Both route inside 320px left pane with long filenames + candidates
        let ctx = egui::Context::default();
        let mut app = make_test_app();
        app.mode = AppMode::Single;
        app.config.route_mode = RouteMode::Both;
        app.single_videos = vec![make_dummy_video_info("DJI_0013.MP4", 45.0)];
        app.single_bbl = Some(make_dummy_bbl_meta(
            "btfl_003_very_long_export_filename_20261229.bbl",
            45.2,
        ));
        app.single_bbl_match_badge = Some("r=0.996".into());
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
            egui::Panel::left("left_single_840")
                .exact_size(320.0)
                .show(ui, |ui| {
                    app.render_left_single(ui, &ui_ctx);
                });
            egui::CentralPanel::default().show(ui, |_| {});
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
                r.left() >= 0.0 && r.right() <= 320.0,
                "single auto-find button overflowed 320px left pane: {r:?}"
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

        let mut app = make_test_app();
        app.mode = AppMode::Single;
        app.config.route_mode = RouteMode::Bbl;
        app.single_videos = vec![make_dummy_video_info("DJI_0001.MP4", 30.0)];
        app.ingest_dropped_paths(std::slice::from_ref(&bbl_dir), &ctx);
        assert_eq!(app.mode, AppMode::Single);
        assert!(app.single_match_running);
        app.single_match_cancel.store(true, Ordering::Relaxed);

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

        let mut app_dual = make_test_app();
        app_dual.ingest_dropped_paths(&[vid_dir, bbl_dir.clone()], &ctx);
        assert_eq!(app_dual.mode, AppMode::Batch);
        assert_eq!(
            app_dual.batch_bbl_folder,
            bbl_dir.to_string_lossy().to_string()
        );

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
            scan_gen: 9,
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

    #[test]
    fn toast_lifecycle_auto_dismiss_only_for_info_and_success() {
        use std::time::Instant;

        let mut info = ToastMessage::info("信息提示");
        assert_eq!(info.kind, ToastKind::Info);
        assert!(!info.is_expired());
        info.created_at = Instant::now() - Duration::from_secs(4);
        assert!(
            info.is_expired(),
            "info toast should auto-dismiss after 3.5s"
        );
        info.hovered = true;
        assert!(!info.is_expired(), "hovering pauses auto-dismiss");

        let mut ok = ToastMessage::success("成功提示");
        ok.created_at = Instant::now() - Duration::from_secs(4);
        assert!(ok.is_expired());

        let mut warn = ToastMessage::warn("警告常驻");
        warn.created_at = Instant::now() - Duration::from_secs(60);
        assert!(!warn.is_expired());

        let mut err = ToastMessage::error("错误常驻");
        err.created_at = Instant::now() - Duration::from_secs(60);
        assert!(!err.is_expired());
    }

    fn make_mock_preview_output(is_partial: bool) -> PreviewOutput {
        use fpv_core::audio_synth::SynthMetrics;
        use fpv_core::pipeline::FusionStatus;

        PreviewOutput {
            token: "test_token".into(),
            source_kind: PreviewSource::Bbl,
            pcm16: Arc::new(vec![[0, 0]; 48_000]),
            waveform_peaks: (0..240)
                .map(|i| ((i as f32 * 0.13).sin().abs() * 0.8 + 0.1).min(1.0))
                .collect(),
            sample_rate: 48_000,
            start_s: if is_partial { 64.0 } else { 0.0 },
            end_s: if is_partial { 84.0 } else { 402.0 },
            auto_start: is_partial,
            start_clamped: false,
            duration_s: if is_partial { 20.0 } else { 402.0 },
            full_duration_s: 402.0,
            is_partial,
            render_ms: 420,
            total_ms: 420,
            cache_hit: false,
            o4_fused: true,
            fusion_status: FusionStatus::Active,
            fusion_message: String::new(),
            metrics: SynthMetrics {
                rms_dbfs: -16.1,
                peak_dbfs: -1.1,
                crest_db: 15.0,
                stereo_corr: 0.85,
                limiter_gr_max_db: -0.5,
                limiter_active_pct: 1.2,
                pulse_rel_db: -7.4,
            },
        }
    }

    #[test]
    fn headless_egui_840px_full_workbench_all_modes_fit() {
        use fpv_core::gyro_match::GyroMatchScore;
        use fpv_core::mp4_mux::MuxResult;

        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(840.0, 620.0));
        let run_workbench = |ctx: &egui::Context,
                             app: &mut FpvAudioMuxApp|
         -> Vec<(String, Rect)> {
            let mut texts = Vec::new();
            for frame in 0..2 {
                let raw = egui::RawInput {
                    screen_rect: Some(viewport),
                    time: Some(frame as f64 * 0.016),
                    ..Default::default()
                };
                let mut out = ctx.run_ui(raw, |ui| {
                    let ui_ctx = ui.ctx().clone();
                    let screen_w = ui_ctx.content_rect().width().max(640.0);
                    let is_narrow = screen_w < 940.0;
                    let left_w = match app.mode {
                        AppMode::Single => {
                            if is_narrow {
                                320.0
                            } else {
                                380.0
                            }
                        }
                        AppMode::Batch => {
                            let ratio = if is_narrow { 0.524 } else { 0.535 };
                            (screen_w * ratio).clamp(360.0, 640.0)
                        }
                    };
                    egui::Panel::top("top_header")
                        .exact_size(crate::theme::TOP_BAR_H)
                        .show_separator_line(false)
                        .frame(Frame::NONE)
                        .show(ui, |ui| {
                            app.render_top_bar(ui, &ui_ctx);
                        });
                    egui::Panel::bottom("bottom_bar")
                        .exact_size(crate::theme::BOTTOM_BAR_H)
                        .show_separator_line(false)
                        .frame(Frame::NONE)
                        .show(ui, |ui| {
                            app.render_bottom_bar(ui, &ui_ctx);
                        });
                    if app.job_logs_open {
                        egui::Panel::bottom("job_log_panel")
                            .exact_size(crate::theme::LOG_PANEL_H)
                            .show_separator_line(false)
                            .frame(Frame::NONE)
                            .show(ui, |ui| {
                                app.render_log_drawer(ui);
                            });
                    }
                    egui::Panel::left("left_pane")
                        .resizable(false)
                        .show_separator_line(false)
                        .exact_size(left_w)
                        .frame(
                            Frame::new()
                                .fill(crate::theme::BG_1)
                                .inner_margin(Margin::same(14)),
                        )
                        .show(ui, |ui| {
                            egui::ScrollArea::vertical()
                                .id_salt("left_pane_scroll")
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    match app.mode {
                                        AppMode::Single => app.render_left_single(ui, &ui_ctx),
                                        AppMode::Batch => app.render_left_batch(ui, &ui_ctx),
                                    }
                                    app.render_results_panel(ui);
                                });
                        });
                    egui::CentralPanel::default()
                        .frame(
                            Frame::new()
                                .fill(crate::theme::BG_0)
                                .inner_margin(Margin::same(14)),
                        )
                        .show(ui, |ui| {
                            let single_empty = app.mode == AppMode::Single && app.is_single_empty();
                            egui::ScrollArea::vertical()
                                .id_salt("right_pane_scroll")
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    ui.add_enabled_ui(!single_empty, |ui| {
                                        app.render_right_acoustic(ui, &ui_ctx);
                                    });
                                });
                        });
                    toast_overlay(&ui_ctx, &mut app.toast);
                });
                if frame == 1 {
                    for c in &out.shapes {
                        collect_shape_text_rects(&c.shape, &mut texts);
                    }
                }
                out.textures_delta.clear();
            }
            texts
        };

        // Case 1: Single empty state at 840x620 + centered header check
        let ctx1 = egui::Context::default();
        configure_fonts_and_style(&ctx1);
        let mut app = make_test_app();
        app.mode = AppMode::Single;
        app.pro_drawer_open = false;
        let t1 = run_workbench(&ctx1, &mut app);
        let single_seg_r = t1.iter().find(|(s, _)| s == "单条配音").unwrap().1;
        let batch_seg_r = t1.iter().find(|(s, _)| s == "批量目录").unwrap().1;
        let seg_mid = (single_seg_r.left() + batch_seg_r.right()) * 0.5;
        assert!(
            (seg_mid - 420.0).abs() < 6.0,
            "top bar switcher should be centered near 420px, got {seg_mid}"
        );
        for (s, r) in &t1 {
            assert!(
                r.left() >= -1.0 && r.right() <= 841.0,
                "single-empty text '{s}' overflowed 840px: {r:?}"
            );
        }

        // Verify clicking disabled export button in single-empty does NOT trigger job_running
        let exp_r = t1.iter().find(|(s, _)| s == "导出带声成片").unwrap().1;
        let click_exp = |t: f64, pressed: bool| egui::RawInput {
            screen_rect: Some(viewport),
            time: Some(t),
            events: vec![
                egui::Event::PointerMoved(exp_r.center()),
                egui::Event::PointerButton {
                    pos: exp_r.center(),
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let _ = ctx1.run_ui(click_exp(0.1, true), |ui| {
            egui::Panel::bottom("b").exact_size(64.0).show(ui, |ui| {
                app.render_bottom_bar(ui, &ui.ctx().clone());
            });
            egui::CentralPanel::default().show(ui, |_| {});
        });
        assert!(!app.job_running);
        let _ = std::any::type_name::<fn(&mut FpvAudioMuxApp, &mut egui::Ui, &mut eframe::Frame)>();

        // Case 2: Single ready + 20s waveform + result + toast
        let ctx2 = egui::Context::default();
        configure_fonts_and_style(&ctx2);
        let mut app2 = make_test_app();
        app2.mode = AppMode::Single;
        app2.config.route_mode = RouteMode::Both;
        app2.single_videos = vec![
            make_dummy_video_info("DJI_20261228162237_0019_D.MP4", 210.0),
            make_dummy_video_info("DJI_20261228162620_0020_D.MP4", 192.0),
        ];
        app2.single_bbl = Some(make_dummy_bbl_meta("btfl_004.bbl", 405.0));
        app2.single_log = Some(make_dummy_log_meta("flylog.log", 408.0));
        app2.single_bbl_match_badge = Some("r=0.986".into());
        app2.single_bbl_candidates_open = true;
        app2.single_bbl_candidates = vec![SingleGyroCandidate {
            meta: make_dummy_bbl_meta("btfl_004.bbl", 405.0),
            score: GyroMatchScore {
                correlation: 0.986,
                offset_s: 0.312,
                valid_coverage: 0.984,
                passed_gate: true,
                reject_reason: None,
            },
        }];
        app2.preview_output = Some(Arc::new(make_mock_preview_output(true)));
        app2.job_results = vec![PipelineItemResult {
            source_videos: vec![PathBuf::from(r"H:\近期耍起\pavo20\DJI_0019.MP4")],
            mode_tag: "bbl".into(),
            mux: MuxResult {
                output_path: r"H:\近期耍起\pavo20\output_video\DJI_0019_merged_bbl_audio.mp4"
                    .into(),
                overwrote_existing: false,
                output_size: 5_540_000_000,
                orig_size: 5_500_000_000,
                segment_count: 2,
                audio_track_id: Some(4),
                video_duration_s: 402.0,
            },
            align: None,
            o4_fused: true,
            render_ms: Some(420),
            metrics: None,
        }];
        app2.toast = Some(ToastMessage::success("导出完成 · 原片未改动"));
        let t2 = run_workbench(&ctx2, &mut app2);
        assert!(t2.iter().any(|(s, _)| s.contains("01:04.0")));
        assert!(t2.iter().any(|(s, _)| s.contains("导出完成")));
        for (s, r) in &t2 {
            assert!(
                r.left() >= -1.0 && r.right() <= 841.0,
                "single-ready text '{s}' overflowed 840px: {r:?}"
            );
        }

        // Case 3a: Batch + Both + Pro drawer open + Log drawer open at 840x620
        let ctx3 = egui::Context::default();
        configure_fonts_and_style(&ctx3);
        let mut app3 = make_test_app();
        app3.mode = AppMode::Batch;
        app3.config.route_mode = RouteMode::Both;
        app3.pro_drawer_open = true;
        app3.adv_drawer_open = false;
        app3.job_logs_open = true;
        app3.job_logs = vec![
            "16:24:10  载入 2 段 DJI 原片 · co64 合并预检通过".into(),
            "16:24:12  3D 陀螺仪对齐 · 偏移 +312 ms · r 0.986".into(),
        ];
        app3.batch_folder = r"H:\近期耍起\pavo20".into();
        app3.batch_bbl_folder = r"H:\近期耍起\bbl".into();
        app3.batch_log_folder = r"H:\logs".into();
        app3.batch_scan = Some(FolderScanResult {
            folder: app3.batch_folder.clone(),
            bbl_folder: Some(app3.batch_bbl_folder.clone()),
            log_folder: Some(app3.batch_log_folder.clone()),
            pairs: vec![BatchPair {
                video: build_video_group(vec![
                    make_dummy_video_info("DJI_20261228162237_0019_D.MP4", 210.0),
                    make_dummy_video_info("DJI_20261228162620_0020_D.MP4", 192.0),
                ]),
                bbl: Some(make_dummy_bbl_meta("btfl_004.bbl", 405.0)),
                log: None,
                bbl_confident: true,
                log_confident: false,
                bbl_gyro_corr: Some(0.986),
                log_gyro_corr: None,
                checked: true,
                note: "陀螺仪锁定".into(),
            }],
            all_videos: vec![],
            all_bbls: vec![make_dummy_bbl_meta("btfl_004.bbl", 405.0)],
            all_logs: vec![],
            skipped: SkippedSummary {
                videos: vec![],
                bbls: vec![],
                logs: vec![],
            },
        });
        let t3a = run_workbench(&ctx3, &mut app3);
        assert!(t3a.iter().any(|(s, _)| s.contains("co64 合并预检通过")));
        for (s, r) in &t3a {
            assert!(
                r.left() >= -1.0 && r.right() <= 841.0,
                "batch-840px-log text '{s}' overflowed 840px: {r:?}"
            );
        }

        // Case 3b: Verify right pane at exact 840px batch width (400px right column) with both
        // Pro Tuning (single-column fallback) and Advanced Options (12.0 ms & _v02 / _v03) fully rendered.
        let right_only_viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 2000.0));
        let ctx3b = egui::Context::default();
        configure_fonts_and_style(&ctx3b);
        app3.pro_drawer_open = true;
        app3.adv_drawer_open = true;
        let mut t3b = Vec::new();
        let mut out3b = ctx3b.run_ui(
            egui::RawInput {
                screen_rect: Some(right_only_viewport),
                ..Default::default()
            },
            |ui| {
                let ui_ctx = ui.ctx().clone();
                egui::CentralPanel::default()
                    .frame(
                        Frame::new()
                            .fill(crate::theme::BG_0)
                            .inner_margin(Margin::same(14)),
                    )
                    .show(ui, |ui| {
                        app3.render_right_acoustic(ui, &ui_ctx);
                    });
            },
        );
        for c in &out3b.shapes {
            collect_shape_text_rects(&c.shape, &mut t3b);
        }
        out3b.textures_delta.clear();
        assert!(t3b.iter().any(|(s, _)| s.contains("音高 / 转速倍率")));
        assert!(t3b.iter().any(|(s, _)| s.contains("12.0 ms")));
        assert!(t3b.iter().any(|(s, _)| s.contains("_v02 / _v03")));
        for (s, r) in &t3b {
            assert!(
                r.left() >= -1.0 && r.right() <= 401.0,
                "right-pane-840px text '{s}' overflowed 400px right pane: {r:?}"
            );
        }
    }

    #[test]
    #[ignore]
    fn real_sample_readonly_h_drive_smoke() {
        let vid_dir = Path::new(r"H:\近期耍起\pavo20");
        let bbl_dir = Path::new(r"H:\近期耍起\bbl");
        assert!(vid_dir.is_dir(), "H:\\近期耍起\\pavo20 不存在");
        assert!(bbl_dir.is_dir(), "H:\\近期耍起\\bbl 不存在");

        let scan =
            fpv_core::pairing::scan_dirs_and_pair(vid_dir, Some(bbl_dir), None).expect("扫描失败");
        assert!(!scan.pairs.is_empty(), "应扫描出 pavo20 视频组");

        let pair = scan
            .pairs
            .iter()
            .find(|p| p.bbl.is_some())
            .expect("应存在已匹配 BBL 的视频组");
        let preview = PipelineEngine::new()
            .generate_preview(&PreviewRequest {
                mode: RouteMode::Bbl,
                preview_source: None,
                bbl_path: pair.bbl.as_ref().map(|b| PathBuf::from(&b.path)),
                log_path: None,
                mp4_paths: pair.video.paths.iter().map(PathBuf::from).collect(),
                preset: fpv_core::audio_synth::DronePresetId::Cinewhoop,
                style: fpv_core::audio_synth::SoundStyleId::Cinematic,
                tuning: fpv_core::audio_synth::TuningParams::default(),
                start_s: None,
                clip_duration_s: 20.0,
                full_render: false,
                response_comp_ms: 12.0,
            })
            .expect("20s 内存试听失败");
        assert_eq!(preview.waveform_peaks.len(), 240);

        let ctx = egui::Context::default();
        configure_fonts_and_style(&ctx);
        let mut app = make_test_app();
        app.mode = AppMode::Batch;
        app.batch_folder = vid_dir.to_string_lossy().to_string();
        app.batch_bbl_folder = bbl_dir.to_string_lossy().to_string();
        app.batch_scan = Some(scan);
        app.preview_output = Some(preview);

        for (w, h) in [(1060.0f32, 820.0f32), (840.0f32, 620.0f32)] {
            let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(w, h));
            for frame in 0..2 {
                let mut out = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(viewport),
                        time: Some(frame as f64 * 0.016),
                        ..Default::default()
                    },
                    |ui| {
                        let ui_ctx = ui.ctx().clone();
                        let left_w =
                            (w * if w < 940.0 { 0.524 } else { 0.535 }).clamp(360.0, 640.0);
                        egui::Panel::top("t")
                            .exact_size(crate::theme::TOP_BAR_H)
                            .show_separator_line(false)
                            .frame(Frame::NONE)
                            .show(ui, |ui| app.render_top_bar(ui, &ui_ctx));
                        egui::Panel::bottom("b")
                            .exact_size(crate::theme::BOTTOM_BAR_H)
                            .show_separator_line(false)
                            .frame(Frame::NONE)
                            .show(ui, |ui| app.render_bottom_bar(ui, &ui_ctx));
                        egui::Panel::left("l")
                            .resizable(false)
                            .exact_size(left_w)
                            .show_separator_line(false)
                            .frame(
                                Frame::new()
                                    .fill(crate::theme::BG_1)
                                    .inner_margin(Margin::same(14)),
                            )
                            .show(ui, |ui| {
                                egui::ScrollArea::vertical()
                                    .id_salt(("real_l", w as i32))
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| app.render_left_batch(ui, &ui_ctx));
                            });
                        egui::CentralPanel::default()
                            .frame(
                                Frame::new()
                                    .fill(crate::theme::BG_0)
                                    .inner_margin(Margin::same(14)),
                            )
                            .show(ui, |ui| {
                                egui::ScrollArea::vertical()
                                    .id_salt(("real_r", w as i32))
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| app.render_right_acoustic(ui, &ui_ctx));
                            });
                    },
                );
                if frame == 1 {
                    let mut texts = Vec::new();
                    for c in &out.shapes {
                        collect_shape_text_rects(&c.shape, &mut texts);
                    }
                    for (s, r) in &texts {
                        assert!(
                            r.left() >= -1.0 && r.right() <= w + 1.0,
                            "real sample text '{s}' overflowed {w}px: {r:?}"
                        );
                    }
                }
                out.textures_delta.clear();
            }
        }
    }
}
