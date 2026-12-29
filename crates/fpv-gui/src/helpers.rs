//! Pure helper logic for `fpv-gui`: toast lifecycle, formatting, batch note syncing,
//! single-video gyro match application, path normalization, Explorer reveal, and Gyroflow launch.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use eframe::egui::Color32;
use fpv_core::audio_synth::{DronePresetId, SoundStyleId};
use fpv_core::gyro_match::{SingleGyroCandidate, SingleGyroMatchResult};
use fpv_core::pairing::BatchPair;
use fpv_core::pipeline::RouteMode;

use crate::theme::{ERR, INFO, OK, WARN};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToastKind {
    Info,
    Success,
    Warn,
    Error,
}

#[derive(Debug, Clone)]
pub struct ToastMessage {
    pub kind: ToastKind,
    pub text: String,
    pub created_at: Instant,
    pub hovered: bool,
}

impl ToastMessage {
    pub fn new(kind: ToastKind, text: impl Into<String>) -> Self {
        Self {
            kind,
            text: text.into(),
            created_at: Instant::now(),
            hovered: false,
        }
    }

    pub fn info(text: impl Into<String>) -> Self {
        Self::new(ToastKind::Info, text)
    }

    pub fn success(text: impl Into<String>) -> Self {
        Self::new(ToastKind::Success, text)
    }

    pub fn warn(text: impl Into<String>) -> Self {
        Self::new(ToastKind::Warn, text)
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self::new(ToastKind::Error, text)
    }

    pub fn dot_color(&self) -> Color32 {
        match self.kind {
            ToastKind::Info => INFO,
            ToastKind::Success => OK,
            ToastKind::Warn => WARN,
            ToastKind::Error => ERR,
        }
    }

    pub fn auto_dismiss_duration(&self) -> Option<Duration> {
        match self.kind {
            ToastKind::Info | ToastKind::Success => Some(Duration::from_millis(3500)),
            ToastKind::Warn | ToastKind::Error => None,
        }
    }

    pub fn is_expired(&self) -> bool {
        if self.hovered {
            return false;
        }
        self.auto_dismiss_duration()
            .is_some_and(|dur| self.created_at.elapsed() >= dur)
    }
}

pub fn drone_preset_subtitle(preset: DronePresetId) -> &'static str {
    match preset {
        DronePresetId::Cinewhoop => "高转速 · 涵道嗡鸣",
        DronePresetId::Tinywhoop => "轻快 · 细碎",
        DronePresetId::Freestyle => "厚重 · 切风",
    }
}

pub fn short_style_label(style: SoundStyleId) -> &'static str {
    match style {
        SoundStyleId::Cinematic => "电影引擎",
        SoundStyleId::BgmBed => "BGM 氛围打底",
        SoundStyleId::Realistic => "真实机载",
        SoundStyleId::Pure => "极简纯净跟手",
    }
}

pub fn short_style_tagline(style: SoundStyleId) -> &'static str {
    match style {
        SoundStyleId::Cinematic => "温润灵动 · 耐听不刺耳",
        SoundStyleId::BgmBed => "柔化中高频 · 专为配乐打底",
        SoundStyleId::Realistic => "清亮生猛 · 还原机载实拍感",
        SoundStyleId::Pure => "极低风噪 · 纯净跟手线条",
    }
}

pub fn short_slider_hint(key: &str) -> &'static str {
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

pub fn format_slider_val(val: f64, unit: &str) -> String {
    match unit {
        "x" => format!("{val:.2}×"),
        "%" => format!("{:.0}%", val * 100.0),
        "dB" => format!("{val:+.1} dB"),
        _ => format!("{val:.2}"),
    }
}

/// Format seconds as `MM:SS` (for compact range labels such as `01:04 – 01:24`).
pub fn format_timecode_mmss(secs: f64) -> String {
    let total = secs.max(0.0).floor() as u64;
    let mins = total / 60;
    let rem = total % 60;
    format!("{mins:02}:{rem:02}")
}

/// Format seconds as `MM:SS.d` (for waveform playhead and remaining duration).
pub fn format_timecode_tenths(secs: f64) -> String {
    let s = secs.max(0.0);
    let mins = (s / 60.0).floor() as u64;
    let rem = (s - (mins as f64 * 60.0)).clamp(0.0, 59.9);
    format!("{mins:02}:{rem:04.1}")
}

pub fn sync_pair_checked_for_route(pair: &mut BatchPair, mode: RouteMode) {
    pair.checked = match mode {
        RouteMode::Bbl => pair.bbl_confident,
        RouteMode::Log => pair.log_confident,
        RouteMode::Both => pair.bbl_confident || pair.log_confident,
    };
}

pub fn rebuild_batch_pair_note(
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

pub struct SingleMatchSlot<'a, T> {
    pub target: &'a mut Option<T>,
    pub candidates: &'a mut Vec<SingleGyroCandidate<T>>,
    pub badge: &'a mut Option<String>,
    pub open: &'a mut bool,
    pub preview_stale: &'a mut bool,
    pub has_preview: bool,
    pub toast: &'a mut Option<ToastMessage>,
}

pub fn apply_single_match_result<T: Clone>(
    kind_label: &str,
    ext_hint: &str,
    result: Result<SingleGyroMatchResult<T>, String>,
    slot: SingleMatchSlot<'_, T>,
    get_name: impl Fn(&T) -> &str,
) {
    match result {
        Ok(res) => {
            if res.cancelled {
                *slot.toast = Some(ToastMessage::warn(format!("已取消 {kind_label} 自动查找")));
            } else if res.total_scanned == 0 {
                *slot.toast = Some(ToastMessage::warn(format!(
                    "在目录 {} 中未找到有效的 {ext_hint} 文件",
                    res.dir
                )));
            } else {
                *slot.candidates = res.candidates;
                if slot.candidates.is_empty() {
                    *slot.toast = Some(ToastMessage::warn(format!(
                        "已扫描 {} 个 {kind_label} 文件，但均无法解析或缺少有效姿态数据",
                        res.total_scanned
                    )));
                } else if res.auto_fill
                    && let Some(best) = res.best_idx.and_then(|i| slot.candidates.get(i)).cloned()
                {
                    let name = get_name(&best.meta).to_string();
                    *slot.target = Some(best.meta);
                    *slot.badge = Some(format!("r={:.3}", best.score.correlation));
                    *slot.open = res.ambiguous_warning.is_some();
                    if slot.has_preview {
                        *slot.preview_stale = true;
                    }
                    if let Some(warn) = res.ambiguous_warning {
                        *slot.toast = Some(ToastMessage::warn(warn));
                    } else {
                        *slot.toast = Some(ToastMessage::success(format!(
                            "已自动匹配 {kind_label}：{name} (相关性 r={:.3}，偏移 {:+.0}ms)",
                            best.score.correlation,
                            best.score.offset_s * 1000.0
                        )));
                    }
                } else {
                    *slot.open = true;
                    let msg = res.ambiguous_warning.unwrap_or_else(|| {
                        format!(
                            "未找到达到门槛的 {kind_label} 匹配，请展开下方候选结果查看得分与原因"
                        )
                    });
                    *slot.toast = Some(ToastMessage::warn(msg));
                }
            }
        }
        Err(e) => {
            *slot.toast = Some(ToastMessage::error(format!(
                "自动查找 {kind_label} 失败: {e}"
            )));
        }
    }
}

pub fn strip_win_extended_prefix(path: &str) -> String {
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

pub fn paths_equal_ci(a: &Path, b: &Path) -> bool {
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

pub fn default_gyroflow_candidates() -> Vec<PathBuf> {
    vec![
        PathBuf::from(r"D:\Gyroflow\Gyroflow.exe"),
        PathBuf::from(r"D:\Gyroflow-nightly\Gyroflow.exe"),
        PathBuf::from(r"C:\Program Files\Gyroflow\Gyroflow.exe"),
    ]
}

pub fn find_gyroflow_exe(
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

pub fn detect_gyroflow_exe() -> Option<PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA");
    let path_env = std::env::var_os("PATH");
    find_gyroflow_exe(
        &default_gyroflow_candidates(),
        local.as_deref(),
        path_env.as_deref(),
    )
}

pub fn build_gyroflow_open_args(file_path: &str) -> (&'static str, String) {
    ("--open", strip_win_extended_prefix(file_path))
}

pub fn launch_gyroflow(gyroflow_exe: &Path, file_path: &str) -> Result<(), String> {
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

pub fn build_explorer_select_args(file_path: &str) -> (String, String) {
    ("/select,".to_string(), strip_win_extended_prefix(file_path))
}

pub fn reveal_in_explorer(file_path: &str) {
    #[cfg(windows)]
    {
        let (flag, target) = build_explorer_select_args(file_path);
        let _ = Command::new("explorer.exe").arg(flag).arg(target).spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = file_path;
    }
}
