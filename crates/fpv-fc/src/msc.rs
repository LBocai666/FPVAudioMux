//! Betaflight Blackbox MSC USB drive scanning, dual SHA-256 verified safe export,
//! and Win32 3-retry volume lock / dismount / safe eject.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use chrono::{Local, TimeZone};
use fpv_core::bbl_parser::{is_blackbox_file_header, read_bbl_quick_meta};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{FcError, Result};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemovableDriveInfo {
    pub root: String,
    pub label: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MscFileEntry {
    pub name: String,
    pub size: u64,
    pub start_ts: Option<f64>,
    pub has_header_ts: bool,
    pub start_time_str: String,
    pub duration_s: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MscSkippedEntry {
    pub name: String,
    pub size: u64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MscDriveInfo {
    pub drive: String,
    pub volume_label: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub files: Vec<MscFileEntry>,
    pub skipped: Vec<MscSkippedEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportAction {
    Copied,
    RenamedCopied,
    SkippedDuplicate,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedFileResult {
    pub source_name: String,
    pub dest_name: String,
    pub dest_path: String,
    pub size: u64,
    pub sha256: String,
    pub action: ExportAction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportResult {
    pub ok: bool,
    pub dest_dir: String,
    pub copied_count: usize,
    pub renamed_count: usize,
    pub skipped_count: usize,
    pub verified_count: usize,
    pub files: Vec<ExportedFileResult>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EjectResult {
    pub ok: bool,
    pub ejected: bool,
    pub drive: String,
    pub hint: String,
}

/// Abstract MSC removable drive backend enabling 100% hardware-free Mock testing.
pub trait MscBackend: Send + Sync {
    fn list_removable_drives(&self) -> Vec<RemovableDriveInfo>;
    fn eject_volume(
        &self,
        drive_letter: &str,
        retry_count: usize,
        retry_delay: Duration,
    ) -> Result<()>;
}

fn is_bf_named_bbl(lower_name: &str) -> bool {
    let Some((stem, ext)) = lower_name.rsplit_once('.') else {
        return false;
    };
    if ext != "bbl" && ext != "bfl" {
        return false;
    }
    if stem == "btfl_all" {
        return true;
    }
    if let Some(rest) = stem.strip_prefix("btfl_") {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(rest) = stem.strip_prefix("log") {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

/// Check whether `root_path` is a Betaflight Blackbox MSC disk and list valid `.bbl`/`.bfl` files.
pub fn scan_msc_drive(
    root_path: &Path,
    volume_label: &str,
    total_bytes: u64,
    free_bytes: u64,
) -> Option<MscDriveInfo> {
    if !root_path.is_dir() {
        return None;
    }

    let mut search_dirs = vec![root_path.to_path_buf()];
    let logs_sub = root_path.join("LOGS");
    if logs_sub.is_dir() {
        search_dirs.push(logs_sub);
    }

    let mut seen_names = HashSet::new();
    let mut candidates: Vec<(String, PathBuf, u64)> = Vec::new();
    for d in search_dirs {
        let Ok(rd) = fs::read_dir(&d) else {
            continue;
        };
        let mut ents: Vec<_> = rd.filter_map(|e| e.ok()).collect();
        ents.sort_by(|a, b| {
            a.file_name()
                .to_string_lossy()
                .to_ascii_lowercase()
                .cmp(&b.file_name().to_string_lossy().to_ascii_lowercase())
        });
        for ent in ents {
            let p = ent.path();
            let Ok(md) = ent.metadata() else {
                continue;
            };
            if !md.is_file() {
                continue;
            }
            let name = ent.file_name().to_string_lossy().to_string();
            let low = name.to_ascii_lowercase();
            let ext = Path::new(&low)
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            if (ext == "bbl" || ext == "bfl") && seen_names.insert(name.clone()) {
                candidates.push((name, p, md.len()));
            }
        }
    }

    let lbl_up = volume_label.to_ascii_uppercase();
    let has_bf_label = lbl_up.contains("BETAFLIGHT") || lbl_up.contains("BTFL");
    let has_bf_names = candidates
        .iter()
        .any(|(n, _, _)| is_bf_named_bbl(&n.to_ascii_lowercase()));
    let has_bb_header = candidates
        .iter()
        .any(|(_, p, _)| is_blackbox_file_header(p));

    if !(has_bb_header || (has_bf_label && total_bytes <= 256 * 1024 * 1024) || has_bf_names) {
        return None;
    }

    let mut files = Vec::new();
    let mut skipped = Vec::new();
    for (name, path, size) in candidates {
        let low = name.to_ascii_lowercase();
        if low == "btfl_all.bbl" {
            skipped.push(MscSkippedEntry {
                name,
                size,
                reason: "虚拟合并视图 btfl_all.bbl".into(),
            });
            continue;
        }
        if size < 20_480 {
            skipped.push(MscSkippedEntry {
                name,
                size,
                reason: "空日志(<20KB，未开启录制)".into(),
            });
            continue;
        }
        if !is_blackbox_file_header(&path) {
            skipped.push(MscSkippedEntry {
                name,
                size,
                reason: "非 Betaflight Blackbox 文件头".into(),
            });
            continue;
        }
        let meta = read_bbl_quick_meta(&path);
        files.push(MscFileEntry {
            name,
            size: meta.size,
            start_ts: (meta.start_ts > 0.0).then_some(meta.start_ts),
            has_header_ts: meta.has_header_ts,
            start_time_str: meta.start_time_str,
            duration_s: meta.duration_s,
        });
    }

    files.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
    });

    let abs_root = fs::canonicalize(root_path)
        .unwrap_or_else(|_| root_path.to_path_buf())
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .to_string();

    Some(MscDriveInfo {
        drive: abs_root,
        volume_label: volume_label.to_string(),
        total_bytes,
        free_bytes,
        files,
        skipped,
    })
}

/// Scan removable drives and return the first confirmed Betaflight MSC disk.
pub fn detect_msc_drive(backend: &dyn MscBackend) -> Option<MscDriveInfo> {
    for drv in backend.list_removable_drives() {
        if let Some(info) = scan_msc_drive(
            Path::new(&drv.root),
            &drv.label,
            drv.total_bytes,
            drv.free_bytes,
        ) {
            return Some(info);
        }
    }
    None
}

pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut f =
        File::open(path).map_err(|e| FcError::Io(format!("读取 {} 失败: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 131_072];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| FcError::Io(format!("读取 {} 失败: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

pub fn validate_safe_filename(name: &str) -> Result<String> {
    let clean = name.trim();
    if clean.is_empty()
        || clean.contains('/')
        || clean.contains('\\')
        || clean.contains("..")
        || Path::new(clean)
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s != clean)
            .unwrap_or(true)
    {
        return Err(FcError::InvalidInput(format!(
            "非法文件名（禁止路径分隔符或路径穿越）: {name}"
        )));
    }
    let ext = Path::new(clean)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext != "bbl" && ext != "bfl" {
        return Err(FcError::InvalidInput(format!(
            "仅允许导出 .bbl/.bfl 日志文件: {name}"
        )));
    }
    Ok(clean.to_string())
}

fn normalize_path_key(p: &Path) -> String {
    let abs = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let mut s = abs
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .to_ascii_lowercase();
    while s.len() > 3 && (s.ends_with('\\') || s.ends_with('/')) {
        s.pop();
    }
    s
}

fn find_source_in_msc(drive_root: &Path, filename: &str) -> Option<PathBuf> {
    for dir in [drive_root.to_path_buf(), drive_root.join("LOGS")] {
        let p = dir.join(filename);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Copy checked `.bbl` files with overwrite protection, SHA-256 deduplication, timestamp rename,
/// and read-back dual SHA-256 disk integrity verification.
pub fn export_bbl_files(
    drive_root: &Path,
    filenames: &[String],
    dest_dir: &Path,
    msc_info: Option<&MscDriveInfo>,
) -> Result<ExportResult> {
    if !drive_root.is_dir() {
        return Err(FcError::Io("飞控 U 盘已断开或路径不存在".into()));
    }
    if !dest_dir.is_dir() {
        return Err(FcError::InvalidInput(format!(
            "导出目标文件夹不存在: {}",
            dest_dir.display()
        )));
    }

    let drive_key = normalize_path_key(drive_root);
    let dest_key = normalize_path_key(dest_dir);
    let drive_prefix = if drive_key.ends_with('\\') || drive_key.ends_with('/') {
        drive_key.clone()
    } else {
        format!("{drive_key}\\")
    };
    if dest_key == drive_key || dest_key.starts_with(&drive_prefix) {
        return Err(FcError::InvalidInput(
            "禁止把日志导回飞控 U 盘自身目录，请选择电脑本地文件夹".into(),
        ));
    }

    if filenames.is_empty() {
        return Err(FcError::InvalidInput(
            "请至少勾选 1 个有效的 .bbl 日志文件".into(),
        ));
    }

    let allowed_map: Option<HashMap<&str, &MscFileEntry>> = msc_info.map(|info| {
        info.files
            .iter()
            .map(|f| (f.name.as_str(), f))
            .collect::<HashMap<_, _>>()
    });

    let mut results = Vec::new();
    let mut copied_count = 0usize;
    let mut renamed_count = 0usize;
    let mut skipped_count = 0usize;

    for raw_name in filenames {
        let fn_clean = validate_safe_filename(raw_name)?;
        if let Some(ref amap) = allowed_map
            && !amap.contains_key(fn_clean.as_str())
        {
            return Err(FcError::InvalidInput(format!(
                "文件 {fn_clean} 不在有效黑匣子清单中"
            )));
        }
        let Some(src_path) = find_source_in_msc(drive_root, &fn_clean) else {
            return Err(FcError::Io(format!("在飞控 U 盘上找不到 {fn_clean}")));
        };
        if !is_blackbox_file_header(&src_path) {
            return Err(FcError::Io(format!(
                "源文件 {fn_clean} 不是有效的 Blackbox 日志"
            )));
        }

        let (has_header_ts, start_ts) = if let Some(entry) = allowed_map
            .as_ref()
            .and_then(|m| m.get(fn_clean.as_str()).copied())
        {
            (entry.has_header_ts, entry.start_ts)
        } else {
            let meta = read_bbl_quick_meta(&src_path);
            (
                meta.has_header_ts,
                (meta.start_ts > 0.0).then_some(meta.start_ts),
            )
        };

        let seq_id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = dest_dir.join(format!(".tmp_fc_{}_{}.part", std::process::id(), seq_id));

        let copy_res = (|| -> Result<ExportedFileResult> {
            let mut sf = File::open(&src_path)
                .map_err(|e| FcError::Io(format!("打开源文件 {fn_clean} 失败: {e}")))?;
            let mut tf = File::create(&tmp_path)
                .map_err(|e| FcError::Io(format!("创建临时文件失败: {e}")))?;
            let mut src_hasher = Sha256::new();
            let mut src_bytes = 0u64;
            let mut buf = [0u8; 131_072];
            loop {
                let n = sf
                    .read(&mut buf)
                    .map_err(|e| FcError::Io(format!("读取 {fn_clean} 失败: {e}")))?;
                if n == 0 {
                    break;
                }
                src_hasher.update(&buf[..n]);
                tf.write_all(&buf[..n])
                    .map_err(|e| FcError::Io(format!("写入临时文件失败: {e}")))?;
                src_bytes += n as u64;
            }
            tf.flush()
                .map_err(|e| FcError::Io(format!("刷新缓冲区失败: {e}")))?;
            tf.sync_all()
                .map_err(|e| FcError::Io(format!("落盘同步失败: {e}")))?;
            drop(tf);

            let src_sha = hex_lower(&src_hasher.finalize());
            // Read back the written temp file to guarantee bit-exact disk integrity
            let dst_sha = sha256_file_hex(&tmp_path)?;
            let dst_bytes = fs::metadata(&tmp_path)
                .map_err(|e| FcError::Io(format!("检查临时文件大小失败: {e}")))?
                .len();
            if dst_bytes != src_bytes || dst_sha != src_sha {
                return Err(FcError::Io(format!(
                    "{fn_clean} 拷贝完整性校验失败（SHA-256 不一致），已取消写入"
                )));
            }

            let target_path = dest_dir.join(&fn_clean);
            if !target_path.exists() {
                fs::rename(&tmp_path, &target_path)
                    .map_err(|e| FcError::Io(format!("移动文件到目标位置失败: {e}")))?;
                copied_count += 1;
                return Ok(ExportedFileResult {
                    source_name: fn_clean.clone(),
                    dest_name: fn_clean.clone(),
                    dest_path: target_path.to_string_lossy().to_string(),
                    size: dst_bytes,
                    sha256: dst_sha,
                    action: ExportAction::Copied,
                });
            }

            // Target exists: deduplicate identical content, rename with flight timestamp otherwise
            if fs::metadata(&target_path)
                .map(|m| m.len())
                .unwrap_or(u64::MAX)
                == dst_bytes
                && sha256_file_hex(&target_path)? == dst_sha
            {
                let _ = fs::remove_file(&tmp_path);
                skipped_count += 1;
                return Ok(ExportedFileResult {
                    source_name: fn_clean.clone(),
                    dest_name: fn_clean.clone(),
                    dest_path: target_path.to_string_lossy().to_string(),
                    size: dst_bytes,
                    sha256: dst_sha,
                    action: ExportAction::SkippedDuplicate,
                });
            }

            let stem = Path::new(&fn_clean)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&fn_clean);
            let ext = Path::new(&fn_clean)
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| format!(".{s}"))
                .unwrap_or_default();

            let ts_tag = if has_header_ts && let Some(ts) = start_ts {
                Local
                    .timestamp_opt(ts.floor() as i64, 0)
                    .single()
                    .map(|dt| dt.format("%Y%m%d_%H%M%S").to_string())
                    .unwrap_or_default()
            } else {
                String::new()
            };

            let mut cand_names = Vec::new();
            if !ts_tag.is_empty() {
                cand_names.push(format!("{stem}_{ts_tag}{ext}"));
                for seq in 2..100 {
                    cand_names.push(format!("{stem}_{ts_tag}_{seq:02}{ext}"));
                }
            } else {
                for seq in 2..200 {
                    cand_names.push(format!("{stem}_{seq:02}{ext}"));
                }
            }

            for cname in cand_names {
                let cpath = dest_dir.join(&cname);
                if !cpath.exists() {
                    fs::rename(&tmp_path, &cpath)
                        .map_err(|e| FcError::Io(format!("重命名保存文件失败: {e}")))?;
                    renamed_count += 1;
                    return Ok(ExportedFileResult {
                        source_name: fn_clean.clone(),
                        dest_name: cname,
                        dest_path: cpath.to_string_lossy().to_string(),
                        size: dst_bytes,
                        sha256: dst_sha,
                        action: ExportAction::RenamedCopied,
                    });
                }
                if fs::metadata(&cpath).map(|m| m.len()).unwrap_or(u64::MAX) == dst_bytes
                    && sha256_file_hex(&cpath)? == dst_sha
                {
                    let _ = fs::remove_file(&tmp_path);
                    skipped_count += 1;
                    return Ok(ExportedFileResult {
                        source_name: fn_clean.clone(),
                        dest_name: cname,
                        dest_path: cpath.to_string_lossy().to_string(),
                        size: dst_bytes,
                        sha256: dst_sha,
                        action: ExportAction::SkippedDuplicate,
                    });
                }
            }

            Err(FcError::Io(format!("无法为 {fn_clean} 生成唯一导出文件名")))
        })();

        match copy_res {
            Ok(item) => results.push(item),
            Err(e) => {
                if tmp_path.exists() {
                    let _ = fs::remove_file(&tmp_path);
                }
                return Err(e);
            }
        }
    }

    let abs_dest = fs::canonicalize(dest_dir)
        .unwrap_or_else(|_| dest_dir.to_path_buf())
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .to_string();

    Ok(ExportResult {
        ok: true,
        dest_dir: abs_dest,
        copied_count,
        renamed_count,
        skipped_count,
        verified_count: results.len(),
        files: results,
    })
}

pub fn extract_drive_letter(drive_root: &str) -> Option<String> {
    let trimmed = drive_root.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        Some((bytes[0] as char).to_ascii_uppercase().to_string())
    } else {
        None
    }
}

pub fn eject_msc_drive(
    backend: &dyn MscBackend,
    drive_root: &str,
    retry_count: usize,
    retry_delay: Duration,
) -> Result<EjectResult> {
    let trimmed = drive_root.trim();
    if trimmed.is_empty() {
        return Err(FcError::InvalidInput("请提供有效的飞控 U 盘路径".into()));
    }
    let letter = extract_drive_letter(trimmed).unwrap_or_else(|| trimmed.to_string());
    backend.eject_volume(&letter, retry_count.max(1), retry_delay)?;
    Ok(EjectResult {
        ok: true,
        ejected: true,
        drive: trimmed.to_string(),
        hint: "飞控 U 盘已安全弹出。若 3 秒内未自动切换回飞控串口模式，请物理拔插一次 USB 数据线。"
            .into(),
    })
}

/// Core 3-retry volume lock / dismount / eject sequence, separated for pure-Mock testing.
pub fn run_lock_dismount_eject_sequence<FLock, FDismount, FRemoval, FEject>(
    retry_count: usize,
    retry_delay: Duration,
    mut lock_fn: FLock,
    mut dismount_fn: FDismount,
    mut allow_removal_fn: FRemoval,
    mut eject_fn: FEject,
) -> Result<()>
where
    FLock: FnMut() -> bool,
    FDismount: FnMut(),
    FRemoval: FnMut(),
    FEject: FnMut() -> std::result::Result<(), u32>,
{
    let attempts = retry_count.max(1);
    let mut locked = false;
    for attempt in 0..attempts {
        if lock_fn() {
            locked = true;
            break;
        }
        if attempt + 1 < attempts && !retry_delay.is_zero() {
            std::thread::sleep(retry_delay);
        }
    }
    if !locked {
        return Err(FcError::Io(
            "无法锁定飞控 U 盘（可能正被资源管理器或杀毒软件占用，请关闭该盘符窗口后重试，或在 Windows 右下角安全弹出）"
                .into(),
        ));
    }
    dismount_fn();
    allow_removal_fn();
    eject_fn().map_err(|err| {
        FcError::Io(format!(
            "发送安全弹出指令失败 (WinError {err})，请关闭相关窗口或从系统托盘弹出"
        ))
    })
}

// ---------------------------------------------------------------------------
// Win32 Native Implementation (only invoked on explicit user click in GUI)
// ---------------------------------------------------------------------------

#[cfg(windows)]
pub mod win32 {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;
    use std::time::Duration;

    use windows_sys::Win32::Foundation::{
        CloseHandle, GENERIC_READ, GENERIC_WRITE, GetLastError, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, GetDiskFreeSpaceExW, GetDriveTypeW,
        GetLogicalDrives, GetVolumeInformationW, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::IO::DeviceIoControl;
    use windows_sys::Win32::System::Ioctl::{
        FSCTL_DISMOUNT_VOLUME, FSCTL_LOCK_VOLUME, IOCTL_STORAGE_EJECT_MEDIA,
        IOCTL_STORAGE_MEDIA_REMOVAL,
    };

    use super::{MscBackend, RemovableDriveInfo, run_lock_dismount_eject_sequence};
    use crate::error::{FcError, Result};

    const DRIVE_REMOVABLE: u32 = 2;

    fn to_wide_null(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(Some(0)).collect()
    }

    fn wide_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    pub struct Win32MscBackend;

    impl MscBackend for Win32MscBackend {
        fn list_removable_drives(&self) -> Vec<RemovableDriveInfo> {
            // SAFETY: GetLogicalDrives takes no parameters.
            let mask = unsafe { GetLogicalDrives() };
            let mut drives = Vec::new();
            for idx in 0..26u32 {
                if (mask & (1u32 << idx)) == 0 {
                    continue;
                }
                let letter = (b'A' + idx as u8) as char;
                let root = format!("{letter}:\\");
                let wroot = to_wide_null(&root);
                // SAFETY: null-terminated wide path.
                let dtype = unsafe { GetDriveTypeW(wroot.as_ptr()) };
                if dtype != DRIVE_REMOVABLE {
                    continue;
                }
                let mut vol_buf = vec![0u16; 260];
                let mut fs_buf = vec![0u16; 64];
                let mut serial: u32 = 0;
                let mut max_len: u32 = 0;
                let mut flags: u32 = 0;
                // SAFETY: properly sized buffers and out pointers.
                let ok = unsafe {
                    GetVolumeInformationW(
                        wroot.as_ptr(),
                        vol_buf.as_mut_ptr(),
                        vol_buf.len() as u32,
                        &mut serial,
                        &mut max_len,
                        &mut flags,
                        fs_buf.as_mut_ptr(),
                        fs_buf.len() as u32,
                    )
                };
                if ok == 0 {
                    continue;
                }
                let mut free_avail: u64 = 0;
                let mut total_b: u64 = 0;
                let mut free_b: u64 = 0;
                // SAFETY: valid wide root and u64 out pointers.
                unsafe {
                    GetDiskFreeSpaceExW(wroot.as_ptr(), &mut free_avail, &mut total_b, &mut free_b);
                }
                drives.push(RemovableDriveInfo {
                    root,
                    label: wide_to_string(&vol_buf).trim().to_string(),
                    total_bytes: total_b,
                    free_bytes: free_b,
                });
            }
            drives
        }

        fn eject_volume(
            &self,
            drive_letter: &str,
            retry_count: usize,
            retry_delay: Duration,
        ) -> Result<()> {
            let letter = drive_letter
                .trim()
                .chars()
                .next()
                .filter(|c| c.is_ascii_alphabetic())
                .ok_or_else(|| {
                    FcError::InvalidInput(format!("无效的 Windows 盘符: {drive_letter}"))
                })?
                .to_ascii_uppercase();
            let vol_path = to_wide_null(&format!(r"\\.\{letter}:"));
            // SAFETY: opening volume device path for lock/dismount/eject.
            let h = unsafe {
                CreateFileW(
                    vol_path.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    ptr::null(),
                    OPEN_EXISTING,
                    0,
                    ptr::null_mut(),
                )
            };
            if h.is_null() || h == INVALID_HANDLE_VALUE {
                // SAFETY: GetLastError has no preconditions.
                let err = unsafe { GetLastError() };
                return Err(FcError::Io(format!(
                    "无法打开飞控 U 盘卷句柄 (WinError {err})"
                )));
            }

            let res = run_lock_dismount_eject_sequence(
                retry_count,
                retry_delay,
                || {
                    let mut dummy: u32 = 0;
                    // SAFETY: valid volume handle.
                    unsafe {
                        DeviceIoControl(
                            h,
                            FSCTL_LOCK_VOLUME,
                            ptr::null(),
                            0,
                            ptr::null_mut(),
                            0,
                            &mut dummy,
                            ptr::null_mut(),
                        ) != 0
                    }
                },
                || {
                    let mut dummy: u32 = 0;
                    // SAFETY: valid locked volume handle.
                    unsafe {
                        DeviceIoControl(
                            h,
                            FSCTL_DISMOUNT_VOLUME,
                            ptr::null(),
                            0,
                            ptr::null_mut(),
                            0,
                            &mut dummy,
                            ptr::null_mut(),
                        );
                    }
                },
                || {
                    let mut dummy: u32 = 0;
                    let prevent: u8 = 0;
                    // SAFETY: valid volume handle and 1-byte PREVENT_MEDIA_REMOVAL struct.
                    unsafe {
                        DeviceIoControl(
                            h,
                            IOCTL_STORAGE_MEDIA_REMOVAL,
                            (&prevent as *const u8).cast(),
                            1,
                            ptr::null_mut(),
                            0,
                            &mut dummy,
                            ptr::null_mut(),
                        );
                    }
                },
                || {
                    let mut dummy: u32 = 0;
                    // SAFETY: valid volume handle.
                    let ok = unsafe {
                        DeviceIoControl(
                            h,
                            IOCTL_STORAGE_EJECT_MEDIA,
                            ptr::null(),
                            0,
                            ptr::null_mut(),
                            0,
                            &mut dummy,
                            ptr::null_mut(),
                        )
                    };
                    if ok != 0 {
                        Ok(())
                    } else {
                        // SAFETY: GetLastError has no preconditions.
                        Err(unsafe { GetLastError() })
                    }
                },
            );

            // SAFETY: handle opened above and closed exactly once.
            unsafe {
                CloseHandle(h);
            }
            res
        }
    }
}
