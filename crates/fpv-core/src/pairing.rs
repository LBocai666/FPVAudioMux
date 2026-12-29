//! DJI 4 GB split video auto-grouping + Hungarian O(N^3) globally optimal pairing
//! + folder scanner for batch flight footage processing.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::bbl_parser::{BblQuickMeta, read_bbl_quick_meta};
use crate::error::{FpvError, Result};
use crate::flylog::{FlylogQuickMeta, parse_flylog_filename_ts, read_flylog_quick_meta};
use crate::mp4_probe::{
    VideoInfo, parse_dji_filename_seq, parse_dji_filename_ts, probe_video_info,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoGroup {
    pub path: String,
    pub paths: Vec<String>,
    pub segments: Vec<VideoInfo>,
    pub is_merged: bool,
    pub name: String,
    pub size: u64,
    pub duration_s: f64,
    pub width: u32,
    pub height: u32,
    pub codec: String,
    pub fps: f64,
    pub has_djmd: bool,
    pub has_audio: bool,
    pub start_ts: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkippedEntry {
    pub name: String,
    pub size: Option<u64>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkippedSummary {
    pub videos: Vec<SkippedEntry>,
    pub bbls: Vec<SkippedEntry>,
    pub logs: Vec<SkippedEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchPair {
    pub video: VideoGroup,
    pub bbl: Option<BblQuickMeta>,
    pub log: Option<FlylogQuickMeta>,
    pub bbl_confident: bool,
    pub log_confident: bool,
    #[serde(default)]
    pub bbl_gyro_corr: Option<f64>,
    #[serde(default)]
    pub log_gyro_corr: Option<f64>,
    pub checked: bool,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FolderScanResult {
    pub folder: String,
    #[serde(default)]
    pub bbl_folder: Option<String>,
    #[serde(default)]
    pub log_folder: Option<String>,
    pub pairs: Vec<BatchPair>,
    pub all_videos: Vec<VideoGroup>,
    pub all_bbls: Vec<BblQuickMeta>,
    pub all_logs: Vec<FlylogQuickMeta>,
    pub skipped: SkippedSummary,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirContentKind {
    pub has_o4_videos: bool,
    pub valid_bbl_count: usize,
    pub valid_log_count: usize,
}

pub fn is_dji_split_continuation(prev_v: &VideoInfo, curr_v: &VideoInfo) -> bool {
    if prev_v.has_audio || curr_v.has_audio {
        return false;
    }
    if prev_v.width != curr_v.width
        || prev_v.height != curr_v.height
        || prev_v.codec != curr_v.codec
    {
        return false;
    }
    if (prev_v.fps - curr_v.fps).abs() > 0.15 {
        return false;
    }
    if prev_v.size < 3_000_000_000 {
        return false;
    }
    if let (Some(sp), Some(sc)) = (
        parse_dji_filename_seq(&prev_v.name),
        parse_dji_filename_seq(&curr_v.name),
    ) && sc != sp + 1
    {
        return false;
    }
    let (Some(ts_prev), Some(ts_curr)) = (
        parse_dji_filename_ts(&prev_v.name),
        parse_dji_filename_ts(&curr_v.name),
    ) else {
        return false;
    };
    let expected_next = ts_prev + prev_v.duration_s;
    let gap = ts_curr - expected_next;
    (-5.0..=10.0).contains(&gap)
}

pub fn build_video_group(segs: Vec<VideoInfo>) -> VideoGroup {
    if segs.len() == 1 {
        let v = segs[0].clone();
        return VideoGroup {
            path: v.path.clone(),
            paths: vec![v.path.clone()],
            segments: vec![v.clone()],
            is_merged: false,
            name: v.name,
            size: v.size,
            duration_s: v.duration_s,
            width: v.width,
            height: v.height,
            codec: v.codec,
            fps: v.fps,
            has_djmd: v.has_djmd,
            has_audio: v.has_audio,
            start_ts: v.start_ts,
        };
    }
    let first = &segs[0];
    let tail_tags: Vec<String> = segs[1..]
        .iter()
        .map(|s| {
            parse_dji_filename_seq(&s.name)
                .map(|seq| format!("_{seq:04}"))
                .unwrap_or_else(|| s.name.clone())
        })
        .collect();
    let stem0 = Path::new(&first.name)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| first.name.clone());
    let display_name = format!("{stem0} + {} ({}段合并)", tail_tags.join(" + "), segs.len());
    let total_size: u64 = segs.iter().map(|s| s.size).sum();
    let total_dur: f64 = segs.iter().map(|s| s.duration_s).sum();
    let all_djmd = segs.iter().all(|s| s.has_djmd);
    let any_audio = segs.iter().any(|s| s.has_audio);

    VideoGroup {
        path: first.path.clone(),
        paths: segs.iter().map(|s| s.path.clone()).collect(),
        is_merged: true,
        name: display_name,
        size: total_size,
        duration_s: (total_dur * 1000.0).round() / 1000.0,
        width: first.width,
        height: first.height,
        codec: first.codec.clone(),
        fps: first.fps,
        has_djmd: all_djmd,
        has_audio: any_audio,
        start_ts: first.start_ts,
        segments: segs,
    }
}

pub fn group_split_dji_videos(mut raw_videos: Vec<VideoInfo>) -> Vec<VideoGroup> {
    if raw_videos.is_empty() {
        return Vec::new();
    }
    raw_videos.sort_by(|a, b| {
        let ta = parse_dji_filename_ts(&a.name).unwrap_or(a.start_ts);
        let tb = parse_dji_filename_ts(&b.name).unwrap_or(b.start_ts);
        ta.total_cmp(&tb)
            .then_with(|| {
                parse_dji_filename_seq(&a.name)
                    .unwrap_or(0)
                    .cmp(&parse_dji_filename_seq(&b.name).unwrap_or(0))
            })
            .then_with(|| {
                a.name
                    .to_ascii_lowercase()
                    .cmp(&b.name.to_ascii_lowercase())
            })
    });

    let mut groups: Vec<Vec<VideoInfo>> = Vec::new();
    for v in raw_videos {
        if let Some(last_g) = groups.last_mut()
            && is_dji_split_continuation(last_g.last().unwrap(), &v)
        {
            last_g.push(v);
            continue;
        }
        groups.push(vec![v]);
    }
    groups.into_iter().map(build_video_group).collect()
}

/// Pure-Rust O(N^3) Hungarian algorithm for minimum-cost rectangular assignment (`n_rows <= n_cols`).
pub fn hungarian_min_cost(cost: &[Vec<f64>]) -> Vec<usize> {
    let n_rows = cost.len();
    if n_rows == 0 {
        return Vec::new();
    }
    let n_cols = cost[0].len();
    let mut u = vec![0.0f64; n_rows + 1];
    let mut v = vec![0.0f64; n_cols + 1];
    let mut p = vec![0usize; n_cols + 1];
    let mut way = vec![0usize; n_cols + 1];

    for i in 1..=n_rows {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n_cols + 1];
        let mut used = vec![false; n_cols + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            let row_i0 = &cost[i0 - 1];
            for j in 1..=n_cols {
                if !used[j] {
                    let cur = row_i0[j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n_cols {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut row_to_col = vec![0usize; n_rows];
    for j in 1..=n_cols {
        if p[j] != 0 {
            row_to_col[p[j] - 1] = j - 1;
        }
    }
    row_to_col
}

pub trait PairCandidate {
    fn duration_s(&self) -> Option<f64>;
    fn start_ts(&self) -> f64;
    fn has_reliable_ts(&self) -> bool;
}

impl PairCandidate for BblQuickMeta {
    fn duration_s(&self) -> Option<f64> {
        self.duration_s
    }
    fn start_ts(&self) -> f64 {
        self.start_ts
    }
    fn has_reliable_ts(&self) -> bool {
        self.has_header_ts
    }
}

impl PairCandidate for FlylogQuickMeta {
    fn duration_s(&self) -> Option<f64> {
        self.duration_s
    }
    fn start_ts(&self) -> f64 {
        self.start_ts
    }
    fn has_reliable_ts(&self) -> bool {
        parse_flylog_filename_ts(&self.name).is_some()
    }
}

#[derive(Debug, Clone)]
pub struct PairMatch<T> {
    pub candidate: T,
    pub dur_diff: f64,
    pub ts_diff: f64,
    pub confident: bool,
}

/// Globally optimal bipartite matching via Hungarian algorithm with per-video unmatched dummy slots.
pub fn pair_globally_optimal<T: PairCandidate + Clone>(
    videos: &[VideoGroup],
    candidates: &[T],
    max_dur_diff: f64,
) -> HashMap<usize, PairMatch<T>> {
    let n_v = videos.len();
    let n_c = candidates.len();
    if n_v == 0 || n_c == 0 {
        return HashMap::new();
    }

    const UNMATCHED_COST: f64 = 15_000.0;
    const FORBIDDEN_COST: f64 = 1e8;

    let n_cols = n_c + n_v;
    let mut cost_mat = vec![vec![FORBIDDEN_COST; n_cols]; n_v];
    let mut meta_mat: HashMap<(usize, usize), (f64, f64)> = HashMap::new();

    for (vi, v) in videos.iter().enumerate() {
        let v_dur = v.duration_s.max(0.5);
        let v_ts = v.start_ts;
        cost_mat[vi][n_c + vi] = UNMATCHED_COST;

        for (ci, c) in candidates.iter().enumerate() {
            let ts_diff = (c.start_ts() - v_ts).abs();
            let reliable_ts = c.has_reliable_ts();
            let (dur_diff, score) = match c.duration_s() {
                None => {
                    if !reliable_ts || ts_diff > 120.0 {
                        continue;
                    }
                    (999.0, 12_000.0 + ts_diff * 5.0)
                }
                Some(cdur) => {
                    let dd = (cdur - v_dur).abs();
                    let cov_ratio = cdur.min(v_dur) / v_dur;
                    if dd > max_dur_diff
                        && !(reliable_ts && cdur < v_dur && ts_diff <= 90.0 && cov_ratio >= 0.5)
                    {
                        continue;
                    }
                    let ts_term = if reliable_ts {
                        ts_diff.min(3600.0) * 0.05
                    } else {
                        0.0
                    };
                    let sc = dd * 12.0 + dd * dd * 0.4 + ts_term + (1.0 - cov_ratio) * 180.0;
                    (dd, sc)
                }
            };
            if score < UNMATCHED_COST {
                cost_mat[vi][ci] = score;
                meta_mat.insert((vi, ci), (dur_diff, ts_diff));
            }
        }
    }

    let assignment = hungarian_min_cost(&cost_mat);
    let mut assigned = HashMap::new();
    for (vi, &col_idx) in assignment.iter().enumerate() {
        if col_idx < n_c
            && let Some(&(dur_diff, ts_diff)) = meta_mat.get(&(vi, col_idx))
        {
            let mut row_scores: Vec<f64> = cost_mat[vi][..n_c]
                .iter()
                .copied()
                .filter(|&s| s < UNMATCHED_COST)
                .collect();
            row_scores.sort_by(|a, b| a.total_cmp(b));
            let best_s = cost_mat[vi][col_idx];
            let second_s = row_scores.get(1).copied().unwrap_or(UNMATCHED_COST);
            let tie_close = (second_s - best_s) < 12.0;
            let ambiguous = if candidates[col_idx].has_reliable_ts() {
                dur_diff > 3.0 && tie_close
            } else {
                tie_close
            };
            let confident = dur_diff < 999.0 && !ambiguous;
            assigned.insert(
                vi,
                PairMatch {
                    candidate: candidates[col_idx].clone(),
                    dur_diff,
                    ts_diff,
                    confident,
                },
            );
        }
    }
    assigned
}

fn norm_path_key(p: &Path) -> String {
    let abs = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let s = abs.to_string_lossy();
    let trimmed = s.trim();
    let bytes = trimmed.as_bytes();
    let clean = if bytes.len() >= 8
        && bytes.starts_with(br"\\?\")
        && bytes[4..8].eq_ignore_ascii_case(br"unc\")
    {
        format!(r"\\{}", &trimmed[8..])
    } else if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        trimmed.to_string()
    };
    clean.to_ascii_lowercase()
}

pub fn same_dir_ci(a: &Path, b: &Path) -> bool {
    norm_path_key(a) == norm_path_key(b)
}

fn is_ignored_scan_dir(name_low: &str) -> bool {
    name_low.starts_with('.')
        || name_low == "output_video"
        || name_low == "output_audio"
        || name_low == "system volume information"
        || name_low == "$recycle.bin"
}

fn is_muxed_output_filename(name_low: &str) -> bool {
    name_low.ends_with("_audio.mp4")
        || name_low.ends_with("_bbl_audio.mp4")
        || name_low.ends_with("_log_audio.mp4")
        || name_low.ends_with("_wav_audio.mp4")
}

fn walk_dir_bounded(
    dir: &Path,
    depth: usize,
    max_depth: usize,
    seen_files: &mut HashSet<String>,
    seen_dirs: &mut HashSet<String>,
    out: &mut Vec<PathBuf>,
) -> Result<()> {
    let dir_key = norm_path_key(dir);
    if !seen_dirs.insert(dir_key) {
        return Ok(());
    }
    let read_res = fs::read_dir(dir);
    let dir_iter = match read_res {
        Ok(it) => it,
        Err(e) => {
            if depth == 0 {
                return Err(e.into());
            }
            return Ok(());
        }
    };
    let mut entries: Vec<_> = dir_iter.filter_map(std::result::Result::ok).collect();
    entries.sort_by_key(|e| e.file_name().to_string_lossy().to_ascii_lowercase());

    for ent in entries {
        let p = ent.path();
        let name_low = ent.file_name().to_string_lossy().to_ascii_lowercase();
        if p.is_file() {
            let fk = norm_path_key(&p);
            if seen_files.insert(fk) {
                out.push(p);
            }
        } else if p.is_dir() && depth < max_depth && !is_ignored_scan_dir(&name_low) {
            walk_dir_bounded(&p, depth + 1, max_depth, seen_files, seen_dirs, out)?;
        }
    }
    Ok(())
}

pub fn collect_files_bounded(folder: &Path, max_depth: usize) -> Result<Vec<PathBuf>> {
    if !folder.is_dir() {
        return Err(FpvError::InvalidArgument(format!(
            "文件夹不存在: {}",
            folder.display()
        )));
    }
    let mut out = Vec::new();
    let mut seen_files = HashSet::new();
    let mut seen_dirs = HashSet::new();
    walk_dir_bounded(
        folder,
        0,
        max_depth,
        &mut seen_files,
        &mut seen_dirs,
        &mut out,
    )?;
    Ok(out)
}

fn scan_videos_in_files(files: &[PathBuf]) -> (Vec<VideoInfo>, Vec<SkippedEntry>) {
    let mut raw_videos = Vec::new();
    let mut skipped_videos = Vec::new();
    for p in files {
        let ext = p
            .extension()
            .map(|s| s.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if ext != "mp4" && ext != "mov" {
            continue;
        }
        let name = p
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let low = name.to_ascii_lowercase();
        if is_muxed_output_filename(&low) {
            skipped_videos.push(SkippedEntry {
                name,
                size: None,
                reason: "已合成的带声文件".to_string(),
            });
            continue;
        }
        match probe_video_info(p) {
            Ok(vi) => {
                if !vi.has_djmd {
                    skipped_videos.push(SkippedEntry {
                        name,
                        size: Some(vi.size),
                        reason: "无 DJI djmd 陀螺仪轨（如眼镜录屏）".to_string(),
                    });
                } else if vi.has_audio {
                    skipped_videos.push(SkippedEntry {
                        name,
                        size: Some(vi.size),
                        reason: "已包含音轨（非天空端无声原片）".to_string(),
                    });
                } else {
                    raw_videos.push(vi);
                }
            }
            Err(e) => {
                skipped_videos.push(SkippedEntry {
                    name,
                    size: None,
                    reason: format!("探测失败: {e}"),
                });
            }
        }
    }
    (raw_videos, skipped_videos)
}

fn scan_bbls_in_files(files: &[PathBuf]) -> (Vec<BblQuickMeta>, Vec<SkippedEntry>) {
    let mut bbls = Vec::new();
    let mut skipped_bbls = Vec::new();
    for p in files {
        let ext = p
            .extension()
            .map(|s| s.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if ext != "bbl" && ext != "bfl" {
            continue;
        }
        let bm = read_bbl_quick_meta(p);
        if bm.valid {
            bbls.push(bm);
        } else {
            skipped_bbls.push(SkippedEntry {
                name: bm.name,
                size: Some(bm.size),
                reason: bm.reason,
            });
        }
    }
    (bbls, skipped_bbls)
}

fn scan_logs_in_files(files: &[PathBuf]) -> (Vec<FlylogQuickMeta>, Vec<SkippedEntry>) {
    let mut logs = Vec::new();
    let mut skipped_logs = Vec::new();
    for p in files {
        let ext = p
            .extension()
            .map(|s| s.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if ext != "log" {
            continue;
        }
        let lm = read_flylog_quick_meta(p);
        if lm.valid {
            logs.push(lm);
        } else {
            skipped_logs.push(SkippedEntry {
                name: lm.name,
                size: Some(lm.size),
                reason: lm.reason,
            });
        }
    }
    (logs, skipped_logs)
}

pub fn scan_bbls_in_dir(dir: &Path) -> Result<(Vec<BblQuickMeta>, Vec<SkippedEntry>)> {
    if !dir.is_dir() {
        return Err(FpvError::InvalidArgument(format!(
            "BBL 目录不存在: {}",
            dir.display()
        )));
    }
    let files = collect_files_bounded(dir, 2)?;
    Ok(scan_bbls_in_files(&files))
}

pub fn scan_logs_in_dir(dir: &Path) -> Result<(Vec<FlylogQuickMeta>, Vec<SkippedEntry>)> {
    if !dir.is_dir() {
        return Err(FpvError::InvalidArgument(format!(
            "LOG 目录不存在: {}",
            dir.display()
        )));
    }
    let files = collect_files_bounded(dir, 2)?;
    Ok(scan_logs_in_files(&files))
}

/// Inspect up to depth 2 to classify whether a folder contains valid silent DJI O4原片, `.bbl`, or `.log`.
pub fn inspect_dir_content_kind(dir: &Path) -> Result<DirContentKind> {
    if !dir.is_dir() {
        return Err(FpvError::InvalidArgument(format!(
            "文件夹不存在: {}",
            dir.display()
        )));
    }
    let files = collect_files_bounded(dir, 2)?;
    let mut kind = DirContentKind::default();
    for p in files {
        let ext = p
            .extension()
            .map(|s| s.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if ext == "mp4" || ext == "mov" {
            if kind.has_o4_videos {
                continue;
            }
            let low = p
                .file_name()
                .map(|s| s.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if is_muxed_output_filename(&low) {
                continue;
            }
            if let Ok(vi) = probe_video_info(&p)
                && vi.has_djmd
                && !vi.has_audio
            {
                kind.has_o4_videos = true;
            }
        } else if ext == "bbl" || ext == "bfl" {
            if read_bbl_quick_meta(&p).valid {
                kind.valid_bbl_count += 1;
            }
        } else if ext == "log" && read_flylog_quick_meta(&p).valid {
            kind.valid_log_count += 1;
        }
    }
    Ok(kind)
}

pub fn scan_dirs_and_pair(
    video_dir: &Path,
    bbl_dir: Option<&Path>,
    log_dir: Option<&Path>,
) -> Result<FolderScanResult> {
    if !video_dir.is_dir() {
        return Err(FpvError::InvalidArgument(format!(
            "视频目录不存在: {}",
            video_dir.display()
        )));
    }
    if let Some(bd) = bbl_dir
        && !bd.is_dir()
    {
        return Err(FpvError::InvalidArgument(format!(
            "BBL 目录不存在: {}",
            bd.display()
        )));
    }
    if let Some(ld) = log_dir
        && !ld.is_dir()
    {
        return Err(FpvError::InvalidArgument(format!(
            "LOG 目录不存在: {}",
            ld.display()
        )));
    }

    let eff_bbl_dir = bbl_dir.filter(|d| !same_dir_ci(d, video_dir));
    let eff_log_dir = log_dir.filter(|d| !same_dir_ci(d, video_dir));

    let mut dir_files_cache: HashMap<String, Vec<PathBuf>> = HashMap::new();
    let video_key = norm_path_key(video_dir);
    dir_files_cache.insert(video_key.clone(), collect_files_bounded(video_dir, 2)?);

    let bbl_target = eff_bbl_dir.unwrap_or(video_dir);
    let bbl_key = norm_path_key(bbl_target);
    if !dir_files_cache.contains_key(&bbl_key) {
        dir_files_cache.insert(bbl_key.clone(), collect_files_bounded(bbl_target, 2)?);
    }

    let log_target = eff_log_dir.unwrap_or(video_dir);
    let log_key = norm_path_key(log_target);
    if !dir_files_cache.contains_key(&log_key) {
        dir_files_cache.insert(log_key.clone(), collect_files_bounded(log_target, 2)?);
    }

    let (raw_videos, skipped_videos) = scan_videos_in_files(&dir_files_cache[&video_key]);
    let (bbls, skipped_bbls) = scan_bbls_in_files(&dir_files_cache[&bbl_key]);
    let (logs, skipped_logs) = scan_logs_in_files(&dir_files_cache[&log_key]);

    let videos = group_split_dji_videos(raw_videos);
    let bbl_map = pair_globally_optimal(&videos, &bbls, 20.0);
    let log_map = pair_globally_optimal(&videos, &logs, 20.0);

    let mut pairs = Vec::with_capacity(videos.len());
    for (vi_idx, v) in videos.iter().enumerate() {
        let b_hit = bbl_map.get(&vi_idx);
        let l_hit = log_map.get(&vi_idx);
        let mut note_parts = Vec::new();
        if v.is_merged {
            note_parts.push(format!("自动合并 {} 段", v.segments.len()));
        }
        if let Some(bh) = b_hit {
            if bh.dur_diff >= 999.0 {
                note_parts.push("BBL 时长未知(待核对)".to_string());
            } else if bh.confident {
                note_parts.push(format!("BBL 时长差 {:.2}s", bh.dur_diff));
            } else {
                note_parts.push(format!("BBL 时长差 {:.2}s 待确认", bh.dur_diff));
            }
        }
        if let Some(lh) = l_hit {
            if lh.dur_diff >= 999.0 {
                note_parts.push("LOG 时长未知(待核对)".to_string());
            } else if lh.confident {
                note_parts.push(format!("LOG 时长差 {:.2}s", lh.dur_diff));
            } else {
                note_parts.push(format!("LOG 时长差 {:.2}s 待确认", lh.dur_diff));
            }
        }
        let b_conf = b_hit.is_some_and(|h| h.confident);
        let l_conf = l_hit.is_some_and(|h| h.confident);
        pairs.push(BatchPair {
            video: v.clone(),
            bbl: b_hit.map(|h| h.candidate.clone()),
            log: l_hit.map(|h| h.candidate.clone()),
            bbl_confident: b_conf,
            log_confident: l_conf,
            bbl_gyro_corr: None,
            log_gyro_corr: None,
            checked: b_conf || l_conf,
            note: if note_parts.is_empty() {
                "未匹配到有效日志".to_string()
            } else {
                note_parts.join(" · ")
            },
        });
    }

    Ok(FolderScanResult {
        folder: video_dir.display().to_string(),
        bbl_folder: eff_bbl_dir.map(|p| p.display().to_string()),
        log_folder: eff_log_dir.map(|p| p.display().to_string()),
        pairs,
        all_videos: videos,
        all_bbls: bbls,
        all_logs: logs,
        skipped: SkippedSummary {
            videos: skipped_videos,
            bbls: skipped_bbls,
            logs: skipped_logs,
        },
    })
}

pub fn scan_folder_and_pair<P: AsRef<Path>>(folder: P) -> Result<FolderScanResult> {
    scan_dirs_and_pair(folder.as_ref(), None, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hungarian_matches_bruteforce_global_optimum() {
        let mat = vec![
            vec![12.3, 45.1, 8.7, 22.4, 31.0],
            vec![19.5, 6.2, 41.3, 15.8, 9.1],
            vec![7.4, 28.9, 11.2, 3.5, 44.0],
            vec![33.1, 14.7, 5.9, 27.6, 18.2],
        ];
        let ass = hungarian_min_cost(&mat);
        let h_cost: f64 = (0..4).map(|i| mat[i][ass[i]]).sum();

        // Brute-force all 5*4*3*2 = 120 injective assignments
        let mut bf = f64::INFINITY;
        for c0 in 0..5 {
            for c1 in 0..5 {
                if c1 == c0 {
                    continue;
                }
                for c2 in 0..5 {
                    if c2 == c0 || c2 == c1 {
                        continue;
                    }
                    for c3 in 0..5 {
                        if c3 == c0 || c3 == c1 || c3 == c2 {
                            continue;
                        }
                        let s = mat[0][c0] + mat[1][c1] + mat[2][c2] + mat[3][c3];
                        if s < bf {
                            bf = s;
                        }
                    }
                }
            }
        }
        assert!((h_cost - bf).abs() < 1e-9, "h={h_cost} bf={bf}");
    }

    fn pack_test_box(typ: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let sz = (payload.len() + 8) as u32;
        let mut out = Vec::with_capacity(sz as usize);
        out.extend_from_slice(&sz.to_be_bytes());
        out.extend_from_slice(typ);
        out.extend_from_slice(payload);
        out
    }

    fn write_test_mp4(path: &Path, has_djmd: bool, has_audio: bool, dur_s: f64) {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).unwrap();
        }
        let ftyp = pack_test_box(b"ftyp", b"isom\0\0\x02\0isommp41");
        let mdat = pack_test_box(b"mdat", &[0xA5u8; 64]);
        let ts = 60_000u32;
        let dur_units = (dur_s * f64::from(ts)).round() as u32;

        let mut mvhd_pl = vec![0u8; 100];
        mvhd_pl[12..16].copy_from_slice(&ts.to_be_bytes());
        mvhd_pl[16..20].copy_from_slice(&dur_units.to_be_bytes());
        mvhd_pl[96..100].copy_from_slice(&4u32.to_be_bytes());

        let make_trak = |tid: u32, hdlr: &[u8; 4], fcc: &[u8; 4]| -> Vec<u8> {
            let mut tkhd_pl = vec![0u8; 84];
            tkhd_pl[12..16].copy_from_slice(&tid.to_be_bytes());
            tkhd_pl[20..24].copy_from_slice(&dur_units.to_be_bytes());
            let mut mdhd_pl = vec![0u8; 24];
            mdhd_pl[12..16].copy_from_slice(&ts.to_be_bytes());
            mdhd_pl[16..20].copy_from_slice(&dur_units.to_be_bytes());
            let mut hdlr_pl = vec![0u8; 25];
            hdlr_pl[8..12].copy_from_slice(hdlr);

            let entry_len = if hdlr == b"vide" { 44usize } else { 16usize };
            let mut stsd_pl = vec![0u8; 8 + entry_len];
            stsd_pl[4..8].copy_from_slice(&1u32.to_be_bytes());
            stsd_pl[8..12].copy_from_slice(&(entry_len as u32).to_be_bytes());
            stsd_pl[12..16].copy_from_slice(fcc);
            if hdlr == b"vide" {
                stsd_pl[40..42].copy_from_slice(&3840u16.to_be_bytes());
                stsd_pl[42..44].copy_from_slice(&2880u16.to_be_bytes());
            }

            let mut stts_pl = vec![0u8; 16];
            stts_pl[4..8].copy_from_slice(&1u32.to_be_bytes());
            stts_pl[8..12].copy_from_slice(&60u32.to_be_bytes());
            stts_pl[12..16].copy_from_slice(&1001u32.to_be_bytes());

            let stbl = pack_test_box(
                b"stbl",
                &[
                    pack_test_box(b"stsd", &stsd_pl),
                    pack_test_box(b"stts", &stts_pl),
                ]
                .concat(),
            );
            let minf = pack_test_box(b"minf", &stbl);
            let mdia = pack_test_box(
                b"mdia",
                &[
                    pack_test_box(b"mdhd", &mdhd_pl),
                    pack_test_box(b"hdlr", &hdlr_pl),
                    minf,
                ]
                .concat(),
            );
            pack_test_box(b"trak", &[pack_test_box(b"tkhd", &tkhd_pl), mdia].concat())
        };

        let mut moov_body = Vec::new();
        moov_body.extend_from_slice(&pack_test_box(b"mvhd", &mvhd_pl));
        moov_body.extend_from_slice(&make_trak(1, b"vide", b"hvc1"));
        if has_djmd {
            moov_body.extend_from_slice(&make_trak(2, b"meta", b"djmd"));
        }
        if has_audio {
            moov_body.extend_from_slice(&make_trak(3, b"soun", b"alac"));
        }
        let moov = pack_test_box(b"moov", &moov_body);
        let mut raw = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len());
        raw.extend_from_slice(&ftyp);
        raw.extend_from_slice(&mdat);
        raw.extend_from_slice(&moov);
        fs::write(path, raw).unwrap();
    }

    fn write_test_bbl(path: &Path, dur_s: f64, header_rfc3339: Option<&str>) {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).unwrap();
        }
        let uvb = |mut v: u64| -> Vec<u8> {
            let mut out = Vec::new();
            loop {
                let b = (v & 0x7F) as u8;
                v >>= 7;
                if v != 0 {
                    out.push(b | 0x80);
                } else {
                    out.push(b);
                    break;
                }
            }
            out
        };
        let mut hdr = String::from(
            "H Product:Blackbox flight data recorder by Nicholas Sherlock\n\
             H Data version:2\n\
             H Field I name:loopIteration,time\n\
             H Field I signed:0,0\n\
             H Field I predictor:0,0\n\
             H Field I encoding:1,1\n",
        );
        if let Some(ts) = header_rfc3339 {
            hdr.push_str(&format!("H Log start datetime:{ts}\n"));
        }
        let mut buf = hdr.into_bytes();
        // First I-frame
        buf.push(b'I');
        buf.extend(uvb(0));
        buf.extend(uvb(0));
        // Pad > 20KB so quick meta marks it valid
        buf.resize(22_000, b'P');
        // Final I-frame near tail with valid loopIteration/time ratio (250 us per loopIteration)
        let loops = ((dur_s * 1e6) / 250.0).round() as u64;
        let t_us = (dur_s * 1e6).round() as u64;
        buf.push(b'I');
        buf.extend(uvb(loops));
        buf.extend(uvb(t_us));
        buf.extend_from_slice(b"E\xffEnd of log\0");
        fs::write(path, buf).unwrap();
    }

    fn write_test_flylog(path: &Path, dur_s: f64) {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).unwrap();
        }
        let mut s = String::from("# columns: t,thr,yaw,pitch,roll\n");
        let steps = (dur_s / 0.1).round() as usize;
        for k in 0..=steps {
            s.push_str(&format!("{:.2},100,0,0,0\n", k as f64 * 0.1));
        }
        fs::write(path, s).unwrap();
    }

    #[test]
    fn cross_dir_pairing_depth2_and_dvr_classification() {
        let root = std::env::temp_dir().join(format!("fpv_pair_cross_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);

        let vid_dir = root.join("sd_card");
        let bbl_dir = root.join("fc_bbls");
        let log_dir = root.join("tx_logs");

        // Depth-2 O4 video under DCIM/DJI_001/ and a 2nd video at depth 1
        let v1 = vid_dir.join("DCIM").join("DJI_001").join("DJI_0001.MP4");
        let v2 = vid_dir.join("sub").join("DJI_0002.MP4");
        let v_dvr = vid_dir.join("DCIM").join("DJI_001").join("GOGGLE_DVR.MP4");
        write_test_mp4(&v1, true, false, 45.0);
        write_test_mp4(&v2, true, false, 95.0);
        write_test_mp4(&v_dvr, false, true, 45.0);

        let b1 = bbl_dir.join("sub").join("btfl_001.bbl");
        let b2 = bbl_dir.join("btfl_002.bbl");
        write_test_bbl(&b1, 45.2, None);
        write_test_bbl(&b2, 95.1, None);

        let l1 = log_dir.join("20261229_100000_FLY.log");
        write_test_flylog(&l1, 45.3);

        // Put a DVR video inside a mixed DVR+BBL folder to verify inspect_dir_content_kind ignores DVR
        let dvr_bbl_dir = root.join("goggles_plus_bbl");
        write_test_mp4(&dvr_bbl_dir.join("GOGGLE_01.MP4"), false, true, 60.0);
        write_test_bbl(&dvr_bbl_dir.join("btfl_mix.bbl"), 60.0, None);
        let kind_mix = inspect_dir_content_kind(&dvr_bbl_dir).unwrap();
        assert!(!kind_mix.has_o4_videos);
        assert_eq!(kind_mix.valid_bbl_count, 1);
        assert_eq!(kind_mix.valid_log_count, 0);

        let kind_vid = inspect_dir_content_kind(&vid_dir).unwrap();
        assert!(kind_vid.has_o4_videos);
        assert_eq!(kind_vid.valid_bbl_count, 0);

        let scan = scan_dirs_and_pair(&vid_dir, Some(&bbl_dir), Some(&log_dir)).unwrap();
        assert_eq!(scan.pairs.len(), 2);
        assert_eq!(scan.all_bbls.len(), 2);
        assert_eq!(scan.all_logs.len(), 1);
        assert!(scan.bbl_folder.is_some());
        assert!(scan.log_folder.is_some());

        let p_45 = scan
            .pairs
            .iter()
            .find(|p| (p.video.duration_s - 45.0).abs() < 1.0)
            .unwrap();
        assert_eq!(p_45.bbl.as_ref().unwrap().name, "btfl_001.bbl");
        assert_eq!(p_45.log.as_ref().unwrap().name, "20261229_100000_FLY.log");
        assert!(p_45.bbl_confident);

        // Same dir normalization clears bbl_folder/log_folder
        let same_scan = scan_dirs_and_pair(&vid_dir, Some(&vid_dir), None).unwrap();
        assert!(same_scan.bbl_folder.is_none());
        assert!(same_scan.log_folder.is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn no_header_ts_close_duration_pair_marks_ambiguous() {
        let make_vg = |name: &str, dur: f64, ts: f64| VideoGroup {
            path: format!(r"H:\test\{name}"),
            paths: vec![format!(r"H:\test\{name}")],
            segments: vec![],
            is_merged: false,
            name: name.to_string(),
            size: 1000,
            duration_s: dur,
            width: 3840,
            height: 2880,
            codec: "hevc".into(),
            fps: 59.94,
            has_djmd: true,
            has_audio: false,
            start_ts: ts,
        };
        let make_bbl = |name: &str, dur: f64, ts: f64, has_ts: bool| BblQuickMeta {
            path: format!(r"H:\bbl\{name}"),
            name: name.to_string(),
            size: 50_000,
            valid: true,
            start_ts: ts,
            has_header_ts: has_ts,
            start_time_str: String::new(),
            duration_s: Some(dur),
            reason: String::new(),
        };

        // Two nearly equal durations without header timestamp -> MUST mark ambiguous (confident = false)
        let videos = vec![
            make_vg("v1.MP4", 120.0, 1000.0),
            make_vg("v2.MP4", 120.4, 2000.0),
        ];
        let bbls_no_ts = vec![
            make_bbl("b1.bbl", 120.1, 9000.0, false),
            make_bbl("b2.bbl", 120.5, 9010.0, false),
        ];
        let res_no_ts = pair_globally_optimal(&videos, &bbls_no_ts, 20.0);
        assert_eq!(res_no_ts.len(), 2);
        assert!(!res_no_ts[&0].confident);
        assert!(!res_no_ts[&1].confident);

        // With reliable header timestamp matching v1/v2 -> confident = true!
        let bbls_with_ts = vec![
            make_bbl("b1.bbl", 120.1, 1000.0, true),
            make_bbl("b2.bbl", 120.5, 2000.0, true),
        ];
        let res_with_ts = pair_globally_optimal(&videos, &bbls_with_ts, 20.0);
        assert_eq!(res_with_ts[&0].candidate.name, "b1.bbl");
        assert_eq!(res_with_ts[&1].candidate.name, "b2.bbl");
        assert!(res_with_ts[&0].confident);
        assert!(res_with_ts[&1].confident);
    }
}
