//! DJI 4 GB split video auto-grouping + Hungarian O(N^3) globally optimal pairing
//! + folder scanner for batch flight footage processing.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::bbl_parser::{BblQuickMeta, read_bbl_quick_meta};
use crate::error::{FpvError, Result};
use crate::flylog::{FlylogQuickMeta, read_flylog_quick_meta};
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
    pub checked: bool,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FolderScanResult {
    pub folder: String,
    pub pairs: Vec<BatchPair>,
    pub all_videos: Vec<VideoGroup>,
    pub all_bbls: Vec<BblQuickMeta>,
    pub all_logs: Vec<FlylogQuickMeta>,
    pub skipped: SkippedSummary,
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
}

impl PairCandidate for BblQuickMeta {
    fn duration_s(&self) -> Option<f64> {
        self.duration_s
    }
    fn start_ts(&self) -> f64 {
        self.start_ts
    }
}

impl PairCandidate for FlylogQuickMeta {
    fn duration_s(&self) -> Option<f64> {
        self.duration_s
    }
    fn start_ts(&self) -> f64 {
        self.start_ts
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
            let (dur_diff, score) = match c.duration_s() {
                None => {
                    if ts_diff > 120.0 {
                        continue;
                    }
                    (999.0, 12_000.0 + ts_diff * 5.0)
                }
                Some(cdur) => {
                    let dd = (cdur - v_dur).abs();
                    let cov_ratio = cdur.min(v_dur) / v_dur;
                    if dd > max_dur_diff && !(cdur < v_dur && ts_diff <= 90.0 && cov_ratio >= 0.5) {
                        continue;
                    }
                    let sc = dd * 12.0
                        + dd * dd * 0.4
                        + ts_diff.min(3600.0) * 0.05
                        + (1.0 - cov_ratio) * 180.0;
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
            let ambiguous = dur_diff > 3.0 && (second_s - best_s) < 12.0;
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

fn collect_files_shallow(folder: &Path, include_depth1_subdirs: bool) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut entries: Vec<_> = fs::read_dir(folder)?
        .filter_map(std::result::Result::ok)
        .collect();
    entries.sort_by_key(|e| e.file_name().to_string_lossy().to_ascii_lowercase());

    for ent in entries {
        let p = ent.path();
        let name_low = ent.file_name().to_string_lossy().to_ascii_lowercase();
        if p.is_file() {
            out.push(p);
        } else if include_depth1_subdirs
            && p.is_dir()
            && !name_low.starts_with('.')
            && name_low != "output_video"
            && name_low != "output_audio"
            && let Ok(sub_iter) = fs::read_dir(&p)
        {
            let mut sub_entries: Vec<_> = sub_iter
                .filter_map(std::result::Result::ok)
                .filter(|se| se.path().is_file())
                .collect();
            sub_entries.sort_by_key(|e| e.file_name().to_string_lossy().to_ascii_lowercase());
            for se in sub_entries {
                out.push(se.path());
            }
        }
    }
    Ok(out)
}

pub fn scan_folder_and_pair<P: AsRef<Path>>(folder: P) -> Result<FolderScanResult> {
    let dir = folder.as_ref();
    if !dir.is_dir() {
        return Err(FpvError::InvalidArgument(format!(
            "文件夹不存在: {}",
            dir.display()
        )));
    }

    let files = collect_files_shallow(dir, true)?;
    let mut raw_videos = Vec::new();
    let mut skipped_videos = Vec::new();
    let mut bbls = Vec::new();
    let mut skipped_bbls = Vec::new();
    let mut logs = Vec::new();
    let mut skipped_logs = Vec::new();

    for p in files {
        let name = p
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let low = name.to_ascii_lowercase();
        let ext = p
            .extension()
            .map(|s| s.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();

        if ext == "mp4" || ext == "mov" {
            if low.ends_with("_audio.mp4")
                || low.ends_with("_bbl_audio.mp4")
                || low.ends_with("_log_audio.mp4")
                || low.ends_with("_wav_audio.mp4")
            {
                skipped_videos.push(SkippedEntry {
                    name,
                    size: None,
                    reason: "已合成的带声文件".to_string(),
                });
                continue;
            }
            match probe_video_info(&p) {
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
        } else if ext == "bbl" || ext == "bfl" {
            let bm = read_bbl_quick_meta(&p);
            if bm.valid {
                bbls.push(bm);
            } else {
                skipped_bbls.push(SkippedEntry {
                    name: bm.name,
                    size: Some(bm.size),
                    reason: bm.reason,
                });
            }
        } else if ext == "log" {
            let lm = read_flylog_quick_meta(&p);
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
    }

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
            checked: b_conf || l_conf,
            note: if note_parts.is_empty() {
                "未匹配到有效日志".to_string()
            } else {
                note_parts.join(" · ")
            },
        });
    }

    Ok(FolderScanResult {
        folder: dir.display().to_string(),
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
}
