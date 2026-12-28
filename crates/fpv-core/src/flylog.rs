//! EdgeTX flight telemetry `.log` parser (supports both legacy 5-column `flylog.lua`
//! and `fpvmux.lua` v1 with optional `vbat`/`curr`/`fm` columns).

use std::fs;
use std::path::Path;

use chrono::{DateTime, Local, NaiveDateTime, TimeZone};
use serde::{Deserialize, Serialize};

use crate::error::{FpvError, Result};

pub const MAX_SYNTH_DURATION_S: f64 = 1800.0;
pub const MAX_FLYLOG_COLS: usize = 32;

#[derive(Debug, Clone)]
pub struct FlylogData {
    pub t_s: Vec<f64>,
    /// Columns: `[thr, yaw, pitch, roll]` in EdgeTX units `[-1024, +1024]`.
    pub sticks: Vec<[f64; 4]>,
    pub vbat: Option<Vec<f64>>,
    pub curr: Option<Vec<f64>>,
    pub fm: Option<Vec<f64>>,
    pub gap_intervals: Vec<(f64, f64)>,
    pub format: String,
    pub duration_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlylogQuickMeta {
    pub path: String,
    pub name: String,
    pub size: u64,
    pub valid: bool,
    pub start_ts: f64,
    pub duration_s: Option<f64>,
    pub reason: String,
}

/// Extract local Unix timestamp from `YYYYMMDD_HHMMSS` anywhere in filename.
pub fn parse_flylog_filename_ts(name: &str) -> Option<f64> {
    let bytes = name.as_bytes();
    if bytes.len() < 15 {
        return None;
    }
    for i in 0..=bytes.len() - 15 {
        if bytes[i + 8] == b'_'
            && bytes[i..i + 8].iter().all(u8::is_ascii_digit)
            && bytes[i + 9..i + 15].iter().all(u8::is_ascii_digit)
        {
            let s = &name[i..i + 15];
            if let Ok(naive) = NaiveDateTime::parse_from_str(s, "%Y%m%d_%H%M%S")
                && let Some(dt) = Local.from_local_datetime(&naive).earliest()
            {
                return Some(dt.timestamp() as f64);
            }
        }
    }
    None
}

fn interp_1d_slice(t_query: &[f64], t_src: &[f64], y_src: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(t_query.len());
    if t_src.is_empty() {
        return vec![0.0; t_query.len()];
    }
    if t_src.len() == 1 {
        return vec![y_src[0]; t_query.len()];
    }
    let mut j = 0usize;
    let last = t_src.len() - 1;
    for &tq in t_query {
        if tq <= t_src[0] {
            out.push(y_src[0]);
            continue;
        }
        if tq >= t_src[last] {
            out.push(y_src[last]);
            continue;
        }
        while j + 1 < last && t_src[j + 1] < tq {
            j += 1;
        }
        let dt = t_src[j + 1] - t_src[j];
        let frac = if dt > 0.0 { (tq - t_src[j]) / dt } else { 0.0 };
        out.push(y_src[j] + (y_src[j + 1] - y_src[j]) * frac);
    }
    out
}

pub fn parse_flylog_str(content: &str) -> Result<FlylogData> {
    let mut col_names: Option<Vec<String>> = None;
    let mut rows: Vec<Vec<f64>> = Vec::new();

    for line in content.lines() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if s.starts_with('#') {
            let low = s.to_ascii_lowercase();
            if let Some(pos) = low.find("columns:") {
                let cpart = s[pos + "columns:".len()..].trim();
                let cols: Vec<String> = cpart
                    .split(',')
                    .map(|c| c.trim().to_ascii_lowercase())
                    .filter(|c| !c.is_empty())
                    .collect();
                if cols.len() > MAX_FLYLOG_COLS {
                    return Err(FpvError::FlylogParse(format!(
                        "遥控器 .log 表头列数异常 ({} > {MAX_FLYLOG_COLS})",
                        cols.len()
                    )));
                }
                if cols.len() < 5
                    || cols[0] != "t"
                    || cols[1] != "thr"
                    || cols[2] != "yaw"
                    || cols[3] != "pitch"
                    || cols[4] != "roll"
                {
                    return Err(FpvError::FlylogParse(format!(
                        "遥控器 .log 表头核心列不匹配（期望 t,thr,yaw,pitch,roll，实际 {:?}）",
                        &cols[..cols.len().min(5)]
                    )));
                }
                col_names = Some(cols);
            }
            continue;
        }
        let parts: Vec<&str> = s.split(',').collect();
        if parts.len() < 5 {
            continue;
        }
        if parts.len() > MAX_FLYLOG_COLS {
            return Err(FpvError::FlylogParse(format!(
                "遥控器 .log 行列数异常 ({} > {MAX_FLYLOG_COLS})",
                parts.len()
            )));
        }
        let mut vals = Vec::with_capacity(parts.len());
        let mut valid_core = true;
        for (idx, raw) in parts.iter().enumerate() {
            let ps = raw.trim();
            if ps.is_empty() {
                if idx < 5 {
                    valid_core = false;
                    break;
                }
                vals.push(f64::NAN);
            } else {
                match ps.parse::<f64>() {
                    Ok(fv) => {
                        if !fv.is_finite() {
                            if idx < 5 {
                                return Err(FpvError::FlylogParse(
                                    "遥控器 .log 核心列包含 NaN/Inf 非有限数值，请检查日志是否损坏"
                                        .into(),
                                ));
                            }
                            vals.push(f64::NAN);
                        } else {
                            vals.push(fv);
                        }
                    }
                    Err(_) => {
                        if idx < 5 {
                            valid_core = false;
                            break;
                        }
                        vals.push(f64::NAN);
                    }
                }
            }
        }
        if valid_core {
            rows.push(vals);
        }
    }

    if rows.len() < 20 {
        return Err(FpvError::FlylogParse(
            "遥控器 .log 文件行数过少或格式异常".into(),
        ));
    }

    let max_cols = rows.iter().map(Vec::len).max().unwrap_or(5);
    for r in &mut rows {
        if r.len() < max_cols {
            r.resize(max_cols, f64::NAN);
        }
    }

    // Validate monotonic non-decreasing timestamps and deduplicate equal timestamps
    for w in rows.windows(2) {
        if w[1][0] < w[0][0] {
            return Err(FpvError::FlylogParse(
                "遥控器 .log 时间列出现倒退或重置（非单调递增），请检查日志文件是否损坏".into(),
            ));
        }
    }

    let mut kept_rows: Vec<&Vec<f64>> = Vec::with_capacity(rows.len());
    let mut last_t = f64::NEG_INFINITY;
    for r in &rows {
        if r[0] > last_t {
            kept_rows.push(r);
            last_t = r[0];
        }
    }
    if kept_rows.len() < 20 {
        return Err(FpvError::FlylogParse(
            "遥控器 .log 有效递增时间点过少或格式异常".into(),
        ));
    }

    let t0 = kept_rows[0][0];
    let t_s: Vec<f64> = kept_rows.iter().map(|r| r[0] - t0).collect();
    let total_dur = *t_s.last().unwrap_or(&0.0);
    if !total_dur.is_finite() || total_dur <= 0.25 || total_dur > MAX_SYNTH_DURATION_S {
        return Err(FpvError::FlylogParse(format!(
            "遥控器 .log 时长异常 ({total_dur:.2}s)，超出安全合成范围 (0.25–{MAX_SYNTH_DURATION_S:.0}s)"
        )));
    }

    let mut gap_intervals = Vec::new();
    for i in 0..t_s.len() - 1 {
        if t_s[i + 1] - t_s[i] > 0.50 {
            gap_intervals.push((t_s[i], t_s[i + 1]));
        }
    }

    let sticks: Vec<[f64; 4]> = kept_rows.iter().map(|r| [r[1], r[2], r[3], r[4]]).collect();

    let extract_opt = |name: &str, fallback_idx: usize| -> Option<Vec<f64>> {
        let idx = if let Some(ref names) = col_names {
            names.iter().position(|c| c == name)?
        } else if max_cols > fallback_idx {
            fallback_idx
        } else {
            return None;
        };
        if idx >= max_cols {
            return None;
        }
        let mut good_t = Vec::new();
        let mut good_v = Vec::new();
        for (i, r) in kept_rows.iter().enumerate() {
            let v = r[idx];
            if v.is_finite() {
                good_t.push(t_s[i]);
                good_v.push(v);
            }
        }
        let min_req = 10usize.max((0.2 * kept_rows.len() as f64) as usize);
        if good_v.len() < min_req {
            return None;
        }
        if good_v.len() == kept_rows.len() {
            Some(good_v)
        } else {
            Some(interp_1d_slice(&t_s, &good_t, &good_v))
        }
    };

    let vbat = extract_opt("vbat", 5);
    let curr = extract_opt("curr", 6);
    let fm = extract_opt("fm", 7);

    Ok(FlylogData {
        t_s,
        sticks,
        vbat,
        curr,
        fm,
        gap_intervals,
        format: if col_names.is_some() {
            "fpvmux_v1".to_string()
        } else {
            "flylog_legacy".to_string()
        },
        duration_s: total_dur,
    })
}

pub fn parse_flylog<P: AsRef<Path>>(log_path: P) -> Result<FlylogData> {
    let raw = fs::read(log_path.as_ref())?;
    let content = String::from_utf8_lossy(&raw);
    parse_flylog_str(&content)
}

pub fn read_flylog_quick_meta<P: AsRef<Path>>(log_path: P) -> FlylogQuickMeta {
    let path = log_path.as_ref();
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let meta_fs = fs::metadata(path).ok();
    let size = meta_fs.as_ref().map(|m| m.len()).unwrap_or(0);
    let mtime_ts = meta_fs
        .and_then(|m| m.modified().ok())
        .map(|st| {
            let dt: DateTime<Local> = st.into();
            dt.timestamp() as f64
        })
        .unwrap_or(0.0);
    let start_ts = parse_flylog_filename_ts(&name).unwrap_or(mtime_ts);

    let mut out = FlylogQuickMeta {
        path: path.display().to_string(),
        name,
        size,
        valid: false,
        start_ts,
        duration_s: None,
        reason: String::new(),
    };
    match parse_flylog(path) {
        Ok(parsed) => {
            let d = (parsed.duration_s * 100.0).round() / 100.0;
            out.duration_s = Some(d);
            out.valid = d >= 1.0;
            if !out.valid {
                out.reason = "飞行时长过短(<1s)".to_string();
            }
        }
        Err(e) => {
            out.reason = e.to_string();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nan_and_backward_time() {
        let mut lines: Vec<String> = (0..25)
            .map(|i| format!("{:.2},0,0,0,0", i as f64 * 0.05))
            .collect();
        lines.push("1.30,nan,0,0,0".to_string());
        assert!(parse_flylog_str(&lines.join("\n")).is_err());

        let mut lines2: Vec<String> = (0..25)
            .map(|i| format!("{:.2},0,0,0,0", i as f64 * 0.05))
            .collect();
        lines2.push("0.50,0,0,0,0".to_string());
        assert!(parse_flylog_str(&lines2.join("\n")).is_err());
    }

    #[test]
    fn parses_fpvmux_v1_with_gap_and_optional_vbat() {
        let mut lines = vec!["# columns: t,thr,yaw,pitch,roll,vbat".to_string()];
        for k in 0..40 {
            lines.push(format!("{:.2},100,10,-20,30,15.8", k as f64 * 0.05));
        }
        for k in 0..40 {
            lines.push(format!("{:.2},200,0,0,0,", 22.0 + k as f64 * 0.05));
        }
        let parsed = parse_flylog_str(&lines.join("\n")).expect("parse ok");
        assert_eq!(parsed.format, "fpvmux_v1");
        assert_eq!(parsed.gap_intervals.len(), 1);
        assert!((parsed.gap_intervals[0].1 - parsed.gap_intervals[0].0) > 19.5);
        assert!(parsed.vbat.is_some());
    }

    #[test]
    fn parses_filename_timestamp() {
        assert!(parse_flylog_filename_ts("20261221_154904_FLY.log").is_some());
        assert!(parse_flylog_filename_ts("20261227_162110_01_FPV.log").is_some());
        assert!(parse_flylog_filename_ts("random.log").is_none());
    }
}
