//! Pure-Rust Betaflight Blackbox (Data version 2) binary decoder.
//!
//! Bit-exact port of the validated Python reference decoder:
//! - Standard Betaflight 4.x / 2025.x encodings (0, 1, 3, 6, 7, 8, 9, 10)
//! - All 12 predictors (0..=11) and frame types (I/P/S/G/H/E)
//! - Transactional per-frame commit, strict EOF & encoding/predictor validation
//! - Firmware-aware Q15 quaternion scaling & `EVT_LOGGING_RESUME` pause gap tracking
//! - Fast header + tail metadata scanner (`read_bbl_quick_meta`)

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

use crate::error::{FpvError, Result};

// Encodings
pub const ENC_SIGNED_VB: u32 = 0;
pub const ENC_UNSIGNED_VB: u32 = 1;
pub const ENC_NEG_14BIT: u32 = 3;
pub const ENC_TAG8_8SVB: u32 = 6;
pub const ENC_TAG2_3S32: u32 = 7;
pub const ENC_TAG8_4S16: u32 = 8;
pub const ENC_NULL: u32 = 9;
pub const ENC_TAG2_3SVARIABLE: u32 = 10;

// Predictors
pub const PRED_ZERO: u32 = 0;
pub const PRED_PREVIOUS: u32 = 1;
pub const PRED_STRAIGHT_LINE: u32 = 2;
pub const PRED_AVERAGE_2: u32 = 3;
pub const PRED_MINTHROTTLE: u32 = 4;
pub const PRED_MOTOR_0: u32 = 5;
pub const PRED_INC: u32 = 6;
pub const PRED_HOME_COORD: u32 = 7;
pub const PRED_1500: u32 = 8;
pub const PRED_VBATREF: u32 = 9;
pub const PRED_LAST_MAIN_FRAME_TIME: u32 = 10;
pub const PRED_MINMOTOR: u32 = 11;

// Event IDs
pub const EVT_SYNC_BEEP: u8 = 0;
pub const EVT_AUTOTUNE_CYCLE_START: u8 = 10;
pub const EVT_AUTOTUNE_CYCLE_RESULT: u8 = 11;
pub const EVT_AUTOTUNE_TARGETS: u8 = 12;
pub const EVT_INFLIGHT_ADJUSTMENT: u8 = 13;
pub const EVT_LOGGING_RESUME: u8 = 14;
pub const EVT_DISARM: u8 = 15;
pub const EVT_FLIGHT_MODE: u8 = 30;
pub const EVT_IMU_FAILURE: u8 = 40;
pub const EVT_LOG_END: u8 = 255;

const LOG_END_MARKER: &[u8] = b"End of log\0";
const BBL_HEADER_MARKER: &[u8] = b"H Product:Blackbox flight data recorder";

#[derive(Debug, Clone)]
pub struct BblData {
    pub t_s: Vec<f64>,
    pub gyro_dps: Vec<[f64; 3]>,
    pub motor_norm: Vec<[f64; 4]>,
    pub motor_raw: Vec<[f64; 4]>,
    pub erpm: Option<Vec<[f64; 4]>>,
    pub rc_cmd: Option<Vec<[f64; 4]>>,
    pub quat: Option<Vec<[f64; 4]>>,
    pub vbat: Option<Vec<f64>>,
    pub curr: Option<Vec<f64>>,
    pub sample_rate_hz: f64,
    pub duration_s: f64,
    pub frame_count: usize,
    pub headers: HashMap<String, String>,
    pub has_motor_data: bool,
    pub has_gyro_data: bool,
    pub has_valid_rpm: bool,
    pub quat_scale_confident: bool,
    pub dropped_frames: usize,
    pub resync_count: usize,
    pub truncated_tail: bool,
    pub gap_intervals: Vec<(f64, f64)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BblQuickMeta {
    pub path: String,
    pub name: String,
    pub size: u64,
    pub valid: bool,
    pub start_ts: f64,
    pub has_header_ts: bool,
    pub start_time_str: String,
    pub duration_s: Option<f64>,
    pub reason: String,
}

#[derive(Debug)]
enum FrameErr {
    Truncated,
    Corrupt,
}

fn is_supported_encoding(e: u32) -> bool {
    matches!(
        e,
        ENC_SIGNED_VB
            | ENC_UNSIGNED_VB
            | ENC_NEG_14BIT
            | ENC_TAG8_8SVB
            | ENC_TAG2_3S32
            | ENC_TAG8_4S16
            | ENC_NULL
            | ENC_TAG2_3SVARIABLE
    )
}

fn is_valid_frame_byte(b: u8) -> bool {
    matches!(b, b'I' | b'P' | b'S' | b'G' | b'H' | b'E')
}

#[inline]
fn sign_extend_2(b: u8) -> i64 {
    let v = (b & 0x03) as i64;
    if (v & 0x02) != 0 { v - 4 } else { v }
}

#[inline]
fn sign_extend_4(b: u8) -> i64 {
    let v = (b & 0x0F) as i64;
    if (v & 0x08) != 0 { v - 16 } else { v }
}

#[inline]
fn sign_extend_6(b: u8) -> i64 {
    let v = (b & 0x3F) as i64;
    if (v & 0x20) != 0 { v - 64 } else { v }
}

#[inline]
fn sign_extend_14(v: u64) -> i64 {
    let x = (v & 0x3FFF) as i64;
    if (x & 0x2000) != 0 { x - 0x4000 } else { x }
}

#[inline]
fn sign_extend_24(v: u32) -> i64 {
    let x = (v & 0x00FF_FFFF) as i64;
    if (x & 0x0080_0000) != 0 {
        x - 0x0100_0000
    } else {
        x
    }
}

fn read_uvarint(
    buf: &[u8],
    mut pos: usize,
    end: usize,
) -> std::result::Result<(u64, usize), FrameErr> {
    let mut res: u64 = 0;
    let mut shift: u32 = 0;
    while pos < end {
        let b = buf[pos];
        pos += 1;
        res |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok((res, pos));
        }
        shift += 7;
        if shift > 63 {
            return Err(FrameErr::Corrupt);
        }
    }
    Err(FrameErr::Truncated)
}

fn read_svarint(buf: &[u8], pos: usize, end: usize) -> std::result::Result<(i64, usize), FrameErr> {
    let (u, next) = read_uvarint(buf, pos, end)?;
    let s = ((u >> 1) as i64) ^ -((u & 1) as i64);
    Ok((s, next))
}

fn read_var_width_3(
    buf: &[u8],
    mut pos: usize,
    end: usize,
    lead: u8,
) -> std::result::Result<(i64, i64, i64, usize), FrameErr> {
    let mut vals = [0i64; 3];
    for (k, slot) in vals.iter_mut().enumerate() {
        let w = (lead >> (k * 2)) & 0x03;
        let need = (w as usize) + 1;
        if pos + need > end {
            return Err(FrameErr::Truncated);
        }
        *slot = match w {
            0 => {
                let v = buf[pos] as i8;
                pos += 1;
                i64::from(v)
            }
            1 => {
                let v = i16::from_le_bytes([buf[pos], buf[pos + 1]]);
                pos += 2;
                i64::from(v)
            }
            2 => {
                let u = u32::from(buf[pos])
                    | (u32::from(buf[pos + 1]) << 8)
                    | (u32::from(buf[pos + 2]) << 16);
                pos += 3;
                sign_extend_24(u)
            }
            _ => {
                let v = i32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                pos += 4;
                i64::from(v)
            }
        };
    }
    Ok((vals[0], vals[1], vals[2], pos))
}

fn read_tag2_3s32(
    buf: &[u8],
    mut pos: usize,
    end: usize,
) -> std::result::Result<(i64, i64, i64, usize), FrameErr> {
    if pos >= end {
        return Err(FrameErr::Truncated);
    }
    let lead = buf[pos];
    pos += 1;
    match (lead >> 6) & 0x03 {
        0 => Ok((
            sign_extend_2(lead >> 4),
            sign_extend_2(lead >> 2),
            sign_extend_2(lead),
            pos,
        )),
        1 => {
            if pos >= end {
                return Err(FrameErr::Truncated);
            }
            let b1 = buf[pos];
            pos += 1;
            Ok((
                sign_extend_4(lead),
                sign_extend_4(b1 >> 4),
                sign_extend_4(b1),
                pos,
            ))
        }
        2 => {
            if pos + 2 > end {
                return Err(FrameErr::Truncated);
            }
            let v0 = sign_extend_6(lead);
            let v1 = sign_extend_6(buf[pos]);
            let v2 = sign_extend_6(buf[pos + 1]);
            Ok((v0, v1, v2, pos + 2))
        }
        _ => read_var_width_3(buf, pos, end, lead),
    }
}

fn read_tag2_3svariable(
    buf: &[u8],
    mut pos: usize,
    end: usize,
) -> std::result::Result<(i64, i64, i64, usize), FrameErr> {
    if pos >= end {
        return Err(FrameErr::Truncated);
    }
    let lead = buf[pos];
    pos += 1;
    match (lead >> 6) & 0x03 {
        0 => Ok((
            sign_extend_2(lead >> 4),
            sign_extend_2(lead >> 2),
            sign_extend_2(lead),
            pos,
        )),
        1 => {
            if pos >= end {
                return Err(FrameErr::Truncated);
            }
            let b1 = buf[pos];
            pos += 1;
            let comb = (u32::from(lead & 0x3F) << 8) | u32::from(b1);
            let mut v0 = ((comb >> 9) & 0x1F) as i64;
            let mut v1 = ((comb >> 4) & 0x1F) as i64;
            let mut v2 = (comb & 0x0F) as i64;
            if (v0 & 0x10) != 0 {
                v0 -= 32;
            }
            if (v1 & 0x10) != 0 {
                v1 -= 32;
            }
            if (v2 & 0x08) != 0 {
                v2 -= 16;
            }
            Ok((v0, v1, v2, pos))
        }
        2 => {
            if pos + 2 > end {
                return Err(FrameErr::Truncated);
            }
            let comb = (u32::from(lead & 0x3F) << 16)
                | (u32::from(buf[pos]) << 8)
                | u32::from(buf[pos + 1]);
            pos += 2;
            let mut v0 = ((comb >> 14) & 0xFF) as i64;
            let mut v1 = ((comb >> 7) & 0x7F) as i64;
            let mut v2 = (comb & 0x7F) as i64;
            if (v0 & 0x80) != 0 {
                v0 -= 256;
            }
            if (v1 & 0x40) != 0 {
                v1 -= 128;
            }
            if (v2 & 0x40) != 0 {
                v2 -= 128;
            }
            Ok((v0, v1, v2, pos))
        }
        _ => read_var_width_3(buf, pos, end, lead),
    }
}

fn read_tag8_4s16_v2(
    buf: &[u8],
    mut pos: usize,
    end: usize,
) -> std::result::Result<(i64, i64, i64, i64, usize), FrameErr> {
    if pos >= end {
        return Err(FrameErr::Truncated);
    }
    let mut selector = buf[pos];
    pos += 1;
    let mut vals = [0i64; 4];
    let mut nibble_idx = 0u8;
    let mut buf_byte = 0u8;
    for slot in &mut vals {
        let s = selector & 0x03;
        selector >>= 2;
        match s {
            0 => *slot = 0,
            1 => {
                if nibble_idx == 0 {
                    if pos >= end {
                        return Err(FrameErr::Truncated);
                    }
                    buf_byte = buf[pos];
                    pos += 1;
                    *slot = sign_extend_4(buf_byte >> 4);
                    nibble_idx = 1;
                } else {
                    *slot = sign_extend_4(buf_byte & 0x0F);
                    nibble_idx = 0;
                }
            }
            2 => {
                if pos >= end {
                    return Err(FrameErr::Truncated);
                }
                if nibble_idx == 0 {
                    let b = buf[pos] as i8;
                    pos += 1;
                    *slot = i64::from(b);
                } else {
                    let b2 = buf[pos];
                    pos += 1;
                    let b = ((buf_byte & 0x0F) << 4) | (b2 >> 4);
                    buf_byte = b2;
                    *slot = i64::from(b as i8);
                }
            }
            _ => {
                if pos + 2 > end {
                    return Err(FrameErr::Truncated);
                }
                if nibble_idx == 0 {
                    let v = i16::from_be_bytes([buf[pos], buf[pos + 1]]);
                    pos += 2;
                    *slot = i64::from(v);
                } else {
                    let b1 = buf[pos];
                    let b2 = buf[pos + 1];
                    pos += 2;
                    let v = ((u16::from(buf_byte & 0x0F)) << 12)
                        | (u16::from(b1) << 4)
                        | u16::from(b2 >> 4);
                    buf_byte = b2;
                    *slot = i64::from(v as i16);
                }
            }
        }
    }
    Ok((vals[0], vals[1], vals[2], vals[3], pos))
}

fn read_tag8_8svb(
    buf: &[u8],
    mut pos: usize,
    end: usize,
    count: usize,
    out: &mut [i64],
) -> std::result::Result<usize, FrameErr> {
    if count <= 1 {
        let (v, next) = read_svarint(buf, pos, end)?;
        out[0] = v;
        return Ok(next);
    }
    if pos >= end {
        return Err(FrameErr::Truncated);
    }
    let header = buf[pos];
    pos += 1;
    for (k, slot) in out.iter_mut().take(count).enumerate() {
        if (header & (1u8 << k)) != 0 {
            let (v, next) = read_svarint(buf, pos, end)?;
            *slot = v;
            pos = next;
        } else {
            *slot = 0;
        }
    }
    Ok(pos)
}

fn decode_field_values(
    buf: &[u8],
    mut pos: usize,
    end: usize,
    encodings: &[u32],
    out: &mut [i64],
) -> std::result::Result<usize, FrameErr> {
    let n_fields = out.len();
    let mut i = 0;
    while i < n_fields {
        match encodings[i] {
            ENC_SIGNED_VB => {
                let (v, next) = read_svarint(buf, pos, end)?;
                out[i] = v;
                pos = next;
                i += 1;
            }
            ENC_UNSIGNED_VB => {
                let (v, next) = read_uvarint(buf, pos, end)?;
                out[i] = v as i64;
                pos = next;
                i += 1;
            }
            ENC_NEG_14BIT => {
                let (u, next) = read_uvarint(buf, pos, end)?;
                out[i] = -sign_extend_14(u);
                pos = next;
                i += 1;
            }
            ENC_NULL => {
                out[i] = 0;
                i += 1;
            }
            ENC_TAG8_8SVB => {
                let mut run = 1;
                while i + run < n_fields && run < 8 && encodings[i + run] == ENC_TAG8_8SVB {
                    run += 1;
                }
                pos = read_tag8_8svb(buf, pos, end, run, &mut out[i..i + run])?;
                i += run;
            }
            ENC_TAG2_3S32 => {
                let (v0, v1, v2, next) = read_tag2_3s32(buf, pos, end)?;
                pos = next;
                out[i] = v0;
                if i + 1 < n_fields {
                    out[i + 1] = v1;
                }
                if i + 2 < n_fields {
                    out[i + 2] = v2;
                }
                i += 3;
            }
            ENC_TAG2_3SVARIABLE => {
                let (v0, v1, v2, next) = read_tag2_3svariable(buf, pos, end)?;
                pos = next;
                out[i] = v0;
                if i + 1 < n_fields {
                    out[i + 1] = v1;
                }
                if i + 2 < n_fields {
                    out[i + 2] = v2;
                }
                i += 3;
            }
            ENC_TAG8_4S16 => {
                let (v0, v1, v2, v3, next) = read_tag8_4s16_v2(buf, pos, end)?;
                pos = next;
                out[i] = v0;
                if i + 1 < n_fields {
                    out[i + 1] = v1;
                }
                if i + 2 < n_fields {
                    out[i + 2] = v2;
                }
                if i + 3 < n_fields {
                    out[i + 3] = v3;
                }
                i += 4;
            }
            _ => {
                return Err(FrameErr::Corrupt);
            }
        }
    }
    Ok(pos)
}

enum EventAction {
    Continue,
    LogEnd,
    Resume(i64, i64),
}

fn skip_event_frame(
    buf: &[u8],
    mut pos: usize,
    end: usize,
) -> std::result::Result<(usize, EventAction), FrameErr> {
    if pos >= end {
        return Err(FrameErr::Truncated);
    }
    let evt = buf[pos];
    pos += 1;
    match evt {
        EVT_LOG_END => {
            if pos + LOG_END_MARKER.len() <= end
                && &buf[pos..pos + LOG_END_MARKER.len()] == LOG_END_MARKER
            {
                Ok((pos + LOG_END_MARKER.len(), EventAction::LogEnd))
            } else {
                Err(FrameErr::Corrupt)
            }
        }
        EVT_SYNC_BEEP | EVT_DISARM | EVT_IMU_FAILURE => {
            let (_, next) = read_uvarint(buf, pos, end)?;
            Ok((next, EventAction::Continue))
        }
        EVT_INFLIGHT_ADJUSTMENT => {
            if pos >= end {
                return Err(FrameErr::Truncated);
            }
            let func = buf[pos];
            pos += 1;
            if (func & 0x80) != 0 {
                if pos + 4 > end {
                    return Err(FrameErr::Truncated);
                }
                Ok((pos + 4, EventAction::Continue))
            } else {
                let (_, next) = read_svarint(buf, pos, end)?;
                Ok((next, EventAction::Continue))
            }
        }
        EVT_LOGGING_RESUME => {
            let (resume_iter, p1) = read_uvarint(buf, pos, end)?;
            let (resume_time_us, p2) = read_uvarint(buf, p1, end)?;
            Ok((
                p2,
                EventAction::Resume(resume_iter as i64, resume_time_us as i64),
            ))
        }
        EVT_FLIGHT_MODE => {
            let (_, p1) = read_uvarint(buf, pos, end)?;
            let (_, p2) = read_uvarint(buf, p1, end)?;
            Ok((p2, EventAction::Continue))
        }
        EVT_AUTOTUNE_CYCLE_START => {
            if pos + 3 > end {
                return Err(FrameErr::Truncated);
            }
            Ok((pos + 3, EventAction::Continue))
        }
        EVT_AUTOTUNE_CYCLE_RESULT => {
            if pos + 4 > end {
                return Err(FrameErr::Truncated);
            }
            Ok((pos + 4, EventAction::Continue))
        }
        EVT_AUTOTUNE_TARGETS => {
            if pos + 7 > end {
                return Err(FrameErr::Truncated);
            }
            Ok((pos + 7, EventAction::Continue))
        }
        _ => Err(FrameErr::Corrupt),
    }
}

fn parse_u32_list(val: &str) -> Vec<u32> {
    val.split(',')
        .filter_map(|s| {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                t.parse::<u32>().ok()
            }
        })
        .collect()
}

fn parse_i64_list(val: &str) -> Vec<i64> {
    val.split(',')
        .filter_map(|s| {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                t.parse::<i64>().ok()
            }
        })
        .collect()
}

fn parse_hex_or_f64(val: &str, default: f64) -> f64 {
    let s = val.trim();
    if s.is_empty() {
        return default;
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if let Ok(bits) = u32::from_str_radix(hex, 16) {
            return f64::from(f32::from_bits(bits));
        }
        return default;
    }
    s.parse::<f64>().unwrap_or(default)
}

fn parse_version_major_minor(fw_rev: &str) -> Option<(u32, u32)> {
    let bytes = fw_rev.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < bytes.len()
                && bytes[i] == b'.'
                && i + 1 < bytes.len()
                && bytes[i + 1].is_ascii_digit()
            {
                let major = fw_rev[start..i].parse::<u32>().ok()?;
                i += 1;
                let mstart = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let minor = fw_rev[mstart..i].parse::<u32>().ok()?;
                return Some((major, minor));
            }
        } else {
            i += 1;
        }
    }
    None
}

fn detect_quat_scale(headers: &HashMap<String, String>, q_raw: &[[f64; 3]]) -> (f64, bool) {
    let fw_rev = headers
        .get("Firmware revision")
        .map(|s| s.trim())
        .unwrap_or("");
    let fw_type = headers
        .get("Firmware type")
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if (fw_rev.to_ascii_lowercase().contains("betaflight") || fw_type.contains("betaflight"))
        && let Some((major, minor)) = parse_version_major_minor(fw_rev)
    {
        if major >= 2025 || major >= 5 || (major == 4 && minor >= 5) {
            return (32767.0, true);
        }
        return (10000.0, true);
    }
    let q_max = q_raw
        .iter()
        .flat_map(|q| q.iter())
        .fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if q_max > 11000.0 {
        (32767.0, true)
    } else {
        (10000.0, false)
    }
}

fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let mid = s.len() / 2;
    if s.len() % 2 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}

fn percentile_f64(vals: &[f64], pct: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let pos = (pct / 100.0).clamp(0.0, 1.0) * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(s.len() - 1);
    let frac = pos - lo as f64;
    s[lo] + (s[hi] - s[lo]) * frac
}

pub fn decode_single_segment(
    buf: &[u8],
    start_pos: usize,
    end_pos: usize,
) -> Result<Option<BblData>> {
    let mut pos = start_pos;
    let mut headers = HashMap::new();
    while pos + 2 <= end_pos && &buf[pos..pos + 2] == b"H " {
        let Some(rel_nl) = buf[pos..end_pos].iter().position(|&b| b == b'\n') else {
            break;
        };
        let nl = pos + rel_nl;
        let line = String::from_utf8_lossy(&buf[pos + 2..nl]);
        let trimmed = line.trim();
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_string(), v.trim().to_string());
        }
        pos = nl + 1;
    }

    let Some(i_name_raw) = headers.get("Field I name") else {
        return Ok(None);
    };

    if let Some(dv) = headers.get("Data version") {
        let dv_s = dv.trim();
        if !dv_s.is_empty() && dv_s != "2" {
            return Err(FpvError::BblDecode(format!(
                "不支持的 Betaflight Blackbox Data version: {dv_s}（仅支持 Data version 2）"
            )));
        }
    }

    let i_names: Vec<String> = i_name_raw
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let n_fields = i_names.len();
    if n_fields < 4 {
        return Ok(None);
    }

    let i_pred = parse_u32_list(
        headers
            .get("Field I predictor")
            .map(String::as_str)
            .unwrap_or(""),
    );
    let i_enc = parse_u32_list(
        headers
            .get("Field I encoding")
            .map(String::as_str)
            .unwrap_or(""),
    );
    let p_pred = parse_u32_list(
        headers
            .get("Field P predictor")
            .map(String::as_str)
            .unwrap_or(""),
    );
    let p_enc = parse_u32_list(
        headers
            .get("Field P encoding")
            .map(String::as_str)
            .unwrap_or(""),
    );
    if i_pred.len() < n_fields
        || i_enc.len() < n_fields
        || p_pred.len() < n_fields
        || p_enc.len() < n_fields
    {
        return Ok(None);
    }

    for (tag, list) in [("I", &i_enc[..n_fields]), ("P", &p_enc[..n_fields])] {
        for &e in list {
            if !is_supported_encoding(e) {
                return Err(FpvError::BblDecode(format!(
                    "黑匣子 {tag} 帧包含不支持的编码类型: {e}"
                )));
            }
        }
    }
    for (tag, list) in [("I", &i_pred[..n_fields]), ("P", &p_pred[..n_fields])] {
        for &p in list {
            if p > PRED_MINMOTOR {
                return Err(FpvError::BblDecode(format!(
                    "黑匣子 {tag} 帧包含不支持的预测器类型: {p}"
                )));
            }
        }
    }

    let s_enc = parse_u32_list(
        headers
            .get("Field S encoding")
            .map(String::as_str)
            .unwrap_or(""),
    );
    let g_enc = parse_u32_list(
        headers
            .get("Field G encoding")
            .map(String::as_str)
            .unwrap_or(""),
    );
    let h_enc = parse_u32_list(
        headers
            .get("Field H encoding")
            .map(String::as_str)
            .unwrap_or(""),
    );

    let minthrottle = headers
        .get("minthrottle")
        .and_then(|s| s.split(',').next())
        .and_then(|s| s.trim().parse::<i64>().ok())
        .unwrap_or(1070);
    let motor_out = parse_i64_list(
        headers
            .get("motorOutput")
            .map(String::as_str)
            .unwrap_or("1000,2000"),
    );
    let minmotor = motor_out.first().copied().unwrap_or(minthrottle);
    let maxmotor = motor_out.get(1).copied().unwrap_or(2000);
    let vbatref = headers
        .get("vbatref")
        .and_then(|s| s.split(',').next())
        .and_then(|s| s.trim().parse::<i64>().ok())
        .unwrap_or(4200);
    let p_interval = headers
        .get("P interval")
        .and_then(|s| s.split(',').next())
        .and_then(|s| s.trim().parse::<i64>().ok())
        .unwrap_or(1)
        .max(1);

    let name_to_idx: HashMap<&str, usize> = i_names
        .iter()
        .enumerate()
        .map(|(idx, s)| (s.as_str(), idx))
        .collect();
    let motor0_idx = name_to_idx.get("motor[0]").copied();
    let time_idx = name_to_idx.get("time").copied().unwrap_or(1);
    let iter_idx = name_to_idx.get("loopIteration").copied().unwrap_or(0);

    let mut gyro_idxs = [
        name_to_idx.get("gyroADC[0]").copied(),
        name_to_idx.get("gyroADC[1]").copied(),
        name_to_idx.get("gyroADC[2]").copied(),
    ];
    if gyro_idxs.iter().any(Option::is_none) {
        gyro_idxs = [
            name_to_idx.get("gyroUnfilt[0]").copied(),
            name_to_idx.get("gyroUnfilt[1]").copied(),
            name_to_idx.get("gyroUnfilt[2]").copied(),
        ];
    }
    let motor_idxs = [
        name_to_idx.get("motor[0]").copied(),
        name_to_idx.get("motor[1]").copied(),
        name_to_idx.get("motor[2]").copied(),
        name_to_idx.get("motor[3]").copied(),
    ];
    let rc_idxs = [
        name_to_idx.get("rcCommand[0]").copied(),
        name_to_idx.get("rcCommand[1]").copied(),
        name_to_idx.get("rcCommand[2]").copied(),
        name_to_idx.get("rcCommand[3]").copied(),
    ];
    let quat_idxs = [
        name_to_idx.get("imuQuaternion[0]").copied(),
        name_to_idx.get("imuQuaternion[1]").copied(),
        name_to_idx.get("imuQuaternion[2]").copied(),
    ];
    let erpm_idxs = [
        name_to_idx
            .get("eRPM[0]")
            .or_else(|| name_to_idx.get("erpm[0]"))
            .copied(),
        name_to_idx
            .get("eRPM[1]")
            .or_else(|| name_to_idx.get("erpm[1]"))
            .copied(),
        name_to_idx
            .get("eRPM[2]")
            .or_else(|| name_to_idx.get("erpm[2]"))
            .copied(),
        name_to_idx
            .get("eRPM[3]")
            .or_else(|| name_to_idx.get("erpm[3]"))
            .copied(),
    ];
    let vbat_idx = name_to_idx.get("vbatLatest").copied();
    let curr_idx = name_to_idx.get("amperageLatest").copied();

    let gyro_i =
        gyro_idxs[0].and_then(|a| gyro_idxs[1].and_then(|b| gyro_idxs[2].map(|c| [a, b, c])));
    let motor_i = motor_idxs[0].and_then(|a| {
        motor_idxs[1].and_then(|b| motor_idxs[2].and_then(|c| motor_idxs[3].map(|d| [a, b, c, d])))
    });
    let rc_i = rc_idxs[0].and_then(|a| {
        rc_idxs[1].and_then(|b| rc_idxs[2].and_then(|c| rc_idxs[3].map(|d| [a, b, c, d])))
    });
    let quat_i =
        quat_idxs[0].and_then(|a| quat_idxs[1].and_then(|b| quat_idxs[2].map(|c| [a, b, c])));
    let erpm_i = erpm_idxs[0].and_then(|a| {
        erpm_idxs[1].and_then(|b| erpm_idxs[2].and_then(|c| erpm_idxs[3].map(|d| [a, b, c, d])))
    });

    let has_gyro = gyro_i.is_some();
    let has_motors = motor_i.is_some();

    let est_frames = ((end_pos.saturating_sub(pos)) / 12).max(256);
    let mut rows_time: Vec<i64> = Vec::with_capacity(est_frames);
    let mut rows_gyro: Vec<[i64; 3]> = if has_gyro {
        Vec::with_capacity(est_frames)
    } else {
        Vec::new()
    };
    let mut rows_motor: Vec<[i64; 4]> = if has_motors {
        Vec::with_capacity(est_frames)
    } else {
        Vec::new()
    };
    let mut rows_rc: Vec<[i64; 4]> = if rc_i.is_some() {
        Vec::with_capacity(est_frames)
    } else {
        Vec::new()
    };
    let mut rows_quat: Vec<[i64; 3]> = if quat_i.is_some() {
        Vec::with_capacity(est_frames)
    } else {
        Vec::new()
    };
    let mut rows_erpm: Vec<[i64; 4]> = if erpm_i.is_some() {
        Vec::with_capacity(est_frames)
    } else {
        Vec::new()
    };
    let mut rows_vbat: Vec<i64> = Vec::new();
    let mut rows_curr: Vec<i64> = Vec::new();

    let mut prev = vec![0i64; n_fields];
    let mut prev2 = vec![0i64; n_fields];
    let mut raw_vals = vec![0i64; n_fields];
    let mut cur = vec![0i64; n_fields];
    let mut skip_buf = vec![0i64; s_enc.len().max(g_enc.len()).max(h_enc.len())];

    let mut have_i = false;
    let mut last_main_time: i64 = 0;
    let mut last_iter: i64 = -1;
    let mut pending_resume: Option<(i64, i64)> = None;
    let mut explicit_gap_us: Vec<(i64, i64)> = Vec::new();

    let mut dropped_frames: usize = 0;
    let mut resync_count: usize = 0;
    let mut truncated_tail = false;
    let mut lost_sync = false;

    const MAX_P_TIME_JUMP_US: i64 = 2_000_000;
    const MAX_I_TIME_JUMP_US: i64 = 10_000_000;
    const MAX_RESUME_JUMP_US: i64 = 3_600_000_000;

    let apply_predictors = |raw: &[i64],
                            preds: &[u32],
                            is_p: bool,
                            prev: &[i64],
                            prev2: &[i64],
                            last_main_time: i64,
                            out: &mut [i64]| {
        for fi in 0..n_fields {
            let val = raw[fi];
            out[fi] = match preds[fi] {
                PRED_ZERO | PRED_HOME_COORD => val,
                PRED_PREVIOUS => prev[fi].wrapping_add(val),
                PRED_STRAIGHT_LINE => prev[fi]
                    .wrapping_mul(2)
                    .wrapping_sub(prev2[fi])
                    .wrapping_add(val),
                PRED_AVERAGE_2 => (prev[fi].wrapping_add(prev2[fi]) / 2).wrapping_add(val),
                PRED_MINTHROTTLE => minthrottle.wrapping_add(val),
                PRED_MOTOR_0 => {
                    let base = motor0_idx.map(|mi| out[mi]).unwrap_or(0);
                    base.wrapping_add(val)
                }
                PRED_INC => {
                    let step = if is_p && fi == iter_idx {
                        p_interval
                    } else {
                        1
                    };
                    prev[fi].wrapping_add(step).wrapping_add(val)
                }
                PRED_1500 => 1500i64.wrapping_add(val),
                PRED_VBATREF => vbatref.wrapping_add(val),
                PRED_LAST_MAIN_FRAME_TIME => last_main_time.wrapping_add(val),
                PRED_MINMOTOR => minmotor.wrapping_add(val),
                _ => val,
            };
        }
    };

    let plausible = |vals: &[i64]| -> bool {
        if let Some([g0, g1, g2]) = gyro_i
            && (vals[g0].abs() > 50_000 || vals[g1].abs() > 50_000 || vals[g2].abs() > 50_000)
        {
            return false;
        }
        if let Some([m0, m1, m2, m3]) = motor_i {
            for mi in [m0, m1, m2, m3] {
                if vals[mi] < -500 || vals[mi] > 10_000 {
                    return false;
                }
            }
        }
        true
    };

    while pos < end_pos {
        let ftype = buf[pos];
        pos += 1;
        match ftype {
            b'I' => {
                let next_pos =
                    match decode_field_values(buf, pos, end_pos, &i_enc[..n_fields], &mut raw_vals)
                    {
                        Ok(np) => np,
                        Err(FrameErr::Truncated) => {
                            truncated_tail = true;
                            break;
                        }
                        Err(FrameErr::Corrupt) => {
                            dropped_frames += 1;
                            have_i = false;
                            lost_sync = true;
                            continue;
                        }
                    };
                apply_predictors(
                    &raw_vals,
                    &i_pred[..n_fields],
                    false,
                    &prev,
                    &prev2,
                    last_main_time,
                    &mut cur,
                );
                let t_cur = cur[time_idx];
                let it_cur = cur[iter_idx];
                if !plausible(&cur) {
                    dropped_frames += 1;
                    continue;
                }
                if let Some(&last_t) = rows_time.last() {
                    let dt_us = t_cur - last_t;
                    let di = it_cur - last_iter;
                    if let Some((_res_iter, res_time)) = pending_resume {
                        if dt_us <= 0
                            || dt_us > MAX_RESUME_JUMP_US
                            || di < 0
                            || (t_cur - res_time).abs() > 5_000_000
                        {
                            dropped_frames += 1;
                            continue;
                        }
                    } else if !(0..=MAX_I_TIME_JUMP_US).contains(&dt_us) || di < 0 {
                        dropped_frames += 1;
                        continue;
                    }
                }
                if lost_sync && next_pos < end_pos && !is_valid_frame_byte(buf[next_pos]) {
                    dropped_frames += 1;
                    continue;
                }
                if pending_resume.is_some() {
                    if let Some(&last_t) = rows_time.last()
                        && t_cur - last_t > 150_000
                    {
                        explicit_gap_us.push((last_t, t_cur));
                    }
                    pending_resume = None;
                }
                if lost_sync {
                    resync_count += 1;
                    lost_sync = false;
                }
                pos = next_pos;
                prev.copy_from_slice(&cur);
                prev2.copy_from_slice(&cur);
                have_i = true;
                last_main_time = t_cur;
                last_iter = it_cur;
            }
            b'P' => {
                if !have_i {
                    continue;
                }
                let next_pos =
                    match decode_field_values(buf, pos, end_pos, &p_enc[..n_fields], &mut raw_vals)
                    {
                        Ok(np) => np,
                        Err(FrameErr::Truncated) => {
                            truncated_tail = true;
                            break;
                        }
                        Err(FrameErr::Corrupt) => {
                            dropped_frames += 1;
                            have_i = false;
                            lost_sync = true;
                            continue;
                        }
                    };
                apply_predictors(
                    &raw_vals,
                    &p_pred[..n_fields],
                    true,
                    &prev,
                    &prev2,
                    last_main_time,
                    &mut cur,
                );
                let t_cur = cur[time_idx];
                let it_cur = cur[iter_idx];
                let last_t = rows_time.last().copied().unwrap_or(0);
                let dt_us = t_cur - last_t;
                let di = it_cur - last_iter;
                if !(0..=MAX_P_TIME_JUMP_US).contains(&dt_us) || di < 0 || !plausible(&cur) {
                    dropped_frames += 1;
                    have_i = false;
                    lost_sync = true;
                    continue;
                }
                pos = next_pos;
                prev2.copy_from_slice(&prev);
                prev.copy_from_slice(&cur);
                last_main_time = t_cur;
                last_iter = it_cur;
            }
            b'S' => {
                if !s_enc.is_empty() {
                    let n = s_enc.len();
                    match decode_field_values(buf, pos, end_pos, &s_enc, &mut skip_buf[..n]) {
                        Ok(np) => pos = np,
                        Err(FrameErr::Truncated) => {
                            truncated_tail = true;
                            break;
                        }
                        Err(FrameErr::Corrupt) => {
                            have_i = false;
                            lost_sync = true;
                        }
                    }
                }
                continue;
            }
            b'G' => {
                if !g_enc.is_empty() {
                    let n = g_enc.len();
                    match decode_field_values(buf, pos, end_pos, &g_enc, &mut skip_buf[..n]) {
                        Ok(np) => pos = np,
                        Err(FrameErr::Truncated) => {
                            truncated_tail = true;
                            break;
                        }
                        Err(FrameErr::Corrupt) => {
                            have_i = false;
                            lost_sync = true;
                        }
                    }
                }
                continue;
            }
            b'H' => {
                if !h_enc.is_empty() {
                    let n = h_enc.len();
                    match decode_field_values(buf, pos, end_pos, &h_enc, &mut skip_buf[..n]) {
                        Ok(np) => pos = np,
                        Err(FrameErr::Truncated) => {
                            truncated_tail = true;
                            break;
                        }
                        Err(FrameErr::Corrupt) => {
                            have_i = false;
                            lost_sync = true;
                        }
                    }
                }
                continue;
            }
            b'E' => {
                match skip_event_frame(buf, pos, end_pos) {
                    Ok((np, action)) => {
                        pos = np;
                        match action {
                            EventAction::LogEnd => break,
                            EventAction::Resume(ri, rt) => {
                                pending_resume = Some((ri, rt));
                                have_i = false;
                            }
                            EventAction::Continue => {}
                        }
                    }
                    Err(FrameErr::Truncated) => {
                        truncated_tail = true;
                        break;
                    }
                    Err(FrameErr::Corrupt) => {
                        have_i = false;
                        lost_sync = true;
                    }
                }
                continue;
            }
            _ => {
                have_i = false;
                lost_sync = true;
                continue;
            }
        }

        // Transactional commit
        rows_time.push(cur[time_idx]);
        if let Some([g0, g1, g2]) = gyro_i {
            rows_gyro.push([cur[g0], cur[g1], cur[g2]]);
        }
        if let Some([m0, m1, m2, m3]) = motor_i {
            rows_motor.push([cur[m0], cur[m1], cur[m2], cur[m3]]);
        }
        if let Some([r0, r1, r2, r3]) = rc_i {
            rows_rc.push([cur[r0], cur[r1], cur[r2], cur[r3]]);
        }
        if let Some([q0, q1, q2]) = quat_i {
            rows_quat.push([cur[q0], cur[q1], cur[q2]]);
        }
        if let Some([e0, e1, e2, e3]) = erpm_i {
            rows_erpm.push([cur[e0], cur[e1], cur[e2], cur[e3]]);
        }
        if let Some(vi) = vbat_idx {
            rows_vbat.push(cur[vi]);
        }
        if let Some(ci) = curr_idx {
            rows_curr.push(cur[ci]);
        }
    }

    if rows_time.len() < 50 {
        return Ok(None);
    }

    let t_us0 = rows_time[0] as f64;
    let mut keep_indices = Vec::with_capacity(rows_time.len());
    let mut t_s = Vec::with_capacity(rows_time.len());
    let mut last_t = f64::NEG_INFINITY;
    for (idx, &tu) in rows_time.iter().enumerate() {
        let tv = (tu as f64 - t_us0) / 1e6;
        if tv.is_finite() && tv > last_t {
            keep_indices.push(idx);
            t_s.push(tv);
            last_t = tv;
        }
    }
    if t_s.len() < 50 {
        return Ok(None);
    }

    let duration_s = *t_s.last().unwrap_or(&0.0);

    // Pause gap collection
    let mut gap_intervals: Vec<(f64, f64)> = Vec::new();
    for (g0_us, g1_us) in explicit_gap_us {
        let gs = ((g0_us as f64 - t_us0) / 1e6).max(0.0);
        let ge = ((g1_us as f64 - t_us0) / 1e6).min(duration_s);
        if ge - gs > 0.15 {
            gap_intervals.push((gs, ge));
        }
    }
    let mut dt_all = Vec::with_capacity(t_s.len().saturating_sub(1));
    for i in 0..t_s.len() - 1 {
        let dt = t_s[i + 1] - t_s[i];
        dt_all.push(dt);
        if dt > 0.50 {
            let (gs, ge) = (t_s[i], t_s[i + 1]);
            if !gap_intervals
                .iter()
                .any(|&(a, b)| (gs - a).abs() < 0.05 && (ge - b).abs() < 0.05)
            {
                gap_intervals.push((gs, ge));
            }
        }
    }
    gap_intervals.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    // Gyro scaling
    let gyro_scale = parse_hex_or_f64(
        headers
            .get("gyro_scale")
            .map(String::as_str)
            .unwrap_or("0x3f800000"),
        1.0,
    );
    let high_res = headers
        .get("blackbox_high_resolution")
        .and_then(|s| s.split(',').next())
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(0);
    let gyro_dps: Vec<[f64; 3]> = if has_gyro {
        let scale = if (gyro_scale - 1.0).abs() < 1e-4 {
            if high_res != 0 { 0.1 } else { 1.0 }
        } else if gyro_scale > 0.0 && gyro_scale < 0.05 {
            gyro_scale * (180.0 / std::f64::consts::PI)
        } else {
            gyro_scale
        };
        keep_indices
            .iter()
            .map(|&idx| {
                let r = rows_gyro[idx];
                [
                    r[0] as f64 * scale,
                    r[1] as f64 * scale,
                    r[2] as f64 * scale,
                ]
            })
            .collect()
    } else {
        vec![[0.0; 3]; t_s.len()]
    };

    // Motor normalization
    let (motor_raw, motor_norm) = if has_motors {
        let m_span = ((maxmotor - minmotor) as f64).max(1.0);
        let minm = minmotor as f64;
        let mut mr = Vec::with_capacity(t_s.len());
        let mut mn = Vec::with_capacity(t_s.len());
        for &idx in &keep_indices {
            let r = rows_motor[idx];
            let raw = [r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64];
            let norm = [
                ((raw[0] - minm) / m_span).clamp(0.0, 1.0),
                ((raw[1] - minm) / m_span).clamp(0.0, 1.0),
                ((raw[2] - minm) / m_span).clamp(0.0, 1.0),
                ((raw[3] - minm) / m_span).clamp(0.0, 1.0),
            ];
            mr.push(raw);
            mn.push(norm);
        }
        (mr, mn)
    } else {
        (vec![[0.0; 4]; t_s.len()], vec![[0.0; 4]; t_s.len()])
    };

    // Optional eRPM -> mechanical RPM
    let mut erpm = None;
    let mut has_valid_rpm = false;
    if erpm_i.is_some() && !rows_erpm.is_empty() {
        let poles = headers
            .get("motor_poles")
            .and_then(|s| s.split(',').next())
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(12)
            .max(2) as f64;
        let scale_100 = 100.0 * (2.0 / poles);
        let scale_1 = 2.0 / poles;
        let mut pos_vals = Vec::new();
        let mut e100 = Vec::with_capacity(t_s.len());
        for &idx in &keep_indices {
            let r = rows_erpm[idx];
            let v = [
                r[0] as f64 * scale_100,
                r[1] as f64 * scale_100,
                r[2] as f64 * scale_100,
                r[3] as f64 * scale_100,
            ];
            for &x in &v {
                if x > 0.0 {
                    pos_vals.push(x);
                }
            }
            e100.push(v);
        }
        let arr: Vec<[f64; 4]> =
            if pos_vals.len() > 20 && percentile_f64(&pos_vals, 95.0) > 120_000.0 {
                keep_indices
                    .iter()
                    .map(|&idx| {
                        let r = rows_erpm[idx];
                        [
                            r[0] as f64 * scale_1,
                            r[1] as f64 * scale_1,
                            r[2] as f64 * scale_1,
                            r[3] as f64 * scale_1,
                        ]
                    })
                    .collect()
            } else {
                e100
            };
        let n = arr.len() as f64;
        let all_ok = (0..4).all(|c| {
            let cnt = arr
                .iter()
                .filter(|row| row[c] >= 600.0 && row[c] <= 90_000.0)
                .count();
            (cnt as f64 / n) >= 0.15
        });
        has_valid_rpm = all_ok;
        erpm = Some(arr);
    }

    let rc_cmd = if rc_i.is_some() && !rows_rc.is_empty() {
        Some(
            keep_indices
                .iter()
                .map(|&idx| {
                    let r = rows_rc[idx];
                    [r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64]
                })
                .collect(),
        )
    } else {
        None
    };

    let mut quat = None;
    let mut quat_scale_confident = true;
    if quat_i.is_some() && !rows_quat.is_empty() {
        let q_raw: Vec<[f64; 3]> = keep_indices
            .iter()
            .map(|&idx| {
                let r = rows_quat[idx];
                [r[0] as f64, r[1] as f64, r[2] as f64]
            })
            .collect();
        let (q_scale, conf) = detect_quat_scale(&headers, &q_raw);
        quat_scale_confident = conf;
        let mut q_arr: Vec<[f64; 4]> = Vec::with_capacity(q_raw.len());
        for q in &q_raw {
            let mut x = q[0] / q_scale;
            let mut y = q[1] / q_scale;
            let mut z = q[2] / q_scale;
            let n3 = (x * x + y * y + z * z).sqrt();
            if n3 > 1.0 {
                let d = n3.max(1e-9);
                x /= d;
                y /= d;
                z /= d;
            }
            let w = (1.0 - (x * x + y * y + z * z)).clamp(0.0, 1.0).sqrt();
            q_arr.push([w, x, y, z]);
        }
        for i in 1..q_arr.len() {
            let dot = q_arr[i - 1][0] * q_arr[i][0]
                + q_arr[i - 1][1] * q_arr[i][1]
                + q_arr[i - 1][2] * q_arr[i][2]
                + q_arr[i - 1][3] * q_arr[i][3];
            if dot < 0.0 {
                for v in &mut q_arr[i] {
                    *v = -*v;
                }
            }
        }
        quat = Some(q_arr);
    }

    let vbat = if vbat_idx.is_some() && !rows_vbat.is_empty() {
        let vb: Vec<f64> = keep_indices
            .iter()
            .map(|&idx| rows_vbat[idx] as f64)
            .collect();
        let med = median_f64(&vb);
        if med > 50.0 {
            Some(vb.into_iter().map(|x| x / 100.0).collect())
        } else {
            Some(vb)
        }
    } else {
        None
    };

    let curr = if curr_idx.is_some() && !rows_curr.is_empty() {
        Some(
            keep_indices
                .iter()
                .map(|&idx| rows_curr[idx] as f64 / 100.0)
                .collect(),
        )
    } else {
        None
    };

    let normal_dts: Vec<f64> = dt_all.iter().copied().filter(|&d| d <= 0.1).collect();
    let med_dt = if !normal_dts.is_empty() {
        median_f64(&normal_dts)
    } else {
        median_f64(&dt_all)
    };
    let fs = if med_dt > 1e-6 { 1.0 / med_dt } else { 500.0 };
    let sample_rate_hz = (fs * 100.0).round() / 100.0;
    let frame_count = t_s.len();

    Ok(Some(BblData {
        t_s,
        gyro_dps,
        motor_norm,
        motor_raw,
        erpm,
        rc_cmd,
        quat,
        vbat,
        curr,
        sample_rate_hz,
        duration_s,
        frame_count,
        headers,
        has_motor_data: has_motors,
        has_gyro_data: has_gyro,
        has_valid_rpm,
        quat_scale_confident,
        dropped_frames,
        resync_count,
        truncated_tail,
        gap_intervals,
    }))
}

pub fn parse_bbl_bytes(buf: &[u8], display_name: &str) -> Result<BblData> {
    if buf.len() < 2048 {
        return Err(FpvError::BblDecode(format!(
            "黑匣子文件过小或为空 ({} B): {display_name}",
            buf.len()
        )));
    }
    let mut starts = Vec::new();
    let mut idx = 0;
    while idx + BBL_HEADER_MARKER.len() <= buf.len() {
        if let Some(rel) = buf[idx..]
            .windows(BBL_HEADER_MARKER.len())
            .position(|w| w == BBL_HEADER_MARKER)
        {
            let found = idx + rel;
            starts.push(found);
            idx = found + BBL_HEADER_MARKER.len();
        } else {
            break;
        }
    }
    if starts.is_empty() {
        return Err(FpvError::BblDecode(format!(
            "未识别到有效的 Betaflight Blackbox 文件头: {display_name}"
        )));
    }

    let mut best: Option<BblData> = None;
    let mut last_err: Option<FpvError> = None;
    for (si, &s_pos) in starts.iter().enumerate() {
        let e_pos = starts.get(si + 1).copied().unwrap_or(buf.len());
        match decode_single_segment(buf, s_pos, e_pos) {
            Ok(Some(seg)) => {
                if best.as_ref().is_none_or(|b| seg.duration_s > b.duration_s) {
                    best = Some(seg);
                }
            }
            Ok(None) => {}
            Err(err) => last_err = Some(err),
        }
    }

    match best {
        Some(b) if b.frame_count >= 50 && b.duration_s >= 0.5 => Ok(b),
        _ => {
            if let Some(err) = last_err {
                Err(FpvError::BblDecode(format!(
                    "黑匣子 {display_name} 解码失败: {err}"
                )))
            } else {
                Err(FpvError::BblDecode(format!(
                    "黑匣子 {display_name} 中没有有效飞行帧（可能是未开启录制开关的 6KB 空日志）"
                )))
            }
        }
    }
}

pub fn parse_bbl<P: AsRef<Path>>(bbl_path: P) -> Result<BblData> {
    let path = bbl_path.as_ref();
    let display = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string());
    if !path.is_file() {
        return Err(FpvError::BblDecode(format!(
            "黑匣子文件不存在: {}",
            path.display()
        )));
    }
    let buf = fs::read(path)?;
    parse_bbl_bytes(&buf, &display)
}

pub fn is_blackbox_file_header<P: AsRef<Path>>(path: P) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut head = [0u8; 64];
    let Ok(n) = f.read(&mut head) else {
        return false;
    };
    head[..n]
        .windows(b"H Product:Blackbox".len())
        .any(|w| w == b"H Product:Blackbox")
}

/// Fast scan of BBL header datetime (UTC -> local) and approximate duration via I-frames.
pub fn read_bbl_quick_meta<P: AsRef<Path>>(bbl_path: P) -> BblQuickMeta {
    let path = bbl_path.as_ref();
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let meta_fs = fs::metadata(path).ok();
    let size = meta_fs.as_ref().map(|m| m.len()).unwrap_or(0);
    let mtime_dt: DateTime<Local> = meta_fs
        .and_then(|m| m.modified().ok())
        .map(DateTime::<Local>::from)
        .unwrap_or_else(Local::now);
    let fallback_ts =
        mtime_dt.timestamp() as f64 + f64::from(mtime_dt.timestamp_subsec_nanos()) * 1e-9;

    let mut out = BblQuickMeta {
        path: path.display().to_string(),
        name: name.clone(),
        size,
        valid: size >= 20_480,
        start_ts: fallback_ts,
        has_header_ts: false,
        start_time_str: mtime_dt.format("%Y-%m-%d %H:%M:%S").to_string(),
        duration_s: None,
        reason: if size >= 20_480 {
            String::new()
        } else {
            "空日志(<20KB，未开启录制开关)".to_string()
        },
    };

    if name.eq_ignore_ascii_case("btfl_all.bbl") {
        out.valid = false;
        out.reason = "跳过合并虚拟视图 btfl_all.bbl".to_string();
        return out;
    }

    if let Ok(mut f) = File::open(path) {
        let mut head = vec![0u8; 16384.min(size as usize)];
        if let Ok(n) = f.read(&mut head) {
            head.truncate(n);
            let mut pos = 0usize;
            while pos + 2 <= head.len() && &head[pos..pos + 2] == b"H " {
                let Some(rel_nl) = head[pos..].iter().position(|&b| b == b'\n') else {
                    break;
                };
                let nl = pos + rel_nl;
                let line = String::from_utf8_lossy(&head[pos + 2..nl]);
                if let Some(dt_str) = line.strip_prefix("Log start datetime:")
                    && let Ok(dt_utc) = DateTime::parse_from_rfc3339(dt_str.trim())
                {
                    let dt_local: DateTime<Local> = dt_utc.with_timezone(&Local);
                    out.start_ts = dt_local.timestamp() as f64
                        + f64::from(dt_local.timestamp_subsec_nanos()) * 1e-9;
                    out.has_header_ts = true;
                    out.start_time_str = dt_local.format("%Y-%m-%d %H:%M:%S").to_string();
                }
                pos = nl + 1;
            }

            if out.valid {
                let read_uvb = |buf: &[u8], mut idx: usize| -> (u64, usize) {
                    let mut v = 0u64;
                    let mut sh = 0u32;
                    while idx < buf.len() && sh <= 63 {
                        let b = buf[idx];
                        idx += 1;
                        v |= u64::from(b & 0x7F) << sh;
                        if (b & 0x80) == 0 {
                            break;
                        }
                        sh += 7;
                    }
                    (v, idx)
                };

                let first_i = head[pos..].iter().position(|&b| b == b'I').map(|r| pos + r);
                if let Some(fi) = first_i {
                    let (li_first, p2) = read_uvb(&head, fi + 1);
                    let (t_first, _) = read_uvb(&head, p2);

                    let tail_start = (pos as u64).max(size.saturating_sub(8192));
                    if f.seek(SeekFrom::Start(tail_start)).is_ok() {
                        let mut tail = Vec::new();
                        if f.read_to_end(&mut tail).is_ok() && tail.len() >= 10 {
                            let mut best_t = None;
                            for j in (0..=tail.len() - 10).rev() {
                                if tail[j] == b'I' {
                                    let (li2, k2) = read_uvb(&tail, j + 1);
                                    let (t2, _) = read_uvb(&tail, k2);
                                    if li2 > li_first.saturating_add(64)
                                        && t2 > t_first.saturating_add(100_000)
                                    {
                                        let ratio = (t2 - t_first) as f64 / (li2 - li_first) as f64;
                                        if (80.0..=600.0).contains(&ratio) {
                                            best_t = Some((t2 - t_first) as f64 / 1e6);
                                            break;
                                        }
                                    }
                                }
                            }
                            if let Some(bt) = best_t
                                && (0.5..=3600.0).contains(&bt)
                            {
                                out.duration_s = Some((bt * 100.0).round() / 100.0);
                            }
                        }
                    }
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uvb(mut v: u64) -> Vec<u8> {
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
    }

    fn svb(v: i64) -> Vec<u8> {
        let u = if v >= 0 {
            (v as u64) << 1
        } else {
            ((-v as u64) << 1) - 1
        };
        uvb(u)
    }

    #[test]
    fn synthetic_q15_10deg_and_logging_resume_gap() {
        let sin5 = (5.0f64.to_radians().sin() * 32767.0).round() as i64;
        let hdr = concat!(
            "H Product:Blackbox flight data recorder by Nicholas Sherlock\n",
            "H Data version:2\n",
            "H Firmware type:Betaflight\n",
            "H Firmware revision:Betaflight 2025.12.2 (79065c96b) STM32G47X\n",
            "H Field I name:loopIteration,time,gyroADC[0],gyroADC[1],gyroADC[2],",
            "motor[0],motor[1],motor[2],motor[3],imuQuaternion[0],imuQuaternion[1],imuQuaternion[2]\n",
            "H Field I signed:0,0,1,1,1,0,0,0,0,1,1,1\n",
            "H Field I predictor:0,0,0,0,0,0,0,0,0,0,0,0\n",
            "H Field I encoding:1,1,0,0,0,1,1,1,1,0,0,0\n",
            "H Field P predictor:6,1,1,1,1,1,1,1,1,1,1,1\n",
            "H Field P encoding:9,1,0,0,0,0,0,0,0,0,0,0\n",
            "H motorOutput:238,2047\n",
            "H gyro_scale:0x3f800000\n"
        );
        let mut buf = hdr.as_bytes().to_vec();
        let push_i = |buf: &mut Vec<u8>, it: u64, t_us: u64, m_val: u64| {
            buf.push(b'I');
            buf.extend(uvb(it));
            buf.extend(uvb(t_us));
            buf.extend(svb(10));
            buf.extend(svb(-5));
            buf.extend(svb(2));
            for _ in 0..4 {
                buf.extend(uvb(m_val));
            }
            buf.extend(svb(sin5));
            buf.extend(svb(0));
            buf.extend(svb(0));
        };

        for k in 0..35u64 {
            push_i(&mut buf, k, k * 2000, 800 + k * 4);
        }
        let resume_t = 34 * 2000 + 4_000_000;
        buf.push(b'E');
        buf.push(EVT_LOGGING_RESUME);
        buf.extend(uvb(2035));
        buf.extend(uvb(resume_t));
        for k in 0..35u64 {
            push_i(&mut buf, 2035 + k, resume_t + k * 2000, 900 + k * 4);
        }
        buf.extend_from_slice(b"E\xffEnd of log\0");

        let seg = decode_single_segment(&buf, 0, buf.len())
            .expect("decode ok")
            .expect("segment present");
        assert_eq!(seg.frame_count, 70);
        assert_eq!(seg.gap_intervals.len(), 1);
        assert!(((seg.gap_intervals[0].1 - seg.gap_intervals[0].0) - 4.0).abs() < 0.01);
        let q = seg.quat.as_ref().expect("quat present")[0];
        let cos_t = (1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2])).clamp(-1.0, 1.0);
        let deg = cos_t.acos().to_degrees();
        assert!((deg - 10.0).abs() < 0.05, "deg={deg}");
    }

    #[test]
    fn missing_motors_flagged() {
        let hdr = concat!(
            "H Product:Blackbox flight data recorder\n",
            "H Data version:2\n",
            "H Field I name:loopIteration,time,gyroADC[0],gyroADC[1],gyroADC[2]\n",
            "H Field I signed:0,0,1,1,1\n",
            "H Field I predictor:0,0,0,0,0\n",
            "H Field I encoding:1,1,0,0,0\n",
            "H Field P predictor:6,1,1,1,1\n",
            "H Field P encoding:9,1,0,0,0\n"
        );
        let mut buf = hdr.as_bytes().to_vec();
        for k in 0..60u64 {
            buf.push(b'I');
            buf.extend(uvb(k));
            buf.extend(uvb(k * 2000));
            buf.extend(svb(10));
            buf.extend(svb(20));
            buf.extend(svb(30));
        }
        let seg = decode_single_segment(&buf, 0, buf.len())
            .expect("decode ok")
            .expect("segment present");
        assert!(!seg.has_motor_data);
        assert!(seg.has_gyro_data);
    }

    #[test]
    fn truncated_tail_never_forges_zero_frame() {
        let hdr = concat!(
            "H Product:Blackbox flight data recorder\n",
            "H Data version:2\n",
            "H Field I name:loopIteration,time,gyroADC[0],gyroADC[1],gyroADC[2],motor[0],motor[1],motor[2],motor[3]\n",
            "H Field I signed:0,0,1,1,1,0,0,0,0\n",
            "H Field I predictor:0,0,0,0,0,0,0,0,0\n",
            "H Field I encoding:1,1,0,0,0,1,1,1,1\n",
            "H Field P predictor:6,1,1,1,1,1,1,1,1\n",
            "H Field P encoding:9,1,0,0,0,0,0,0,0\n"
        );
        let mut buf = hdr.as_bytes().to_vec();
        for k in 0..60u64 {
            buf.push(b'I');
            buf.extend(uvb(k));
            buf.extend(uvb(k * 2000));
            buf.extend(svb(100));
            buf.extend(svb(-50));
            buf.extend(svb(25));
            for _ in 0..4 {
                buf.extend(uvb(1200));
            }
        }
        // Append partial truncated I-frame at EOF
        buf.push(b'I');
        buf.extend(uvb(60));
        buf.extend(uvb(60 * 2000));
        buf.extend(svb(100));
        let seg = decode_single_segment(&buf, 0, buf.len())
            .expect("decode ok")
            .expect("segment present");
        assert_eq!(seg.frame_count, 60);
        assert!(seg.truncated_tail);
        assert_eq!(seg.gyro_dps[59], [100.0, -50.0, 25.0]);
    }
}
