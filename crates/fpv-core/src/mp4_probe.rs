//! Pure-Rust ISO BMFF / MP4 container prober.
//!
//! Replaces external `ffprobe.exe` completely: reads `mvhd`, `trak`, `mdhd`,
//! `hdlr`, `stsd`, and `stts` directly from MP4/MOV boxes in < 1 ms even on
//! multi-GB 4K DJI O4 Pro footage.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use chrono::{DateTime, Local, NaiveDateTime, TimeZone};
use serde::{Deserialize, Serialize};

use crate::error::{FpvError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoxHeader {
    pub typ: [u8; 4],
    pub pos: u64,
    pub size: u64,
    pub hdr_len: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MvhdInfo {
    pub version: u8,
    pub timescale: u32,
    pub duration_units: u64,
    pub duration_s: f64,
    pub next_track_id: u32,
}

#[derive(Debug, Clone)]
pub struct Mp4Layout {
    pub file_size: u64,
    pub top_boxes: Vec<BoxHeader>,
    pub moov_at_end: bool,
    pub mvhd: MvhdInfo,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoInfo {
    pub path: String,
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

pub fn read_atoms_buf(
    buf: &[u8],
    start: usize,
    end: usize,
    strict: bool,
) -> Result<Vec<BoxHeader>> {
    let mut atoms = Vec::new();
    let mut pos = start;
    while pos + 8 <= end {
        let size32 = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
        let typ = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
        let (size, hdr) = if size32 == 1 {
            if pos + 16 > end {
                if strict {
                    return Err(FpvError::Mp4(format!(
                        "MP4 原子 64 位扩展头被截断: {:?} pos={pos}",
                        String::from_utf8_lossy(&typ)
                    )));
                }
                break;
            }
            let s64 = u64::from_be_bytes([
                buf[pos + 8],
                buf[pos + 9],
                buf[pos + 10],
                buf[pos + 11],
                buf[pos + 12],
                buf[pos + 13],
                buf[pos + 14],
                buf[pos + 15],
            ]);
            (s64, 16u64)
        } else if size32 == 0 {
            ((end - pos) as u64, 8u64)
        } else {
            (u64::from(size32), 8u64)
        };
        if size < hdr || pos as u64 + size > end as u64 {
            if strict {
                return Err(FpvError::Mp4(format!(
                    "MP4 原子越界或被截断: {:?} pos={pos} size={size} end={end}",
                    String::from_utf8_lossy(&typ)
                )));
            }
            break;
        }
        atoms.push(BoxHeader {
            typ,
            pos: pos as u64,
            size,
            hdr_len: hdr,
        });
        pos += size as usize;
    }
    if strict && pos != end {
        return Err(FpvError::Mp4(format!(
            "MP4 原子尾部残留未完整字节: pos={pos} end={end}"
        )));
    }
    Ok(atoms)
}

pub fn find_atom_buf(
    buf: &[u8],
    start: usize,
    end: usize,
    target: &[u8; 4],
    strict: bool,
) -> Result<Option<BoxHeader>> {
    for a in read_atoms_buf(buf, start, end, strict)? {
        if &a.typ == target {
            return Ok(Some(a));
        }
    }
    Ok(None)
}

pub fn parse_mvhd_payload(pl: &[u8]) -> Result<MvhdInfo> {
    if pl.len() < 20 {
        return Err(FpvError::Mp4("MP4 mvhd 原子长度异常".into()));
    }
    let ver = pl[0];
    match ver {
        0 => {
            if pl.len() < 100 {
                return Err(FpvError::Mp4("MP4 mvhd (v0) 原子被截断".into()));
            }
            let ts = u32::from_be_bytes([pl[12], pl[13], pl[14], pl[15]]);
            let dur = u64::from(u32::from_be_bytes([pl[16], pl[17], pl[18], pl[19]]));
            let next_id = u32::from_be_bytes([pl[96], pl[97], pl[98], pl[99]]);
            Ok(MvhdInfo {
                version: 0,
                timescale: ts,
                duration_units: dur,
                duration_s: if ts > 0 {
                    dur as f64 / f64::from(ts)
                } else {
                    0.0
                },
                next_track_id: next_id,
            })
        }
        1 => {
            if pl.len() < 112 {
                return Err(FpvError::Mp4("MP4 mvhd (v1) 原子被截断".into()));
            }
            let ts = u32::from_be_bytes([pl[20], pl[21], pl[22], pl[23]]);
            let dur = u64::from_be_bytes([
                pl[24], pl[25], pl[26], pl[27], pl[28], pl[29], pl[30], pl[31],
            ]);
            let next_id = u32::from_be_bytes([pl[108], pl[109], pl[110], pl[111]]);
            Ok(MvhdInfo {
                version: 1,
                timescale: ts,
                duration_units: dur,
                duration_s: if ts > 0 {
                    dur as f64 / f64::from(ts)
                } else {
                    0.0
                },
                next_track_id: next_id,
            })
        }
        _ => Err(FpvError::Mp4(format!("不支持的 mvhd 版本: {ver}"))),
    }
}

pub fn parse_mdhd_payload(pl: &[u8]) -> Result<(u8, u32, u64)> {
    if pl.len() < 20 {
        return Err(FpvError::Mp4("MP4 mdhd 原子长度异常".into()));
    }
    let ver = pl[0];
    match ver {
        0 => {
            if pl.len() < 24 {
                return Err(FpvError::Mp4("MP4 mdhd (v0) 原子被截断".into()));
            }
            let ts = u32::from_be_bytes([pl[12], pl[13], pl[14], pl[15]]);
            let dur = u64::from(u32::from_be_bytes([pl[16], pl[17], pl[18], pl[19]]));
            Ok((0, ts, dur))
        }
        1 => {
            if pl.len() < 36 {
                return Err(FpvError::Mp4("MP4 mdhd (v1) 原子被截断".into()));
            }
            let ts = u32::from_be_bytes([pl[20], pl[21], pl[22], pl[23]]);
            let dur = u64::from_be_bytes([
                pl[24], pl[25], pl[26], pl[27], pl[28], pl[29], pl[30], pl[31],
            ]);
            Ok((1, ts, dur))
        }
        _ => Err(FpvError::Mp4(format!("不支持的 mdhd 版本: {ver}"))),
    }
}

pub fn read_mp4_layout<P: AsRef<Path>>(mp4_path: P) -> Result<Mp4Layout> {
    let path = mp4_path.as_ref();
    let display = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string());
    let file_size = fs::metadata(path)?.len();
    if file_size < 16 {
        return Err(FpvError::Mp4(format!("MP4 文件过小或损坏: {display}")));
    }

    let mut f = File::open(path)?;
    let mut top = Vec::new();
    let mut mvhd_info = MvhdInfo::default();
    let mut pos = 0u64;

    while pos + 8 <= file_size {
        f.seek(SeekFrom::Start(pos))?;
        let mut hdr = [0u8; 8];
        f.read_exact(&mut hdr)?;
        let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let typ = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let (size, hlen) = if size32 == 1 {
            let mut ext = [0u8; 8];
            f.read_exact(&mut ext)?;
            (u64::from_be_bytes(ext), 16u64)
        } else if size32 == 0 {
            (file_size - pos, 8u64)
        } else {
            (u64::from(size32), 8u64)
        };
        if size < hlen || pos.saturating_add(size) > file_size {
            return Err(FpvError::Mp4(format!(
                "MP4 文件损坏或被截断（顶层原子 {:?} 越界: pos={pos}, size={size}, file_size={file_size}）",
                String::from_utf8_lossy(&typ)
            )));
        }
        top.push(BoxHeader {
            typ,
            pos,
            size,
            hdr_len: hlen,
        });
        if &typ == b"moov" {
            let read_len = (size - hlen).min(4096) as usize;
            let mut moov_head = vec![0u8; read_len];
            f.seek(SeekFrom::Start(pos + hlen))?;
            f.read_exact(&mut moov_head)?;
            if let Some(m) = find_atom_buf(&moov_head, 0, moov_head.len(), b"mvhd", false)? {
                let s = (m.pos + m.hdr_len) as usize;
                let e = (m.pos + m.size) as usize;
                mvhd_info = parse_mvhd_payload(&moov_head[s..e])?;
            }
        }
        pos += size;
    }

    if pos != file_size {
        return Err(FpvError::Mp4(format!(
            "MP4 顶层原子未完整覆盖文件末尾（疑似拷贝中断截断: pos={pos}, file_size={file_size}）"
        )));
    }

    let moov_at_end = top.last().is_some_and(|b| &b.typ == b"moov");
    Ok(Mp4Layout {
        file_size,
        top_boxes: top,
        moov_at_end,
        mvhd: mvhd_info,
    })
}

/// Extract local Unix timestamp from DJI 14-digit filename stamp `YYYYMMDDHHMMSS`.
pub fn parse_dji_filename_ts(name: &str) -> Option<f64> {
    let bytes = name.as_bytes();
    if bytes.len() < 14 {
        return None;
    }
    for i in 0..=bytes.len() - 14 {
        let prev_is_digit = i > 0 && bytes[i - 1].is_ascii_digit();
        let next_is_digit = i + 14 < bytes.len() && bytes[i + 14].is_ascii_digit();
        if !prev_is_digit && !next_is_digit && bytes[i..i + 14].iter().all(u8::is_ascii_digit) {
            let s = &name[i..i + 14];
            if let Ok(naive) = NaiveDateTime::parse_from_str(s, "%Y%m%d%H%M%S")
                && let Some(dt) = Local.from_local_datetime(&naive).earliest()
            {
                return Some(dt.timestamp() as f64);
            }
        }
    }
    None
}

/// Extract 4-digit DJI sequence counter from `DJI_YYYYMMDDHHMMSS_SSSS_...`.
pub fn parse_dji_filename_seq(name: &str) -> Option<u32> {
    let up = name.to_ascii_uppercase();
    let idx = up.find("DJI_")?;
    let rest = &up[idx + 4..];
    let bytes = rest.as_bytes();
    // 14 digits + '_' + 4 digits + '_'
    if bytes.len() < 20 {
        return None;
    }
    if bytes[..14].iter().all(u8::is_ascii_digit)
        && bytes[14] == b'_'
        && bytes[15..19].iter().all(u8::is_ascii_digit)
        && bytes[19] == b'_'
    {
        return rest[15..19].parse::<u32>().ok();
    }
    None
}

fn codec_name_from_fourcc(fourcc: &[u8; 4]) -> String {
    match fourcc {
        b"hvc1" | b"hev1" => "hevc".to_string(),
        b"avc1" | b"avc3" => "h264".to_string(),
        b"mp4v" => "mpeg4".to_string(),
        b"jpeg" | b"mjpa" | b"mjpb" => "mjpeg".to_string(),
        b"apch" | b"apcn" | b"apcs" | b"apco" => "prores".to_string(),
        _ => String::from_utf8_lossy(fourcc).trim().to_ascii_lowercase(),
    }
}

pub fn read_video_track_exact_duration_s<P: AsRef<Path>>(mp4_path: P) -> Result<f64> {
    let layout = read_mp4_layout(&mp4_path)?;
    if let Some(moov) = layout.top_boxes.iter().find(|b| &b.typ == b"moov") {
        let mut f = File::open(mp4_path.as_ref())?;
        f.seek(SeekFrom::Start(moov.pos))?;
        let mut mbuf = vec![0u8; moov.size as usize];
        f.read_exact(&mut mbuf)?;
        for child in read_atoms_buf(&mbuf, moov.hdr_len as usize, mbuf.len(), true)? {
            if &child.typ != b"trak" {
                continue;
            }
            let ts = (child.pos + child.hdr_len) as usize;
            let te = (child.pos + child.size) as usize;
            let Some(mdia) = find_atom_buf(&mbuf, ts, te, b"mdia", true)? else {
                continue;
            };
            let ms = (mdia.pos + mdia.hdr_len) as usize;
            let me = (mdia.pos + mdia.size) as usize;
            let Some(hdlr) = find_atom_buf(&mbuf, ms, me, b"hdlr", true)? else {
                continue;
            };
            let hs = (hdlr.pos + hdlr.hdr_len) as usize;
            if hs + 12 <= mbuf.len() && &mbuf[hs + 8..hs + 12] == b"vide" {
                // Skip MJPEG cover art tracks (1-frame thumbnail)
                if let Some(minf) = find_atom_buf(&mbuf, ms, me, b"minf", true)?
                    && let Some(stbl) = find_atom_buf(
                        &mbuf,
                        (minf.pos + minf.hdr_len) as usize,
                        (minf.pos + minf.size) as usize,
                        b"stbl",
                        true,
                    )?
                    && let Some(stsd) = find_atom_buf(
                        &mbuf,
                        (stbl.pos + stbl.hdr_len) as usize,
                        (stbl.pos + stbl.size) as usize,
                        b"stsd",
                        true,
                    )?
                {
                    let sp = (stsd.pos + stsd.hdr_len) as usize;
                    if sp + 16 <= (stsd.pos + stsd.size) as usize {
                        let fourcc = [mbuf[sp + 12], mbuf[sp + 13], mbuf[sp + 14], mbuf[sp + 15]];
                        if codec_name_from_fourcc(&fourcc) == "mjpeg" {
                            continue;
                        }
                    }
                }
                if let Some(mdhd) = find_atom_buf(&mbuf, ms, me, b"mdhd", true)? {
                    let (_, md_ts, md_dur) = parse_mdhd_payload(
                        &mbuf[(mdhd.pos + mdhd.hdr_len) as usize..(mdhd.pos + mdhd.size) as usize],
                    )?;
                    if md_ts > 0 && md_dur > 0 {
                        return Ok(md_dur as f64 / f64::from(md_ts));
                    }
                }
            }
        }
    }
    Ok(layout.mvhd.duration_s)
}

/// Pure-Rust native video prober (no `ffprobe` required).
pub fn probe_video_info<P: AsRef<Path>>(mp4_path: P) -> Result<VideoInfo> {
    let path = mp4_path.as_ref();
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let layout = read_mp4_layout(path)?;
    let moov = layout
        .top_boxes
        .iter()
        .find(|b| &b.typ == b"moov")
        .ok_or_else(|| FpvError::Mp4(format!("MP4 缺少 moov 原子: {name}")))?;

    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(moov.pos))?;
    let mut mbuf = vec![0u8; moov.size as usize];
    f.read_exact(&mut mbuf)?;

    let mut width = 0u32;
    let mut height = 0u32;
    let mut codec = String::new();
    let mut fps = 0.0f64;
    let mut has_djmd = false;
    let mut has_audio = false;
    let mut video_dur_s = 0.0f64;

    for child in read_atoms_buf(&mbuf, moov.hdr_len as usize, mbuf.len(), true)? {
        if &child.typ != b"trak" {
            continue;
        }
        let ts = (child.pos + child.hdr_len) as usize;
        let te = (child.pos + child.size) as usize;
        let Some(mdia) = find_atom_buf(&mbuf, ts, te, b"mdia", true)? else {
            continue;
        };
        let ms = (mdia.pos + mdia.hdr_len) as usize;
        let me = (mdia.pos + mdia.size) as usize;
        let Some(hdlr) = find_atom_buf(&mbuf, ms, me, b"hdlr", true)? else {
            continue;
        };
        let hs = (hdlr.pos + hdlr.hdr_len) as usize;
        if hs + 12 > (hdlr.pos + hdlr.size) as usize {
            continue;
        }
        let hdlr_type = &mbuf[hs + 8..hs + 12];
        if hdlr_type == b"soun" {
            has_audio = true;
        }

        let mdhd_info = if let Some(mdhd) = find_atom_buf(&mbuf, ms, me, b"mdhd", true)? {
            parse_mdhd_payload(
                &mbuf[(mdhd.pos + mdhd.hdr_len) as usize..(mdhd.pos + mdhd.size) as usize],
            )
            .ok()
        } else {
            None
        };

        let Some(minf) = find_atom_buf(&mbuf, ms, me, b"minf", true)? else {
            continue;
        };
        let Some(stbl) = find_atom_buf(
            &mbuf,
            (minf.pos + minf.hdr_len) as usize,
            (minf.pos + minf.size) as usize,
            b"stbl",
            true,
        )?
        else {
            continue;
        };
        let stbl_s = (stbl.pos + stbl.hdr_len) as usize;
        let stbl_e = (stbl.pos + stbl.size) as usize;

        let mut entry_fourcc: Option<[u8; 4]> = None;
        let mut entry_w = 0u32;
        let mut entry_h = 0u32;
        if let Some(stsd) = find_atom_buf(&mbuf, stbl_s, stbl_e, b"stsd", true)? {
            let sp = (stsd.pos + stsd.hdr_len) as usize;
            let se = (stsd.pos + stsd.size) as usize;
            if sp + 16 <= se {
                let cnt =
                    u32::from_be_bytes([mbuf[sp + 4], mbuf[sp + 5], mbuf[sp + 6], mbuf[sp + 7]]);
                if cnt >= 1 {
                    let fcc = [mbuf[sp + 12], mbuf[sp + 13], mbuf[sp + 14], mbuf[sp + 15]];
                    entry_fourcc = Some(fcc);
                    if &fcc == b"djmd" {
                        has_djmd = true;
                    }
                    // VisualSampleEntry layout: entry starts at sp+8:
                    // [0..4] size, [4..8] fourcc, [8..14] reserved(6), [14..16] data_ref_idx,
                    // [16..32] pre_defined+reserved(16), [32..34] width, [34..36] height
                    if hdlr_type == b"vide" && sp + 8 + 36 <= se {
                        entry_w = u32::from(u16::from_be_bytes([mbuf[sp + 40], mbuf[sp + 41]]));
                        entry_h = u32::from(u16::from_be_bytes([mbuf[sp + 42], mbuf[sp + 43]]));
                    }
                }
            }
        }

        if hdlr_type == b"vide" && width == 0 {
            let c_name = entry_fourcc
                .as_ref()
                .map(codec_name_from_fourcc)
                .unwrap_or_default();
            if c_name != "mjpeg" {
                width = entry_w;
                height = entry_h;
                codec = c_name;
                if let Some((_, md_ts, md_dur)) = mdhd_info
                    && md_ts > 0
                {
                    if md_dur > 0 {
                        video_dur_s = md_dur as f64 / f64::from(md_ts);
                    }
                    if let Some(stts) = find_atom_buf(&mbuf, stbl_s, stbl_e, b"stts", true)? {
                        let tp = (stts.pos + stts.hdr_len) as usize;
                        let te_b = (stts.pos + stts.size) as usize;
                        if tp + 8 <= te_b {
                            let cnt = u32::from_be_bytes([
                                mbuf[tp + 4],
                                mbuf[tp + 5],
                                mbuf[tp + 6],
                                mbuf[tp + 7],
                            ]) as usize;
                            let mut total_samples = 0u64;
                            let mut total_ticks = 0u64;
                            for i in 0..cnt {
                                let off = tp + 8 + i * 8;
                                if off + 8 > te_b {
                                    break;
                                }
                                let sc = u64::from(u32::from_be_bytes([
                                    mbuf[off],
                                    mbuf[off + 1],
                                    mbuf[off + 2],
                                    mbuf[off + 3],
                                ]));
                                let sd = u64::from(u32::from_be_bytes([
                                    mbuf[off + 4],
                                    mbuf[off + 5],
                                    mbuf[off + 6],
                                    mbuf[off + 7],
                                ]));
                                total_samples += sc;
                                total_ticks += sc * sd;
                            }
                            if total_samples > 0 && total_ticks > 0 {
                                let raw_fps =
                                    (total_samples as f64 * f64::from(md_ts)) / total_ticks as f64;
                                fps = (raw_fps * 1000.0).round() / 1000.0;
                            }
                        }
                    }
                }
            }
        }
    }

    let duration_s = if layout.mvhd.duration_s > 0.0 {
        layout.mvhd.duration_s
    } else {
        video_dur_s
    };

    let mtime_ts = fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .map(|st| {
            let dt: DateTime<Local> = st.into();
            dt.timestamp() as f64
        })
        .unwrap_or(0.0);
    let start_ts = parse_dji_filename_ts(&name).unwrap_or(mtime_ts);

    Ok(VideoInfo {
        path: path.display().to_string(),
        name,
        size: layout.file_size,
        duration_s,
        width,
        height,
        codec,
        fps,
        has_djmd,
        has_audio,
        start_ts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dji_filename_ts_and_seq() {
        assert!(parse_dji_filename_ts("DJI_20261227162110_0011_D.MP4").is_some());
        assert_eq!(
            parse_dji_filename_seq("DJI_20261227162110_0011_D.MP4"),
            Some(11)
        );
        assert_eq!(
            parse_dji_filename_seq("DJI_20261227162453_0012_D.MP4"),
            Some(12)
        );
        assert_eq!(parse_dji_filename_seq("DJI_0013.MOV"), None);
    }
}
