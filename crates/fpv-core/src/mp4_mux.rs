//! Bit-exact ISO BMFF box-level DJI O3/O4 MP4 lossless ALAC injector & >4GB multi-segment merger.
//!
//! Preserves 100% of original HEVC/H.264 video bitstreams, `djmd`/`dbgi` gyro metadata tracks,
//! and `udta`/`meta` camera calibration atoms without re-encoding or external `ffmpeg`.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

use crate::alac::{EncodedAlac, encode_pcm16_stereo_to_alac, pack_box, slice_pcm16_stereo};
use crate::error::{FpvError, Result};
use crate::mp4_probe::{
    find_atom_buf, parse_mdhd_payload, parse_mvhd_payload, read_atoms_buf, read_mp4_layout,
    read_video_track_exact_duration_s,
};

const UNSUPPORTED_MERGE_STBL_ATOMS: &[[u8; 4]] = &[
    *b"sbgp", *b"sgpd", *b"stdp", *b"padb", *b"sdtp", *b"subs", *b"saiz", *b"saio", *b"cslg",
];

#[derive(Debug, Clone)]
pub struct TrakTables {
    pub trak_bytes: Vec<u8>,
    pub track_id: u32,
    pub elst_entries: Option<Vec<(u64, i64, i32)>>,
    pub stbl_types: HashSet<[u8; 4]>,
    pub hdlr_type: [u8; 4],
    pub mdhd_ts: u32,
    pub mdhd_dur: u64,
    pub stsd: Vec<u8>,
    pub stts: Vec<(u32, u32)>,
    pub ctts: Option<Vec<(u32, i32)>>,
    pub ctts_ver: u8,
    pub stss: Option<Vec<u32>>,
    pub stsc: Vec<(u32, u32, u32)>,
    pub fixed_sz: u32,
    pub sample_cnt: u32,
    pub sample_sizes: Option<Vec<u32>>,
    pub chunk_offsets: Vec<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MuxResult {
    pub output_path: String,
    pub overwrote_existing: bool,
    pub output_size: u64,
    pub orig_size: u64,
    pub segment_count: usize,
    pub audio_track_id: Option<u32>,
    pub video_duration_s: f64,
}

fn parse_tkhd_track_id(payload: &[u8]) -> Result<u32> {
    if payload.len() < 20 {
        return Err(FpvError::Mp4("MP4 tkhd 原子长度异常".into()));
    }
    match payload[0] {
        0 => {
            if payload.len() < 24 {
                return Err(FpvError::Mp4("MP4 tkhd (v0) 原子被截断".into()));
            }
            Ok(u32::from_be_bytes([
                payload[12],
                payload[13],
                payload[14],
                payload[15],
            ]))
        }
        1 => {
            if payload.len() < 36 {
                return Err(FpvError::Mp4("MP4 tkhd (v1) 原子被截断".into()));
            }
            Ok(u32::from_be_bytes([
                payload[20],
                payload[21],
                payload[22],
                payload[23],
            ]))
        }
        v => Err(FpvError::Mp4(format!("不支持的 tkhd 版本: {v}"))),
    }
}

fn parse_elst_entries(payload: &[u8]) -> Result<Vec<(u64, i64, i32)>> {
    if payload.len() < 8 {
        return Err(FpvError::Mp4("MP4 elst 原子长度异常".into()));
    }
    let ver = payload[0];
    let cnt = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
    let entry_sz = match ver {
        0 => 12,
        1 => 20,
        _ => return Err(FpvError::Mp4(format!("不支持的 elst 版本: {ver}"))),
    };
    if payload.len() < 8 + cnt * entry_sz {
        return Err(FpvError::Mp4("MP4 elst 原子被截断".into()));
    }
    let mut entries = Vec::with_capacity(cnt);
    for i in 0..cnt {
        let o = 8 + i * entry_sz;
        if ver == 0 {
            let sd = u64::from(u32::from_be_bytes([
                payload[o],
                payload[o + 1],
                payload[o + 2],
                payload[o + 3],
            ]));
            let mt = i64::from(i32::from_be_bytes([
                payload[o + 4],
                payload[o + 5],
                payload[o + 6],
                payload[o + 7],
            ]));
            let rate = i32::from_be_bytes([
                payload[o + 8],
                payload[o + 9],
                payload[o + 10],
                payload[o + 11],
            ]);
            entries.push((sd, mt, rate));
        } else {
            let sd = u64::from_be_bytes(payload[o..o + 8].try_into().unwrap());
            let mt = i64::from_be_bytes(payload[o + 8..o + 16].try_into().unwrap());
            let rate = i32::from_be_bytes(payload[o + 16..o + 20].try_into().unwrap());
            entries.push((sd, mt, rate));
        }
    }
    Ok(entries)
}

pub fn extract_trak_tables(trak_bytes: &[u8]) -> Result<TrakTables> {
    let top = read_atoms_buf(trak_bytes, 0, trak_bytes.len(), true)?;
    if top.len() != 1 || &top[0].typ != b"trak" {
        return Err(FpvError::Mp4("无效的 trak 盒结构".into()));
    }
    let trak_s = (top[0].pos + top[0].hdr_len) as usize;
    let trak_e = (top[0].pos + top[0].size) as usize;

    let tkhd = find_atom_buf(trak_bytes, trak_s, trak_e, b"tkhd", true)?
        .ok_or_else(|| FpvError::Mp4("trak 缺少 tkhd 盒子".into()))?;
    let track_id = parse_tkhd_track_id(
        &trak_bytes[(tkhd.pos + tkhd.hdr_len) as usize..(tkhd.pos + tkhd.size) as usize],
    )?;

    let mut elst_entries = None;
    if let Some(edts) = find_atom_buf(trak_bytes, trak_s, trak_e, b"edts", true)?
        && let Some(elst) = find_atom_buf(
            trak_bytes,
            (edts.pos + edts.hdr_len) as usize,
            (edts.pos + edts.size) as usize,
            b"elst",
            true,
        )?
    {
        elst_entries = Some(parse_elst_entries(
            &trak_bytes[(elst.pos + elst.hdr_len) as usize..(elst.pos + elst.size) as usize],
        )?);
    }

    let mdia = find_atom_buf(trak_bytes, trak_s, trak_e, b"mdia", true)?
        .ok_or_else(|| FpvError::Mp4("trak 缺少 mdia 盒子".into()))?;
    let mdia_s = (mdia.pos + mdia.hdr_len) as usize;
    let mdia_e = (mdia.pos + mdia.size) as usize;
    let mdhd = find_atom_buf(trak_bytes, mdia_s, mdia_e, b"mdhd", true)?
        .ok_or_else(|| FpvError::Mp4("mdia 缺少 mdhd 盒子".into()))?;
    let hdlr = find_atom_buf(trak_bytes, mdia_s, mdia_e, b"hdlr", true)?
        .ok_or_else(|| FpvError::Mp4("mdia 缺少 hdlr 盒子".into()))?;
    let minf = find_atom_buf(trak_bytes, mdia_s, mdia_e, b"minf", true)?
        .ok_or_else(|| FpvError::Mp4("mdia 缺少 minf 盒子".into()))?;

    let (_, mdhd_ts, mdhd_dur) = parse_mdhd_payload(
        &trak_bytes[(mdhd.pos + mdhd.hdr_len) as usize..(mdhd.pos + mdhd.size) as usize],
    )?;
    let hs = (hdlr.pos + hdlr.hdr_len) as usize;
    if hs + 12 > (hdlr.pos + hdlr.size) as usize {
        return Err(FpvError::Mp4("hdlr 原子长度异常".into()));
    }
    let hdlr_type = [
        trak_bytes[hs + 8],
        trak_bytes[hs + 9],
        trak_bytes[hs + 10],
        trak_bytes[hs + 11],
    ];

    let stbl = find_atom_buf(
        trak_bytes,
        (minf.pos + minf.hdr_len) as usize,
        (minf.pos + minf.size) as usize,
        b"stbl",
        true,
    )?
    .ok_or_else(|| FpvError::Mp4("minf 缺少 stbl 盒子".into()))?;

    let mut stbl_children: HashMap<[u8; 4], &[u8]> = HashMap::new();
    for a in read_atoms_buf(
        trak_bytes,
        (stbl.pos + stbl.hdr_len) as usize,
        (stbl.pos + stbl.size) as usize,
        true,
    )? {
        stbl_children.insert(
            a.typ,
            &trak_bytes[(a.pos + a.hdr_len) as usize..(a.pos + a.size) as usize],
        );
    }

    let stsd = stbl_children
        .get(b"stsd")
        .ok_or_else(|| FpvError::Mp4("stbl 缺少 stsd".into()))?
        .to_vec();

    // stts
    let pl_stts = stbl_children
        .get(b"stts")
        .ok_or_else(|| FpvError::Mp4("stbl 缺少 stts".into()))?;
    if pl_stts.len() < 8 {
        return Err(FpvError::Mp4("stts 表长度异常".into()));
    }
    let cnt = u32::from_be_bytes(pl_stts[4..8].try_into().unwrap()) as usize;
    if pl_stts.len() < 8 + cnt * 8 {
        return Err(FpvError::Mp4("stts 表被截断".into()));
    }
    let mut stts = Vec::with_capacity(cnt);
    for i in 0..cnt {
        let o = 8 + i * 8;
        let sc = u32::from_be_bytes(pl_stts[o..o + 4].try_into().unwrap());
        let sd = u32::from_be_bytes(pl_stts[o + 4..o + 8].try_into().unwrap());
        stts.push((sc, sd));
    }

    // ctts (optional)
    let mut ctts = None;
    let mut ctts_ver = 0u8;
    if let Some(&pl) = stbl_children.get(b"ctts") {
        if pl.len() < 8 {
            return Err(FpvError::Mp4("ctts 表长度异常".into()));
        }
        ctts_ver = pl[0];
        if ctts_ver > 1 {
            return Err(FpvError::Mp4(format!("不支持的 ctts 版本: {ctts_ver}")));
        }
        let c_cnt = u32::from_be_bytes(pl[4..8].try_into().unwrap()) as usize;
        if pl.len() < 8 + c_cnt * 8 {
            return Err(FpvError::Mp4("ctts 表被截断".into()));
        }
        let mut entries = Vec::with_capacity(c_cnt);
        for i in 0..c_cnt {
            let o = 8 + i * 8;
            let sc = u32::from_be_bytes(pl[o..o + 4].try_into().unwrap());
            let off = i32::from_be_bytes(pl[o + 4..o + 8].try_into().unwrap());
            entries.push((sc, off));
        }
        ctts = Some(entries);
    }

    // stss (optional)
    let mut stss = None;
    if let Some(&pl) = stbl_children.get(b"stss") {
        if pl.len() < 8 {
            return Err(FpvError::Mp4("stss 表长度异常".into()));
        }
        let k_cnt = u32::from_be_bytes(pl[4..8].try_into().unwrap()) as usize;
        if pl.len() < 8 + k_cnt * 4 {
            return Err(FpvError::Mp4("stss 表被截断".into()));
        }
        let mut entries = Vec::with_capacity(k_cnt);
        for i in 0..k_cnt {
            let o = 8 + i * 4;
            entries.push(u32::from_be_bytes(pl[o..o + 4].try_into().unwrap()));
        }
        stss = Some(entries);
    }

    // stsc
    let pl_stsc = stbl_children
        .get(b"stsc")
        .ok_or_else(|| FpvError::Mp4("stbl 缺少 stsc".into()))?;
    if pl_stsc.len() < 8 {
        return Err(FpvError::Mp4("stsc 表长度异常".into()));
    }
    let sc_cnt = u32::from_be_bytes(pl_stsc[4..8].try_into().unwrap()) as usize;
    if pl_stsc.len() < 8 + sc_cnt * 12 {
        return Err(FpvError::Mp4("stsc 表被截断".into()));
    }
    let mut stsc = Vec::with_capacity(sc_cnt);
    for i in 0..sc_cnt {
        let o = 8 + i * 12;
        let fc = u32::from_be_bytes(pl_stsc[o..o + 4].try_into().unwrap());
        let spc = u32::from_be_bytes(pl_stsc[o + 4..o + 8].try_into().unwrap());
        let sdi = u32::from_be_bytes(pl_stsc[o + 8..o + 12].try_into().unwrap());
        stsc.push((fc, spc, sdi));
    }

    // stsz
    let pl_stsz = stbl_children
        .get(b"stsz")
        .ok_or_else(|| FpvError::Mp4("stbl 缺少 stsz".into()))?;
    if pl_stsz.len() < 12 {
        return Err(FpvError::Mp4("stsz 表长度异常".into()));
    }
    let fixed_sz = u32::from_be_bytes(pl_stsz[4..8].try_into().unwrap());
    let sample_cnt = u32::from_be_bytes(pl_stsz[8..12].try_into().unwrap());
    let sample_sizes = if fixed_sz == 0 {
        let sc = sample_cnt as usize;
        if pl_stsz.len() < 12 + sc * 4 {
            return Err(FpvError::Mp4("stsz 样本大小表被截断".into()));
        }
        let mut sizes = Vec::with_capacity(sc);
        for i in 0..sc {
            let o = 12 + i * 4;
            sizes.push(u32::from_be_bytes(pl_stsz[o..o + 4].try_into().unwrap()));
        }
        Some(sizes)
    } else {
        None
    };

    // stco / co64
    let chunk_offsets = if let Some(&pl) = stbl_children.get(b"stco") {
        if pl.len() < 8 {
            return Err(FpvError::Mp4("stco 表长度异常".into()));
        }
        let c_cnt = u32::from_be_bytes(pl[4..8].try_into().unwrap()) as usize;
        if pl.len() < 8 + c_cnt * 4 {
            return Err(FpvError::Mp4("stco 表被截断".into()));
        }
        let mut offs = Vec::with_capacity(c_cnt);
        for i in 0..c_cnt {
            let o = 8 + i * 4;
            offs.push(u64::from(u32::from_be_bytes(
                pl[o..o + 4].try_into().unwrap(),
            )));
        }
        offs
    } else if let Some(&pl) = stbl_children.get(b"co64") {
        if pl.len() < 8 {
            return Err(FpvError::Mp4("co64 表长度异常".into()));
        }
        let c_cnt = u32::from_be_bytes(pl[4..8].try_into().unwrap()) as usize;
        if pl.len() < 8 + c_cnt * 8 {
            return Err(FpvError::Mp4("co64 表被截断".into()));
        }
        let mut offs = Vec::with_capacity(c_cnt);
        for i in 0..c_cnt {
            let o = 8 + i * 8;
            offs.push(u64::from_be_bytes(pl[o..o + 8].try_into().unwrap()));
        }
        offs
    } else {
        return Err(FpvError::Mp4("stbl 缺少 stco/co64 块偏移表".into()));
    };

    let stbl_types: HashSet<[u8; 4]> = stbl_children.keys().copied().collect();
    Ok(TrakTables {
        trak_bytes: trak_bytes.to_vec(),
        track_id,
        elst_entries,
        stbl_types,
        hdlr_type,
        mdhd_ts,
        mdhd_dur,
        stsd,
        stts,
        ctts,
        ctts_ver,
        stss,
        stsc,
        fixed_sz,
        sample_cnt,
        sample_sizes,
        chunk_offsets,
    })
}

pub fn validate_trak_tables(
    tbl: &TrakTables,
    mdat_range: Option<(u64, u64)>,
    seg_idx: usize,
    for_merge: bool,
) -> Result<()> {
    let tag = format!("第 {} 段轨道 (track_id={})", seg_idx + 1, tbl.track_id);
    if for_merge {
        let mut bad: Vec<String> = tbl
            .stbl_types
            .iter()
            .filter(|a| UNSUPPORTED_MERGE_STBL_ATOMS.contains(*a))
            .map(|a| String::from_utf8_lossy(a).to_string())
            .collect();
        if !bad.is_empty() {
            bad.sort();
            return Err(FpvError::Mp4(format!(
                "{tag} 包含暂不支持直接合并的逐样本附加表 ({})，中止合并",
                bad.join(", ")
            )));
        }
    }

    if let Some(ref elst) = tbl.elst_entries {
        if elst.len() != 1 {
            return Err(FpvError::Mp4(format!(
                "{tag} 包含多条目 elst 编辑表 (cnt={})，不支持直接合并",
                elst.len()
            )));
        }
        let (_sd, media_time, rate) = elst[0];
        if for_merge && (media_time != 0 || rate != 0x0001_0000) {
            return Err(FpvError::Mp4(format!(
                "{tag} 包含特殊时间轴偏移或变速 elst (media_time={media_time}, rate={rate})，不支持直接合并"
            )));
        }
    }

    let sample_cnt = u64::from(tbl.sample_cnt);
    let stts_cnt: u64 = tbl.stts.iter().map(|&(c, _)| u64::from(c)).sum();
    if stts_cnt != sample_cnt {
        return Err(FpvError::Mp4(format!(
            "{tag} stts 样本数 ({stts_cnt}) 与 stsz ({sample_cnt}) 不一致"
        )));
    }
    let stts_dur: u64 = tbl
        .stts
        .iter()
        .map(|&(c, d)| u64::from(c) * u64::from(d))
        .sum();
    if sample_cnt > 0 && tbl.mdhd_dur > 0 {
        let max_delta = tbl
            .stts
            .iter()
            .map(|&(_, d)| u64::from(d))
            .max()
            .unwrap_or(0);
        if stts_dur.abs_diff(tbl.mdhd_dur) > max_delta.max(2) {
            return Err(FpvError::Mp4(format!(
                "{tag} stts 累计时长 ({stts_dur}) 与 mdhd 时长 ({}) 严重不一致",
                tbl.mdhd_dur
            )));
        }
    }

    if let Some(ref ctts) = tbl.ctts {
        let ctts_cnt: u64 = ctts.iter().map(|&(c, _)| u64::from(c)).sum();
        if ctts_cnt != sample_cnt {
            return Err(FpvError::Mp4(format!(
                "{tag} ctts 样本数 ({ctts_cnt}) 与 stsz ({sample_cnt}) 不一致"
            )));
        }
    }
    if let Some(ref stss) = tbl.stss {
        for &kf in stss {
            if kf < 1 || kf > tbl.sample_cnt {
                return Err(FpvError::Mp4(format!(
                    "{tag} stss 关键帧索引越界 ({kf} not in [1, {}])",
                    tbl.sample_cnt
                )));
            }
        }
    }

    if sample_cnt == 0 {
        return Ok(());
    }
    let n_chunks = tbl.chunk_offsets.len() as u32;
    if tbl.stsc.is_empty() || n_chunks == 0 {
        return Err(FpvError::Mp4(format!("{tag} stsc 或 chunk 偏移表为空")));
    }
    if tbl.stsc[0].0 != 1 {
        return Err(FpvError::Mp4(format!(
            "{tag} stsc 首条 first_chunk 应为 1（实际为 {}）",
            tbl.stsc[0].0
        )));
    }
    let mut prev_fc = 0u32;
    for &(fc, spc, sdi) in &tbl.stsc {
        if fc <= prev_fc || fc > n_chunks {
            return Err(FpvError::Mp4(format!(
                "{tag} stsc first_chunk 非严格递增或越界 ({fc}, chunks={n_chunks})"
            )));
        }
        if spc == 0 || sdi == 0 {
            return Err(FpvError::Mp4(format!(
                "{tag} stsc 包含无效项 (spc={spc}, sdi={sdi})"
            )));
        }
        prev_fc = fc;
    }

    let mut sample_cursor = 0usize;
    let total_samples = tbl.sample_cnt as usize;
    for (ei, &(fc, spc, _)) in tbl.stsc.iter().enumerate() {
        let next_fc = tbl.stsc.get(ei + 1).map(|e| e.0).unwrap_or(n_chunks + 1);
        for ci in (fc - 1) as usize..(next_fc - 1) as usize {
            let spc_u = spc as usize;
            if sample_cursor + spc_u > total_samples {
                return Err(FpvError::Mp4(format!(
                    "{tag} stsc 展开的样本总数超出 stsz ({total_samples})"
                )));
            }
            let chunk_bytes: u64 = if tbl.fixed_sz > 0 {
                u64::from(tbl.fixed_sz) * u64::from(spc)
            } else {
                tbl.sample_sizes.as_ref().unwrap()[sample_cursor..sample_cursor + spc_u]
                    .iter()
                    .map(|&s| u64::from(s))
                    .sum()
            };
            sample_cursor += spc_u;
            if let Some((m_start, m_end)) = mdat_range {
                let off = tbl.chunk_offsets[ci];
                if off < m_start || off.saturating_add(chunk_bytes) > m_end {
                    return Err(FpvError::Mp4(format!(
                        "{tag} chunk #{} 越出 mdat 边界 ([{off}, {}) not in [{m_start}, {m_end}))",
                        ci + 1,
                        off.saturating_add(chunk_bytes)
                    )));
                }
            }
        }
    }
    if sample_cursor != total_samples {
        return Err(FpvError::Mp4(format!(
            "{tag} stsc 展开样本总数 ({sample_cursor}) 与 stsz ({total_samples}) 不一致"
        )));
    }
    Ok(())
}

fn patch_tkhd_payload(payload: &[u8], new_track_id: Option<u32>, new_dur: u64) -> Result<Vec<u8>> {
    let ver = payload[0];
    if ver == 0 && new_dur > u64::from(u32::MAX) {
        let flags = &payload[1..4];
        let ctime = u64::from(u32::from_be_bytes(payload[4..8].try_into().unwrap()));
        let mtime = u64::from(u32::from_be_bytes(payload[8..12].try_into().unwrap()));
        let mut tid = u32::from_be_bytes(payload[12..16].try_into().unwrap());
        let res1 = u32::from_be_bytes(payload[16..20].try_into().unwrap());
        if let Some(nt) = new_track_id {
            tid = nt;
        }
        let mut out = Vec::with_capacity(payload.len() + 12);
        out.push(1);
        out.extend_from_slice(flags);
        out.extend_from_slice(&ctime.to_be_bytes());
        out.extend_from_slice(&mtime.to_be_bytes());
        out.extend_from_slice(&tid.to_be_bytes());
        out.extend_from_slice(&res1.to_be_bytes());
        out.extend_from_slice(&new_dur.to_be_bytes());
        out.extend_from_slice(&payload[24..]);
        return Ok(out);
    }
    let mut out = payload.to_vec();
    match ver {
        0 => {
            if let Some(nt) = new_track_id {
                out[12..16].copy_from_slice(&nt.to_be_bytes());
            }
            out[20..24].copy_from_slice(&(new_dur as u32).to_be_bytes());
        }
        1 => {
            if let Some(nt) = new_track_id {
                out[20..24].copy_from_slice(&nt.to_be_bytes());
            }
            out[28..36].copy_from_slice(&new_dur.to_be_bytes());
        }
        _ => return Err(FpvError::Mp4(format!("不支持的 tkhd 版本: {ver}"))),
    }
    Ok(out)
}

fn patch_mdhd_payload(payload: &[u8], new_dur: u64) -> Result<Vec<u8>> {
    let ver = payload[0];
    if ver == 0 && new_dur > u64::from(u32::MAX) {
        let flags = &payload[1..4];
        let ctime = u64::from(u32::from_be_bytes(payload[4..8].try_into().unwrap()));
        let mtime = u64::from(u32::from_be_bytes(payload[8..12].try_into().unwrap()));
        let ts = u32::from_be_bytes(payload[12..16].try_into().unwrap());
        let mut out = Vec::with_capacity(payload.len() + 12);
        out.push(1);
        out.extend_from_slice(flags);
        out.extend_from_slice(&ctime.to_be_bytes());
        out.extend_from_slice(&mtime.to_be_bytes());
        out.extend_from_slice(&ts.to_be_bytes());
        out.extend_from_slice(&new_dur.to_be_bytes());
        out.extend_from_slice(&payload[20..]);
        return Ok(out);
    }
    let mut out = payload.to_vec();
    match ver {
        0 => out[16..20].copy_from_slice(&(new_dur as u32).to_be_bytes()),
        1 => out[24..32].copy_from_slice(&new_dur.to_be_bytes()),
        _ => return Err(FpvError::Mp4(format!("不支持的 mdhd 版本: {ver}"))),
    }
    Ok(out)
}

fn patch_mvhd_payload(
    payload: &[u8],
    new_dur: Option<u64>,
    new_next_track_id: u32,
) -> Result<Vec<u8>> {
    let ver = payload[0];
    if ver == 0
        && let Some(nd) = new_dur
        && nd > u64::from(u32::MAX)
    {
        let flags = &payload[1..4];
        let ctime = u64::from(u32::from_be_bytes(payload[4..8].try_into().unwrap()));
        let mtime = u64::from(u32::from_be_bytes(payload[8..12].try_into().unwrap()));
        let ts = u32::from_be_bytes(payload[12..16].try_into().unwrap());
        let mut tail = payload[20..].to_vec();
        tail[76..80].copy_from_slice(&new_next_track_id.to_be_bytes());
        let mut out = Vec::with_capacity(payload.len() + 12);
        out.push(1);
        out.extend_from_slice(flags);
        out.extend_from_slice(&ctime.to_be_bytes());
        out.extend_from_slice(&mtime.to_be_bytes());
        out.extend_from_slice(&ts.to_be_bytes());
        out.extend_from_slice(&nd.to_be_bytes());
        out.extend_from_slice(&tail);
        return Ok(out);
    }
    let mut out = payload.to_vec();
    match ver {
        0 => {
            if let Some(nd) = new_dur {
                out[16..20].copy_from_slice(&(nd as u32).to_be_bytes());
            }
            out[96..100].copy_from_slice(&new_next_track_id.to_be_bytes());
        }
        1 => {
            if let Some(nd) = new_dur {
                out[24..32].copy_from_slice(&nd.to_be_bytes());
            }
            out[108..112].copy_from_slice(&new_next_track_id.to_be_bytes());
        }
        _ => return Err(FpvError::Mp4(format!("不支持的 mvhd 版本: {ver}"))),
    }
    Ok(out)
}

fn patch_elst_payload(payload: &[u8], new_dur: u64) -> Result<Vec<u8>> {
    let ver = payload[0];
    let cnt = u32::from_be_bytes(payload[4..8].try_into().unwrap());
    if cnt != 1 {
        return Err(FpvError::Mp4(format!(
            "轨道包含非单条目 elst 编辑表 (cnt={cnt})，中止封装以防时间轴截断"
        )));
    }
    if ver == 0 && new_dur > u64::from(u32::MAX) {
        let flags = &payload[1..4];
        let media_time = i64::from(i32::from_be_bytes(payload[12..16].try_into().unwrap()));
        let rate = i32::from_be_bytes(payload[16..20].try_into().unwrap());
        let mut out = Vec::with_capacity(28);
        out.push(1);
        out.extend_from_slice(flags);
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(&new_dur.to_be_bytes());
        out.extend_from_slice(&media_time.to_be_bytes());
        out.extend_from_slice(&rate.to_be_bytes());
        return Ok(out);
    }
    let mut out = payload.to_vec();
    match ver {
        0 => out[8..12].copy_from_slice(&(new_dur as u32).to_be_bytes()),
        1 => out[8..16].copy_from_slice(&new_dur.to_be_bytes()),
        _ => return Err(FpvError::Mp4(format!("不支持的 elst 版本: {ver}"))),
    }
    Ok(out)
}

fn merge_trak_boxes(
    seg_tables: &[&TrakTables],
    chunk_deltas: &[i64],
    mdat_ranges: &[(u64, u64)],
    base_mvhd_ts: u32,
) -> Result<(Vec<u8>, u64)> {
    let t0 = seg_tables[0];
    let mdhd_ts = t0.mdhd_ts;
    for (idx, t) in seg_tables.iter().enumerate().skip(1) {
        if t.hdlr_type != t0.hdlr_type {
            return Err(FpvError::Mp4(format!(
                "第 {} 段视频轨道类型不一致，无法无损合并",
                idx + 1
            )));
        }
        if t.mdhd_ts != mdhd_ts {
            return Err(FpvError::Mp4(format!(
                "第 {} 段视频轨道时间基不一致 ({} != {mdhd_ts})，无法无损合并",
                idx + 1,
                t.mdhd_ts
            )));
        }
        if t.stsd != t0.stsd {
            return Err(FpvError::Mp4(format!(
                "第 {} 段视频编码参数 (stsd) 与首段不同，无法无损合并",
                idx + 1
            )));
        }
        if t.ctts.is_some() != t0.ctts.is_some() {
            return Err(FpvError::Mp4(format!(
                "第 {} 段视频 ctts 结构与首段不一致，无法无损合并",
                idx + 1
            )));
        }
        if t.stss.is_some() != t0.stss.is_some() {
            return Err(FpvError::Mp4(format!(
                "第 {} 段视频关键帧表结构与首段不一致，无法无损合并",
                idx + 1
            )));
        }
    }

    let mut merged_stts: Vec<(u32, u32)> = Vec::new();
    for t in seg_tables {
        for &(sc, sd) in &t.stts {
            if let Some(last) = merged_stts.last_mut()
                && last.1 == sd
            {
                last.0 += sc;
            } else {
                merged_stts.push((sc, sd));
            }
        }
    }

    let merged_ctts = if t0.ctts.is_some() {
        let mut mc: Vec<(u32, i32)> = Vec::new();
        for t in seg_tables {
            for &(sc, off) in t.ctts.as_ref().unwrap() {
                if let Some(last) = mc.last_mut()
                    && last.1 == off
                {
                    last.0 += sc;
                } else {
                    mc.push((sc, off));
                }
            }
        }
        Some(mc)
    } else {
        None
    };

    let all_fixed = seg_tables
        .iter()
        .all(|t| t.fixed_sz > 0 && t.fixed_sz == t0.fixed_sz);
    let merged_sample_cnt: u32 = seg_tables.iter().map(|t| t.sample_cnt).sum();
    let (merged_fixed_sz, merged_sample_sizes) = if all_fixed {
        (t0.fixed_sz, None)
    } else {
        let mut sizes = Vec::with_capacity(merged_sample_cnt as usize);
        for t in seg_tables {
            if let Some(ref ss) = t.sample_sizes {
                sizes.extend_from_slice(ss);
            } else {
                sizes.resize(sizes.len() + t.sample_cnt as usize, t.fixed_sz);
            }
        }
        (0u32, Some(sizes))
    };

    let mut merged_stss = t0.stss.as_ref().map(|_| Vec::<u32>::new());
    let mut merged_stsc: Vec<(u32, u32, u32)> = Vec::new();
    let mut merged_offsets: Vec<u64> = Vec::new();
    let mut sample_acc = 0u32;
    let mut chunk_acc = 0u32;

    for (seg_i, t) in seg_tables.iter().enumerate() {
        validate_trak_tables(t, Some(mdat_ranges[seg_i]), seg_i, true)?;
        if let (Some(dst), Some(src)) = (merged_stss.as_mut(), t.stss.as_ref()) {
            dst.extend(src.iter().map(|&s| s + sample_acc));
        }
        for &(fc, spc, sdi) in &t.stsc {
            let fc_new = fc + chunk_acc;
            if let Some(last) = merged_stsc.last()
                && last.1 == spc
                && last.2 == sdi
            {
                continue;
            }
            merged_stsc.push((fc_new, spc, sdi));
        }
        let delta = chunk_deltas[seg_i];
        for &off in &t.chunk_offsets {
            let shifted = (off as i128 + i128::from(delta)) as u64;
            merged_offsets.push(shifted);
        }
        sample_acc += t.sample_cnt;
        chunk_acc += t.chunk_offsets.len() as u32;
    }

    let total_media_dur: u64 = seg_tables.iter().map(|t| t.mdhd_dur).sum();
    let total_mvhd_dur =
        ((total_media_dur as f64) * f64::from(base_mvhd_ts) / f64::from(mdhd_ts)).round() as u64;

    // Build replacement stbl atom payloads
    let mut stts_pl = Vec::with_capacity(8 + merged_stts.len() * 8);
    stts_pl.extend_from_slice(&[0u8; 4]);
    stts_pl.extend_from_slice(&(merged_stts.len() as u32).to_be_bytes());
    for (c, d) in merged_stts {
        stts_pl.extend_from_slice(&c.to_be_bytes());
        stts_pl.extend_from_slice(&d.to_be_bytes());
    }

    let ctts_pl = merged_ctts.map(|mc| {
        let mut pl = Vec::with_capacity(8 + mc.len() * 8);
        pl.extend_from_slice(&[t0.ctts_ver, 0, 0, 0]);
        pl.extend_from_slice(&(mc.len() as u32).to_be_bytes());
        for (c, o) in mc {
            pl.extend_from_slice(&c.to_be_bytes());
            pl.extend_from_slice(&o.to_be_bytes());
        }
        pl
    });

    let stss_pl = merged_stss.map(|ms| {
        let mut pl = Vec::with_capacity(8 + ms.len() * 4);
        pl.extend_from_slice(&[0u8; 4]);
        pl.extend_from_slice(&(ms.len() as u32).to_be_bytes());
        for s in ms {
            pl.extend_from_slice(&s.to_be_bytes());
        }
        pl
    });

    let mut stsc_pl = Vec::with_capacity(8 + merged_stsc.len() * 12);
    stsc_pl.extend_from_slice(&[0u8; 4]);
    stsc_pl.extend_from_slice(&(merged_stsc.len() as u32).to_be_bytes());
    for (fc, spc, sdi) in merged_stsc {
        stsc_pl.extend_from_slice(&fc.to_be_bytes());
        stsc_pl.extend_from_slice(&spc.to_be_bytes());
        stsc_pl.extend_from_slice(&sdi.to_be_bytes());
    }

    let mut stsz_pl = Vec::new();
    stsz_pl.extend_from_slice(&[0u8; 4]);
    stsz_pl.extend_from_slice(&merged_fixed_sz.to_be_bytes());
    stsz_pl.extend_from_slice(&merged_sample_cnt.to_be_bytes());
    if let Some(sizes) = merged_sample_sizes {
        stsz_pl.reserve(sizes.len() * 4);
        for s in sizes {
            stsz_pl.extend_from_slice(&s.to_be_bytes());
        }
    }

    let use_co64 = merged_offsets.iter().copied().max().unwrap_or(0) > u64::from(u32::MAX);
    let (chunk_typ, chunk_pl) = if use_co64 {
        let mut pl = Vec::with_capacity(8 + merged_offsets.len() * 8);
        pl.extend_from_slice(&[0u8; 4]);
        pl.extend_from_slice(&(merged_offsets.len() as u32).to_be_bytes());
        for o in merged_offsets {
            pl.extend_from_slice(&o.to_be_bytes());
        }
        (*b"co64", pl)
    } else {
        let mut pl = Vec::with_capacity(8 + merged_offsets.len() * 4);
        pl.extend_from_slice(&[0u8; 4]);
        pl.extend_from_slice(&(merged_offsets.len() as u32).to_be_bytes());
        for o in merged_offsets {
            pl.extend_from_slice(&(o as u32).to_be_bytes());
        }
        (*b"stco", pl)
    };

    #[allow(clippy::too_many_arguments)]
    fn rebuild(
        data: &[u8],
        total_mvhd_dur: u64,
        total_media_dur: u64,
        stts_pl: &[u8],
        ctts_pl: Option<&[u8]>,
        stss_pl: Option<&[u8]>,
        stsc_pl: &[u8],
        stsz_pl: &[u8],
        chunk_typ: &[u8; 4],
        chunk_pl: &[u8],
    ) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for a in read_atoms_buf(data, 0, data.len(), true)? {
            let pl = &data[(a.pos + a.hdr_len) as usize..(a.pos + a.size) as usize];
            let mut typ = a.typ;
            let new_pl = match &a.typ {
                b"trak" | b"mdia" | b"minf" | b"stbl" | b"edts" => rebuild(
                    pl,
                    total_mvhd_dur,
                    total_media_dur,
                    stts_pl,
                    ctts_pl,
                    stss_pl,
                    stsc_pl,
                    stsz_pl,
                    chunk_typ,
                    chunk_pl,
                )?,
                b"tkhd" => patch_tkhd_payload(pl, None, total_mvhd_dur)?,
                b"mdhd" => patch_mdhd_payload(pl, total_media_dur)?,
                b"elst" => patch_elst_payload(pl, total_mvhd_dur)?,
                b"stts" => stts_pl.to_vec(),
                b"ctts" if ctts_pl.is_some() => ctts_pl.unwrap().to_vec(),
                b"stss" if stss_pl.is_some() => stss_pl.unwrap().to_vec(),
                b"stsc" => stsc_pl.to_vec(),
                b"stsz" => stsz_pl.to_vec(),
                b"stco" | b"co64" => {
                    typ = *chunk_typ;
                    chunk_pl.to_vec()
                }
                _ => pl.to_vec(),
            };
            out.extend_from_slice(&pack_box(&typ, &new_pl));
        }
        Ok(out)
    }

    let merged = rebuild(
        &t0.trak_bytes,
        total_mvhd_dur,
        total_media_dur,
        &stts_pl,
        ctts_pl.as_deref(),
        stss_pl.as_deref(),
        &stsc_pl,
        &stsz_pl,
        &chunk_typ,
        &chunk_pl,
    )?;
    Ok((merged, total_mvhd_dur))
}

fn canonical_norm(p: &Path) -> String {
    let abs = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    abs.to_string_lossy()
        .trim_start_matches(r"\\?\")
        .to_ascii_lowercase()
}

pub fn assert_not_overwriting_sources(src_paths: &[PathBuf], out_path: &Path) -> Result<()> {
    let out_norm = canonical_norm(out_path);
    for p in src_paths {
        if canonical_norm(p) == out_norm {
            return Err(FpvError::Mp4(
                "禁止覆盖原始视频文件，输出路径必须与原文件不同".into(),
            ));
        }
    }
    Ok(())
}

pub fn next_versioned_mp4_path(desired_path: &Path, start_ver: u32) -> Result<PathBuf> {
    let folder = desired_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let stem = desired_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "output".to_string());
    let ext = desired_path
        .extension()
        .map(|s| format!(".{}", s.to_string_lossy()))
        .unwrap_or_default();

    let low = stem.to_ascii_lowercase();
    for suffix in ["_bbl_audio", "_log_audio", "_wav_audio", "_audio"] {
        if low.ends_with(suffix) {
            let base = &stem[..stem.len() - suffix.len()];
            let tail = &stem[stem.len() - suffix.len()..];
            for v in start_ver..1000 {
                let cand = folder.join(format!("{base}_v{v:02}{tail}{ext}"));
                if !cand.exists() {
                    return Ok(cand);
                }
            }
            break;
        }
    }
    for v in start_ver..1000 {
        let cand = folder.join(format!("{stem}_v{v:02}{ext}"));
        if !cand.exists() {
            return Ok(cand);
        }
    }
    Err(FpvError::Mp4(format!(
        "无法为输出文件分配可用版本号: {}",
        desired_path.display()
    )))
}

fn create_exclusive_temp(dir: &Path) -> Result<(PathBuf, File)> {
    fs::create_dir_all(dir)?;
    let pid = std::process::id();
    let base_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    for attempt in 0..64u128 {
        let name = format!(".fpvmux_{pid}_{:x}.tmp", base_ns.wrapping_add(attempt));
        let path = dir.join(name);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(f) => return Ok((path, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Err(FpvError::Mp4("无法在输出目录创建独占临时文件".into()))
}

pub fn publish_temp_mp4(
    tmp_out: &Path,
    desired_out: &Path,
    src_paths: &[PathBuf],
    keep_versions: bool,
) -> Result<(PathBuf, bool)> {
    if !keep_versions {
        assert_not_overwriting_sources(src_paths, desired_out)?;
        let existed = desired_out.exists();
        // Rust's `fs::rename` uses atomic `MoveFileExW(..., MOVEFILE_REPLACE_EXISTING)` on Windows
        // and `rename(2)` on Unix — NEVER pre-delete `desired_out`, so a failed rename cannot lose
        // the previously published file.
        fs::rename(tmp_out, desired_out)?;
        return Ok((desired_out.to_path_buf(), existed));
    }

    let mut cand = desired_out.to_path_buf();
    let mut ver = 2u32;
    loop {
        assert_not_overwriting_sources(src_paths, &cand)?;
        if cand.exists() {
            cand = next_versioned_mp4_path(desired_out, ver)?;
            ver += 1;
            continue;
        }
        // Prefer atomic non-overwriting hard-link + unlink on NTFS/ext4 so concurrent writers
        // can never clobber an existing version; fall back to rename on FAT32/exFAT.
        match fs::hard_link(tmp_out, &cand) {
            Ok(()) => {
                let _ = fs::remove_file(tmp_out);
                return Ok((cand, false));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                cand = next_versioned_mp4_path(desired_out, ver)?;
                ver += 1;
                continue;
            }
            Err(_) => {
                if cand.exists() {
                    cand = next_versioned_mp4_path(desired_out, ver)?;
                    ver += 1;
                    continue;
                }
                fs::rename(tmp_out, &cand)?;
                return Ok((cand, false));
            }
        }
    }
}

/// Bit-exact single-segment ALAC injector into an original DJI O3/O4 MP4 (with optional cancel flag).
pub fn inject_alac_into_dji_mp4_cancellable(
    orig_mp4_path: &Path,
    alac: &EncodedAlac,
    out_mp4_path: &Path,
    keep_versions: bool,
    cancel: Option<&AtomicBool>,
    mut progress_cb: impl FnMut(f64),
) -> Result<MuxResult> {
    let srcs = vec![orig_mp4_path.to_path_buf()];
    assert_not_overwriting_sources(&srcs, out_mp4_path)?;

    let layout = read_mp4_layout(orig_mp4_path)?;
    if !layout.moov_at_end {
        return Err(FpvError::Mp4(
            "该 MP4 的 moov 盒子不在文件末尾（可能已被剪辑软件重封装），请使用大疆天空端原始录制的 MP4 文件"
                .into(),
        ));
    }
    let moov_box = layout.top_boxes.last().unwrap();
    let mut orig_moov = vec![0u8; moov_box.size as usize];
    {
        let mut f = File::open(orig_mp4_path)?;
        f.seek(SeekFrom::Start(moov_box.pos))?;
        f.read_exact(&mut orig_moov)?;
    }

    let mdats: Vec<_> = layout
        .top_boxes
        .iter()
        .filter(|b| &b.typ == b"mdat")
        .collect();
    let mdat_range = if mdats.len() == 1 {
        Some((
            mdats[0].pos + mdats[0].hdr_len,
            mdats[0].pos + mdats[0].size,
        ))
    } else {
        None
    };

    let moov_children =
        read_atoms_buf(&orig_moov, moov_box.hdr_len as usize, orig_moov.len(), true)?;
    let mvhd_entry = moov_children
        .iter()
        .find(|c| &c.typ == b"mvhd")
        .ok_or_else(|| FpvError::Mp4("原片 MP4 缺少 mvhd 原子".into()))?;

    let mut max_existing_tid = 0u32;
    for c in &moov_children {
        if &c.typ == b"trak" {
            let tbl = extract_trak_tables(&orig_moov[c.pos as usize..(c.pos + c.size) as usize])?;
            validate_trak_tables(&tbl, mdat_range, 0, false)?;
            max_existing_tid = max_existing_tid.max(tbl.track_id);
        }
    }

    let mvhd_pl_orig = &orig_moov[(mvhd_entry.pos + mvhd_entry.hdr_len) as usize
        ..(mvhd_entry.pos + mvhd_entry.size) as usize];
    let mvhd_parsed = parse_mvhd_payload(mvhd_pl_orig)?;
    let new_track_id = mvhd_parsed.next_track_id.max(max_existing_tid + 1).max(4);
    let mvhd_pl = patch_mvhd_payload(mvhd_pl_orig, None, new_track_id + 1)?;

    let audio_mdat_box = alac.build_mdat_box();
    let audio_data_offset = moov_box.pos + alac.mdat_header_len();
    let audio_trak_box =
        alac.build_trak_box(new_track_id, mvhd_parsed.timescale, audio_data_offset);

    let mut new_moov_body = Vec::with_capacity(orig_moov.len() + audio_trak_box.len());
    let mut inserted = false;
    for c in &moov_children {
        if &c.typ == b"mvhd" {
            new_moov_body.extend_from_slice(&pack_box(b"mvhd", &mvhd_pl));
        } else {
            if !inserted && (&c.typ == b"udta" || &c.typ == b"meta") {
                new_moov_body.extend_from_slice(&audio_trak_box);
                inserted = true;
            }
            new_moov_body.extend_from_slice(&orig_moov[c.pos as usize..(c.pos + c.size) as usize]);
        }
    }
    if !inserted {
        new_moov_body.extend_from_slice(&audio_trak_box);
    }
    let new_moov = pack_box(b"moov", &new_moov_body);

    let out_dir = out_mp4_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let (tmp_out, mut fout) = create_exclusive_temp(&out_dir)?;

    let write_res: Result<()> = (|| {
        let mut fin = File::open(orig_mp4_path)?;
        let mut rem = moov_box.pos;
        let mut copied = 0u64;
        let mut buf = vec![0u8; 8 * 1024 * 1024];
        while rem > 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
            }
            let want = (rem as usize).min(buf.len());
            let n = fin.read(&mut buf[..want])?;
            if n == 0 {
                return Err(FpvError::Mp4(
                    "原片读取不完整（文件可能被截断或存储设备异常断开）".into(),
                ));
            }
            fout.write_all(&buf[..n])?;
            rem -= n as u64;
            copied += n as u64;
            if moov_box.pos > 0 {
                progress_cb((copied as f64 / moov_box.pos as f64).min(0.95));
            }
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
        }
        fout.write_all(&audio_mdat_box)?;
        fout.write_all(&new_moov)?;
        fout.flush()?;
        Ok(())
    })();

    drop(fout);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_out);
        return Err(e);
    }

    let (final_out, overwrote) =
        match publish_temp_mp4(&tmp_out, out_mp4_path, &srcs, keep_versions) {
            Ok(v) => v,
            Err(e) => {
                let _ = fs::remove_file(&tmp_out);
                return Err(e);
            }
        };
    progress_cb(1.0);

    Ok(MuxResult {
        output_size: fs::metadata(&final_out)?.len(),
        orig_size: layout.file_size,
        output_path: final_out.display().to_string(),
        overwrote_existing: overwrote,
        segment_count: 1,
        audio_track_id: Some(new_track_id),
        video_duration_s: layout.mvhd.duration_s,
    })
}

/// Bit-exact single-segment ALAC injector into an original DJI O3/O4 MP4.
pub fn inject_alac_into_dji_mp4(
    orig_mp4_path: &Path,
    alac: &EncodedAlac,
    out_mp4_path: &Path,
    keep_versions: bool,
    progress_cb: impl FnMut(f64),
) -> Result<MuxResult> {
    inject_alac_into_dji_mp4_cancellable(
        orig_mp4_path,
        alac,
        out_mp4_path,
        keep_versions,
        None,
        progress_cb,
    )
}

/// Single-pass bit-exact MP4 box-level merger + lossless ALAC injector for 1 or more DJI split MP4s (>4GB co64).
pub fn merge_and_inject_alac_into_dji_mp4_cancellable(
    orig_mp4_paths: &[PathBuf],
    alac: Option<&EncodedAlac>,
    out_mp4_path: &Path,
    keep_versions: bool,
    cancel: Option<&AtomicBool>,
    mut progress_cb: impl FnMut(f64),
) -> Result<MuxResult> {
    if orig_mp4_paths.is_empty() {
        return Err(FpvError::Mp4("未提供有效的 MP4 视频路径".into()));
    }
    assert_not_overwriting_sources(orig_mp4_paths, out_mp4_path)?;

    if orig_mp4_paths.len() == 1
        && let Some(a) = alac
    {
        return inject_alac_into_dji_mp4_cancellable(
            &orig_mp4_paths[0],
            a,
            out_mp4_path,
            keep_versions,
            cancel,
            progress_cb,
        );
    }

    let mut seg_moovs: Vec<(Vec<u8>, Vec<crate::mp4_probe::BoxHeader>)> = Vec::new();
    let mut seg_traks_list: Vec<Vec<TrakTables>> = Vec::new();
    let mut copy_plan: Vec<(PathBuf, u64, u64)> = Vec::new();
    let mut chunk_deltas: Vec<i64> = Vec::new();
    let mut mdat_ranges: Vec<(u64, u64)> = Vec::new();
    let mut cur_out_pos = 0u64;
    let mut orig_total_size = 0u64;

    for (idx, p) in orig_mp4_paths.iter().enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
        }
        let info = read_mp4_layout(p)?;
        orig_total_size += info.file_size;
        if !info.moov_at_end {
            return Err(FpvError::Mp4(format!(
                "第 {} 段 MP4 ({}) 的 moov 盒子不在文件末尾（可能已被重封装），请使用大疆原片",
                idx + 1,
                p.file_name()
                    .map(|s| s.to_string_lossy())
                    .unwrap_or_default()
            )));
        }
        let moov_box = info.top_boxes.last().unwrap();
        let mut moov_bytes = vec![0u8; moov_box.size as usize];
        {
            let mut f = File::open(p)?;
            f.seek(SeekFrom::Start(moov_box.pos))?;
            f.read_exact(&mut moov_bytes)?;
        }

        let mdats: Vec<_> = info
            .top_boxes
            .iter()
            .filter(|b| &b.typ == b"mdat")
            .collect();
        if mdats.len() != 1 {
            return Err(FpvError::Mp4(format!(
                "第 {} 段 MP4 包含 {} 个 mdat 盒子（期望 1 个），不支持直接拼接",
                idx + 1,
                mdats.len()
            )));
        }
        let mdat = mdats[0];
        mdat_ranges.push((mdat.pos + mdat.hdr_len, mdat.pos + mdat.size));

        if idx == 0 {
            copy_plan.push((p.clone(), 0, moov_box.pos));
            chunk_deltas.push(0);
            cur_out_pos += moov_box.pos;
        } else {
            copy_plan.push((p.clone(), mdat.pos, mdat.size));
            chunk_deltas.push(cur_out_pos as i64 - mdat.pos as i64);
            cur_out_pos += mdat.size;
        }

        let children = read_atoms_buf(
            &moov_bytes,
            moov_box.hdr_len as usize,
            moov_bytes.len(),
            true,
        )?;
        let mut traks = Vec::new();
        for c in &children {
            if &c.typ == b"trak" {
                traks.push(extract_trak_tables(
                    &moov_bytes[c.pos as usize..(c.pos + c.size) as usize],
                )?);
            }
        }
        if traks.is_empty() {
            return Err(FpvError::Mp4(format!(
                "第 {} 段 MP4 未包含任何轨道",
                idx + 1
            )));
        }
        if idx > 0 && traks.len() != seg_traks_list[0].len() {
            return Err(FpvError::Mp4(format!(
                "第 {} 段 MP4 轨道数与首段不一致 ({} != {})",
                idx + 1,
                traks.len(),
                seg_traks_list[0].len()
            )));
        }
        seg_moovs.push((moov_bytes, children));
        seg_traks_list.push(traks);
    }

    let (moov0_bytes, moov0_children) = &seg_moovs[0];
    let mvhd0_entry = moov0_children
        .iter()
        .find(|c| &c.typ == b"mvhd")
        .ok_or_else(|| FpvError::Mp4("首段 MP4 缺少 mvhd 原子".into()))?;
    let mvhd0_pl = &moov0_bytes[(mvhd0_entry.pos + mvhd0_entry.hdr_len) as usize
        ..(mvhd0_entry.pos + mvhd0_entry.size) as usize];
    let mvhd0_parsed = parse_mvhd_payload(mvhd0_pl)?;
    let base_ts = mvhd0_parsed.timescale;

    let mut merged_traks = Vec::with_capacity(seg_traks_list[0].len());
    let mut max_trak_dur_mvhd = 0u64;
    for t_idx in 0..seg_traks_list[0].len() {
        let per_seg: Vec<&TrakTables> = seg_traks_list.iter().map(|st| &st[t_idx]).collect();
        let (m_trak, m_dur) = merge_trak_boxes(&per_seg, &chunk_deltas, &mdat_ranges, base_ts)?;
        merged_traks.push(m_trak);
        max_trak_dur_mvhd = max_trak_dur_mvhd.max(m_dur);
    }

    let max_existing_tid = seg_traks_list[0]
        .iter()
        .map(|t| t.track_id)
        .max()
        .unwrap_or(0);
    let mut audio_mdat_box = Vec::new();
    let mut audio_trak_box = None;
    let mut new_track_id = None;

    let next_track_id_out = if let Some(a) = alac {
        let tid = mvhd0_parsed
            .next_track_id
            .max(max_existing_tid + 1)
            .max(merged_traks.len() as u32 + 1);
        audio_mdat_box = a.build_mdat_box();
        let audio_data_offset = cur_out_pos + a.mdat_header_len();
        audio_trak_box = Some(a.build_trak_box(tid, base_ts, audio_data_offset));
        new_track_id = Some(tid);
        tid + 1
    } else {
        mvhd0_parsed.next_track_id.max(max_existing_tid + 1)
    };

    let new_mvhd_pl = patch_mvhd_payload(mvhd0_pl, Some(max_trak_dur_mvhd), next_track_id_out)?;

    let mut new_moov_body = Vec::new();
    let mut traks_written = false;
    for c in moov0_children {
        if &c.typ == b"mvhd" {
            new_moov_body.extend_from_slice(&pack_box(b"mvhd", &new_mvhd_pl));
        } else if &c.typ == b"trak" {
            if !traks_written {
                for mt in &merged_traks {
                    new_moov_body.extend_from_slice(mt);
                }
                if let Some(ref at) = audio_trak_box {
                    new_moov_body.extend_from_slice(at);
                }
                traks_written = true;
            }
        } else {
            if !traks_written && (&c.typ == b"udta" || &c.typ == b"meta") {
                for mt in &merged_traks {
                    new_moov_body.extend_from_slice(mt);
                }
                if let Some(ref at) = audio_trak_box {
                    new_moov_body.extend_from_slice(at);
                }
                traks_written = true;
            }
            new_moov_body
                .extend_from_slice(&moov0_bytes[c.pos as usize..(c.pos + c.size) as usize]);
        }
    }
    if !traks_written {
        for mt in &merged_traks {
            new_moov_body.extend_from_slice(mt);
        }
        if let Some(ref at) = audio_trak_box {
            new_moov_body.extend_from_slice(at);
        }
    }
    let new_moov = pack_box(b"moov", &new_moov_body);

    let out_dir = out_mp4_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let (tmp_out, mut fout) = create_exclusive_temp(&out_dir)?;

    let total_copy_bytes: u64 = copy_plan.iter().map(|(_, _, l)| *l).sum();
    let write_res: Result<()> = (|| {
        let mut copied = 0u64;
        let mut buf = vec![0u8; 8 * 1024 * 1024];
        for (src_path, src_start, copy_len) in &copy_plan {
            let mut fin = File::open(src_path)?;
            fin.seek(SeekFrom::Start(*src_start))?;
            let mut rem = *copy_len;
            while rem > 0 {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
                }
                let want = (rem as usize).min(buf.len());
                let n = fin.read(&mut buf[..want])?;
                if n == 0 {
                    return Err(FpvError::Mp4(format!(
                        "源文件读取不完整（可能被截断或外接磁盘断开）: {}",
                        src_path
                            .file_name()
                            .map(|s| s.to_string_lossy())
                            .unwrap_or_default()
                    )));
                }
                fout.write_all(&buf[..n])?;
                rem -= n as u64;
                copied += n as u64;
                if total_copy_bytes > 0 {
                    progress_cb((copied as f64 / total_copy_bytes as f64).min(0.95));
                }
            }
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
        }
        if !audio_mdat_box.is_empty() {
            fout.write_all(&audio_mdat_box)?;
        }
        fout.write_all(&new_moov)?;
        fout.flush()?;
        Ok(())
    })();

    drop(fout);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_out);
        return Err(e);
    }

    let (final_out, overwrote) =
        match publish_temp_mp4(&tmp_out, out_mp4_path, orig_mp4_paths, keep_versions) {
            Ok(v) => v,
            Err(e) => {
                let _ = fs::remove_file(&tmp_out);
                return Err(e);
            }
        };
    progress_cb(1.0);

    Ok(MuxResult {
        output_size: fs::metadata(&final_out)?.len(),
        orig_size: orig_total_size,
        output_path: final_out.display().to_string(),
        overwrote_existing: overwrote,
        segment_count: orig_mp4_paths.len(),
        audio_track_id: new_track_id,
        video_duration_s: max_trak_dur_mvhd as f64 / f64::from(base_ts),
    })
}

/// Single-pass bit-exact MP4 box-level merger + lossless ALAC injector for 1 or more DJI split MP4s (>4GB co64).
pub fn merge_and_inject_alac_into_dji_mp4(
    orig_mp4_paths: &[PathBuf],
    alac: Option<&EncodedAlac>,
    out_mp4_path: &Path,
    keep_versions: bool,
    progress_cb: impl FnMut(f64),
) -> Result<MuxResult> {
    merge_and_inject_alac_into_dji_mp4_cancellable(
        orig_mp4_paths,
        alac,
        out_mp4_path,
        keep_versions,
        None,
        progress_cb,
    )
}

/// High-level helper: slice stereo PCM16 at `offset_s`, encode lossless ALAC in pure Rust,
/// and box-merge/inject into 1 or more original DJI MP4s (with optional mid-copy cancellation).
#[allow(clippy::too_many_arguments)]
pub fn mux_pcm16_into_dji_mp4_cancellable(
    mp4_paths: &[PathBuf],
    pcm_stereo: &[[i16; 2]],
    sample_rate: u32,
    out_mp4_path: &Path,
    offset_s: f64,
    min_coverage_ratio: f64,
    keep_versions: bool,
    gap_intervals: &[(f64, f64)],
    cancel: Option<&AtomicBool>,
    mut emit: impl FnMut(&str),
    progress_cb: impl FnMut(f64),
) -> Result<MuxResult> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
    }
    let mut target_dur = 0.0;
    for p in mp4_paths {
        target_dur += read_video_track_exact_duration_s(p)?;
    }
    if target_dur <= 0.0 {
        return Err(FpvError::Mp4("无法读取原片 MP4 精确时长".into()));
    }
    emit(&format!(
        "正在精确切片音频（偏移 {:+.1} ms，对齐视频 {target_dur:.3}s）并原生封装无损 ALAC...",
        offset_s * 1000.0
    ));
    let aligned_pcm = slice_pcm16_stereo(
        pcm_stereo,
        sample_rate,
        offset_s,
        target_dur,
        min_coverage_ratio,
        gap_intervals,
    )?;
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
    }
    let alac = encode_pcm16_stereo_to_alac(&aligned_pcm, sample_rate)?;

    if mp4_paths.len() > 1 {
        emit(&format!(
            "正在执行 {} 段大疆原片盒级无损合并与注音（一次直出 >4GB，原视频与 djmd 陀螺仪逐字节保留）...",
            mp4_paths.len()
        ));
    } else {
        emit("正在执行 MP4 盒级无损注音（原视频与大疆陀螺仪逐字节零损保留）...");
    }

    let res = merge_and_inject_alac_into_dji_mp4_cancellable(
        mp4_paths,
        Some(&alac),
        out_mp4_path,
        keep_versions,
        cancel,
        progress_cb,
    )?;
    let actual_name = Path::new(&res.output_path)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| res.output_path.clone());
    let ov_tag = if res.overwrote_existing {
        "（已覆盖同名旧成片）"
    } else {
        ""
    };
    emit(&format!(
        "合并完成 -> {actual_name} ({:.1} MB){ov_tag}",
        res.output_size as f64 / 1_048_576.0
    ));
    Ok(res)
}

/// High-level helper: slice stereo PCM16 at `offset_s`, encode lossless ALAC in pure Rust,
/// and box-merge/inject into 1 or more original DJI MP4s.
#[allow(clippy::too_many_arguments)]
pub fn mux_pcm16_into_dji_mp4(
    mp4_paths: &[PathBuf],
    pcm_stereo: &[[i16; 2]],
    sample_rate: u32,
    out_mp4_path: &Path,
    offset_s: f64,
    min_coverage_ratio: f64,
    keep_versions: bool,
    gap_intervals: &[(f64, f64)],
    emit: impl FnMut(&str),
    progress_cb: impl FnMut(f64),
) -> Result<MuxResult> {
    mux_pcm16_into_dji_mp4_cancellable(
        mp4_paths,
        pcm_stereo,
        sample_rate,
        out_mp4_path,
        offset_s,
        min_coverage_ratio,
        keep_versions,
        gap_intervals,
        None,
        emit,
        progress_cb,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_chunk_bounds_and_multi_elst() {
        let mut stbl_types = HashSet::new();
        for t in [b"stsd", b"stts", b"stsc", b"stsz", b"stco"] {
            stbl_types.insert(*t);
        }
        let bad_tbl = TrakTables {
            trak_bytes: Vec::new(),
            track_id: 1,
            elst_entries: None,
            stbl_types: stbl_types.clone(),
            hdlr_type: *b"vide",
            mdhd_ts: 60000,
            mdhd_dur: 1000,
            stsd: Vec::new(),
            stts: vec![(1, 1000)],
            ctts: None,
            ctts_ver: 0,
            stss: None,
            stsc: vec![(1, 1, 1)],
            fixed_sz: 100,
            sample_cnt: 1,
            sample_sizes: None,
            chunk_offsets: vec![199], // 199 + 100 > 200 -> overflow
        };
        assert!(validate_trak_tables(&bad_tbl, Some((100, 200)), 0, true).is_err());

        let mut bad_elst = bad_tbl;
        bad_elst.chunk_offsets = vec![100];
        bad_elst.elst_entries = Some(vec![(500, 0, 65536), (500, 500, 65536)]);
        assert!(validate_trak_tables(&bad_elst, Some((100, 200)), 1, true).is_err());
    }

    #[test]
    fn publish_modes_overwrite_and_versioned() {
        let td = std::env::temp_dir().join(format!("fpv_mux_pub_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();

        let src = td.join("orig.mp4");
        fs::write(&src, b"orig").unwrap();
        let des = td.join("orig_bbl_audio.mp4");

        let t1 = td.join("t1.tmp");
        fs::write(&t1, b"v1").unwrap();
        let (p1, ov1) = publish_temp_mp4(&t1, &des, std::slice::from_ref(&src), false).unwrap();
        assert_eq!(p1, des);
        assert!(!ov1);

        let t2 = td.join("t2.tmp");
        fs::write(&t2, b"v2").unwrap();
        let (p2, ov2) = publish_temp_mp4(&t2, &des, std::slice::from_ref(&src), false).unwrap();
        assert_eq!(p2, des);
        assert!(ov2);

        let t3 = td.join("t3.tmp");
        fs::write(&t3, b"v3").unwrap();
        let (p3, ov3) = publish_temp_mp4(&t3, &des, std::slice::from_ref(&src), true).unwrap();
        assert!(p3.to_string_lossy().ends_with("orig_v02_bbl_audio.mp4"));
        assert!(!ov3);

        let _ = fs::remove_dir_all(&td);
    }

    fn build_synthetic_mp4(path: &Path, mdat_payload_len: usize) {
        let ftyp = pack_box(b"ftyp", b"isom\0\0\x02\0isommp41");
        let mdat_payload = vec![0xA5u8; mdat_payload_len];
        let mdat = pack_box(b"mdat", &mdat_payload);
        let chunk_off = (ftyp.len() + 8) as u32;

        // Build minimal valid moov: mvhd + 1 vide trak (tkhd, mdia{mdhd, hdlr, minf{stbl{stsd, stts, stsc, stsz, stco}}})
        let mut mvhd_pl = vec![0u8; 100];
        mvhd_pl[12..16].copy_from_slice(&60_000u32.to_be_bytes());
        mvhd_pl[16..20].copy_from_slice(&60_000u32.to_be_bytes());
        mvhd_pl[96..100].copy_from_slice(&2u32.to_be_bytes()); // next_track_id = 2

        let mut tkhd_pl = vec![0u8; 84];
        tkhd_pl[12..16].copy_from_slice(&1u32.to_be_bytes()); // track_id = 1
        tkhd_pl[20..24].copy_from_slice(&60_000u32.to_be_bytes());

        let mut mdhd_pl = vec![0u8; 24];
        mdhd_pl[12..16].copy_from_slice(&60_000u32.to_be_bytes());
        mdhd_pl[16..20].copy_from_slice(&60_000u32.to_be_bytes());

        let mut hdlr_pl = vec![0u8; 25];
        hdlr_pl[8..12].copy_from_slice(b"vide");

        let mut stsd_pl = vec![0u8; 24];
        stsd_pl[4..8].copy_from_slice(&1u32.to_be_bytes());
        stsd_pl[8..12].copy_from_slice(&16u32.to_be_bytes());
        stsd_pl[12..16].copy_from_slice(b"hvc1");

        let mut stts_pl = vec![0u8; 16];
        stts_pl[4..8].copy_from_slice(&1u32.to_be_bytes());
        stts_pl[8..12].copy_from_slice(&1u32.to_be_bytes());
        stts_pl[12..16].copy_from_slice(&60_000u32.to_be_bytes());

        let mut stsc_pl = vec![0u8; 20];
        stsc_pl[4..8].copy_from_slice(&1u32.to_be_bytes());
        stsc_pl[8..12].copy_from_slice(&1u32.to_be_bytes());
        stsc_pl[12..16].copy_from_slice(&1u32.to_be_bytes());
        stsc_pl[16..20].copy_from_slice(&1u32.to_be_bytes());

        let mut stsz_pl = vec![0u8; 12];
        stsz_pl[4..8].copy_from_slice(&(mdat_payload_len as u32).to_be_bytes());
        stsz_pl[8..12].copy_from_slice(&1u32.to_be_bytes());

        let mut stco_pl = vec![0u8; 12];
        stco_pl[4..8].copy_from_slice(&1u32.to_be_bytes());
        stco_pl[8..12].copy_from_slice(&chunk_off.to_be_bytes());

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&pack_box(b"stsd", &stsd_pl));
        stbl_body.extend_from_slice(&pack_box(b"stts", &stts_pl));
        stbl_body.extend_from_slice(&pack_box(b"stsc", &stsc_pl));
        stbl_body.extend_from_slice(&pack_box(b"stsz", &stsz_pl));
        stbl_body.extend_from_slice(&pack_box(b"stco", &stco_pl));

        let minf = pack_box(b"minf", &pack_box(b"stbl", &stbl_body));
        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&pack_box(b"mdhd", &mdhd_pl));
        mdia_body.extend_from_slice(&pack_box(b"hdlr", &hdlr_pl));
        mdia_body.extend_from_slice(&minf);
        let mdia = pack_box(b"mdia", &mdia_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&pack_box(b"tkhd", &tkhd_pl));
        trak_body.extend_from_slice(&mdia);
        let trak = pack_box(b"trak", &trak_body);

        let mut moov_body = Vec::new();
        moov_body.extend_from_slice(&pack_box(b"mvhd", &mvhd_pl));
        moov_body.extend_from_slice(&trak);
        let moov = pack_box(b"moov", &moov_body);

        let mut out = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len());
        out.extend_from_slice(&ftyp);
        out.extend_from_slice(&mdat);
        out.extend_from_slice(&moov);
        fs::write(path, &out).unwrap();
    }

    #[test]
    fn mid_copy_cancellation_removes_temp_file_without_publishing() {
        let td = std::env::temp_dir().join(format!("fpv_mux_cancel_mid_{}", std::process::id()));
        let _ = fs::remove_dir_all(&td);
        fs::create_dir_all(&td).unwrap();

        // Two synthetic valid segments (each 9 MiB > 8 MiB copy buffer so progress fires mid-stream)
        let seg1 = td.join("seg1.mp4");
        let seg2 = td.join("seg2.mp4");
        build_synthetic_mp4(&seg1, 9 * 1024 * 1024);
        build_synthetic_mp4(&seg2, 9 * 1024 * 1024);

        let pcm = vec![[1200i16, -1200i16]; 48_000];
        let alac = encode_pcm16_stereo_to_alac(&pcm, 48_000).unwrap();
        let out_mp4 = td.join("merged_cancelled.mp4");
        let cancel = AtomicBool::new(false);
        let mut seen_tmp_during_copy = false;
        let mut progress_calls = 0usize;

        let err = merge_and_inject_alac_into_dji_mp4_cancellable(
            &[seg1.clone(), seg2.clone()],
            Some(&alac),
            &out_mp4,
            false,
            Some(&cancel),
            |p| {
                progress_calls += 1;
                if p > 0.0 {
                    // Confirm a real .tmp file exists mid-copy before flipping cancel!
                    if fs::read_dir(&td).unwrap().any(|e| {
                        e.ok()
                            .is_some_and(|x| x.file_name().to_string_lossy().ends_with(".tmp"))
                    }) {
                        seen_tmp_during_copy = true;
                    }
                    cancel.store(true, Ordering::Relaxed);
                }
            },
        )
        .unwrap_err();

        assert!(err.to_string().contains("取消"), "err={err}");
        assert!(
            progress_calls >= 1 && seen_tmp_during_copy,
            "cancel must fire mid-copy after .tmp was created (calls={progress_calls}, seen_tmp={seen_tmp_during_copy})"
        );
        assert!(
            !out_mp4.exists(),
            "cancelled mux must never publish final mp4"
        );
        let leftovers: Vec<_> = fs::read_dir(&td)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "mid-copy cancel leaked .tmp files: {leftovers:?}"
        );

        let _ = fs::remove_dir_all(&td);
    }
}
