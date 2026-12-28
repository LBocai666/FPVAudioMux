//! Pure-Rust lossless ALAC encoder and ISO BMFF audio `trak` + `mdat` builder.
//!
//! Replaces `ffmpeg -c:a alac` completely, supporting arbitrary sample lengths
//! including non-4096-multiple final tail packets with bit-exact PCM16 roundtrip.

use alac_encoder::{AlacEncoder, FormatDescription};

use crate::dsp::compute_valid_coverage_s;
use crate::error::{FpvError, Result};

pub const ALAC_FRAMES_PER_PACKET: usize = 4096;
const CHUNK_PACKETS: usize = 12; // ~1.02s per chunk at 48 kHz

#[derive(Debug, Clone)]
pub struct EncodedAlac {
    pub sample_rate: u32,
    pub channels: u16,
    pub total_frames: u64,
    pub mdat_payload: Vec<u8>,
    pub packet_sizes: Vec<u32>,
    pub packet_frame_counts: Vec<u32>,
    pub magic_cookie: Vec<u8>,
}

/// Pack a standard ISO BMFF box (`size + fourcc + payload`, automatically upgrading to 64-bit largesize).
pub fn pack_box(typ: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = 8u64 + payload.len() as u64;
    if size <= u64::from(u32::MAX) {
        let mut out = Vec::with_capacity(size as usize);
        out.extend_from_slice(&(size as u32).to_be_bytes());
        out.extend_from_slice(typ);
        out.extend_from_slice(payload);
        out
    } else {
        let big_size = 16u64 + payload.len() as u64;
        let mut out = Vec::with_capacity(big_size as usize);
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(typ);
        out.extend_from_slice(&big_size.to_be_bytes());
        out.extend_from_slice(payload);
        out
    }
}

/// Exact sample-level slicing/padding of interleaved stereo PCM16 to match target video duration.
/// - `offset_s > 0`: audio started BEFORE video -> trim first `offset_s` of audio.
/// - `offset_s < 0`: audio started AFTER video -> prepend silence before audio.
pub fn slice_pcm16_stereo(
    pcm_stereo: &[[i16; 2]],
    sample_rate: u32,
    offset_s: f64,
    target_duration_s: f64,
    min_coverage_ratio: f64,
    gap_intervals: &[(f64, f64)],
) -> Result<Vec<[i16; 2]>> {
    let sr = f64::from(sample_rate);
    let target_frames = (target_duration_s * sr).round() as isize;
    if target_frames <= 0 {
        return Err(FpvError::Alac("目标视频时长无效，无法切片音频".into()));
    }
    let target_frames = target_frames as usize;
    let shift_frames = (offset_s * sr).round() as isize;
    let fade_n = ((0.010 * sr).round() as usize).max(1);

    let mut out = vec![[0i16; 2]; target_frames];
    let covered_frames: usize;

    if shift_frames >= 0 {
        let sf = shift_frames as usize;
        if sf >= pcm_stereo.len() {
            covered_frames = 0;
        } else {
            let sliced = &pcm_stereo[sf..];
            let copy_n = sliced.len().min(target_frames);
            covered_frames = copy_n;
            out[..copy_n].copy_from_slice(&sliced[..copy_n]);
            if sliced.len() < target_frames && copy_n > fade_n {
                let f_start = copy_n - fade_n;
                for (k, frame) in out[f_start..copy_n].iter_mut().enumerate() {
                    let ramp = if fade_n > 1 {
                        1.0 - (k as f64) / ((fade_n - 1) as f64)
                    } else {
                        0.0
                    };
                    frame[0] = (f64::from(frame[0]) * ramp).round() as i16;
                    frame[1] = (f64::from(frame[1]) * ramp).round() as i16;
                }
            }
        }
    } else {
        let lead_pad = (-shift_frames) as usize;
        if lead_pad < target_frames {
            let avail = pcm_stereo.len().min(target_frames - lead_pad);
            covered_frames = avail;
            out[lead_pad..lead_pad + avail].copy_from_slice(&pcm_stereo[..avail]);
            if avail > fade_n {
                for (k, frame) in out[lead_pad..lead_pad + fade_n].iter_mut().enumerate() {
                    let ramp = if fade_n > 1 {
                        (k as f64) / ((fade_n - 1) as f64)
                    } else {
                        1.0
                    };
                    frame[0] = (f64::from(frame[0]) * ramp).round() as i16;
                    frame[1] = (f64::from(frame[1]) * ramp).round() as i16;
                }
            }
            if lead_pad + avail < target_frames && avail > fade_n {
                let f_start = lead_pad + avail - fade_n;
                let f_end = lead_pad + avail;
                for (k, frame) in out[f_start..f_end].iter_mut().enumerate() {
                    let ramp = if fade_n > 1 {
                        1.0 - (k as f64) / ((fade_n - 1) as f64)
                    } else {
                        0.0
                    };
                    frame[0] = (f64::from(frame[0]) * ramp).round() as i16;
                    frame[1] = (f64::from(frame[1]) * ramp).round() as i16;
                }
            }
        } else {
            covered_frames = 0;
        }
    }

    let coverage = if !gap_intervals.is_empty() {
        let valid_s = compute_valid_coverage_s(
            offset_s,
            target_duration_s,
            pcm_stereo.len() as f64 / sr,
            gap_intervals,
        );
        valid_s / target_duration_s.max(1e-6)
    } else {
        covered_frames as f64 / target_frames as f64
    };
    if coverage < min_coverage_ratio {
        return Err(FpvError::Alac(format!(
            "有效飞行日志覆盖不足：对齐后有效音频仅覆盖视频时长的 {:.1}%（低于 {:.0}% 门槛），疑似音频时长不足、停录缺口过长、偏移过大（{:+.0}ms）或日志配对错误",
            coverage * 100.0,
            min_coverage_ratio * 100.0,
            offset_s * 1000.0,
        )));
    }
    Ok(out)
}

/// Encode stereo 16-bit PCM into Apple Lossless (ALAC) packets using pure Rust `alac-encoder`.
pub fn encode_pcm16_stereo_to_alac(
    pcm_stereo: &[[i16; 2]],
    sample_rate: u32,
) -> Result<EncodedAlac> {
    if pcm_stereo.is_empty() {
        return Err(FpvError::Alac("PCM 音频为空，无法编码 ALAC".into()));
    }
    let input_fmt = FormatDescription::pcm::<i16>(f64::from(sample_rate), 2);
    let output_fmt =
        FormatDescription::alac(f64::from(sample_rate), ALAC_FRAMES_PER_PACKET as u32, 2);
    let mut encoder = AlacEncoder::new(&output_fmt);
    let max_pkt = output_fmt.max_packet_size();

    let n_packets = pcm_stereo.len().div_ceil(ALAC_FRAMES_PER_PACKET);
    let mut mdat_payload = Vec::with_capacity(pcm_stereo.len() * 3);
    let mut packet_sizes = Vec::with_capacity(n_packets);
    let mut packet_frame_counts = Vec::with_capacity(n_packets);

    let mut in_bytes = Vec::with_capacity(ALAC_FRAMES_PER_PACKET * 4);
    let mut out_buf = vec![0u8; max_pkt];

    for chunk in pcm_stereo.chunks(ALAC_FRAMES_PER_PACKET) {
        in_bytes.clear();
        for &[l, r] in chunk {
            in_bytes.extend_from_slice(&l.to_le_bytes());
            in_bytes.extend_from_slice(&r.to_le_bytes());
        }
        let encoded_len = encoder.encode(&input_fmt, &in_bytes, &mut out_buf);
        mdat_payload.extend_from_slice(&out_buf[..encoded_len]);
        packet_sizes.push(encoded_len as u32);
        packet_frame_counts.push(chunk.len() as u32);
    }

    let mut magic_cookie = encoder.magic_cookie();
    if magic_cookie.len() < 24 {
        return Err(FpvError::Alac(
            "ALAC magic cookie 长度异常 (<24 字节)".into(),
        ));
    }
    // Patch avgBitRate (bytes 16..20 of ALACSpecificConfig) cleanly for maximum player compatibility
    let dur_s = pcm_stereo.len() as f64 / f64::from(sample_rate);
    let avg_bitrate = if dur_s > 0.0 {
        ((mdat_payload.len() as f64 * 8.0) / dur_s).round() as u32
    } else {
        0
    };
    magic_cookie[16..20].copy_from_slice(&avg_bitrate.to_be_bytes());

    Ok(EncodedAlac {
        sample_rate,
        channels: 2,
        total_frames: pcm_stereo.len() as u64,
        mdat_payload,
        packet_sizes,
        packet_frame_counts,
        magic_cookie,
    })
}

impl EncodedAlac {
    pub fn duration_s(&self) -> f64 {
        self.total_frames as f64 / f64::from(self.sample_rate)
    }

    /// Return the wrapped `mdat` box header length (8 or 16 bytes) and total `mdat` box bytes.
    pub fn mdat_header_len(&self) -> u64 {
        if 8u64 + self.mdat_payload.len() as u64 <= u64::from(u32::MAX) {
            8
        } else {
            16
        }
    }

    pub fn build_mdat_box(&self) -> Vec<u8> {
        pack_box(b"mdat", &self.mdat_payload)
    }

    /// Build a complete, standards-compliant ISO BMFF `trak` box pointing to `mdat_data_file_offset`
    /// (the exact byte offset in the output MP4 where `self.mdat_payload[0]` begins).
    pub fn build_trak_box(
        &self,
        track_id: u32,
        mvhd_timescale: u32,
        mdat_data_file_offset: u64,
    ) -> Vec<u8> {
        let tkhd_dur = ((u128::from(self.total_frames) * u128::from(mvhd_timescale))
            .div_ceil(u128::from(self.sample_rate))) as u64;

        // 1. tkhd (omit edts/elst: ALAC has zero encoder delay, so implicit full mdhd duration
        //    avoids mvhd timescale quantization truncating trailing samples)
        let tkhd = build_audio_tkhd(track_id, tkhd_dur);

        // 2. mdhd
        let mdhd = build_mdhd(self.sample_rate, self.total_frames);

        // 4. hdlr (soun)
        let mut hdlr_pl = Vec::with_capacity(38);
        hdlr_pl.extend_from_slice(&[0u8; 4]); // version + flags
        hdlr_pl.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
        hdlr_pl.extend_from_slice(b"soun");
        hdlr_pl.extend_from_slice(&[0u8; 12]); // reserved
        hdlr_pl.extend_from_slice(b"SoundHandler\0");
        let hdlr = pack_box(b"hdlr", &hdlr_pl);

        // 5. minf -> smhd, dinf, stbl
        let smhd = pack_box(b"smhd", &[0u8; 8]);
        let url_box = pack_box(b"url ", &[0, 0, 0, 1]);
        let mut dref_pl = Vec::with_capacity(8 + url_box.len());
        dref_pl.extend_from_slice(&[0u8; 4]);
        dref_pl.extend_from_slice(&1u32.to_be_bytes());
        dref_pl.extend_from_slice(&url_box);
        let dref = pack_box(b"dref", &dref_pl);
        let dinf = pack_box(b"dinf", &dref);

        // stsd -> alac SampleEntry -> alac FullBox(magic_cookie)
        let mut alac_cfg_pl = Vec::with_capacity(4 + self.magic_cookie.len());
        alac_cfg_pl.extend_from_slice(&[0u8; 4]); // version + flags
        alac_cfg_pl.extend_from_slice(&self.magic_cookie);
        let alac_cfg_box = pack_box(b"alac", &alac_cfg_pl);

        let mut sample_entry_pl = Vec::with_capacity(28 + alac_cfg_box.len());
        sample_entry_pl.extend_from_slice(&[0u8; 6]); // reserved
        sample_entry_pl.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
        sample_entry_pl.extend_from_slice(&[0u8; 8]); // version/rev/vendor
        sample_entry_pl.extend_from_slice(&self.channels.to_be_bytes()); // channelcount = 2
        sample_entry_pl.extend_from_slice(&16u16.to_be_bytes()); // samplesize = 16
        sample_entry_pl.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
        sample_entry_pl.extend_from_slice(&0u16.to_be_bytes()); // reserved
        sample_entry_pl.extend_from_slice(&(self.sample_rate << 16).to_be_bytes()); // 16.16 fixed point
        sample_entry_pl.extend_from_slice(&alac_cfg_box);
        let sample_entry_box = pack_box(b"alac", &sample_entry_pl);

        let mut stsd_pl = Vec::with_capacity(8 + sample_entry_box.len());
        stsd_pl.extend_from_slice(&[0u8; 4]);
        stsd_pl.extend_from_slice(&1u32.to_be_bytes());
        stsd_pl.extend_from_slice(&sample_entry_box);
        let stsd = pack_box(b"stsd", &stsd_pl);

        // stts (run-length coalesced)
        let mut stts_entries: Vec<(u32, u32)> = Vec::new();
        for &fc in &self.packet_frame_counts {
            if let Some(last) = stts_entries.last_mut()
                && last.1 == fc
            {
                last.0 += 1;
            } else {
                stts_entries.push((1, fc));
            }
        }
        let mut stts_pl = Vec::with_capacity(8 + stts_entries.len() * 8);
        stts_pl.extend_from_slice(&[0u8; 4]);
        stts_pl.extend_from_slice(&(stts_entries.len() as u32).to_be_bytes());
        for (sc, sd) in stts_entries {
            stts_pl.extend_from_slice(&sc.to_be_bytes());
            stts_pl.extend_from_slice(&sd.to_be_bytes());
        }
        let stts = pack_box(b"stts", &stts_pl);

        // Group packets into chunks for compact stsc + stco/co64
        let n_pkts = self.packet_sizes.len();
        let mut chunk_offsets: Vec<u64> = Vec::new();
        let mut stsc_entries: Vec<(u32, u32, u32)> = Vec::new();
        let mut byte_cursor = mdat_data_file_offset;
        let mut pkt_idx = 0usize;
        let mut chunk_idx = 1u32;
        while pkt_idx < n_pkts {
            let count = (n_pkts - pkt_idx).min(CHUNK_PACKETS);
            chunk_offsets.push(byte_cursor);
            let spc = count as u32;
            if stsc_entries.last().is_none_or(|last| last.1 != spc) {
                stsc_entries.push((chunk_idx, spc, 1));
            }
            for &sz in &self.packet_sizes[pkt_idx..pkt_idx + count] {
                byte_cursor += u64::from(sz);
            }
            pkt_idx += count;
            chunk_idx += 1;
        }

        let mut stsc_pl = Vec::with_capacity(8 + stsc_entries.len() * 12);
        stsc_pl.extend_from_slice(&[0u8; 4]);
        stsc_pl.extend_from_slice(&(stsc_entries.len() as u32).to_be_bytes());
        for (fc, spc, sdi) in stsc_entries {
            stsc_pl.extend_from_slice(&fc.to_be_bytes());
            stsc_pl.extend_from_slice(&spc.to_be_bytes());
            stsc_pl.extend_from_slice(&sdi.to_be_bytes());
        }
        let stsc = pack_box(b"stsc", &stsc_pl);

        let mut stsz_pl = Vec::with_capacity(12 + n_pkts * 4);
        stsz_pl.extend_from_slice(&[0u8; 4]);
        stsz_pl.extend_from_slice(&0u32.to_be_bytes()); // variable size
        stsz_pl.extend_from_slice(&(n_pkts as u32).to_be_bytes());
        for &sz in &self.packet_sizes {
            stsz_pl.extend_from_slice(&sz.to_be_bytes());
        }
        let stsz = pack_box(b"stsz", &stsz_pl);

        let max_off = chunk_offsets.iter().copied().max().unwrap_or(0);
        let chunk_box = if max_off > u64::from(u32::MAX) {
            let mut pl = Vec::with_capacity(8 + chunk_offsets.len() * 8);
            pl.extend_from_slice(&[0u8; 4]);
            pl.extend_from_slice(&(chunk_offsets.len() as u32).to_be_bytes());
            for off in chunk_offsets {
                pl.extend_from_slice(&off.to_be_bytes());
            }
            pack_box(b"co64", &pl)
        } else {
            let mut pl = Vec::with_capacity(8 + chunk_offsets.len() * 4);
            pl.extend_from_slice(&[0u8; 4]);
            pl.extend_from_slice(&(chunk_offsets.len() as u32).to_be_bytes());
            for off in chunk_offsets {
                pl.extend_from_slice(&(off as u32).to_be_bytes());
            }
            pack_box(b"stco", &pl)
        };

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd);
        stbl_body.extend_from_slice(&stts);
        stbl_body.extend_from_slice(&stsc);
        stbl_body.extend_from_slice(&stsz);
        stbl_body.extend_from_slice(&chunk_box);
        let stbl = pack_box(b"stbl", &stbl_body);

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&smhd);
        minf_body.extend_from_slice(&dinf);
        minf_body.extend_from_slice(&stbl);
        let minf = pack_box(b"minf", &minf_body);

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&mdhd);
        mdia_body.extend_from_slice(&hdlr);
        mdia_body.extend_from_slice(&minf);
        let mdia = pack_box(b"mdia", &mdia_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&tkhd);
        trak_body.extend_from_slice(&mdia);
        pack_box(b"trak", &trak_body)
    }

    /// Build a standalone valid `.m4a`/`.mp4` containing ONLY this ALAC track (useful for direct ffmpeg verification).
    pub fn build_standalone_mp4(&self) -> Vec<u8> {
        let mut ftyp_pl = Vec::new();
        ftyp_pl.extend_from_slice(b"M4A ");
        ftyp_pl.extend_from_slice(&0u32.to_be_bytes());
        ftyp_pl.extend_from_slice(b"isomiso2M4A mp41");
        let ftyp = pack_box(b"ftyp", &ftyp_pl);

        let mdat = self.build_mdat_box();
        let mdat_data_offset = ftyp.len() as u64 + self.mdat_header_len();

        let mvhd_ts = self.sample_rate;
        let mvhd_dur = self.total_frames;
        let mvhd = build_mvhd(mvhd_ts, mvhd_dur, 2);
        let trak = self.build_trak_box(1, mvhd_ts, mdat_data_offset);

        let mut moov_body = Vec::with_capacity(mvhd.len() + trak.len());
        moov_body.extend_from_slice(&mvhd);
        moov_body.extend_from_slice(&trak);
        let moov = pack_box(b"moov", &moov_body);

        let mut out = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len());
        out.extend_from_slice(&ftyp);
        out.extend_from_slice(&mdat);
        out.extend_from_slice(&moov);
        out
    }
}

fn build_mvhd(timescale: u32, duration: u64, next_track_id: u32) -> Vec<u8> {
    let mut pl = Vec::with_capacity(112);
    if duration <= u64::from(u32::MAX) {
        pl.extend_from_slice(&[0, 0, 0, 0]); // v0
        pl.extend_from_slice(&0u32.to_be_bytes()); // ctime
        pl.extend_from_slice(&0u32.to_be_bytes()); // mtime
        pl.extend_from_slice(&timescale.to_be_bytes());
        pl.extend_from_slice(&(duration as u32).to_be_bytes());
    } else {
        pl.extend_from_slice(&[1, 0, 0, 0]); // v1
        pl.extend_from_slice(&0u64.to_be_bytes()); // ctime
        pl.extend_from_slice(&0u64.to_be_bytes()); // mtime
        pl.extend_from_slice(&timescale.to_be_bytes());
        pl.extend_from_slice(&duration.to_be_bytes());
    }
    pl.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
    pl.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
    pl.extend_from_slice(&[0u8; 10]); // reserved
    // Unity matrix
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        pl.extend_from_slice(&v.to_be_bytes());
    }
    pl.extend_from_slice(&[0u8; 24]); // pre_defined
    pl.extend_from_slice(&next_track_id.to_be_bytes());
    pack_box(b"mvhd", &pl)
}

fn build_audio_tkhd(track_id: u32, duration: u64) -> Vec<u8> {
    let mut pl = Vec::with_capacity(96);
    if duration <= u64::from(u32::MAX) {
        pl.extend_from_slice(&[0, 0, 0, 3]); // v0, enabled + in_movie
        pl.extend_from_slice(&0u32.to_be_bytes()); // ctime
        pl.extend_from_slice(&0u32.to_be_bytes()); // mtime
        pl.extend_from_slice(&track_id.to_be_bytes());
        pl.extend_from_slice(&0u32.to_be_bytes()); // reserved
        pl.extend_from_slice(&(duration as u32).to_be_bytes());
    } else {
        pl.extend_from_slice(&[1, 0, 0, 3]); // v1
        pl.extend_from_slice(&0u64.to_be_bytes());
        pl.extend_from_slice(&0u64.to_be_bytes());
        pl.extend_from_slice(&track_id.to_be_bytes());
        pl.extend_from_slice(&0u32.to_be_bytes());
        pl.extend_from_slice(&duration.to_be_bytes());
    }
    pl.extend_from_slice(&[0u8; 8]); // reserved
    pl.extend_from_slice(&0u16.to_be_bytes()); // layer
    pl.extend_from_slice(&1u16.to_be_bytes()); // alternate_group
    pl.extend_from_slice(&0x0100u16.to_be_bytes()); // volume = 1.0
    pl.extend_from_slice(&0u16.to_be_bytes()); // reserved
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        pl.extend_from_slice(&v.to_be_bytes());
    }
    pl.extend_from_slice(&0u32.to_be_bytes()); // width
    pl.extend_from_slice(&0u32.to_be_bytes()); // height
    pack_box(b"tkhd", &pl)
}

fn build_mdhd(timescale: u32, duration: u64) -> Vec<u8> {
    let mut pl = Vec::with_capacity(36);
    if duration <= u64::from(u32::MAX) {
        pl.extend_from_slice(&[0, 0, 0, 0]);
        pl.extend_from_slice(&0u32.to_be_bytes());
        pl.extend_from_slice(&0u32.to_be_bytes());
        pl.extend_from_slice(&timescale.to_be_bytes());
        pl.extend_from_slice(&(duration as u32).to_be_bytes());
    } else {
        pl.extend_from_slice(&[1, 0, 0, 0]);
        pl.extend_from_slice(&0u64.to_be_bytes());
        pl.extend_from_slice(&0u64.to_be_bytes());
        pl.extend_from_slice(&timescale.to_be_bytes());
        pl.extend_from_slice(&duration.to_be_bytes());
    }
    pl.extend_from_slice(&0x55C4u16.to_be_bytes()); // language "und"
    pl.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    pack_box(b"mdhd", &pl)
}

/// Write interleaved stereo PCM16 to a standard 48kHz 16-bit WAV file atomically.
pub fn write_wav_pcm16_stereo(
    out_path: &std::path::Path,
    pcm: &[[i16; 2]],
    sample_rate: u32,
) -> Result<()> {
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let data_bytes = (pcm.len() * 4) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&2u16.to_le_bytes()); // stereo
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 4).to_le_bytes()); // byte rate
    buf.extend_from_slice(&4u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &[l, r] in pcm {
        buf.extend_from_slice(&l.to_le_bytes());
        buf.extend_from_slice(&r.to_le_bytes());
    }

    let tmp_name = format!(
        "{}.writing.wav",
        out_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "audio".to_string())
    );
    let tmp_path = out_path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, &buf)?;
    if let Err(e) = std::fs::rename(&tmp_path, out_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e.into());
    }
    Ok(())
}

/// Read a standard 16-bit PCM WAV file into stereo frames (monaural files duplicated to stereo).
pub fn read_wav_pcm16_stereo(path: &std::path::Path) -> Result<(u32, Vec<[i16; 2]>)> {
    let raw = std::fs::read(path)?;
    if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return Err(FpvError::Alac("无效的 WAV 文件头".into()));
    }
    let mut pos = 12usize;
    let mut sr = 48000u32;
    let mut ch = 2u16;
    let mut bits = 16u16;
    let mut fmt_code = 1u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= raw.len() {
        let id = &raw[pos..pos + 4];
        let sz =
            u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
        pos += 8;
        if pos + sz > raw.len() {
            break;
        }
        if id == b"fmt " && sz >= 16 {
            fmt_code = u16::from_le_bytes([raw[pos], raw[pos + 1]]);
            ch = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]);
            sr = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]);
            bits = u16::from_le_bytes([raw[pos + 14], raw[pos + 15]]);
        } else if id == b"data" {
            data_slice = Some(&raw[pos..pos + sz]);
            break;
        }
        pos += sz + (sz & 1);
    }

    if fmt_code != 1 || bits != 16 || (ch != 1 && ch != 2) {
        return Err(FpvError::Alac(format!(
            "仅支持 16-bit PCM 单/双声道 WAV（实际 fmt={fmt_code}, ch={ch}, bits={bits}）"
        )));
    }
    let data = data_slice.ok_or_else(|| FpvError::Alac("WAV 文件缺少 data 块".into()))?;
    let frame_bytes = (ch as usize) * 2;
    let n_frames = data.len() / frame_bytes;
    let mut out = Vec::with_capacity(n_frames);
    if ch == 2 {
        for i in 0..n_frames {
            let o = i * 4;
            let l = i16::from_le_bytes([data[o], data[o + 1]]);
            let r = i16::from_le_bytes([data[o + 2], data[o + 3]]);
            out.push([l, r]);
        }
    } else {
        for i in 0..n_frames {
            let o = i * 2;
            let m = i16::from_le_bytes([data[o], data[o + 1]]);
            out.push([m, m]);
        }
    }
    Ok((sr, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_non_4096_multiple_tail_packet() {
        // 4096 * 2 + 137 = 8329 frames (explicit non-4096 tail!)
        let n = 4096 * 2 + 137;
        let pcm: Vec<[i16; 2]> = (0..n)
            .map(|i| {
                let t = i as f64 / 48000.0;
                let l = ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 20000.0) as i16;
                let r = ((2.0 * std::f64::consts::PI * 880.0 * t).cos() * 15000.0) as i16;
                [l, r]
            })
            .collect();
        let alac = encode_pcm16_stereo_to_alac(&pcm, 48000).expect("encode ok");
        assert_eq!(alac.total_frames, n as u64);
        assert_eq!(alac.packet_frame_counts, vec![4096, 4096, 137]);
        assert_eq!(alac.magic_cookie.len(), 24);
        let mp4 = alac.build_standalone_mp4();
        assert!(mp4.len() > 200);
    }

    #[test]
    fn coverage_gate_rejects_excessive_pause_gap() {
        let pcm = vec![[1000i16, -1000i16]; 48000 * 40];
        let err = slice_pcm16_stereo(&pcm, 48000, 0.0, 39.9, 0.5, &[(10.0, 35.0)]);
        assert!(err.is_err());
    }
}
