use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "fpv-cli", about = "FPV Audio Mux Rust verification CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Parse a Betaflight .bbl file and dump summary / optional gyro binary
    ParseBbl {
        path: PathBuf,
        #[arg(long)]
        dump_gyro_f64: Option<PathBuf>,
        #[arg(long)]
        dump_motor_f64: Option<PathBuf>,
    },
    /// Probe an MP4/MOV container natively without ffprobe
    ProbeMp4 { path: PathBuf },
    /// Extract DJI O4 IMU angular velocities directly via telemetry-parser
    ExtractO4 { paths: Vec<PathBuf> },
    /// Align Betaflight .bbl against 1 or more DJI O4 MP4 segments
    AlignBbl { bbl: PathBuf, mp4s: Vec<PathBuf> },
    /// Align EdgeTX .log against 1 or more DJI O4 MP4 segments
    AlignLog { log: PathBuf, mp4s: Vec<PathBuf> },
    /// Scan a footage folder, auto-group DJI 4GB splits, and pair with logs
    PairFolder {
        folder: PathBuf,
        #[arg(long)]
        bbl_dir: Option<PathBuf>,
        #[arg(long)]
        log_dir: Option<PathBuf>,
    },
    /// Encode a 16-bit PCM WAV into a standalone pure-Rust ALAC MP4
    EncodeAlac { wav: PathBuf, out_mp4: PathBuf },
    /// Mux a 16-bit PCM WAV into 1 or more DJI O4 MP4s via pure-Rust ALAC + box muxer
    MuxMp4 {
        wav: PathBuf,
        out_mp4: PathBuf,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        offset_s: f64,
        mp4s: Vec<PathBuf>,
    },
    /// Synthesize 48kHz Stereo WAV from a Betaflight .bbl
    SynthBbl {
        bbl: PathBuf,
        out_wav: PathBuf,
        #[arg(long, default_value = "cinewhoop")]
        preset: String,
        #[arg(long, default_value = "cinematic")]
        style: String,
        #[arg(long)]
        start_s: Option<f64>,
        #[arg(long)]
        clip_duration_s: Option<f64>,
        #[arg(long, allow_hyphen_values = true)]
        loudness_db: Option<f64>,
        #[arg(long)]
        propwash_rip: Option<f64>,
    },
    /// Synthesize 48kHz Stereo WAV from an EdgeTX .log (with optional DJI O4 MP4 gyro fusion)
    SynthLog {
        log: PathBuf,
        out_wav: PathBuf,
        #[arg(long, default_value = "cinewhoop")]
        preset: String,
        #[arg(long, default_value = "cinematic")]
        style: String,
        #[arg(long)]
        mp4: Option<PathBuf>,
        #[arg(long)]
        start_s: Option<f64>,
        #[arg(long)]
        clip_duration_s: Option<f64>,
        #[arg(long)]
        compare_bbl_pan: Option<PathBuf>,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::SynthBbl {
            bbl,
            out_wav,
            preset,
            style,
            start_s,
            clip_duration_s,
            loudness_db,
            propwash_rip,
        } => {
            let pid = fpv_core::audio_synth::DronePresetId::parse_id(&preset);
            let sid = fpv_core::audio_synth::SoundStyleId::parse_id(&style);
            let mut tun = sid.profile().defaults;
            if let Some(ld) = loudness_db {
                tun.loudness_db = ld;
            }
            if let Some(pw) = propwash_rip {
                tun.propwash_rip = pw;
            }
            let out = fpv_core::audio_synth::synthesize_from_bbl(
                &bbl,
                pid,
                sid,
                Some(tun),
                None,
                start_s,
                clip_duration_s,
                |m| eprintln!("{m}"),
            )?;
            fpv_core::audio_synth::synthesize_to_wav_file(&out, &out_wav)?;
            println!(
                "{}",
                serde_json::json!({
                    "frames": out.frames,
                    "duration_s": out.duration_s,
                    "render_ms": out.render_ms,
                    "o4_fused": out.o4_fused,
                    "metrics": out.metrics,
                })
            );
        }
        Commands::SynthLog {
            log,
            out_wav,
            preset,
            style,
            mp4,
            start_s,
            clip_duration_s,
            compare_bbl_pan,
        } => {
            let pid = fpv_core::audio_synth::DronePresetId::parse_id(&preset);
            let sid = fpv_core::audio_synth::SoundStyleId::parse_id(&style);
            let parsed = fpv_core::flylog::parse_flylog(&log)?;
            let tele = if let Some(mp4_p) = mp4 {
                let al = fpv_core::align::align_flylog_to_o4(
                    &[mp4_p],
                    &log,
                    Some(&parsed),
                    fpv_core::align::DEFAULT_RESPONSE_COMP_MS,
                    |m| eprintln!("{m}"),
                )?;
                let fuse = fpv_core::audio_synth::O4FusionInput {
                    o4: &al.o4_omega,
                    offset_s: al.align.offset_s,
                    r_o4_to_body: Some(al.r_o4_to_body),
                    rot_confidence: al.rot_confidence,
                };
                fpv_core::audio_synth::telemetry_from_flylog(
                    &parsed,
                    pid,
                    Some(fuse),
                    start_s,
                    clip_duration_s,
                )?
            } else {
                fpv_core::audio_synth::telemetry_from_flylog(
                    &parsed,
                    pid,
                    None,
                    start_s,
                    clip_duration_s,
                )?
            };
            let pan_corr_vs_bbl = if let Some(bbl_p) = compare_bbl_pan {
                let bbl = fpv_core::bbl_parser::parse_bbl(&bbl_p)?;
                let tb =
                    fpv_core::audio_synth::telemetry_from_bbl(&bbl, pid, start_s, clip_duration_s)?;
                let n = tb.gyro_dps.len().min(tele.gyro_dps.len());
                let x: Vec<f64> = (0..n)
                    .map(|i| {
                        ((tb.gyro_dps[i][0] * 0.72 + tb.gyro_dps[i][2] * 0.28) / 620.0)
                            .clamp(-0.24, 0.24)
                    })
                    .collect();
                let y: Vec<f64> = (0..n)
                    .map(|i| {
                        ((tele.gyro_dps[i][0] * 0.72 + tele.gyro_dps[i][2] * 0.28) / 620.0)
                            .clamp(-0.24, 0.24)
                    })
                    .collect();
                let mx = x.iter().sum::<f64>() / n as f64;
                let my = y.iter().sum::<f64>() / n as f64;
                let mut cov = 0.0;
                let mut vx = 0.0;
                let mut vy = 0.0;
                for (&a, &b) in x.iter().zip(&y) {
                    cov += (a - mx) * (b - my);
                    vx += (a - mx).powi(2);
                    vy += (b - my).powi(2);
                }
                Some((cov / (vx * vy).sqrt().max(1e-12) * 10000.0).round() / 10000.0)
            } else {
                None
            };
            let out =
                fpv_core::audio_synth::synthesize_telemetry(&tele, pid, sid, None, None, |m| {
                    eprintln!("{m}")
                })?;
            fpv_core::audio_synth::synthesize_to_wav_file(&out, &out_wav)?;
            println!(
                "{}",
                serde_json::json!({
                    "frames": out.frames,
                    "duration_s": out.duration_s,
                    "render_ms": out.render_ms,
                    "o4_fused": out.o4_fused,
                    "pan_corr_vs_bbl": pan_corr_vs_bbl,
                    "metrics": out.metrics,
                })
            );
        }
        Commands::EncodeAlac { wav, out_mp4 } => {
            let (sr, pcm) = fpv_core::alac::read_wav_pcm16_stereo(&wav)?;
            let alac = fpv_core::alac::encode_pcm16_stereo_to_alac(&pcm, sr)?;
            std::fs::write(&out_mp4, alac.build_standalone_mp4())?;
            println!(
                "{}",
                serde_json::json!({
                    "frames": alac.total_frames,
                    "packets": alac.packet_sizes.len(),
                    "last_packet_frames": alac.packet_frame_counts.last().copied().unwrap_or(0),
                })
            );
        }
        Commands::MuxMp4 {
            wav,
            out_mp4,
            offset_s,
            mp4s,
        } => {
            let (sr, pcm) = fpv_core::alac::read_wav_pcm16_stereo(&wav)?;
            let res = fpv_core::mp4_mux::mux_pcm16_into_dji_mp4(
                &mp4s,
                &pcm,
                sr,
                &out_mp4,
                offset_s,
                0.5,
                false,
                &[],
                |m| eprintln!("{m}"),
                |_| {},
            )?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Commands::PairFolder {
            folder,
            bbl_dir,
            log_dir,
        } => {
            let res = fpv_core::pairing::scan_dirs_and_pair(
                &folder,
                bbl_dir.as_deref(),
                log_dir.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Commands::AlignBbl { bbl, mp4s } => {
            let res = fpv_core::align::align_bbl_to_o4(&mp4s, &bbl, None, |m| eprintln!("{m}"))?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Commands::AlignLog { log, mp4s } => {
            let res = fpv_core::align::align_flylog_to_o4(
                &mp4s,
                &log,
                None,
                fpv_core::align::DEFAULT_RESPONSE_COMP_MS,
                |m| eprintln!("{m}"),
            )?;
            println!("{}", serde_json::to_string_pretty(&res.align)?);
        }
        Commands::ExtractO4 { paths } => {
            let t0 = std::time::Instant::now();
            let o4 = fpv_core::o4_imu::load_o4_omega_sequence(&paths, |_| {})?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let out = serde_json::json!({
                "camera_model": o4.camera_model,
                "quaternion_count": o4.quaternion_count,
                "omega_count": o4.t_s.len(),
                "t_first_s": o4.t_s.first().copied().unwrap_or(0.0),
                "t_last_s": o4.t_s.last().copied().unwrap_or(0.0),
                "total_video_duration_s": o4.total_video_duration_s,
                "extract_ms": (ms * 100.0).round() / 100.0,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Commands::ProbeMp4 { path } => {
            let info = fpv_core::mp4_probe::probe_video_info(&path)?;
            println!("{}", serde_json::to_string_pretty(&info)?);
        }
        Commands::ParseBbl {
            path,
            dump_gyro_f64,
            dump_motor_f64,
        } => {
            let t0 = std::time::Instant::now();
            let bbl = fpv_core::bbl_parser::parse_bbl(&path)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some(out) = dump_gyro_f64 {
                let mut bytes = Vec::with_capacity(bbl.gyro_dps.len() * 24);
                for row in &bbl.gyro_dps {
                    for &v in row {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
                std::fs::write(out, bytes)?;
            }
            if let Some(out) = dump_motor_f64 {
                let mut bytes = Vec::with_capacity(bbl.motor_norm.len() * 32);
                for row in &bbl.motor_norm {
                    for &v in row {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
                std::fs::write(out, bytes)?;
            }
            let summary = serde_json::json!({
                "frame_count": bbl.frame_count,
                "duration_s": bbl.duration_s,
                "sample_rate_hz": bbl.sample_rate_hz,
                "has_motor_data": bbl.has_motor_data,
                "has_gyro_data": bbl.has_gyro_data,
                "has_valid_rpm": bbl.has_valid_rpm,
                "dropped_frames": bbl.dropped_frames,
                "resync_count": bbl.resync_count,
                "truncated_tail": bbl.truncated_tail,
                "gap_intervals": bbl.gap_intervals,
                "parse_ms": (elapsed_ms * 100.0).round() / 100.0,
            });
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
    }
    Ok(())
}
