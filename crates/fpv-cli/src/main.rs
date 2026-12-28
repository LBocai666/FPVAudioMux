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
    PairFolder { folder: PathBuf },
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
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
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
        Commands::PairFolder { folder } => {
            let res = fpv_core::pairing::scan_folder_and_pair(&folder)?;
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
