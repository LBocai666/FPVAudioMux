//! Direct DJI O3 / O4 Pro `djmd` 2000 Hz telemetry extraction via `telemetry-parser`.
//!
//! Eliminates external `Gyroflow.exe` subprocess calls completely while using the
//! exact same underlying Rust DJI protobuf/quaternion parser used by Gyroflow.

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use telemetry_parser::Input;
use telemetry_parser::tags_impl::{GroupId, TagId, TagValue};
use telemetry_parser::util::normalized_imu;

use crate::error::{FpvError, Result};
use crate::mp4_probe::read_video_track_exact_duration_s;

#[derive(Debug, Clone)]
pub struct O4OmegaData {
    /// Timestamps in seconds (strictly increasing).
    pub t_s: Vec<f64>,
    /// Angular velocity in deg/s `[wx, wy, wz]` in camera/O4 IMU frame.
    pub w_dps: Vec<[f64; 3]>,
    /// Exact summed video track duration across all segments (seconds).
    pub total_video_duration_s: f64,
    /// Total raw quaternion samples read (0 if raw gyro fallback was used).
    pub quaternion_count: usize,
    /// Detected camera / product identifier if available.
    pub camera_model: String,
}

fn quaternions_to_omega(mut quats: Vec<(f64, [f64; 4])>) -> Result<(Vec<f64>, Vec<[f64; 3]>)> {
    if quats.len() < 50 {
        return Err(FpvError::O4Imu("有效四元数采样点过少 (<50)".into()));
    }
    quats.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Deduplicate non-increasing timestamps
    let mut clean: Vec<(f64, [f64; 4])> = Vec::with_capacity(quats.len());
    let mut last_t = f64::NEG_INFINITY;
    for (t, q) in quats {
        if t.is_finite() && q.iter().all(|v| v.is_finite()) && t > last_t + 1e-9 {
            clean.push((t, q));
            last_t = t;
        }
    }
    if clean.len() < 50 {
        return Err(FpvError::O4Imu("去重后的有效四元数采样点过少 (<50)".into()));
    }

    let n = clean.len() - 1;
    let mut t_o4 = Vec::with_capacity(n);
    let mut w_o4 = Vec::with_capacity(n);
    for i in 0..n {
        let (t0, [x0, y0, z0, w0]) = clean[i];
        let (t1, [mut x1, mut y1, mut z1, mut w1]) = clean[i + 1];
        let dt = t1 - t0;
        if dt <= 1e-9 {
            continue;
        }
        let dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1;
        if dot < 0.0 {
            x1 = -x1;
            y1 = -y1;
            z1 = -z1;
            w1 = -w1;
        }
        // conj(q0) * q1
        let dw = (w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1).clamp(-1.0, 1.0);
        let dx = w0 * x1 - x0 * w1 - y0 * z1 + z0 * y1;
        let dy = w0 * y1 + x0 * z1 - y0 * w1 - z0 * x1;
        let dz = w0 * z1 - x0 * y1 + y0 * x1 - z0 * w1;
        let vnorm = (dx * dx + dy * dy + dz * dz).sqrt();
        let ang = 2.0 * vnorm.atan2(dw);
        let sc = (ang / dt.max(1e-6)).to_degrees() / vnorm.max(1e-12);
        t_o4.push(0.5 * (t0 + t1));
        w_o4.push([dx * sc, dy * sc, dz * sc]);
    }
    Ok((t_o4, w_o4))
}

/// Extract angular velocity directly from a single DJI O3/O4 MP4 file's embedded `djmd` track,
/// forwarding live progress `[0.0, 1.0]` and optional cancellation into `telemetry-parser`.
pub fn extract_o4_omega_single_with_progress<P: AsRef<Path>>(
    mp4_path: P,
    cancel: Option<&AtomicBool>,
    mut progress_cb: impl FnMut(f64),
) -> Result<O4OmegaData> {
    extract_o4_omega_single_impl(mp4_path.as_ref(), cancel, &mut progress_cb)
}

/// Non-generic core implementation so `telemetry_parser::Input::from_stream` is monomorphized
/// exactly once across the entire binary (avoiding multi-MB code bloat from closure generics).
fn extract_o4_omega_single_impl(
    path: &Path,
    cancel: Option<&AtomicBool>,
    progress_cb: &mut dyn FnMut(f64),
) -> Result<O4OmegaData> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
    }
    let display = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string());
    let mut open_opts = OpenOptions::new();
    open_opts.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // `telemetry-parser` reads header/footer in 5-15 MiB chunks and then seeks to sparse
        // ~500 B `djmd` packets spaced ~270 KiB apart across `mdat`. Passing raw `File` with
        // `FILE_FLAG_RANDOM_ACCESS` avoids both user-space `BufReader` discard/refill
        // amplification and kernel sequential read-ahead of skipped HEVC frames on SD cards.
        const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
        open_opts.custom_flags(FILE_FLAG_RANDOM_ACCESS);
    }
    let mut file = open_opts.open(path)?;
    let size = file.metadata()?.len();
    let inner_cancel = Arc::new(AtomicBool::new(false));
    let inner_cancel_cb = Arc::clone(&inner_cancel);
    let cb_cell = std::cell::RefCell::new(progress_cb);
    let input = Input::from_stream(
        &mut file,
        size,
        path,
        |p| {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                inner_cancel_cb.store(true, Ordering::Relaxed);
            }
            if p.is_finite() {
                (cb_cell.borrow_mut())(p.clamp(0.0, 1.0));
            }
        },
        Arc::clone(&inner_cancel),
    )
    .map_err(|e| {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) || inner_cancel.load(Ordering::Relaxed)
        {
            FpvError::InvalidArgument("任务已被用户取消".into())
        } else {
            FpvError::O4Imu(format!("无法从 {display} 解析 DJI 机载陀螺仪数据: {e}"))
        }
    })?;
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
    }

    let camera_model = input
        .camera_model()
        .cloned()
        .unwrap_or_else(|| input.camera_type());

    let mut quats: Vec<(f64, [f64; 4])> = Vec::new();
    if let Some(samples) = &input.samples {
        for s in samples {
            if let Some(tag_map) = &s.tag_map
                && let Some(q_group) = tag_map.get(&GroupId::Quaternion)
                && let Some(tag) = q_group.get(&TagId::Data)
                && let TagValue::Vec_TimeQuaternion_f64(v) = &tag.value
            {
                for tq in v.get() {
                    // TimeQuaternion.t is in milliseconds -> seconds; order [x, y, z, w]
                    quats.push((tq.t / 1000.0, [tq.v.x, tq.v.y, tq.v.z, tq.v.w]));
                }
            }
        }
    }

    let video_dur = read_video_track_exact_duration_s(path).unwrap_or(0.0);

    if quats.len() >= 50 {
        let q_cnt = quats.len();
        let (t_s, w_dps) = quaternions_to_omega(quats)?;
        let eff_dur = if video_dur > 0.0 {
            video_dur
        } else {
            *t_s.last().unwrap_or(&0.0)
        };
        return Ok(O4OmegaData {
            t_s,
            w_dps,
            total_video_duration_s: eff_dur,
            quaternion_count: q_cnt,
            camera_model,
        });
    }

    // Fallback: raw gyroscope stream if camera stores raw IMU instead of integrated quaternions
    let imu = normalized_imu(&input, None).map_err(|e| {
        FpvError::O4Imu(format!(
            "视频文件 {display} 中未检测到可用的 DJI 陀螺仪数据（请确认拍摄时关闭了机内增稳并保留原始 MP4）: {e}"
        ))
    })?;
    let mut t_s = Vec::with_capacity(imu.len());
    let mut w_dps = Vec::with_capacity(imu.len());
    let mut last_t = f64::NEG_INFINITY;
    for r in imu {
        if let Some([gx, gy, gz]) = r.gyro {
            let t = r.timestamp_ms / 1000.0;
            if t.is_finite()
                && t > last_t + 1e-9
                && gx.is_finite()
                && gy.is_finite()
                && gz.is_finite()
            {
                t_s.push(t);
                w_dps.push([gx, gy, gz]);
                last_t = t;
            }
        }
    }
    if t_s.len() < 50 {
        return Err(FpvError::O4Imu(format!(
            "视频文件 {display} 中未检测到可用的 DJI 陀螺仪数据（请确认拍摄时关闭了机内增稳并保留原始 MP4）"
        )));
    }
    let eff_dur = if video_dur > 0.0 {
        video_dur
    } else {
        *t_s.last().unwrap_or(&0.0)
    };
    Ok(O4OmegaData {
        t_s,
        w_dps,
        total_video_duration_s: eff_dur,
        quaternion_count: 0,
        camera_model,
    })
}

/// Extract angular velocity directly from a single DJI O3/O4 MP4 file's embedded `djmd` track.
pub fn extract_o4_omega_single<P: AsRef<Path>>(mp4_path: P) -> Result<O4OmegaData> {
    extract_o4_omega_single_with_progress(mp4_path, None, |_| {})
}

/// Load and seamlessly stitch O4 IMU angular velocities across 1 or more sequential DJI split MP4 files,
/// streaming per-segment progress `[0.0, 1.0]` and honoring cancellation.
pub fn load_o4_omega_sequence_with_progress(
    mp4_paths: &[PathBuf],
    cancel: Option<&AtomicBool>,
    mut emit: impl FnMut(&str),
    mut progress_cb: impl FnMut(f64),
) -> Result<O4OmegaData> {
    if mp4_paths.is_empty() {
        return Err(FpvError::O4Imu("未提供有效的 MP4 视频路径".into()));
    }
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
    }
    if mp4_paths.len() == 1 {
        let name = mp4_paths[0]
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        emit(&format!(
            "正在原生直读 O4 原片 2000Hz 机载陀螺仪 ({name})..."
        ));
        return extract_o4_omega_single_with_progress(&mp4_paths[0], cancel, progress_cb);
    }

    let mut t_all = Vec::new();
    let mut w_all = Vec::new();
    let mut offset_s = 0.0f64;
    let mut total_q = 0usize;
    let mut model = String::new();
    let total_n = mp4_paths.len();

    for (idx, p) in mp4_paths.iter().enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(FpvError::InvalidArgument("任务已被用户取消".into()));
        }
        let name = p
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        emit(&format!(
            "正在原生直读 O4 机载陀螺仪（分段 {}/{total_n}: {name}）...",
            idx + 1
        ));
        let seg_base = idx as f64 / total_n as f64;
        let seg_span = 1.0 / total_n as f64;
        let seg = extract_o4_omega_single_with_progress(p, cancel, |p_seg| {
            progress_cb((seg_base + seg_span * p_seg).clamp(0.0, 1.0));
        })?;
        if model.is_empty() {
            model = seg.camera_model;
        }
        total_q += seg.quaternion_count;
        for (t, w) in seg.t_s.into_iter().zip(seg.w_dps) {
            t_all.push(t + offset_s);
            w_all.push(w);
        }
        offset_s += seg.total_video_duration_s;
    }

    // Guarantee strictly increasing finite timestamps across segment seams
    let mut t_clean = Vec::with_capacity(t_all.len());
    let mut w_clean = Vec::with_capacity(w_all.len());
    let mut last_t = f64::NEG_INFINITY;
    for (t, w) in t_all.into_iter().zip(w_all) {
        if t.is_finite() && t > last_t + 1e-9 {
            t_clean.push(t);
            w_clean.push(w);
            last_t = t;
        }
    }
    progress_cb(1.0);

    Ok(O4OmegaData {
        t_s: t_clean,
        w_dps: w_clean,
        total_video_duration_s: offset_s,
        quaternion_count: total_q,
        camera_model: model,
    })
}

/// Load and seamlessly stitch O4 IMU angular velocities across 1 or more sequential DJI split MP4 files.
pub fn load_o4_omega_sequence(
    mp4_paths: &[PathBuf],
    emit: impl FnMut(&str),
) -> Result<O4OmegaData> {
    load_o4_omega_sequence_with_progress(mp4_paths, None, emit, |_| {})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quaternion_differentiation_constant_spin() {
        // Pure Z rotation at 180 deg/s for 1 second at 200 Hz
        let rate_rad = std::f64::consts::PI; // 180 deg/s
        let mut quats = Vec::new();
        for i in 0..=200 {
            let t = i as f64 / 200.0;
            let half = 0.5 * rate_rad * t;
            quats.push((t, [0.0, 0.0, half.sin(), half.cos()]));
        }
        let (ts, ws) = quaternions_to_omega(quats).expect("ok");
        assert_eq!(ts.len(), 200);
        for w in &ws {
            assert!(w[0].abs() < 1e-6);
            assert!(w[1].abs() < 1e-6);
            assert!((w[2] - 180.0).abs() < 1e-4, "wz={}", w[2]);
        }
    }
}
