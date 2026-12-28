//! Comprehensive Rust integration regression suite covering all scenarios from the legacy
//! Python `tests/test_regression.py` suite plus pure-Rust edge cases (preview calibration,
//! idle preservation, 0% propwash continuity, pause-gap 3D alignment & drift insufficiency,
//! missing-motor rejection, lock non-leakage on bad requests, DJI split grouping, and EdgeTX naming).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use fpv_core::alac::{encode_pcm16_stereo_to_alac, slice_pcm16_stereo};
use fpv_core::align::{DEFAULT_RESPONSE_COMP_MS, align_bbl_to_o4_data};
use fpv_core::audio_synth::{
    DronePresetId, SAMPLE_RATE, SoundStyleId, TuningParams, synthesize_telemetry,
    telemetry_from_bbl,
};
use fpv_core::bbl_parser::BblData;
use fpv_core::mp4_probe::VideoInfo;
use fpv_core::o4_imu::O4OmegaData;
use fpv_core::pairing::{build_video_group, is_dji_split_continuation};
use fpv_core::pipeline::{
    PipelineEngine, PipelineItem, PipelineRequest, PreviewRequest, PreviewSource, RouteMode,
};

fn make_synthetic_bbl(duration_s: f64, idle_only: bool, gap: Option<(f64, f64)>) -> BblData {
    let fs = 500.0;
    let n = (duration_s * fs).round() as usize;
    let mut t_s = Vec::with_capacity(n);
    let mut gyro_dps = Vec::with_capacity(n);
    let mut motor_norm = Vec::with_capacity(n);
    let mut motor_raw = Vec::with_capacity(n);

    for i in 0..n {
        let t = i as f64 / fs;
        if let Some((gs, ge)) = gap
            && t > gs
            && t < ge
        {
            continue;
        }
        t_s.push(t);
        if idle_only {
            gyro_dps.push([0.5 * (1.2 * t).sin(), 0.3 * (0.8 * t).cos(), 0.2]);
            motor_norm.push([0.04, 0.042, 0.039, 0.041]);
            motor_raw.push([1080.0, 1082.0, 1079.0, 1081.0]);
        } else {
            let roll = 180.0 * (1.7 * t).sin() + 90.0 * (4.3 * t).cos();
            let pitch = 140.0 * (1.3 * t).cos() - 60.0 * (3.1 * t).sin();
            let yaw = 110.0 * (0.9 * t).sin() + 45.0 * (2.6 * t).cos();
            gyro_dps.push([roll, pitch, yaw]);
            let base = (0.34 + 0.18 * (0.45 * t).sin() + 0.08 * (1.9 * t).cos()).clamp(0.08, 0.88);
            let m = [
                (base + 0.03 * (1.7 * t).sin()).clamp(0.05, 0.95),
                (base - 0.03 * (1.7 * t).sin()).clamp(0.05, 0.95),
                (base + 0.02 * (1.3 * t).cos()).clamp(0.05, 0.95),
                (base - 0.02 * (1.3 * t).cos()).clamp(0.05, 0.95),
            ];
            motor_norm.push(m);
            motor_raw.push(m.map(|v| 1000.0 + v * 1000.0));
        }
    }

    let dur = *t_s.last().unwrap_or(&0.0);
    let frame_count = t_s.len();
    BblData {
        t_s,
        gyro_dps,
        motor_norm,
        motor_raw,
        erpm: None,
        rc_cmd: None,
        quat: None,
        vbat: None,
        curr: None,
        sample_rate_hz: fs,
        duration_s: dur,
        frame_count,
        headers: HashMap::new(),
        has_motor_data: true,
        has_gyro_data: true,
        has_valid_rpm: false,
        quat_scale_confident: false,
        dropped_frames: 0,
        resync_count: 0,
        truncated_tail: false,
        gap_intervals: gap.into_iter().collect(),
    }
}

fn rms_dbfs(pcm: &[[i16; 2]]) -> f64 {
    let e: f64 = pcm
        .iter()
        .map(|&[l, r]| (f64::from(l) / 32768.0).powi(2) + (f64::from(r) / 32768.0).powi(2))
        .sum::<f64>()
        / (2.0 * pcm.len().max(1) as f64);
    20.0 * e.sqrt().max(1e-12).log10()
}

#[test]
fn preview_consistency_exact_samples_idle_preservation_and_zero_propwash() {
    let bbl = make_synthetic_bbl(36.0, false, None);
    let sr = SAMPLE_RATE as usize;

    // 1) Full synthesis vs 20s slice starting at 8.0s: exact 960,000 samples & <= 0.20 dB loudness delta
    let full_tele = telemetry_from_bbl(&bbl, DronePresetId::Cinewhoop, None, None).unwrap();
    let full_out = synthesize_telemetry(
        &full_tele,
        DronePresetId::Cinewhoop,
        SoundStyleId::Cinematic,
        None,
        None,
        |_| {},
    )
    .unwrap();

    let clip_tele =
        telemetry_from_bbl(&bbl, DronePresetId::Cinewhoop, Some(8.0), Some(20.0)).unwrap();
    let clip_out = synthesize_telemetry(
        &clip_tele,
        DronePresetId::Cinewhoop,
        SoundStyleId::Cinematic,
        None,
        None,
        |_| {},
    )
    .unwrap();

    assert_eq!(clip_out.frames, 20 * sr);
    let full_seg_rms = rms_dbfs(&full_out.pcm16[8 * sr..28 * sr]);
    let clip_rms = rms_dbfs(&clip_out.pcm16);
    assert!(
        (clip_rms - full_seg_rms).abs() <= 0.20,
        "20s preview loudness drift exceeded 0.2 dB: full_seg={full_seg_rms:.3}, clip={clip_rms:.3}"
    );

    // 2) Pure-idle clip preserves quiet idle floor (never over-amplifies idle to -16 dBFS)
    let idle_bbl = make_synthetic_bbl(10.0, true, None);
    let idle_tele = telemetry_from_bbl(&idle_bbl, DronePresetId::Cinewhoop, None, None).unwrap();
    let idle_out = synthesize_telemetry(
        &idle_tele,
        DronePresetId::Cinewhoop,
        SoundStyleId::Cinematic,
        None,
        None,
        |_| {},
    )
    .unwrap();
    let idle_rms = rms_dbfs(&idle_out.pcm16);
    assert!(
        idle_rms < -21.0,
        "pure idle should stay quiet (<-21 dBFS), got {idle_rms:.2} dBFS"
    );

    // 3) Propwash 0% vs 1% continuity (no discontinuity step at 0)
    let short_bbl = make_synthetic_bbl(6.0, false, None);
    let short_tele = telemetry_from_bbl(&short_bbl, DronePresetId::Cinewhoop, None, None).unwrap();
    let mut t0 = SoundStyleId::Cinematic.profile().defaults;
    t0.propwash_rip = 0.0;
    let mut t1 = t0;
    t1.propwash_rip = 0.01;
    let o0 = synthesize_telemetry(
        &short_tele,
        DronePresetId::Cinewhoop,
        SoundStyleId::Cinematic,
        Some(t0),
        None,
        |_| {},
    )
    .unwrap();
    let o1 = synthesize_telemetry(
        &short_tele,
        DronePresetId::Cinewhoop,
        SoundStyleId::Cinematic,
        Some(t1),
        None,
        |_| {},
    )
    .unwrap();
    assert!(
        (o0.metrics.rms_dbfs - o1.metrics.rms_dbfs).abs() < 0.25,
        "propwash 0%->1% discontinuity: {} vs {}",
        o0.metrics.rms_dbfs,
        o1.metrics.rms_dbfs
    );

    // 4) All 4 styles render cleanly with healthy stereo correlation and zero NaN/clipping
    for style in SoundStyleId::ALL {
        let o = synthesize_telemetry(
            &short_tele,
            DronePresetId::Cinewhoop,
            style,
            None,
            None,
            |_| {},
        )
        .unwrap();
        assert!(o.metrics.peak_dbfs <= -0.5, "style {style:?} clipped");
        assert!(
            o.metrics.stereo_corr > 0.50,
            "style {style:?} low stereo corr: {}",
            o.metrics.stereo_corr
        );
    }
}

#[test]
fn missing_motors_without_valid_rpm_is_rejected_by_synth() {
    let mut bbl = make_synthetic_bbl(5.0, false, None);
    bbl.has_motor_data = false;
    bbl.has_valid_rpm = false;
    let err = telemetry_from_bbl(&bbl, DronePresetId::Cinewhoop, None, None).unwrap_err();
    assert!(err.to_string().contains("motor"));
}

#[test]
fn pause_gap_3d_alignment_accuracy_drift_insufficiency_and_coverage_gate() {
    // True offset: BBL starts 0.720s BEFORE O4 video -> expected offset_s = +0.720s
    let true_offset_s = 0.720;

    // Build rotated 2000Hz O4 gyro sequence matching BBL shifted by +true_offset_s
    let o4_fs = 2000.0;
    let o4_dur = 40.0;
    let n_o4 = (o4_dur * o4_fs) as usize;
    let mut t_o4 = Vec::with_capacity(n_o4);
    let mut w_o4 = Vec::with_capacity(n_o4);
    // Arbitrary 90-degree mount rotation (det = +1)
    let rot = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    for i in 0..n_o4 {
        let t = i as f64 / o4_fs;
        let tb = t + true_offset_s;
        let roll = 180.0 * (1.7 * tb).sin() + 90.0 * (4.3 * tb).cos();
        let pitch = 140.0 * (1.3 * tb).cos() - 60.0 * (3.1 * tb).sin();
        let yaw = 110.0 * (0.9 * tb).sin() + 45.0 * (2.6 * tb).cos();
        let w_rot = [
            rot[0][0] * roll + rot[0][1] * pitch + rot[0][2] * yaw,
            rot[1][0] * roll + rot[1][1] * pitch + rot[1][2] * yaw,
            rot[2][0] * roll + rot[2][1] * pitch + rot[2][2] * yaw,
        ];
        t_o4.push(t);
        w_o4.push(w_rot);
    }
    let o4 = O4OmegaData {
        t_s: t_o4,
        w_dps: w_o4,
        camera_model: "DJI O4P".into(),
        quaternion_count: n_o4 + 1,
        total_video_duration_s: o4_dur,
    };

    // 1) Moderate 10s pause gap (75% coverage >= 50%) aligns accurately despite masked gap
    let bbl_ok_gap = make_synthetic_bbl(44.0, false, Some((12.0, 22.0)));
    let al = align_bbl_to_o4_data(&o4, &bbl_ok_gap, |_| {}).unwrap();
    assert!(
        (al.offset_s - true_offset_s).abs() < 0.005,
        "offset mismatch with pause gap: got {:.4}s vs expected {:.4}s",
        al.offset_s,
        true_offset_s
    );
    assert!(al.correlation > 0.90, "r={}", al.correlation);
    assert!((al.valid_coverage - 0.75).abs() < 0.03);

    // 2) Excessive 26s pause gap (35% coverage < 50%) is rejected by BOTH aligner and audio slicer
    let bbl_bad_gap = make_synthetic_bbl(44.0, false, Some((10.0, 36.0)));
    let al_err = align_bbl_to_o4_data(&o4, &bbl_bad_gap, |_| {}).unwrap_err();
    assert!(al_err.to_string().contains("覆盖不足"));

    let dummy_pcm = vec![[1000i16, -1000i16]; 44 * SAMPLE_RATE as usize];
    let gate_err = slice_pcm16_stereo(
        &dummy_pcm,
        SAMPLE_RATE,
        true_offset_s,
        o4_dur,
        0.50,
        &bbl_bad_gap.gap_intervals,
    )
    .unwrap_err();
    assert!(gate_err.to_string().contains("覆盖不足"));

    // 3) Short 12s clip has < 3 drift windows -> drift_ppm MUST be None (not fake 0.0 ppm)
    let short_bbl = make_synthetic_bbl(14.0, false, None);
    let short_o4 = O4OmegaData {
        t_s: o4.t_s[..12 * 2000].to_vec(),
        w_dps: o4.w_dps[..12 * 2000].to_vec(),
        camera_model: "DJI O4P".into(),
        quaternion_count: 12 * 2000 + 1,
        total_video_duration_s: 12.0,
    };
    let short_al = align_bbl_to_o4_data(&short_o4, &short_bbl, |_| {}).unwrap();
    assert!(
        short_al.drift_ppm.is_none(),
        "expected drift_ppm=None for insufficient windows, got {:?}",
        short_al.drift_ppm
    );
}

#[test]
fn bad_pipeline_and_preview_inputs_never_leak_render_lock() {
    let engine = PipelineEngine::new();

    // Invalid empty pipeline request
    assert!(
        engine
            .run_pipeline(
                &PipelineRequest {
                    items: vec![],
                    mode: RouteMode::Bbl,
                    preset: DronePresetId::Cinewhoop,
                    style: SoundStyleId::Cinematic,
                    tuning: TuningParams::default(),
                    keep_versions: false,
                    response_comp_ms: DEFAULT_RESPONSE_COMP_MS,
                    manual_offset_ms: 0.0,
                    output_dir_override: None,
                },
                &AtomicBool::new(false),
                |_| {},
            )
            .is_err()
    );
    assert!(engine.active_render_owner().is_empty());

    // Invalid negative & NaN preview start_s must fail and release render lock
    for bad_start in [Some(-1.0), Some(f64::NAN), Some(f64::INFINITY)] {
        assert!(
            engine
                .generate_preview(&PreviewRequest {
                    start_s: bad_start,
                    ..Default::default()
                })
                .is_err()
        );
        assert!(engine.active_render_owner().is_empty());
    }

    // Both-mode explicit Log missing log_path fails cleanly without leaking lock
    assert!(
        engine
            .generate_preview(&PreviewRequest {
                mode: RouteMode::Both,
                preview_source: Some(PreviewSource::Log),
                bbl_path: Some(PathBuf::from("nonexistent.bbl")),
                log_path: None,
                ..Default::default()
            })
            .is_err()
    );
    assert!(engine.active_render_owner().is_empty());

    // External WAV non-existent file records failed item and releases render lock
    let summary = engine
        .run_pipeline(
            &PipelineRequest {
                items: vec![PipelineItem {
                    mp4_paths: vec![PathBuf::from("missing_video.mp4")],
                    bbl_path: None,
                    log_path: None,
                    external_wav_path: Some(PathBuf::from("missing_audio.wav")),
                }],
                mode: RouteMode::Bbl,
                preset: DronePresetId::Cinewhoop,
                style: SoundStyleId::Cinematic,
                tuning: TuningParams::default(),
                keep_versions: false,
                response_comp_ms: DEFAULT_RESPONSE_COMP_MS,
                manual_offset_ms: 0.0,
                output_dir_override: None,
            },
            &AtomicBool::new(false),
            |_| {},
        )
        .unwrap();
    assert_eq!(summary.failed.len(), 1);
    assert!(engine.active_render_owner().is_empty());
}

#[test]
fn dji_4gb_split_grouping_and_alac_exact_frame_accounting() {
    let seg1 = VideoInfo {
        path: r"H:\test\DJI_20261227162110_0011_D.MP4".into(),
        name: "DJI_20261227162110_0011_D.MP4".into(),
        size: 3_762_936_555,
        duration_s: 222.6,
        width: 3840,
        height: 2880,
        codec: "hevc".into(),
        fps: 59.94,
        has_djmd: true,
        has_audio: false,
        start_ts: 1_798_359_670.0,
    };
    let seg2 = VideoInfo {
        path: r"H:\test\DJI_20261227162453_0012_D.MP4".into(),
        name: "DJI_20261227162453_0012_D.MP4".into(),
        size: 640_351_317,
        duration_s: 38.2,
        width: 3840,
        height: 2880,
        codec: "hevc".into(),
        fps: 59.94,
        has_djmd: true,
        has_audio: false,
        start_ts: 1_798_359_893.0,
    };
    assert!(is_dji_split_continuation(&seg1, &seg2));
    let grp = build_video_group(vec![seg1, seg2]);
    assert!(grp.is_merged);
    assert_eq!(grp.segments.len(), 2);
    assert!((grp.duration_s - 260.8).abs() < 1e-3);

    // ALAC exact tail frame count (non-4096 multiple)
    let pcm = vec![[1234i16, -5678i16]; 4096 * 3 + 777];
    let alac = encode_pcm16_stereo_to_alac(&pcm, 48_000).unwrap();
    assert_eq!(alac.total_frames, (4096 * 3 + 777) as u64);
    assert_eq!(alac.packet_frame_counts, vec![4096, 4096, 4096, 777]);
}

#[test]
fn edgetx_script_filename_complies_with_6_char_limit() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let script = manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("edgetx")
        .join("fpvmux.lua");
    assert!(script.is_file(), "missing {}", script.display());
    let stem = script.file_stem().unwrap().to_string_lossy();
    assert!(
        stem.len() <= 6,
        "EdgeTX Function script stem must be <= 6 chars, got '{stem}'"
    );
}
