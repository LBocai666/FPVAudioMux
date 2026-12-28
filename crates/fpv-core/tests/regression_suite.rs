//! Comprehensive Rust integration regression suite covering all scenarios from the legacy
//! Python `tests/test_regression.py` suite plus pure-Rust edge cases (preview calibration,
//! idle preservation, 0% propwash continuity, pause-gap 3D alignment & drift insufficiency,
//! missing-motor rejection, lock non-leakage on bad requests, DJI split grouping, and EdgeTX naming).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Barrier};

use fpv_core::alac::{encode_pcm16_stereo_to_alac, slice_pcm16_stereo};
use fpv_core::align::{DEFAULT_RESPONSE_COMP_MS, align_bbl_to_o4_data, align_flylog_to_o4_data};
use fpv_core::audio_synth::{
    DronePresetId, SAMPLE_RATE, SoundStyleId, TuningParams, extract_acoustic_fingerprint,
    synthesize_telemetry, synthesize_to_wav_file, telemetry_from_bbl,
};
use fpv_core::bbl_parser::BblData;
use fpv_core::flylog::parse_flylog_str;
use fpv_core::mp4_mux::{assert_not_overwriting_sources, mux_pcm16_into_dji_mp4_cancellable};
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

#[test]
fn loudness_linearity_determinism_self_fingerprint_and_bbl_gap_silence() {
    let bbl = make_synthetic_bbl(16.0, false, Some((5.0, 11.0)));
    let tele = telemetry_from_bbl(&bbl, DronePresetId::Cinewhoop, None, None).unwrap();

    // 1) valid_mask is strictly 0.0 inside BBL pause gap
    let vm = tele.valid_mask.as_ref().expect("valid_mask present");
    let mut mid_checked = 0usize;
    for (i, &t) in tele.t_s.iter().enumerate() {
        if t > 5.5 && t < 10.5 {
            assert_eq!(vm[i], 0.0, "expected valid_mask=0 inside gap at t={t:.2}s");
            mid_checked += 1;
        }
    }
    assert!(mid_checked > 100);

    // 2) Bit-exact determinism across two runs + silence inside gap
    let out1 = synthesize_telemetry(
        &tele,
        DronePresetId::Cinewhoop,
        SoundStyleId::Cinematic,
        None,
        None,
        |_| {},
    )
    .unwrap();
    let out2 = synthesize_telemetry(
        &tele,
        DronePresetId::Cinewhoop,
        SoundStyleId::Cinematic,
        None,
        None,
        |_| {},
    )
    .unwrap();
    assert_eq!(
        out1.pcm16, out2.pcm16,
        "synthesis must be bit-exact deterministic"
    );

    let sr = SAMPLE_RATE as usize;
    let gap_rms = rms_dbfs(&out1.pcm16[6 * sr..10 * sr]);
    let act_rms = rms_dbfs(&out1.pcm16[sr..4 * sr]);
    assert!(
        gap_rms < -70.0,
        "expected silence inside BBL gap, got {gap_rms:.2} dBFS"
    );
    assert!(
        act_rms > -25.0,
        "active flight segment too quiet: {act_rms:.2} dBFS"
    );

    // 3) -6.0 dB loudness linearity
    let mut tun_m6 = SoundStyleId::Cinematic.profile().defaults;
    tun_m6.loudness_db = -6.0;
    let out_m6 = synthesize_telemetry(
        &tele,
        DronePresetId::Cinewhoop,
        SoundStyleId::Cinematic,
        Some(tun_m6),
        None,
        |_| {},
    )
    .unwrap();
    let delta_db = rms_dbfs(&out_m6.pcm16[sr..4 * sr]) - act_rms;
    assert!(
        (delta_db - (-6.0)).abs() <= 0.15,
        "-6 dB linearity violated: delta={delta_db:+.3} dB"
    );

    // 4) Differential self-fingerprint == 0 dB
    let tmp = std::env::temp_dir().join(format!("fpv_reg_fp_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let wav_p = tmp.join("ref.wav");
    synthesize_to_wav_file(&out1, &wav_p).unwrap();
    let fp = extract_acoustic_fingerprint(&wav_p, Some(&wav_p), 24).unwrap();
    assert!(fp.differential);
    let max_dev = fp.gain_db.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    assert!(max_dev < 1e-6, "self-fingerprint max_dev={max_dev}");
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn flylog_pause_gap_3d_alignment_accuracy_and_coverage_gate() {
    let true_raw_offset_s = 0.680;
    let o4_fs = 1000.0;
    let o4_dur = 40.0;
    let n_o4 = (o4_dur * o4_fs) as usize;

    // Arbitrary orthogonal 3D mount rotation
    let rot = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let mut t_o4 = Vec::with_capacity(n_o4);
    let mut w_o4 = Vec::with_capacity(n_o4);
    for i in 0..n_o4 {
        let t = i as f64 / o4_fs;
        let tl = t + true_raw_offset_s;
        let roll = 180.0 * (1.7 * tl).sin() + 90.0 * (4.3 * tl).cos();
        let pitch = 140.0 * (1.3 * tl).cos() - 60.0 * (3.1 * tl).sin();
        let yaw_body = 110.0 * (0.9 * tl).sin() + 45.0 * (2.6 * tl).cos();
        t_o4.push(t);
        w_o4.push([
            rot[0][0] * roll + rot[0][1] * pitch + rot[0][2] * yaw_body,
            rot[1][0] * roll + rot[1][1] * pitch + rot[1][2] * yaw_body,
            rot[2][0] * roll + rot[2][1] * pitch + rot[2][2] * yaw_body,
        ]);
    }
    let o4 = O4OmegaData {
        t_s: t_o4,
        w_dps: w_o4,
        camera_model: "DJI O4P".into(),
        quaternion_count: n_o4 + 1,
        total_video_duration_s: o4_dur,
    };

    let build_log = |gap: Option<(f64, f64)>| -> String {
        let mut lines = Vec::new();
        for k in 0..=880 {
            let t = k as f64 * 0.05;
            if let Some((gs, ge)) = gap
                && t > gs
                && t < ge
            {
                continue;
            }
            let roll = 180.0 * (1.7 * t).sin() + 90.0 * (4.3 * t).cos();
            let pitch = 140.0 * (1.3 * t).cos() - 60.0 * (3.1 * t).sin();
            let yaw_body = 110.0 * (0.9 * t).sin() + 45.0 * (2.6 * t).cos();
            // EdgeTX stick sign: yaw = -yaw_body
            lines.push(format!(
                "{t:.3},100,{:.2},{:.2},{:.2}",
                -yaw_body * 3.0,
                pitch * 3.0,
                roll * 3.0
            ));
        }
        lines.join("\n")
    };

    // 1) Moderate 10s pause gap (75% coverage >= 50%) aligns accurately
    let log_ok = parse_flylog_str(&build_log(Some((12.0, 22.0)))).unwrap();
    let res =
        align_flylog_to_o4_data(o4.clone(), &log_ok, DEFAULT_RESPONSE_COMP_MS, |_| {}).unwrap();
    let expected_final = true_raw_offset_s + DEFAULT_RESPONSE_COMP_MS / 1000.0;
    assert!(
        (res.align.offset_s - expected_final).abs() < 0.015,
        "flylog offset mismatch: got {:.4}s vs {:.4}s",
        res.align.offset_s,
        expected_final
    );
    assert!(res.align.correlation > 0.90, "r={}", res.align.correlation);
    assert!(res.rot_confidence > 0.90, "rot_conf={}", res.rot_confidence);

    // 2) Excessive 26s pause gap (35% coverage < 50%) MUST be rejected
    let log_bad = parse_flylog_str(&build_log(Some((10.0, 36.0)))).unwrap();
    let err = align_flylog_to_o4_data(o4, &log_bad, DEFAULT_RESPONSE_COMP_MS, |_| {}).unwrap_err();
    assert!(err.to_string().contains("覆盖不足"));
}

#[test]
fn concurrent_render_lock_barrier_race_and_source_protection_and_cancel() {
    // 1) Atomic render lock race behind Barrier(2)
    let engine = Arc::new(PipelineEngine::new());
    let barrier = Arc::new(Barrier::new(2));
    let hold_start = Arc::new(Barrier::new(2));

    let e1 = Arc::clone(&engine);
    let b1 = Arc::clone(&barrier);
    let h1 = Arc::clone(&hold_start);
    let t1 = std::thread::spawn(move || {
        b1.wait();
        match e1.try_acquire_render("任务A") {
            Ok(_g) => {
                h1.wait();
                std::thread::sleep(std::time::Duration::from_millis(60));
                true
            }
            Err(_) => {
                h1.wait();
                false
            }
        }
    });

    let e2 = Arc::clone(&engine);
    let b2 = Arc::clone(&barrier);
    let h2 = Arc::clone(&hold_start);
    let t2 = std::thread::spawn(move || {
        b2.wait();
        match e2.try_acquire_render("任务B") {
            Ok(_g) => {
                h2.wait();
                std::thread::sleep(std::time::Duration::from_millis(60));
                true
            }
            Err(_) => {
                h2.wait();
                false
            }
        }
    });

    let w1 = t1.join().unwrap();
    let w2 = t2.join().unwrap();
    assert_ne!(w1, w2, "exactly one thread must win atomic render_lock");
    assert!(engine.active_render_owner().is_empty());

    // 2) Original source overwrite protection + cancelled mux leaves zero temp files
    let tmp = std::env::temp_dir().join(format!("fpv_reg_prot_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let src = tmp.join("DJI_0001.MP4");
    fs::write(&src, b"dummy").unwrap();
    assert!(assert_not_overwriting_sources(std::slice::from_ref(&src), &src).is_err());

    let cancel = AtomicBool::new(true);
    let pcm = vec![[0i16; 2]; 48_000];
    let out = tmp.join("out.mp4");
    let err = mux_pcm16_into_dji_mp4_cancellable(
        std::slice::from_ref(&src),
        &pcm,
        48_000,
        &out,
        0.0,
        0.5,
        false,
        &[],
        Some(&cancel),
        |_| {},
        |_| {},
    )
    .unwrap_err();
    assert!(err.to_string().contains("取消"));
    let leftovers: Vec<_> = fs::read_dir(&tmp)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "cancelled mux leaked temp files: {leftovers:?}"
    );
    let _ = fs::remove_dir_all(&tmp);
}
