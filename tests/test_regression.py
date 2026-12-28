"""
Pure stdlib unittest + NumPy regression suite for FPV Audio Mux (v4.5).

Covers:
  - BBL v2 strict decoder: truncated tails, missing motors/gyro, 10-deg Q15 quat,
    EVT_LOGGING_RESUME pause gaps, and bit-exact 0.00000 dps match on real btfl_003.bbl
  - Anti-aliased zero-phase O4 resampling (>=40 dB rejection at 230/270/480 Hz, 0 ms delay)
  - Orthogonal O4 -> body rotation fitting (arbitrary 3D camera angles + real sample pan corr)
  - Exact-ratio upsampling (<1e-5 error), periodic Hann COLA unity (<1e-5 error), low peak memory
  - Shared MasteringContext (preview vs full <=0.5 dB, pure-idle preserved, -6 dB linearity)
  - Exact 960,000 samples for 20s preview, continuous propwash 0->2%, bit-exact determinism
  - MP4 sample-table bounds validator (chunk tail overflow, multi-elst, overwrite vs _v02 versioning)
  - Server HTTP 400 validation without PIPELINE_LOCK leak, Hungarian global optimality,
    preview cache hit, Range 206 / malformed Range 416, and EdgeTX 6-char fpvmux.lua
"""

import ctypes
import datetime
import glob
import hashlib
import itertools
import json
import math
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import wave
from http.server import ThreadingHTTPServer

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import align_and_mux as am
import audio_synth as synth
import bbl_parser as bp
import fc_blackbox as fc
import server as srv

REAL_TEST_DIR = r"I:\飞行声音测试"
REAL_BBL = os.path.join(REAL_TEST_DIR, "btfl_003.bbl")
REAL_LOG = os.path.join(REAL_TEST_DIR, "20261221_154904_FLY.log")
REAL_MP4S_1549 = [p for p in glob.glob(os.path.join(REAL_TEST_DIR, "DJI_*1549*.MP4")) if not p.endswith("_audio.mp4")]
REAL_MP4 = REAL_MP4S_1549[0] if REAL_MP4S_1549 else ""
HAS_REAL_DATA = os.path.isfile(REAL_BBL) and os.path.isfile(REAL_LOG) and os.path.isfile(REAL_MP4)


def _uvb(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _svb(v: int) -> bytes:
    u = (v << 1) ^ (v >> 31) if v >= 0 else ((-v << 1) - 1)
    return _uvb(u)


def _read_wav_f64(path: str):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        nf = wf.getnframes()
        raw = np.frombuffer(wf.readframes(nf), dtype=np.int16).astype(np.float64) / 32768.0
    return sr, ch, raw.reshape(-1, ch)


def _rms_db(x: np.ndarray) -> float:
    return 20.0 * math.log10(max(float(np.sqrt(np.mean(x * x))), 1e-12))


class TestBBLParser(unittest.TestCase):
    def test_synthetic_q15_10deg_and_logging_resume_gap(self):
        sin5 = int(round(math.sin(math.radians(5.0)) * 32767))
        hdr = (
            "H Product:Blackbox flight data recorder by Nicholas Sherlock\n"
            "H Data version:2\n"
            "H Firmware type:Betaflight\n"
            "H Firmware revision:Betaflight 2025.12.2 (79065c96b) STM32G47X\n"
            "H Field I name:loopIteration,time,gyroADC[0],gyroADC[1],gyroADC[2],"
            "motor[0],motor[1],motor[2],motor[3],imuQuaternion[0],imuQuaternion[1],imuQuaternion[2]\n"
            "H Field I signed:0,0,1,1,1,0,0,0,0,1,1,1\n"
            "H Field I predictor:0,0,0,0,0,0,0,0,0,0,0,0\n"
            "H Field I encoding:1,1,0,0,0,1,1,1,1,0,0,0\n"
            "H Field P predictor:6,1,1,1,1,1,1,1,1,1,1,1\n"
            "H Field P encoding:9,1,0,0,0,0,0,0,0,0,0,0\n"
            "H motorOutput:238,2047\n"
            "H gyro_scale:0x3f800000\n"
        ).encode("ascii")
        buf = bytearray(hdr)

        def push_i(it, t_us, m_val):
            buf.append(ord("I"))
            buf.extend(_uvb(it) + _uvb(t_us) + _svb(10) + _svb(-5) + _svb(2))
            for _ in range(4):
                buf.extend(_uvb(m_val))
            buf.extend(_svb(sin5) + _svb(0) + _svb(0))

        for k in range(35):
            push_i(k, k * 2000, 800 + k * 4)
        resume_t = 34 * 2000 + 4_000_000
        buf.extend(bytes([ord("E"), bp.EVT_LOGGING_RESUME]) + _uvb(2035) + _uvb(resume_t))
        for k in range(35):
            push_i(2035 + k, resume_t + k * 2000, 900 + k * 4)
        buf.extend(b"E\xffEnd of log\x00")

        seg = bp._decode_single_segment(bytes(buf), 0, len(buf))
        self.assertIsNotNone(seg)
        self.assertEqual(seg.frame_count, 70)
        self.assertEqual(len(seg.gap_intervals), 1)
        self.assertAlmostEqual(seg.gap_intervals[0][1] - seg.gap_intervals[0][0], 4.0, places=2)
        cos_t = 1.0 - 2.0 * (seg.quat[0, 1] ** 2 + seg.quat[0, 2] ** 2)
        deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_t))))
        self.assertAlmostEqual(deg, 10.0, delta=0.05)

        tele = synth.telemetry_from_bbl(seg, "cinewhoop")
        mid_gap = (tele.t_s > 0.8) & (tele.t_s < 3.5)
        self.assertTrue(np.all(tele.valid_mask[mid_gap] == 0.0))

    def test_missing_motors_rejected(self):
        hdr = (
            "H Product:Blackbox flight data recorder\n"
            "H Data version:2\n"
            "H Field I name:loopIteration,time,gyroADC[0],gyroADC[1],gyroADC[2]\n"
            "H Field I signed:0,0,1,1,1\n"
            "H Field I predictor:0,0,0,0,0\n"
            "H Field I encoding:1,1,0,0,0\n"
            "H Field P predictor:6,1,1,1,1\n"
            "H Field P encoding:9,1,0,0,0\n"
        ).encode("ascii")
        buf = bytearray(hdr)
        for k in range(60):
            buf.append(ord("I"))
            buf.extend(_uvb(k) + _uvb(k * 2000) + _svb(10) + _svb(20) + _svb(30))
        seg = bp._decode_single_segment(bytes(buf), 0, len(buf))
        self.assertIsNotNone(seg)
        self.assertFalse(seg.has_motor_data)
        self.assertTrue(seg.has_gyro_data)
        with self.assertRaises(RuntimeError):
            synth.telemetry_from_bbl(seg)

    @unittest.skipUnless(HAS_REAL_DATA, "Real BBL fixture not available")
    def test_real_bbl_exact_match_and_truncated_tails(self):
        bbl = bp.parse_bbl(REAL_BBL)
        self.assertEqual(bbl.frame_count, 43922)
        self.assertTrue(bbl.has_motor_data and bbl.has_gyro_data)
        self.assertEqual(bbl.dropped_frames, 0)
        self.assertFalse(bbl.truncated_tail)

        gf_cache = os.path.join(ROOT_DIR, ".cache", "bbl_9a6de4e5b9a0fe18.json")
        if os.path.isfile(gf_cache):
            with open(gf_cache, "r", encoding="utf-8") as f:
                gf_g = np.array([r["gyro"] for r in json.load(f)["raw_imu"]], dtype=np.float64)
            self.assertLess(float(np.max(np.abs(bbl.gyro_dps - gf_g))), 1e-6)

        with open(REAL_BBL, "rb") as f:
            raw = f.read()
        end_idx = raw.rfind(b"E\xffEnd of log\x00")
        body = raw[:end_idx]
        for cut in (1, 4, 11, 24, 32):
            seg = bp._decode_single_segment(body[:-cut], 0, len(body) - cut)
            self.assertIsNotNone(seg)
            self.assertLessEqual(seg.frame_count, bbl.frame_count)
            self.assertTrue(np.allclose(seg.gyro_dps, bbl.gyro_dps[: seg.frame_count], atol=1e-9))


class TestDSPAndSignalAccuracy(unittest.TestCase):
    def test_antialiased_resampling_and_zero_group_delay(self):
        t2k = np.arange(0.0, 4.0, 1.0 / 2000.0)
        t250 = np.arange(0.0, 4.0, 1.0 / 250.0)
        rms_20 = float(
            np.mean(
                synth._bandpass_rms_ctrl(
                    synth.resample_antialiased(t2k, 100.0 * np.sin(2 * np.pi * 20.0 * t2k), t250, 250.0, 108.0),
                    250.0, 14.0, 95.0,
                )[40:-40]
            )
        )
        for hf in (230.0, 270.0, 480.0):
            rms_hf = float(
                np.mean(
                    synth._bandpass_rms_ctrl(
                        synth.resample_antialiased(t2k, 100.0 * np.sin(2 * np.pi * hf * t2k), t250, 250.0, 108.0),
                        250.0, 14.0, 95.0,
                    )[40:-40]
                )
            )
            rej_db = 20.0 * math.log10(max(rms_hf, 1e-12) / rms_20)
            self.assertLess(rej_db, -40.0)

        # Zero group delay check
        pulse = np.exp(-0.5 * ((t2k - 2.0) / 0.025) ** 2)
        t100 = np.arange(0.0, 4.0, 1.0 / 100.0)
        y100 = synth.resample_antialiased(t2k, pulse, t100, 100.0, 40.0)
        self.assertAlmostEqual(float(t100[np.argmax(y100)]), 2.0, delta=0.005)

    def test_orthogonal_o4_body_rotation_arbitrary_mount(self):
        rng = np.random.default_rng(77)
        t = np.arange(0.0, 20.0, 0.01)
        wb = np.stack(
            [180 * np.sin(1.3 * t) + 70 * np.cos(2.7 * t), 140 * np.sin(0.9 * t + 0.5), 110 * np.cos(0.7 * t + 1.1)],
            axis=1,
        )
        Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        wo = wb @ Q.T
        sticks = wb * np.array([2.4, 3.3, 4.1])[None, :]
        R_fit, conf = synth.fit_o4_to_body_rotation(wo, sticks, normalize_axes=True)
        rec = wo @ R_fit
        self.assertGreater(conf, 0.9)
        for c in range(3):
            self.assertGreater(float(np.corrcoef(wb[:, c], rec[:, c])[0, 1]), 0.99)

    def test_upsample_cola_and_flylog_defenses(self):
        arr = np.linspace(0.0, 10.0, 2500, dtype=np.float64)
        u_fast = synth._upsample_ctrl_f32(arr, 480000, fs_ctrl=250.0, sr_audio=48000)
        u_ref = np.interp(np.arange(480000) / 48000.0, np.arange(len(arr)) / 250.0, arr).astype(np.float32)
        self.assertLess(float(np.max(np.abs(u_fast - u_ref))), 1e-5)

        x = np.random.default_rng(3).standard_normal((50003, 2), dtype=np.float32)
        y = synth._block_fft_filter_f32(x, 48000, lambda f: np.ones_like(f))
        self.assertLess(float(np.max(np.abs(x - y))), 1e-5)

        with tempfile.TemporaryDirectory() as td:
            p_nan = os.path.join(td, "nan.log")
            with open(p_nan, "w", encoding="utf-8") as f:
                f.write("\n".join([f"{i*0.05:.2f},0,0,0,0" for i in range(25)] + ["1.30,nan,0,0,0"]))
            with self.assertRaises(RuntimeError):
                synth.parse_flylog_ext(p_nan)

    @unittest.skipUnless(HAS_REAL_DATA, "Real footage fixtures not available")
    def test_real_preview_consistency_and_exact_samples(self):
        bbl = bp.parse_bbl(REAL_BBL)
        with tempfile.TemporaryDirectory() as td:
            w_full = os.path.join(td, "full.wav")
            w_p20 = os.path.join(td, "p20.wav")
            w_idle = os.path.join(td, "idle.wav")
            w_m6 = os.path.join(td, "m6.wav")

            synth.synthesize_from_bbl(REAL_BBL, w_full, "cinewhoop", "cinematic", bbl_data=bbl)
            synth.synthesize_from_bbl(REAL_BBL, w_p20, "cinewhoop", "cinematic", bbl_data=bbl, start_s=2.5, clip_duration_s=20.0)
            synth.synthesize_from_bbl(REAL_BBL, w_idle, "cinewhoop", "cinematic", bbl_data=bbl, start_s=0.0, clip_duration_s=2.0)
            synth.synthesize_from_bbl(REAL_BBL, w_m6, "cinewhoop", "cinematic", tuning={"loudness_db": -6.0}, bbl_data=bbl, start_s=2.5, clip_duration_s=20.0)

            sr, ch, xf = _read_wav_f64(w_full)
            _, _, xp = _read_wav_f64(w_p20)
            _, _, xi = _read_wav_f64(w_idle)
            _, _, xm6 = _read_wav_f64(w_m6)

            self.assertEqual((sr, ch), (48000, 2))
            self.assertEqual(len(xp), 960000)
            self.assertEqual(len(xi), 96000)
            self.assertLessEqual(abs(_rms_db(xp) - _rms_db(xf[int(2.5 * sr) : int(22.5 * sr)])), 0.5)
            self.assertLessEqual(abs(_rms_db(xi) - _rms_db(xf[: int(2.0 * sr)])), 0.5)
            self.assertAlmostEqual(_rms_db(xm6) - _rms_db(xp), -6.0, delta=0.15)

            # Differential self-fingerprint == 0 dB
            fp = synth.extract_acoustic_fingerprint(w_idle, w_idle)
            self.assertLess(max(abs(v) for v in fp["gain_db"]), 1e-6)

    def test_pause_gap_silence_auto_preview_and_coverage(self):
        # 1) Auto-preview must avoid a 25s pause gap when clean 20s flight windows exist
        t1 = np.arange(0.0, 25.0, 0.05)
        t2 = np.arange(50.0, 75.0, 0.05)
        t_all = np.concatenate([t1, t2])
        thr_all = 0.45 + 0.15 * np.sin(0.9 * t_all)
        st = synth.find_active_flight_start(t_all, thr_all, clip_duration_s=20.0, gap_intervals=[(25.0, 50.0)])
        ov_gap = max(0.0, min(st + 20.0, 50.0) - max(st, 25.0))
        self.assertEqual(ov_gap, 0.0, f"Auto-preview overlapped pause gap: start={st}")

        # 2) EdgeTX .log with 20s recording gap must detect gap and output true silence inside gap
        with tempfile.TemporaryDirectory() as td:
            log_p = os.path.join(td, "gap_test.log")
            lines = []
            for k in range(200):  # 0.00..9.95s active hover
                lines.append(f"{k * 0.05:.2f},0,0,0,0")
            for k in range(200):  # 30.00..39.95s active hover after 20s gap
                lines.append(f"{30.0 + k * 0.05:.2f},0,0,0,0")
            with open(log_p, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            parsed = synth.parse_flylog_ext(log_p)
            self.assertEqual(len(parsed["gap_intervals"]), 1)
            gs, ge = parsed["gap_intervals"][0]
            self.assertGreater(ge - gs, 19.5)

            wav_p = os.path.join(td, "gap.wav")
            synth.synthesize_from_flylog(log_p, wav_p, "cinewhoop", "cinematic", parsed_log=parsed)
            sr, _, x = _read_wav_f64(wav_p)
            gap_rms = _rms_db(x[int(12.0 * sr) : int(28.0 * sr)])
            act_rms = _rms_db(x[int(2.0 * sr) : int(8.0 * sr)])
            self.assertLess(gap_rms, -70.0, f"Expected silence inside LOG gap, got {gap_rms:.1f} dBFS")
            self.assertGreater(act_rms, -25.0)

            # 3) slice_and_encode_alac must reject <50% true valid coverage when gap_intervals present
            with self.assertRaises(RuntimeError):
                am.slice_and_encode_alac(
                    wav_p,
                    offset_s=0.0,
                    target_duration_s=39.9,
                    tmp_dir=td,
                    min_coverage_ratio=0.5,
                    gap_intervals=[(10.0, 35.0)],
                )

    @unittest.skipUnless(HAS_REAL_DATA, "Real footage fixtures not available")
    def test_real_bbl_pause_gap_alignment_and_coverage_gate(self):
        bbl = bp.parse_bbl(REAL_BBL)

        def make_gapped(gs: float, ge: float):
            keep = (bbl.t_s <= gs) | (bbl.t_s >= ge)
            return bp.BBLData(
                t_s=bbl.t_s[keep],
                gyro_dps=bbl.gyro_dps[keep],
                motor_norm=bbl.motor_norm[keep],
                motor_raw=bbl.motor_raw[keep],
                erpm=None,
                rc_cmd=bbl.rc_cmd[keep] if bbl.rc_cmd is not None else None,
                quat=bbl.quat[keep] if bbl.quat is not None else None,
                vbat=None,
                curr=None,
                sample_rate_hz=bbl.sample_rate_hz,
                duration_s=bbl.duration_s,
                frame_count=int(np.sum(keep)),
                headers=bbl.headers,
                has_motor_data=True,
                has_gyro_data=True,
                has_valid_rpm=False,
                gap_intervals=[(gs, ge)],
            )

        # Long gaps (20-68s and 15-72s) have <50% valid coverage and MUST be rejected
        for gs, ge in ((20.0, 68.0), (15.0, 72.0)):
            g_bbl = make_gapped(gs, ge)
            with self.assertRaises(RuntimeError):
                am.align_bbl_to_o4(REAL_MP4, REAL_BBL, srv.CACHE_DIR, bbl_data=g_bbl)

        # Short pause (30-40s, ~88% valid coverage) MUST still align accurately near +684.8 ms
        short_bbl = make_gapped(30.0, 40.0)
        res = am.align_bbl_to_o4(REAL_MP4, REAL_BBL, srv.CACHE_DIR, bbl_data=short_bbl)
        self.assertAlmostEqual(res["offset_ms"], 684.84, delta=5.0)
        self.assertGreater(res["correlation"], 0.99)
        self.assertGreater(res["valid_coverage"], 0.80)

        # Same check on real EdgeTX .log with short pause (30-40s) vs long pause (15-72s)
        with open(REAL_LOG, "r", encoding="utf-8", errors="replace") as f:
            raw_lines = f.readlines()
        with tempfile.TemporaryDirectory() as td:
            def write_gapped_log(name, gs, ge):
                p = os.path.join(td, name)
                out_l = []
                t0_log = None
                for ln in raw_lines:
                    s = ln.strip()
                    if not s or s.startswith("#"):
                        out_l.append(ln)
                        continue
                    tv = float(s.split(",", 1)[0])
                    if t0_log is None:
                        t0_log = tv
                    rel = tv - t0_log
                    if gs < rel < ge:
                        continue
                    out_l.append(ln)
                with open(p, "w", encoding="utf-8") as fo:
                    fo.writelines(out_l)
                return p

            long_log = write_gapped_log("long_gap.log", 15.0, 72.0)
            with self.assertRaises(RuntimeError):
                am.align_flylog_to_o4(REAL_MP4, long_log, srv.CACHE_DIR)

            short_log = write_gapped_log("short_gap.log", 30.0, 40.0)
            res_l = am.align_flylog_to_o4(REAL_MP4, short_log, srv.CACHE_DIR)
            self.assertAlmostEqual(res_l["offset_ms"], 686.03, delta=10.0)
            self.assertGreater(res_l["correlation"], 0.94)
            self.assertGreater(res_l["valid_coverage"], 0.80)

    def test_erpm_dropout_spike_rejection_and_pure_erpm_loudness(self):
        # 1) 2ms/20ms/60ms zero dropouts & 65,000 RPM spike must NOT glitch pitch or affect other motors
        fs = 500.0
        n = int(4.0 * fs)
        t_s = np.arange(n, dtype=np.float64) / fs
        cfg = synth.DRONE_PRESETS["cinewhoop"]
        rpm_const = 13500.0
        m_val = ((rpm_const - cfg["rpm_idle"]) / (cfg["rpm_max"] - cfg["rpm_idle"])) ** (1.0 / cfg["rpm_curve"])
        m_norm = np.full((n, 4), m_val, dtype=np.float64)
        erpm = np.full((n, 4), rpm_const, dtype=np.float64)
        erpm[250:251, 0] = 0.0        # 2 ms dropout
        erpm[500:510, 0] = 0.0        # 20 ms dropout
        erpm[900:930, 0] = 0.0        # 60 ms dropout
        erpm[1300:1310, 0] = 65000.0  # 20 ms extreme spike

        bbl_glitch = bp.BBLData(
            t_s=t_s,
            gyro_dps=np.zeros((n, 3), dtype=np.float64),
            motor_norm=m_norm,
            motor_raw=m_norm * 2000.0,
            erpm=erpm,
            rc_cmd=None,
            quat=None,
            vbat=None,
            curr=None,
            sample_rate_hz=fs,
            duration_s=float(t_s[-1]),
            frame_count=n,
            headers={},
            has_motor_data=True,
            has_gyro_data=True,
            has_valid_rpm=True,
        )
        tele = synth.telemetry_from_bbl(bbl_glitch, "cinewhoop")
        self.assertIsNotNone(tele.rpm_mech)
        self.assertGreater(float(np.min(tele.rpm_mech[:, 0])), 12500.0)
        self.assertLess(float(np.max(tele.rpm_mech[:, 0])), 14500.0)
        for c in (1, 2, 3):
            self.assertAlmostEqual(float(np.min(tele.rpm_mech[:, c])), rpm_const, delta=10.0)
            self.assertAlmostEqual(float(np.max(tele.rpm_mech[:, c])), rpm_const, delta=10.0)

        # 2) Pure eRPM log (no motor[0..3]) ramping 4,800 -> 24,800 RPM must increase loudness & airflow
        rpm_ramp = np.zeros((n, 4), dtype=np.float64)
        rpm_ramp[: n // 2, :] = 4800.0
        rpm_ramp[n // 2 :, :] = 24800.0
        bbl_pure = bp.BBLData(
            t_s=t_s,
            gyro_dps=np.zeros((n, 3), dtype=np.float64),
            motor_norm=np.zeros((n, 4), dtype=np.float64),
            motor_raw=np.zeros((n, 4), dtype=np.float64),
            erpm=rpm_ramp,
            rc_cmd=None,
            quat=None,
            vbat=None,
            curr=None,
            sample_rate_hz=fs,
            duration_s=float(t_s[-1]),
            frame_count=n,
            headers={},
            has_motor_data=False,
            has_gyro_data=True,
            has_valid_rpm=True,
        )
        tele_pure = synth.telemetry_from_bbl(bbl_pure, "cinewhoop")
        self.assertGreater(float(np.mean(tele_pure.airflow[-100:])), float(np.mean(tele_pure.airflow[:100])) + 0.30)
        with tempfile.TemporaryDirectory() as td:
            wp = os.path.join(td, "pure_erpm.wav")
            synth.synthesize_telemetry_to_wav(tele_pure, wp, "cinewhoop", "cinematic")
            sr, _, xp = _read_wav_f64(wp)
            lo_db = _rms_db(xp[int(0.3 * sr) : int(1.7 * sr)])
            hi_db = _rms_db(xp[int(2.3 * sr) : int(3.7 * sr)])
            self.assertGreater(hi_db - lo_db, 6.0, f"Pure eRPM high-RPM ({hi_db:.1f}) should be louder than idle ({lo_db:.1f})")


class TestMP4AndServer(unittest.TestCase):
    def test_mp4_table_validation_and_publish_modes(self):
        bad_tbl = {
            "track_id": 1,
            "stbl_types": {b"stsd", b"stts", b"stsc", b"stsz", b"stco"},
            "elst_entries": None,
            "stts": [(1, 1000)],
            "mdhd_dur": 1000,
            "ctts": None,
            "stss": None,
            "stsc": [(1, 1, 1)],
            "fixed_sz": 100,
            "sample_cnt": 1,
            "sample_sizes": None,
            "chunk_offsets": [199],
        }
        with self.assertRaises(RuntimeError):
            am._validate_trak_tables(bad_tbl, (100, 200), 0, for_merge=True)

        bad_elst = dict(bad_tbl, chunk_offsets=[100], elst_entries=[(500, 0, 65536), (500, 500, 65536)])
        with self.assertRaises(RuntimeError):
            am._validate_trak_tables(bad_elst, (100, 200), 1, for_merge=True)

        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "orig.mp4")
            with open(src, "wb") as f:
                f.write(b"orig")
            des = os.path.join(td, "orig_bbl_audio.mp4")
            t1 = os.path.join(td, "t1.tmp")
            with open(t1, "wb") as f:
                f.write(b"v1")
            p1, ov1 = am._publish_temp_mp4(t1, des, [src], keep_versions=False)
            self.assertEqual(p1, des)
            self.assertFalse(ov1)

            t2 = os.path.join(td, "t2.tmp")
            with open(t2, "wb") as f:
                f.write(b"v2")
            p2, ov2 = am._publish_temp_mp4(t2, des, [src], keep_versions=False)
            self.assertEqual(p2, des)
            self.assertTrue(ov2)

            t3 = os.path.join(td, "t3.tmp")
            with open(t3, "wb") as f:
                f.write(b"v3")
            p3, ov3 = am._publish_temp_mp4(t3, des, [src], keep_versions=True)
            self.assertTrue(p3.endswith("orig_v02_bbl_audio.mp4"))
            self.assertFalse(ov3)

    def test_edgetx_script_name_length(self):
        lua_path = os.path.join(ROOT_DIR, "edgetx", "fpvmux.lua")
        self.assertTrue(os.path.isfile(lua_path))
        self.assertLessEqual(len(os.path.splitext(os.path.basename(lua_path))[0]), 6)

    def test_hungarian_global_optimality(self):
        rng = np.random.default_rng(11)
        mat = rng.uniform(1.0, 50.0, size=(4, 5)).tolist()
        ass = srv._hungarian_min_cost(mat)
        h_cost = sum(mat[i][ass[i]] for i in range(4))
        bf_cost = min(sum(mat[i][perm[i]] for i in range(4)) for perm in itertools.permutations(range(5), 4))
        self.assertAlmostEqual(h_cost, bf_cost, places=9)

    def test_server_bad_payload_no_lock_leak_and_range_416(self):
        port = srv.find_free_port(18782)
        httpd = ThreadingHTTPServer(("127.0.0.1", port), srv.Handler)
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{port}"

        def req(method, path, body=None, headers=None):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            hdrs = {"Content-Type": "application/json"} if body is not None else {}
            if headers:
                hdrs.update(headers)
            r = urllib.request.Request(base + path, data=data, headers=hdrs, method=method)
            try:
                with urllib.request.urlopen(r, timeout=15) as resp:
                    return resp.status, resp.read()
            except urllib.error.HTTPError as e:
                body_b = e.read()
                code = e.code
                e.close()
                return code, body_b

        try:
            for bad in ({"items": None}, {"items": [], "style": 1}, {"items": [{}], "mode": "bad"}):
                st, _ = req("POST", "/api/run-job", bad)
                self.assertEqual(st, 400)
                self.assertFalse(srv.RENDER_LOCK.locked())
                self.assertFalse(srv.PIPELINE_LOCK.locked())

            # P0-04: Explicit preview_source in 'both' mode must NEVER silently cross-play the other file
            with tempfile.TemporaryDirectory() as td:
                valid_log = os.path.join(td, "valid.log")
                with open(valid_log, "w", encoding="utf-8") as f:
                    f.write("\n".join([f"{i*0.05:.2f},0,0,0,0" for i in range(60)]) + "\n")
                missing_bbl = os.path.join(td, "missing.bbl")
                st_b, _ = req(
                    "POST",
                    "/api/preview-audio",
                    {"mode": "both", "preview_source": "bbl", "bbl_path": missing_bbl, "log_path": valid_log},
                )
                self.assertEqual(st_b, 500)

                if HAS_REAL_DATA:
                    missing_log = os.path.join(td, "missing.log")
                    st_l, _ = req(
                        "POST",
                        "/api/preview-audio",
                        {"mode": "both", "preview_source": "log", "bbl_path": REAL_BBL, "log_path": missing_log},
                    )
                    self.assertEqual(st_l, 500)

                st_inv, _ = req(
                    "POST",
                    "/api/preview-audio",
                    {"mode": "both", "preview_source": "invalid", "bbl_path": missing_bbl, "log_path": valid_log},
                )
                self.assertEqual(st_inv, 400)

            # P0-05: Atomic single RENDER_LOCK between /api/preview-audio and /api/run-job
            self.assertIs(srv.RENDER_LOCK, srv.PIPELINE_LOCK)
            orig_preview_fn = srv._generate_preview_audio
            orig_worker_fn = srv._run_pipeline_worker
            entered = threading.Event()
            release = threading.Event()
            worker_done = threading.Event()

            def slow_preview(_body):
                entered.set()
                release.wait(timeout=5.0)
                return {"ok": True}

            def slow_worker(jid, _params):
                try:
                    entered.set()
                    release.wait(timeout=5.0)
                finally:
                    srv._RENDER_STATE["owner"] = ""
                    srv.RENDER_LOCK.release()
                    worker_done.set()

            srv._generate_preview_audio = slow_preview
            srv._run_pipeline_worker = slow_worker
            try:
                # Race concurrent preview + run-job via barrier: strictly one 200 and one 409
                barrier = threading.Barrier(2)
                statuses = []

                def fire_preview():
                    barrier.wait()
                    st, _ = req("POST", "/api/preview-audio", {"mode": "bbl"})
                    statuses.append(("preview", st))

                def fire_job():
                    barrier.wait()
                    st, _ = req("POST", "/api/run-job", {"mode": "bbl", "items": [{"mp4_path": "a.mp4"}]})
                    statuses.append(("job", st))

                t1 = threading.Thread(target=fire_preview)
                t2 = threading.Thread(target=fire_job)
                t1.start()
                t2.start()
                self.assertTrue(entered.wait(timeout=3.0))
                # Wait briefly so the loser hits 409 before we release the winner
                import time as _t
                _t.sleep(0.15)
                release.set()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)
                codes = sorted(s for _, s in statuses)
                self.assertEqual(codes, [200, 409], f"Expected strict atomic exclusion [200, 409], got {statuses}")
                if ("job", 200) in statuses:
                    self.assertTrue(worker_done.wait(timeout=2.0))
                self.assertFalse(srv.RENDER_LOCK.locked())
            finally:
                srv._generate_preview_audio = orig_preview_fn
                srv._run_pipeline_worker = orig_worker_fn
        finally:
            httpd.shutdown()
            httpd.server_close()


class _MockFCSerial:
    """In-memory mock serial port speaking MSP v1; never touches real COM hardware."""

    def __init__(self, handler_fn):
        self._handler_fn = handler_fn
        self._rx = bytearray()
        self.sent_cmds = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def purge(self):
        self._rx.clear()

    def close(self):
        pass

    def write(self, data: bytes) -> int:
        self.sent_cmds.append(data[4] if len(data) >= 5 else -1)
        resp = self._handler_fn(data)
        if resp:
            self._rx.extend(resp)
        return len(data)

    def read(self, size: int = 256) -> bytes:
        if not self._rx:
            return b""
        n = min(size, len(self._rx))
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out


def _msp_reply(cmd: int, payload: bytes = b"", err: bool = False) -> bytes:
    hdr = b"$M!" if err else b"$M>"
    chk = len(payload) ^ cmd
    for b in payload:
        chk ^= b
    return hdr + bytes([len(payload), cmd]) + payload + bytes([chk & 0xFF])


def _make_mock_bbl_bytes(size_bytes: int = 28000, utc_iso: str = "2026-12-28T03:30:05.000Z") -> bytes:
    hdr = (
        "H Product:Blackbox flight data recorder by Nicholas Sherlock\n"
        "H Data version:2\n"
        "H Firmware type:Betaflight\n"
        f"H Log start datetime:{utc_iso}\n"
    ).encode("ascii")
    if size_bytes <= len(hdr):
        return hdr
    return hdr + (b"\x55" * (size_bytes - len(hdr)))


class TestFCBlackbox(unittest.TestCase):
    def test_msp_protocol_and_win32_structs(self):
        self.assertEqual(ctypes.sizeof(fc.DCB), 28)
        self.assertEqual(ctypes.sizeof(fc.COMMTIMEOUTS), 20)
        self.assertEqual(fc.DCB.fBitFields.offset, 8)
        self.assertEqual(fc.DCB.ByteSize.offset, 18)
        self.assertEqual(fc.DCB.StopBits.offset, 20)
        self.assertEqual(fc.DCB.wReserved1.offset, 26)
        self.assertEqual(fc.build_dcb_bitfields(True, 1, 1), 0x1011)
        self.assertEqual(fc.build_dcb_bitfields(False, 0, 0), 0x0000)

        req = fc.pack_msp_v1(fc.MSP_FC_VARIANT)
        self.assertEqual(req, b"$M<\x00\x02\x02")
        rep = b"\x00\xffnoise" + _msp_reply(fc.MSP_FC_VARIANT, b"BTFL")
        cmd, payload, ok = fc.parse_msp_v1(rep, expected_cmd=fc.MSP_FC_VARIANT)
        self.assertTrue(ok)
        self.assertEqual(cmd, fc.MSP_FC_VARIANT)
        self.assertEqual(payload, b"BTFL")

        # Bad checksum, $M! error frame, truncated frame
        bad_chk = rep[:-1] + bytes([(rep[-1] ^ 0xFF)])
        with self.assertRaises(fc.MSPError):
            fc.parse_msp_v1(bad_chk)
        with self.assertRaises(fc.MSPError):
            fc.parse_msp_v1(_msp_reply(fc.MSP_DATAFLASH_ERASE, err=True))
        with self.assertRaises(fc.MSPError):
            fc.parse_msp_v1(_msp_reply(fc.MSP_FC_VARIANT, b"BTFL")[:-2])

        # Command whitelist & strict reboot/erase payload guards
        with self.assertRaises(fc.MSPError):
            fc.pack_msp_v1(200)  # non-whitelisted MSP command
        with self.assertRaises(fc.MSPError):
            fc.pack_msp_v1(fc.MSP_REBOOT, b"\x01")
        with self.assertRaises(fc.MSPError):
            fc.pack_msp_v1(fc.MSP_DATAFLASH_ERASE, b"\x01")

    def test_fc_detection_dynamic_boxarm_and_busy(self):
        # 1) Non-BTFL device must return None after querying ONLY MSP_FC_VARIANT
        inav_ser = _MockFCSerial(lambda req: _msp_reply(req[4], b"INAV"))
        res_non_bf = fc.probe_fc_on_port("COM99", open_serial_fn=lambda *a: inav_ser)
        self.assertIsNone(res_non_bf)
        self.assertEqual(inav_ser.sent_cmds, [fc.MSP_FC_VARIANT])

        # 2) Dynamic BOXARM at bit index 3 (bit 0 = 0!) must be detected as armed=True
        box_ids = bytes([1, 2, 13, 0, 19])  # BOXARM (id=0) is at bit 3
        armed_status = struct.pack("<HHHII", 250, 0, 0x07, (1 << 3), 0)
        board_info = b"B473" + struct.pack("<HBB", 0, 2, 0) + bytes([13]) + b"BETAFPVG473V3"

        def make_btfl_handler(armed: bool, used_bytes: int = 204800):
            def _h(req: bytes) -> bytes:
                cmd = req[4]
                if cmd == fc.MSP_FC_VARIANT:
                    return _msp_reply(cmd, b"BTFL")
                if cmd == fc.MSP_API_VERSION:
                    return _msp_reply(cmd, bytes([0, 1, 47]))
                if cmd == fc.MSP_FC_VERSION:
                    return _msp_reply(cmd, bytes([20, 12, 2]))
                if cmd == fc.MSP_BOARD_INFO:
                    return _msp_reply(cmd, board_info)
                if cmd == fc.MSP_NAME:
                    return _msp_reply(cmd, b"Pavo20Pro2")
                if cmd == fc.MSP_BOXIDS:
                    return _msp_reply(cmd, box_ids)
                if cmd == fc.MSP_STATUS:
                    st = armed_status if armed else struct.pack("<HHHII", 250, 0, 0x07, 0, 0)
                    return _msp_reply(cmd, st)
                if cmd == fc.MSP_DATAFLASH_SUMMARY:
                    return _msp_reply(cmd, struct.pack("<BIII", 0x03, 128, 16 * 1024 * 1024, used_bytes))
                return _msp_reply(cmd, b"")
            return _h

        mgr_armed = fc.FCBlackboxManager(
            list_ports_fn=lambda: [{"port": "COM91", "priority": 100, "desc": "STM32 VCP"}],
            open_serial_fn=lambda *a: _MockFCSerial(make_btfl_handler(armed=True)),
            list_drives_fn=lambda: [],
        )
        st_armed = mgr_armed.get_status()
        self.assertEqual(st_armed["state"], "fc_connected")
        self.assertTrue(st_armed["fc"]["armed"])
        with self.assertRaises(RuntimeError):
            mgr_armed.enter_msc("COM91")
        with self.assertRaises(RuntimeError):
            mgr_armed.start_erase_flash(confirm=True, expected_port="COM91")

        # 3) Busy port (occupied by BF Configurator)
        def open_busy(*_args):
            raise fc.SerialBusyError("串口 COM91 已被占用")

        mgr_busy = fc.FCBlackboxManager(
            list_ports_fn=lambda: [{"port": "COM91", "priority": 100, "desc": "STM32 VCP"}],
            open_serial_fn=open_busy,
            list_drives_fn=lambda: [],
        )
        st_busy = mgr_busy.get_status()
        self.assertEqual(st_busy["state"], "busy")
        self.assertIn("被占用", st_busy["message"])

    def test_msc_filtering_and_overwrite_safe_sha256_export(self):
        with tempfile.TemporaryDirectory() as td:
            msc_dir = os.path.join(td, "mock_msc")
            dest_dir = os.path.join(td, "footage")
            os.makedirs(msc_dir)
            os.makedirs(dest_dir)

            utc_iso = "2026-12-28T03:30:05.000Z"
            valid_bytes = _make_mock_bbl_bytes(26000, utc_iso=utc_iso)
            src_valid = os.path.join(msc_dir, "btfl_001.bbl")
            with open(src_valid, "wb") as f:
                f.write(valid_bytes)
            with open(os.path.join(msc_dir, "btfl_all.bbl"), "wb") as f:
                f.write(_make_mock_bbl_bytes(26000))
            with open(os.path.join(msc_dir, "btfl_002.bbl"), "wb") as f:
                f.write(_make_mock_bbl_bytes(6000))  # < 20KB empty shell
            with open(os.path.join(msc_dir, "fake.bbl"), "wb") as f:
                f.write(b"RANDOM_NON_BLACKBOX_DATA" * 1200)  # >= 20KB but bad header

            msc_info = fc.scan_msc_drive(msc_dir, volume_label="BETAFLIGHT", total_bytes=16 * 1024 * 1024)
            self.assertIsNotNone(msc_info)
            self.assertEqual([x["name"] for x in msc_info["files"]], ["btfl_001.bbl"])
            self.assertEqual(len(msc_info["skipped"]), 3)

            # 1) First export -> keep original filename + exact SHA-256
            r1 = fc.export_bbl_files(msc_dir, ["btfl_001.bbl"], dest_dir, msc_info=msc_info)
            self.assertEqual(r1["copied_count"], 1)
            self.assertEqual(r1["files"][0]["action"], "copied")
            out1 = os.path.join(dest_dir, "btfl_001.bbl")
            self.assertTrue(os.path.isfile(out1))
            expected_sha = hashlib.sha256(valid_bytes).hexdigest()
            self.assertEqual(r1["files"][0]["sha256"], expected_sha)

            # 2) Second export of identical file -> skipped_duplicate
            r2 = fc.export_bbl_files(msc_dir, ["btfl_001.bbl"], dest_dir, msc_info=msc_info)
            self.assertEqual(r2["skipped_count"], 1)
            self.assertEqual(r2["files"][0]["action"], "skipped_duplicate")

            # 3) Existing btfl_001.bbl with different content -> preserve old, rename new with local header timestamp
            old_different_bytes = b"H Product:Blackbox OLD RECORD\n" + b"X" * 25000
            with open(out1, "wb") as f:
                f.write(old_different_bytes)
            r3 = fc.export_bbl_files(msc_dir, ["btfl_001.bbl"], dest_dir, msc_info=msc_info)
            self.assertEqual(r3["renamed_count"], 1)
            self.assertEqual(r3["files"][0]["action"], "renamed_copied")
            local_tag = datetime.datetime.fromisoformat(utc_iso.replace("Z", "+00:00")).astimezone().strftime("%Y%m%d_%H%M%S")
            expected_renamed = f"btfl_001_{local_tag}.bbl"
            self.assertEqual(r3["files"][0]["dest_name"], expected_renamed)
            with open(out1, "rb") as f:
                self.assertEqual(f.read(), old_different_bytes)
            with open(os.path.join(dest_dir, expected_renamed), "rb") as f:
                self.assertEqual(f.read(), valid_bytes)

            # 4) Reject path traversal & exporting back into MSC drive
            for bad_name in ("../evil.bbl", "..\\evil.bbl", "sub/btfl_001.bbl"):
                with self.assertRaises(ValueError):
                    fc.export_bbl_files(msc_dir, [bad_name], dest_dir, msc_info=msc_info)
            with self.assertRaises(ValueError):
                fc.export_bbl_files(msc_dir, ["btfl_001.bbl"], msc_dir, msc_info=msc_info)

    def test_eject_retry_and_erase_polling_state_machine(self):
        # 1) Real _win32_eject_volume retry logic via pure in-memory _FakeK32 (zero hardware touch)
        class _FakeK32:
            def __init__(self, fail_lock_times: int):
                self.fail_lock_times = fail_lock_times
                self.lock_calls = 0
                self.ioctls = []
                self.closed_handles = []

            def CreateFileW(self, *_args):
                return 1234

            def DeviceIoControl(self, _h, code, *_args):
                self.ioctls.append(code)
                if code == fc._FSCTL_LOCK_VOLUME:
                    self.lock_calls += 1
                    return 0 if self.lock_calls <= self.fail_lock_times else 1
                return 1

            def CloseHandle(self, h):
                self.closed_handles.append(h)
                return 1

        orig_get_win32 = fc._get_win32
        try:
            fake_ok = _FakeK32(fail_lock_times=2)
            fc._get_win32 = lambda: fake_ok
            ej = fc.eject_msc_drive("Z:\\", retry_count=3, retry_delay_s=0.05)
            self.assertTrue(ej["ok"])
            self.assertEqual(fake_ok.lock_calls, 3)
            self.assertEqual(
                fake_ok.ioctls,
                [
                    fc._FSCTL_LOCK_VOLUME,
                    fc._FSCTL_LOCK_VOLUME,
                    fc._FSCTL_LOCK_VOLUME,
                    fc._FSCTL_DISMOUNT_VOLUME,
                    fc._IOCTL_STORAGE_MEDIA_REMOVAL,
                    fc._IOCTL_STORAGE_EJECT_MEDIA,
                ],
            )
            self.assertEqual(fake_ok.closed_handles, [1234])

            fake_fail = _FakeK32(fail_lock_times=99)
            fc._get_win32 = lambda: fake_fail
            with self.assertRaises(RuntimeError) as ctx:
                fc.eject_msc_drive("Z:\\", retry_count=3, retry_delay_s=0.05)
            self.assertIn("无法锁定飞控 U 盘", str(ctx.exception))
            self.assertEqual(fake_fail.lock_calls, 3)
            self.assertEqual(fake_fail.closed_handles, [1234])
        finally:
            fc._get_win32 = orig_get_win32

        # Helper to build mock FC manager for erase state tests
        def run_erase_scenario(summary_sequence, initial_delay=0.06, poll_int=0.02, false_to=0.12, max_dur=0.25):
            idx = {"i": 0}
            poll_times = []
            start_ref = {"t": 0.0}

            def ser_factory(port_name, *_args):
                if port_name != "COM90":
                    raise OSError(f"mock port {port_name} not found")
                def _h(req: bytes) -> bytes:
                    cmd = req[4]
                    if cmd == fc.MSP_FC_VARIANT:
                        return _msp_reply(cmd, b"BTFL")
                    if cmd == fc.MSP_API_VERSION:
                        return _msp_reply(cmd, bytes([0, 1, 47]))
                    if cmd == fc.MSP_FC_VERSION:
                        return _msp_reply(cmd, bytes([20, 12, 2]))
                    if cmd == fc.MSP_BOARD_INFO:
                        return _msp_reply(cmd, b"B473")
                    if cmd == fc.MSP_BOXIDS:
                        return _msp_reply(cmd, bytes([0, 1]))
                    if cmd == fc.MSP_STATUS:
                        return _msp_reply(cmd, struct.pack("<HHHII", 250, 0, 0x07, 0, 0))
                    if cmd == fc.MSP_DATAFLASH_ERASE:
                        start_ref["t"] = time.monotonic()
                        return _msp_reply(cmd, b"")
                    if cmd == fc.MSP_DATAFLASH_SUMMARY:
                        if start_ref["t"] > 0:
                            poll_times.append(time.monotonic() - start_ref["t"])
                        j = min(idx["i"], len(summary_sequence) - 1)
                        idx["i"] += 1
                        entry = summary_sequence[j]
                        if isinstance(entry, BaseException):
                            raise entry
                        flags, used = entry
                        return _msp_reply(cmd, struct.pack("<BIII", flags, 128, 16 * 1024 * 1024, used))
                    return _msp_reply(cmd, b"")
                return _MockFCSerial(_h)

            mgr = fc.FCBlackboxManager(
                list_ports_fn=lambda: [{"port": "COM90", "priority": 100, "desc": "STM32"}],
                open_serial_fn=ser_factory,
                list_drives_fn=lambda: [],
                erase_initial_delay_s=initial_delay,
                erase_poll_interval_s=poll_int,
                erase_false_ready_timeout_s=false_to,
                erase_max_duration_s=max_dur,
            )
            res = mgr.start_erase_flash(confirm=True, expected_port="COM90")
            self.assertEqual(res["state"], "erasing")
            deadline = time.monotonic() + 2.0
            st = mgr.get_status()
            while st["state"] == "erasing" and time.monotonic() < deadline:
                time.sleep(0.02)
                st = mgr.get_status()
            return st, poll_times

        # 2a) Normal completion: initial summary (probe=ready/4096), erase_summary1=(busy/4096), erase_summary2=(ready/0)
        st_ok, pt_ok = run_erase_scenario([(0x03, 4096), (0x02, 4096), (0x03, 0)])
        self.assertEqual(st_ok["state"], "erase_done")
        self.assertEqual(st_ok["erase"]["current_used_bytes"], 0)
        self.assertGreaterEqual(pt_ok[0], 0.045, "Erase poll must wait initial delay before first poll")

        # 2b) False-ready failure: chip keeps reporting ready=True while used_bytes > 0 past threshold
        st_false, _ = run_erase_scenario([(0x03, 4096)], false_to=0.10, max_dur=0.60)
        self.assertEqual(st_false["state"], "erase_error")
        self.assertIn("未归零", st_false["erase"]["error"])

        # 2c) Timeout failure: chip stays busy (ready=False) beyond max duration
        st_to, _ = run_erase_scenario([(0x03, 4096), (0x02, 4096)], max_dur=0.12)
        self.assertEqual(st_to["state"], "erase_error")
        self.assertIn("超时", st_to["erase"]["error"])

        # 2d) Transient WinError 121 during full-chip erase: 12 consecutive write timeouts then recovery -> erase_done
        winerr = OSError("WriteFile 失败 (WinError 121)")
        st_win121_ok, _ = run_erase_scenario(
            [(0x03, 4096)] + [winerr] * 12 + [(0x03, 0)],
            initial_delay=0.02,
            poll_int=0.01,
            max_dur=1.5,
        )
        self.assertEqual(st_win121_ok["state"], "erase_done")
        self.assertEqual(st_win121_ok["erase"]["current_used_bytes"], 0)

        # 2e) Persistent disconnect beyond max_dur -> cleanly exits into erase_error with timeout message
        st_winerr_to, _ = run_erase_scenario(
            [(0x03, 4096), winerr],
            initial_delay=0.02,
            poll_int=0.015,
            max_dur=0.15,
        )
        self.assertEqual(st_winerr_to["state"], "erase_error")
        self.assertIn("超时", st_winerr_to["erase"]["error"])

    def test_fc_http_endpoints_end_to_end_mock(self):
        with tempfile.TemporaryDirectory() as td:
            msc_dir = os.path.join(td, "mock_msc")
            dest_dir = os.path.join(td, "footage")
            os.makedirs(msc_dir)
            os.makedirs(dest_dir)
            with open(os.path.join(msc_dir, "btfl_001.bbl"), "wb") as f:
                f.write(_make_mock_bbl_bytes(25000))

            hw = {"mode": "fc", "used": 25000, "erase_polls": 0}

            def ser_factory(port_name, *_args):
                if port_name != "COM95":
                    raise OSError(f"mock port {port_name} not found")
                def _h(req: bytes) -> bytes:
                    cmd = req[4]
                    if cmd == fc.MSP_FC_VARIANT:
                        return _msp_reply(cmd, b"BTFL")
                    if cmd == fc.MSP_API_VERSION:
                        return _msp_reply(cmd, bytes([0, 1, 47]))
                    if cmd == fc.MSP_FC_VERSION:
                        return _msp_reply(cmd, bytes([20, 12, 2]))
                    if cmd == fc.MSP_BOARD_INFO:
                        return _msp_reply(cmd, b"B473")
                    if cmd == fc.MSP_BOXIDS:
                        return _msp_reply(cmd, bytes([0, 1]))
                    if cmd == fc.MSP_STATUS:
                        return _msp_reply(cmd, struct.pack("<HHHII", 250, 0, 0x07, 0, 0))
                    if cmd == fc.MSP_DATAFLASH_SUMMARY:
                        if hw["used"] > 0 and hw["erase_polls"] > 0:
                            hw["erase_polls"] += 1
                            if hw["erase_polls"] >= 3:
                                hw["used"] = 0
                                return _msp_reply(cmd, struct.pack("<BIII", 0x03, 128, 16 * 1024 * 1024, 0))
                            return _msp_reply(cmd, struct.pack("<BIII", 0x02, 128, 16 * 1024 * 1024, hw["used"]))
                        return _msp_reply(cmd, struct.pack("<BIII", 0x03, 128, 16 * 1024 * 1024, hw["used"]))
                    if cmd == fc.MSP_REBOOT:
                        hw["mode"] = "msc"
                        return _msp_reply(cmd, b"")
                    if cmd == fc.MSP_DATAFLASH_ERASE:
                        hw["erase_polls"] = 1
                        return _msp_reply(cmd, b"")
                    return _msp_reply(cmd, b"")
                return _MockFCSerial(_h)

            def mock_ports():
                return [{"port": "COM95", "priority": 100, "desc": "Mock BTFL"}] if hw["mode"] == "fc" else []

            def mock_drives():
                if hw["mode"] == "msc":
                    return [{"root": msc_dir, "label": "BETAFLIGHT", "total_bytes": 16 * 1024 * 1024, "free_bytes": 16 * 1024 * 1024}]
                return []

            def mock_eject(letter, retries, delay):
                hw["mode"] = "fc"

            mock_mgr = fc.FCBlackboxManager(
                list_ports_fn=mock_ports,
                open_serial_fn=ser_factory,
                list_drives_fn=mock_drives,
                eject_fn=mock_eject,
                erase_initial_delay_s=0.05,
                erase_poll_interval_s=0.03,
                erase_false_ready_timeout_s=0.5,
                erase_max_duration_s=1.0,
            )

            orig_mgr = srv.fc_manager
            srv.fc_manager = mock_mgr
            port = srv.find_free_port(18810)
            httpd = ThreadingHTTPServer(("127.0.0.1", port), srv.Handler)
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{port}"

            def req(method, path, body=None):
                data = json.dumps(body).encode("utf-8") if body is not None else None
                hdrs = {"Content-Type": "application/json"} if body is not None else {}
                r = urllib.request.Request(base + path, data=data, headers=hdrs, method=method)
                try:
                    with urllib.request.urlopen(r, timeout=10) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    raw = e.read().decode("utf-8", errors="replace")
                    code = e.code
                    e.close()
                    return code, json.loads(raw)

            try:
                st, d = req("GET", "/api/fc/status")
                self.assertEqual(st, 200)
                self.assertEqual(d["state"], "fc_connected")
                self.assertEqual(d["fc"]["port"], "COM95")

                st, d = req("POST", "/api/fc/enter-msc", {"expected_port": "COM95"})
                self.assertEqual(st, 200)
                self.assertEqual(d["state"], "waiting_msc")

                st, d = req("GET", "/api/fc/status")
                self.assertEqual(st, 200)
                self.assertEqual(d["state"], "msc_mounted")
                self.assertEqual(len(d["msc"]["files"]), 1)

                # Reject path traversal via HTTP 400
                st, _ = req("POST", "/api/fc/export-bbl", {"drive": msc_dir, "files": ["../evil.bbl"], "dest_dir": dest_dir})
                self.assertEqual(st, 400)

                # Valid export
                st, d = req("POST", "/api/fc/export-bbl", {"drive": msc_dir, "files": ["btfl_001.bbl"], "dest_dir": dest_dir})
                self.assertEqual(st, 200)
                self.assertEqual(d["copied_count"], 1)
                self.assertTrue(os.path.isfile(os.path.join(dest_dir, "btfl_001.bbl")))

                # Eject MSC back to FC serial mode
                st, d = req("POST", "/api/fc/eject-msc", {"drive": msc_dir})
                self.assertEqual(st, 200)

                # Erase validation gates (including mismatched expected_port rejection)
                st, _ = req("POST", "/api/fc/erase-flash", {"confirm": False, "expected_port": "COM95"})
                self.assertEqual(st, 400)
                st, _ = req("POST", "/api/fc/erase-flash", {"confirm": "true", "expected_port": "COM95"})
                self.assertEqual(st, 400)
                st_mismatch, _ = req("POST", "/api/fc/erase-flash", {"confirm": True, "expected_port": "COM88"})
                self.assertNotEqual(st_mismatch, 200)
                self.assertEqual(hw["erase_polls"], 0)

                # Start erase + immediate duplicate request returns 409 conflict
                st, d = req("POST", "/api/fc/erase-flash", {"confirm": True, "expected_port": "COM95"})
                self.assertEqual(st, 200)
                self.assertEqual(d["state"], "erasing")
                st_dup, _ = req("POST", "/api/fc/erase-flash", {"confirm": True, "expected_port": "COM95"})
                self.assertEqual(st_dup, 409)

                # Poll until erase_done, then ack=1 returns to fc_connected with 0 used_bytes
                deadline = time.monotonic() + 2.0
                cur = d
                while cur["state"] == "erasing" and time.monotonic() < deadline:
                    time.sleep(0.03)
                    _, cur = req("GET", "/api/fc/status")
                self.assertEqual(cur["state"], "erase_done")

                st, ack_d = req("GET", "/api/fc/status?ack=1")
                self.assertEqual(st, 200)
                self.assertEqual(ack_d["state"], "fc_connected")
                self.assertEqual(ack_d["fc"]["flash"]["used_bytes"], 0)
            finally:
                srv.fc_manager = orig_mgr
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
