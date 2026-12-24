"""
Pure-NumPy 6-layer physically-grounded FPV quadcopter audio synthesis engine.

Generates 48 kHz / 16-bit Stereo lossless WAV directly from Betaflight .bbl
or EdgeTX .log (+ optional aligned DJI O4 2000 Hz gyro fusion), requiring zero
external websites, zero browser automation, and zero dependencies beyond NumPy.

Acoustic architecture (v3 — Aerodynamic Blade-Strut Pulse + Dynamic Chopped Air):
  Layer 0: Unified FlightTelemetry (4-motor RPM + propwash + airflow + O4 fusion)
  Layer 1: 4 independent aerodynamic blade-strut pulse oscillators (1x/2x shaft +
           Chebyshev 1x..6x BPF pressure pulses + load/propwash-driven FM/AM jitter)
  Layer 2: RPM-tracking broadband blade-tip & trailing-edge air noise strongly
           amplitude-chopped by spinning blades (dynamic: clean in hover, opens on punch)
  Layer 3: Dual-band physical propwash vortex-ring rip (low-mid flutter + mid-high
           blade stall tear + punch-out chest thump)
  Layer 4: Acoustic duct/frame body resonance H_body(f) + wind rush + subtle ESC detail
           (with pluggable real-drone acoustic fingerprint calibration hook)
  Layer 5: Natural near-field quad stereo field (M1..M4 layout, ITD, crossfeed, roll pan)
  Layer 6: Cinematic mastering chain (35Hz HPF, warm tanh saturation, downward-only
           compressor preserving idle-to-punch contrast, -1.5 dBFS soft true-peak limiter)
"""

from dataclasses import dataclass
import math
import os
import time
import wave
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from bbl_parser import BBLData, parse_bbl

SAMPLE_RATE = 48000
CHANNELS = 2


# ---------------------------------------------------------------------------
# Presets, Styles & Tuning Schema (Single Source of Truth for Backend & UI)
# ---------------------------------------------------------------------------

DRONE_PRESETS: Dict[str, Dict] = {
    "cinewhoop": {
        "label": "2–3.5 寸涵道机（Pavo20 Pro II）",
        "short": "2–3.5 寸涵道机",
        "blades": 3,
        # Real 2" 4S ducted 3-blade mechanical RPM curve under load:
        # Idle ~3,500 RPM (BPF ~175 Hz) -> Hover (m~0.38) ~10,800 RPM (BPF ~540 Hz) -> Full ~18,800 RPM (BPF ~940 Hz)
        "rpm_idle": 3500.0,
        "rpm_max": 18800.0,
        "rpm_curve": 0.72,
        "motor_tau_up": 0.020,
        "motor_tau_down": 0.048,
        "detune": [-0.012, 0.008, -0.005, 0.014],
        "pulse_skew": 0.30,
        "pulse_drive": 1.55,
        # [shaft_1x, shaft_2x, bpf_1x..bpf_6x]
        "harm_base": [0.22, 0.11, 1.00, 0.52, 0.28, 0.15, 0.08, 0.04],
        "harm_load_boost": [0.08, 0.06, 0.00, 0.36, 0.32, 0.24, 0.16, 0.10],
        # Ducted cavity resonance EQ: lush 160-650Hz body + clean 1-3kHz blade presence + silky >4.5kHz roll-off
        "body_eq_hz": [30, 70, 140, 240, 390, 580, 950, 1600, 2800, 4800, 8000, 13000, 20000, 24000],
        "body_eq_db": [-14, -3.0, 2.2, 4.6, 3.0, 3.2, 1.0, 0.8, -1.6, -5.2, -9.8, -14.5, -20.0, -26.0],
        "duct_resonance": 1.0,
        "propwash_band_hz": (110.0, 460.0),
        "propwash_tear_hz": (650.0, 2600.0),
        "blade_air_center_mul": 2.5,
        "esc_freq_mul": 7.0,
    },
    "tinywhoop": {
        "label": "65–75 mm 小圈机（Caddx P18）",
        "short": "65–75 mm 小圈机",
        "blades": 3,
        "rpm_idle": 5600.0,
        "rpm_max": 26500.0,
        "rpm_curve": 0.74,
        "motor_tau_up": 0.014,
        "motor_tau_down": 0.034,
        "detune": [-0.015, 0.010, -0.006, 0.017],
        "pulse_skew": 0.28,
        "pulse_drive": 1.45,
        "harm_base": [0.16, 0.09, 1.00, 0.48, 0.24, 0.13, 0.07, 0.035],
        "harm_load_boost": [0.06, 0.05, 0.00, 0.32, 0.28, 0.20, 0.13, 0.08],
        "body_eq_hz": [30, 90, 180, 340, 580, 960, 1650, 2900, 5000, 8500, 13500, 20000, 24000],
        "body_eq_db": [-18, -7.5, -1.5, 2.4, 3.2, 2.6, 1.0, -1.5, -5.2, -9.8, -15.0, -20.0, -26.0],
        "duct_resonance": 0.80,
        "propwash_band_hz": (150.0, 600.0),
        "propwash_tear_hz": (850.0, 3200.0),
        "blade_air_center_mul": 2.7,
        "esc_freq_mul": 6.5,
    },
    "freestyle": {
        "label": "4–5 寸花飞机",
        "short": "4–5 寸花飞机",
        "blades": 3,
        "rpm_idle": 2300.0,
        "rpm_max": 14000.0,
        "rpm_curve": 0.70,
        "motor_tau_up": 0.024,
        "motor_tau_down": 0.056,
        "detune": [-0.010, 0.008, -0.005, 0.012],
        "pulse_skew": 0.38,
        "pulse_drive": 1.85,
        "harm_base": [0.28, 0.15, 1.00, 0.60, 0.36, 0.21, 0.12, 0.065],
        "harm_load_boost": [0.14, 0.10, 0.00, 0.44, 0.40, 0.30, 0.22, 0.15],
        "body_eq_hz": [30, 65, 130, 220, 380, 640, 1150, 2100, 3600, 6000, 10000, 15000, 24000],
        "body_eq_db": [-10, -0.5, 3.6, 4.4, 2.4, 1.8, 1.4, 1.0, -1.4, -5.5, -10.5, -16.0, -24.0],
        "duct_resonance": 0.35,
        "propwash_band_hz": (80.0, 370.0),
        "propwash_tear_hz": (500.0, 2400.0),
        "blade_air_center_mul": 2.8,
        "esc_freq_mul": 7.5,
    },
}

SOUND_PROFILES: Dict[str, Dict] = {
    "cinematic": {
        "label": "电影耐听（默认）",
        "desc": "压低刺耳高频电调尖啸与乱风噪，突出扎实涵道共鸣、清晰四轴拍频与利落洗桨，出片或叠 BGM 俱佳",
        "defaults": {
            "body_warmth": 0.66,
            "propwash": 0.60,
            "wind_air": 0.46,
            "esc_whine": 0.08,
            "stereo_width": 0.58,
            "loudness_db": 0.0,
        },
        "hf_tilt_db": -1.5,
        "sat_drive": 1.38,
        "target_rms_dbfs": -14.2,
    },
    "realistic": {
        "label": "真实机载（GoPro 感）",
        "desc": "更宽的切风频带与生猛的 4 电机拍频、叶片脉冲与洗桨撕裂，模拟无破音的真实机载麦克风",
        "defaults": {
            "body_warmth": 0.44,
            "propwash": 0.80,
            "wind_air": 0.78,
            "esc_whine": 0.26,
            "stereo_width": 0.68,
            "loudness_db": 0.0,
        },
        "hf_tilt_db": 2.8,
        "sat_drive": 1.58,
        "target_rms_dbfs": -13.6,
    },
    "aggressive": {
        "label": "狂暴花飞冲击",
        "desc": "强化急加速低频推力、凶猛洗桨撕裂瞬态与更宽立体声动态张力",
        "defaults": {
            "body_warmth": 0.74,
            "propwash": 0.94,
            "wind_air": 0.64,
            "esc_whine": 0.20,
            "stereo_width": 0.76,
            "loudness_db": 0.5,
        },
        "hf_tilt_db": 0.8,
        "sat_drive": 1.82,
        "target_rms_dbfs": -13.0,
    },
}

TUNING_META = [
    {"key": "body_warmth", "label": "涵道/机身厚度", "min": 0.0, "max": 1.0, "step": 0.02, "unit": "%"},
    {"key": "propwash", "label": "洗桨撕裂感", "min": 0.0, "max": 1.0, "step": 0.02, "unit": "%"},
    {"key": "wind_air", "label": "切风/空气感", "min": 0.0, "max": 1.0, "step": 0.02, "unit": "%"},
    {"key": "esc_whine", "label": "电调高频细节", "min": 0.0, "max": 1.0, "step": 0.02, "unit": "%"},
    {"key": "stereo_width", "label": "立体声宽度", "min": 0.0, "max": 1.0, "step": 0.02, "unit": "%"},
    {"key": "loudness_db", "label": "输出响度微调", "min": -6.0, "max": 3.0, "step": 0.5, "unit": "dB"},
]


def get_audio_presets_schema() -> Dict:
    return {
        "presets": {k: {"label": v["label"], "short": v["short"]} for k, v in DRONE_PRESETS.items()},
        "styles": {
            k: {"label": v["label"], "desc": v["desc"], "defaults": dict(v["defaults"])}
            for k, v in SOUND_PROFILES.items()
        },
        "tuning_meta": TUNING_META,
    }


def resolve_tuning(style: str, overrides: Optional[Dict[str, float]] = None) -> Tuple[Dict, Dict[str, float]]:
    prof = SOUND_PROFILES.get(style, SOUND_PROFILES["cinematic"])
    t = dict(prof["defaults"])
    if overrides:
        for meta in TUNING_META:
            k = meta["key"]
            if k in overrides and overrides[k] is not None:
                try:
                    val = float(overrides[k])
                    t[k] = max(float(meta["min"]), min(float(meta["max"]), val))
                except (TypeError, ValueError):
                    pass
    return prof, t


# ---------------------------------------------------------------------------
# Flight Telemetry Normalization & Cross-Source O4 Fusion (Layer 0)
# ---------------------------------------------------------------------------

@dataclass
class FlightTelemetry:
    """Uniform 250 Hz physical flight control state driving the 6-layer synth."""
    t_s: np.ndarray
    fs_ctrl: float
    duration_s: float
    motor_norm: np.ndarray          # (M, 4) [0, 1]
    rpm_mech: Optional[np.ndarray]  # (M, 4) optional real mechanical RPM from eRPM
    gyro_dps: np.ndarray            # (M, 3) [roll, pitch, yaw] deg/s
    propwash: np.ndarray            # (M,) [0, 1]
    punch: np.ndarray               # (M,) [0, 1]
    airflow: np.ndarray             # (M,) [0, 1]
    vbat_scale: np.ndarray          # (M,)
    source_kind: str                # "bbl" | "log"
    o4_fused: bool = False


def _smooth_1d(x: np.ndarray, win_samples: int) -> np.ndarray:
    w = max(1, int(win_samples))
    if w <= 1 or len(x) < w:
        return x.copy()
    k = np.ones(w, dtype=np.float64) / float(w)
    pad_l = w // 2
    pad_r = w - 1 - pad_l
    xp = np.pad(x, (pad_l, pad_r), mode="edge")
    return np.convolve(xp, k, mode="valid")


def _asymmetric_smooth(x: np.ndarray, fs: float, tau_up: float, tau_down: float) -> np.ndarray:
    a_up = 1.0 - math.exp(-1.0 / max(1e-4, tau_up * fs))
    a_dn = 1.0 - math.exp(-1.0 / max(1e-4, tau_down * fs))
    out = np.empty_like(x, dtype=np.float64)
    if x.ndim == 1:
        y = float(x[0])
        out[0] = y
        for i in range(1, len(x)):
            v = float(x[i])
            y += (a_up if v > y else a_dn) * (v - y)
            out[i] = y
        return out
    y = x[0].astype(np.float64).copy()
    out[0] = y
    for i in range(1, len(x)):
        v = x[i]
        alpha = np.where(v > y, a_up, a_dn)
        y = y + alpha * (v - y)
        out[i] = y
    return out


def _bandpass_rms_ctrl(x: np.ndarray, fs: float, f_lo: float, f_hi: float, env_win_s: float = 0.07) -> np.ndarray:
    n = len(x)
    if n < 16:
        return np.zeros(n, dtype=np.float64)
    nfft = 1 << int(math.ceil(math.log2(n)))
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    mask = ((freqs >= f_lo) & (freqs <= f_hi)).astype(np.float64)
    x2 = x[:, None] if x.ndim == 1 else x
    energy = np.zeros(n, dtype=np.float64)
    for c in range(x2.shape[1]):
        xc = x2[:, c] - np.mean(x2[:, c])
        bp = np.fft.irfft(np.fft.rfft(xc, nfft) * mask, nfft)[:n]
        energy += bp * bp
    energy /= float(x2.shape[1])
    return np.sqrt(np.maximum(0.0, _smooth_1d(energy, int(round(env_win_s * fs)))))


def telemetry_from_bbl(
    bbl_data: BBLData,
    preset: str = "cinewhoop",
    max_duration_s: Optional[float] = None,
) -> FlightTelemetry:
    cfg = DRONE_PRESETS.get(preset, DRONE_PRESETS["cinewhoop"])
    dur = float(bbl_data.duration_s)
    if max_duration_s is not None and max_duration_s > 0:
        dur = min(dur, float(max_duration_s))
    fs_ctrl = 250.0
    t_grid = np.arange(0.0, dur, 1.0 / fs_ctrl, dtype=np.float64)
    if len(t_grid) < 25:
        raise RuntimeError("黑匣子有效时长过短，无法合成音频")

    m_raw = np.stack([np.interp(t_grid, bbl_data.t_s, bbl_data.motor_norm[:, c]) for c in range(4)], axis=1)
    g_raw = np.stack([np.interp(t_grid, bbl_data.t_s, bbl_data.gyro_dps[:, c]) for c in range(3)], axis=1)

    rpm_mech = None
    if bbl_data.erpm is not None:
        rpm_mech = np.stack([np.interp(t_grid, bbl_data.t_s, bbl_data.erpm[:, c]) for c in range(4)], axis=1)

    m_smooth = _asymmetric_smooth(m_raw, fs_ctrl, cfg["motor_tau_up"], cfg["motor_tau_down"])

    if bbl_data.vbat is not None and len(bbl_data.vbat) > 10:
        vb = np.interp(t_grid, bbl_data.t_s, bbl_data.vbat)
        vb_ref = float(np.percentile(vb, 92))
        if vb_ref > 2.5:
            vbat_scale = _smooth_1d(np.clip((vb / vb_ref) ** 0.75, 0.80, 1.06), int(0.4 * fs_ctrl))
        else:
            vbat_scale = np.ones_like(t_grid)
    else:
        vbat_scale = np.ones_like(t_grid)

    m_mean = np.mean(m_raw, axis=1, keepdims=True)
    m_diff = m_raw - m_mean
    hf_motor = _bandpass_rms_ctrl(m_diff, fs_ctrl, 16.0, 110.0, env_win_s=0.075)
    g_acc = np.linalg.norm(np.gradient(g_raw, 1.0 / fs_ctrl, axis=0), axis=1)
    g_acc_env = _smooth_1d(g_acc, int(0.075 * fs_ctrl))
    m_spread = _smooth_1d(np.std(m_raw, axis=1), int(0.075 * fs_ctrl))
    dthr = np.gradient(np.mean(m_smooth, axis=1), 1.0 / fs_ctrl)
    punch_raw = np.clip(dthr / 2.0, 0.0, 1.0)
    punch = _asymmetric_smooth(punch_raw, fs_ctrl, 0.012, 0.15)

    in_flight = np.clip((np.mean(m_smooth, axis=1) - 0.05) / 0.14, 0.0, 1.0)
    pw_raw = (
        0.48 * np.clip(hf_motor / 0.036, 0.0, 1.4)
        + 0.28 * np.clip(g_acc_env / 750.0, 0.0, 1.4)
        + 0.24 * np.clip(m_spread / 0.12, 0.0, 1.4)
        + 0.30 * punch
    ) * in_flight
    propwash = np.clip(_asymmetric_smooth(pw_raw, fs_ctrl, 0.020, 0.14), 0.0, 1.0)

    tilt_proxy = np.zeros_like(t_grid)
    if bbl_data.quat is not None:
        q = np.stack([np.interp(t_grid, bbl_data.t_s, bbl_data.quat[:, c]) for c in range(4)], axis=1)
        cos_tilt = np.clip(1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1.0, 1.0)
        tilt_proxy = np.clip(np.sqrt(np.maximum(0.0, 1.0 - cos_tilt * cos_tilt)), 0.0, 1.0)
    g_mag = np.linalg.norm(g_raw, axis=1)
    air_raw = (
        0.55 * np.mean(m_smooth, axis=1)
        + 0.25 * tilt_proxy * in_flight
        + 0.20 * np.clip(g_mag / 280.0, 0.0, 1.0) * in_flight
    )
    airflow = np.clip(_asymmetric_smooth(air_raw, fs_ctrl, 0.07, 0.20), 0.0, 1.0)

    return FlightTelemetry(
        t_s=t_grid,
        fs_ctrl=fs_ctrl,
        duration_s=dur,
        motor_norm=m_smooth,
        rpm_mech=rpm_mech,
        gyro_dps=g_raw,
        propwash=propwash,
        punch=punch,
        airflow=airflow,
        vbat_scale=vbat_scale,
        source_kind="bbl",
        o4_fused=False,
    )


def parse_flylog_ext(log_path: str) -> Dict:
    """
    Parse either legacy FPVSound flylog.lua (5 cols: t,thr,yaw,pitch,roll)
    or open-source FPV Audio Mux fpvmux_log.lua (with '# FPVMUX_LOG' header
    and optional telemetry cols: vbat, curr, fm).
    """
    col_names: Optional[List[str]] = None
    rows: List[List[float]] = []
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                low = s.lower()
                if "columns:" in low:
                    cpart = s.split(":", 1)[1].strip()
                    col_names = [c.strip().lower() for c in cpart.split(",") if c.strip()]
                continue
            parts = s.split(",")
            if len(parts) < 5:
                continue
            vals: List[float] = []
            valid_core = True
            for idx, p in enumerate(parts):
                ps = p.strip()
                if ps == "":
                    if idx < 5:
                        valid_core = False
                        break
                    vals.append(float("nan"))
                else:
                    try:
                        vals.append(float(ps))
                    except ValueError:
                        if idx < 5:
                            valid_core = False
                            break
                        vals.append(float("nan"))
            if valid_core:
                rows.append(vals)

    if len(rows) < 20:
        raise RuntimeError("遥控器 .log 文件行数过少或格式异常")

    max_cols = max(len(r) for r in rows)
    padded = [r + [float("nan")] * (max_cols - len(r)) for r in rows]
    arr = np.array(padded, dtype=np.float64)
    t = arr[:, 0]
    dt = np.diff(t)
    if np.any(dt < 0):
        raise RuntimeError("遥控器 .log 时间列出现倒退或重置（非单调递增），请检查日志文件是否损坏")
    if np.any(dt == 0):
        keep = np.concatenate(([True], dt > 0))
        arr = arr[keep]
        t = arr[:, 0]
    if len(t) < 20 or not np.all(np.diff(t) > 0):
        raise RuntimeError("遥控器 .log 有效递增时间点过少或格式异常")

    t = t - t[0]
    res: Dict = {
        "t_s": t,
        "sticks": arr[:, 1:5],
        "vbat": None,
        "curr": None,
        "fm": None,
        "format": "fpvmux_v1" if col_names else "flylog_legacy",
    }

    def _extract_opt(name: str, fallback_idx: int) -> Optional[np.ndarray]:
        idx = -1
        if col_names and name in col_names:
            idx = col_names.index(name)
        elif col_names is None and max_cols > fallback_idx:
            idx = fallback_idx
        if 0 <= idx < arr.shape[1]:
            col = arr[:, idx]
            if np.sum(np.isfinite(col)) >= max(10, int(0.2 * len(col))):
                good = np.isfinite(col)
                if not np.all(good):
                    col = np.interp(t, t[good], col[good])
                return col
        return None

    res["vbat"] = _extract_opt("vbat", 5)
    res["curr"] = _extract_opt("curr", 6)
    res["fm"] = _extract_opt("fm", 7)
    return res


def telemetry_from_flylog(
    log_path: str,
    preset: str = "cinewhoop",
    o4_fusion: Optional[Dict] = None,
    max_duration_s: Optional[float] = None,
) -> FlightTelemetry:
    cfg = DRONE_PRESETS.get(preset, DRONE_PRESETS["cinewhoop"])
    parsed = parse_flylog_ext(log_path)
    t_log = parsed["t_s"]
    sticks = parsed["sticks"]

    dur = float(t_log[-1])
    if max_duration_s is not None and max_duration_s > 0:
        dur = min(dur, float(max_duration_s))
    fs_ctrl = 250.0
    t_grid = np.arange(0.0, dur, 1.0 / fs_ctrl, dtype=np.float64)
    if len(t_grid) < 25:
        raise RuntimeError("遥控器日志有效时长过短，无法合成音频")

    s_interp = np.stack([np.interp(t_grid, t_log, sticks[:, c]) for c in range(4)], axis=1)
    s_smooth = np.stack([_smooth_1d(s_interp[:, c], int(0.032 * fs_ctrl)) for c in range(4)], axis=1)

    thr = np.clip((s_smooth[:, 0] + 1024.0) / 2048.0, 0.0, 1.0)
    yaw = np.clip(s_smooth[:, 1] / 1024.0, -1.0, 1.0)
    pitch = np.clip(s_smooth[:, 2] / 1024.0, -1.0, 1.0)
    roll = np.clip(s_smooth[:, 3] / 1024.0, -1.0, 1.0)

    d_roll = np.clip(np.gradient(roll, 1.0 / fs_ctrl) / 8.0, -0.35, 0.35)
    d_pitch = np.clip(np.gradient(pitch, 1.0 / fs_ctrl) / 8.0, -0.35, 0.35)
    d_yaw = np.clip(np.gradient(yaw, 1.0 / fs_ctrl) / 8.0, -0.30, 0.30)

    in_flight = np.clip((thr - 0.04) / 0.14, 0.0, 1.0)
    r_eff = (0.14 * roll + 0.08 * d_roll) * in_flight
    p_eff = (0.14 * pitch + 0.08 * d_pitch) * in_flight
    y_eff = (0.11 * yaw + 0.05 * d_yaw) * in_flight

    m_virt = np.stack(
        [
            thr - r_eff + p_eff - y_eff,
            thr - r_eff - p_eff + y_eff,
            thr + r_eff + p_eff + y_eff,
            thr + r_eff - p_eff - y_eff,
        ],
        axis=1,
    )

    o4_fused = False
    gyro_dps = np.stack([roll * 320.0, pitch * 320.0, yaw * 240.0], axis=1)
    o4_hf_jitter = np.zeros_like(t_grid)
    o4_acc_env = np.zeros_like(t_grid)

    if o4_fusion and o4_fusion.get("t_o4") is not None and o4_fusion.get("w_o4") is not None:
        t_o4 = np.asarray(o4_fusion["t_o4"], dtype=np.float64)
        w_o4 = np.asarray(o4_fusion["w_o4"], dtype=np.float64)
        off_s = float(o4_fusion.get("offset_s", 0.0))
        t_query = t_grid - off_s
        valid_mask = (t_query >= t_o4[0]) & (t_query <= t_o4[-1])
        if np.mean(valid_mask) >= 0.25 and len(t_o4) > 100:
            o4_fused = True
            w_res = np.stack(
                [np.interp(np.clip(t_query, t_o4[0], t_o4[-1]), t_o4, w_o4[:, c]) for c in range(3)],
                axis=1,
            )
            vm = _smooth_1d(valid_mask.astype(np.float64), int(0.15 * fs_ctrl))
            gyro_dps = w_res * vm[:, None] + gyro_dps * (1.0 - vm[:, None])
            o4_hf_jitter = _bandpass_rms_ctrl(w_res, fs_ctrl, 12.0, 95.0, env_win_s=0.07) * vm
            w_acc = np.linalg.norm(np.gradient(w_res, 1.0 / fs_ctrl, axis=0), axis=1)
            o4_acc_env = _smooth_1d(w_acc, int(0.075 * fs_ctrl)) * vm

            w_hp = w_res - np.stack([_smooth_1d(w_res[:, c], int(0.12 * fs_ctrl)) for c in range(3)], axis=1)
            gx = np.clip(w_hp[:, 0] / 360.0, -0.16, 0.16) * vm * in_flight
            gy = np.clip(w_hp[:, 1] / 360.0, -0.16, 0.16) * vm * in_flight
            gz = np.clip(w_hp[:, 2] / 320.0, -0.12, 0.12) * vm * in_flight
            m_virt[:, 0] += -gx + gy - gz
            m_virt[:, 1] += -gx - gy + gz
            m_virt[:, 2] += gx + gy + gz
            m_virt[:, 3] += gx - gy - gz

    m_virt = np.clip(m_virt, 0.0, 1.0)
    m_smooth = _asymmetric_smooth(m_virt, fs_ctrl, cfg["motor_tau_up"], cfg["motor_tau_down"])

    vbat_scale = np.ones_like(t_grid)
    if parsed.get("vbat") is not None:
        vb = np.interp(t_grid, t_log, parsed["vbat"])
        vb_ref = float(np.percentile(vb, 92))
        if vb_ref > 2.5:
            vbat_scale = _smooth_1d(np.clip((vb / vb_ref) ** 0.75, 0.80, 1.06), int(0.4 * fs_ctrl))

    curr_load = np.zeros_like(t_grid)
    if parsed.get("curr") is not None:
        cr = np.interp(t_grid, t_log, parsed["curr"])
        cr_p95 = max(5.0, float(np.percentile(cr, 95)))
        curr_load = np.clip(cr / cr_p95, 0.0, 1.2)

    dthr = np.gradient(thr, 1.0 / fs_ctrl)
    punch = _asymmetric_smooth(np.clip(dthr / 1.9, 0.0, 1.0), fs_ctrl, 0.012, 0.15)
    stick_activity = np.sqrt(roll * roll + pitch * pitch + 0.7 * yaw * yaw)
    stick_jerk = np.sqrt(d_roll * d_roll + d_pitch * d_pitch + d_yaw * d_yaw)

    if o4_fused:
        pw_raw = (
            0.44 * np.clip(o4_hf_jitter / 15.0, 0.0, 1.4)
            + 0.30 * np.clip(o4_acc_env / 720.0, 0.0, 1.4)
            + 0.28 * punch
            + 0.16 * np.clip(stick_jerk / 0.22, 0.0, 1.0)
            + 0.12 * curr_load
        ) * in_flight
    else:
        pw_raw = (
            0.42 * np.clip(stick_jerk / 0.20, 0.0, 1.3)
            + 0.32 * punch
            + 0.26 * stick_activity
            + 0.15 * curr_load
        ) * in_flight
    propwash = np.clip(_asymmetric_smooth(pw_raw, fs_ctrl, 0.020, 0.15), 0.0, 1.0)

    g_mag = np.linalg.norm(gyro_dps, axis=1)
    air_raw = (
        0.55 * thr
        + 0.25 * np.clip(g_mag / 280.0, 0.0, 1.0) * in_flight
        + 0.20 * np.maximum(stick_activity, curr_load) * in_flight
    )
    airflow = np.clip(_asymmetric_smooth(air_raw, fs_ctrl, 0.07, 0.20), 0.0, 1.0)

    return FlightTelemetry(
        t_s=t_grid,
        fs_ctrl=fs_ctrl,
        duration_s=dur,
        motor_norm=m_smooth,
        rpm_mech=None,
        gyro_dps=gyro_dps,
        propwash=propwash,
        punch=punch,
        airflow=airflow,
        vbat_scale=vbat_scale,
        source_kind="log",
        o4_fused=o4_fused,
    )


# ---------------------------------------------------------------------------
# Fast Pure-NumPy float32 DSP Building Blocks (Zero Python Sample Loops)
# ---------------------------------------------------------------------------

def _upsample_ctrl_f32(arr_ctrl: np.ndarray, n_audio: int) -> np.ndarray:
    """Fast uniform linear upsampling from control grid (len M) to audio grid (len N) in float32."""
    m = len(arr_ctrl)
    if m <= 1:
        return np.full(n_audio, float(arr_ctrl[0]) if m else 0.0, dtype=np.float32)
    pos = np.linspace(0.0, m - 1.0, n_audio, dtype=np.float64)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, m - 1)
    frac = (pos - i0).astype(np.float32)
    a32 = np.asarray(arr_ctrl, dtype=np.float32)
    return a32[i0] * (1.0 - frac) + a32[i1] * frac


def _lowrate_bandlimited_noise_f32(
    rng: np.random.Generator,
    n_audio: int,
    sr_audio: int,
    f_lo: float,
    f_hi: float,
    slope_db_per_oct: float = -2.0,
) -> np.ndarray:
    """Generate <150 Hz bandlimited modulation noise at low rate and upsample to 48 kHz float32."""
    fs_low = max(400.0, f_hi * 4.5)
    n_low = max(64, int(math.ceil(n_audio * fs_low / float(sr_audio))) + 2)
    nfft = 1 << int(math.ceil(math.log2(n_low)))
    w = rng.standard_normal(n_low)
    W = np.fft.rfft(w, nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs_low)
    lo = 1.0 / np.sqrt(1.0 + (f_lo / np.maximum(freqs, 1e-6)) ** 6) if f_lo > 0 else np.ones_like(freqs)
    hi = 1.0 / np.sqrt(1.0 + (freqs / max(f_hi, 1.0)) ** 6)
    slope = np.power(np.maximum(freqs, 4.0) / 30.0, slope_db_per_oct / 6.0206) if slope_db_per_oct != 0.0 else 1.0
    H = lo * hi * slope
    H[0] = 0.0
    y_low = np.fft.irfft(W * H, nfft)[:n_low]
    std = float(np.std(y_low))
    if std > 1e-9:
        y_low /= std
    return _upsample_ctrl_f32(y_low, n_audio)


def _block_fft_filter_f32(x: np.ndarray, sr: int, gain_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """
    Fast zero-phase block Overlap-Add FFT filter in float32 (N=2048, hop=512, 4-phase vectorized).
    """
    is_1d = x.ndim == 1
    x2 = x[:, None] if is_1d else x
    n_samples, n_ch = x2.shape

    nfft = 2048
    hop = 512
    win = np.hanning(nfft).astype(np.float32)
    ola_norm = np.float32(float(np.sum(win * win)) / float(hop))

    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    H = gain_fn(freqs).astype(np.float32)

    pad_l = nfft
    n_frames = (n_samples + pad_l + hop - 1) // hop + 2
    total_len = (n_frames - 1) * hop + nfft
    pad_r = total_len - pad_l - n_samples

    x_pad = np.pad(x2.astype(np.float32, copy=False), ((pad_l, pad_r), (0, 0)), mode="constant")
    out_pad = np.zeros_like(x_pad, dtype=np.float32)

    batch_sz = 512
    ar_nfft = np.arange(nfft)[None, :]
    for c in range(n_ch):
        xc = x_pad[:, c]
        oc = out_pad[:, c]
        for b0 in range(0, n_frames, batch_sz):
            b1 = min(n_frames, b0 + batch_sz)
            starts = (np.arange(b0, b1) * hop)[:, None]
            frames = xc[starts + ar_nfft] * win[None, :]
            recon = np.fft.irfft(np.fft.rfft(frames, axis=1) * H[None, :], n=nfft, axis=1).astype(np.float32) * win[None, :]
            for ph in range(4):
                idxs = np.arange(ph, b1 - b0, 4)
                if len(idxs) == 0:
                    continue
                st0 = (b0 + ph) * hop
                ed0 = st0 + len(idxs) * nfft
                oc[st0:ed0] += recon[idxs].reshape(-1)

    res = out_pad[pad_l : pad_l + n_samples] / ola_norm
    return res[:, 0] if is_1d else res


def _ola_aerodynamic_layers_f32(
    rng: np.random.Generator,
    n_samples: int,
    sr: int,
    bpf_ctrl: np.ndarray,
    load_ctrl: np.ndarray,
    pw_ctrl: np.ndarray,
    punch_ctrl: np.ndarray,
    air_ctrl: np.ndarray,
    cfg: Dict,
    tun: Dict[str, float],
    blade_chop_env: np.ndarray,
) -> np.ndarray:
    """
    Unified single-pass float32 4-phase vectorized OLA spectral synthesizer for ALL broadband
    aerodynamic layers simultaneously (Layer 2 Blade-Tip Air + Layer 3 Dual-Band Propwash +
    Punch Thump + Forward Wind Rush). Eliminates 4 separate multi-million-sample FFT passes!
    """
    nfft = 1024
    hop = 256  # 4-phase exact COLA
    win = np.hanning(nfft).astype(np.float32)
    ola_norm = np.float32(float(np.sum(win * win)) / float(hop))

    pad_l = nfft
    n_frames = (n_samples + pad_l + hop - 1) // hop + 2
    total_len = (n_frames - 1) * hop + nfft
    pad_r = total_len - pad_l - n_samples

    # Generate correlated stereo broadband source in float32 (healthy ~0.78 base correlation)
    sw = float(tun["stereo_width"])
    side_mix = np.float32(0.18 + 0.28 * sw)
    mid_mix = np.float32(math.sqrt(max(0.1, 1.0 - float(side_mix) ** 2)))
    n_mid = rng.standard_normal(total_len, dtype=np.float32)
    n_s1 = rng.standard_normal(total_len, dtype=np.float32)
    n_s2 = rng.standard_normal(total_len, dtype=np.float32)
    src_L = n_mid * mid_mix + n_s1 * side_mix
    src_R = n_mid * mid_mix + n_s2 * side_mix

    # Separate lightly-correlated turbulence noise for propwash flutter
    pw_mid = rng.standard_normal(total_len, dtype=np.float32)
    pw_s = rng.standard_normal(total_len, dtype=np.float32)
    pw_src_L = pw_mid * np.float32(0.86) + pw_s * np.float32(0.26 * sw)
    pw_src_R = pw_mid * np.float32(0.86) - pw_s * np.float32(0.26 * sw)

    # Frame-level control curves
    frame_centers = np.arange(n_frames) * hop + (nfft // 2) - pad_l
    ctrl_pos = np.clip(frame_centers / max(1.0, float(n_samples - 1)), 0.0, 1.0) * (len(bpf_ctrl) - 1)
    ctrl_idx = np.arange(len(bpf_ctrl), dtype=np.float64)
    f_bpf = np.interp(ctrl_pos, ctrl_idx, bpf_ctrl).astype(np.float32)
    f_load = np.interp(ctrl_pos, ctrl_idx, load_ctrl).astype(np.float32)
    f_pw = np.interp(ctrl_pos, ctrl_idx, pw_ctrl).astype(np.float32)
    f_punch = np.interp(ctrl_pos, ctrl_idx, punch_ctrl).astype(np.float32)
    f_air = np.interp(ctrl_pos, ctrl_idx, air_ctrl).astype(np.float32)

    freqs = np.fft.rfftfreq(nfft, 1.0 / sr).astype(np.float32)
    log_f = np.log2(np.maximum(freqs, np.float32(20.0)))

    # Static propwash & wind spectral masks (computed once on 513 bins!)
    pw_lo, pw_hi = cfg["propwash_band_hz"]
    tear_lo, tear_hi = cfg["propwash_tear_hz"]
    H_pw_low = (
        (1.0 / np.sqrt(1.0 + (pw_lo / np.maximum(freqs, 1.0)) ** 6))
        * (1.0 / np.sqrt(1.0 + (freqs / pw_hi) ** 6))
        * np.power(np.maximum(freqs, 30.0) / 300.0, -1.8 / 6.0206)
    ).astype(np.float32)
    H_pw_tear = (
        (1.0 / np.sqrt(1.0 + (tear_lo / np.maximum(freqs, 1.0)) ** 6))
        * (1.0 / np.sqrt(1.0 + (freqs / tear_hi) ** 6))
        * np.power(np.maximum(freqs, 100.0) / 1000.0, -1.5 / 6.0206)
    ).astype(np.float32)
    H_thump = (
        (1.0 / np.sqrt(1.0 + (75.0 / np.maximum(freqs, 1.0)) ** 6))
        * (1.0 / np.sqrt(1.0 + (freqs / 220.0) ** 6))
    ).astype(np.float32)
    H_wind = (
        (1.0 / np.sqrt(1.0 + (160.0 / np.maximum(freqs, 1.0)) ** 6))
        * (1.0 / np.sqrt(1.0 + (freqs / 3600.0) ** 6))
        * np.power(np.maximum(freqs, 40.0) / 500.0, -4.0 / 6.0206)
    ).astype(np.float32)
    for h in (H_pw_low, H_pw_tear, H_thump, H_wind):
        h[0] = 0.0
        # Normalize RMS gain per mask so mixing weights are predictable
        nrm = float(np.sqrt(np.mean(h * h)))
        if nrm > 1e-6:
            h /= np.float32(nrm)

    edges = (
        (1.0 / np.sqrt(1.0 + (95.0 / np.maximum(freqs, 1.0)) ** 4))
        * (1.0 / np.sqrt(1.0 + (freqs / 11500.0) ** 4))
    ).astype(np.float32)
    edges[0] = 0.0

    # Low-rate fast chaotic vortex-ring flutter envelopes (24..88 Hz) for propwash L/R
    flut_L = np.clip(
        0.42 + 0.98 * np.abs(_lowrate_bandlimited_noise_f32(rng, n_samples, sr, 24.0, 90.0, -1.0)),
        0.10,
        2.5,
    ).astype(np.float32)
    flut_R = np.clip(
        0.42 + 0.98 * np.abs(_lowrate_bandlimited_noise_f32(rng, n_samples, sr, 22.0, 84.0, -1.0)),
        0.10,
        2.5,
    ).astype(np.float32)

    out_blade = np.zeros((total_len, 2), dtype=np.float32)
    out_pw = np.zeros((total_len, 2), dtype=np.float32)
    out_wind = np.zeros((total_len, 2), dtype=np.float32)

    center_mul = np.float32(cfg["blade_air_center_mul"])
    duct_res = np.float32(cfg["duct_resonance"])
    pw_gain = np.float32(0.10 + 0.56 * float(tun["propwash"]))
    tear_gain = np.float32(0.06 + 0.34 * float(tun["propwash"]))
    punch_gain = np.float32(0.14 + 0.28 * float(tun["body_warmth"]))
    wind_gain = np.float32(0.025 + 0.14 * float(tun["wind_air"]))

    batch_sz = 512
    ar_nfft = np.arange(nfft)[None, :]
    for b0 in range(0, n_frames, batch_sz):
        b1 = min(n_frames, b0 + batch_sz)
        starts = (np.arange(b0, b1) * hop)[:, None]
        idx_mat = starts + ar_nfft

        bpf_b = np.maximum(f_bpf[b0:b1], np.float32(110.0))[:, None]
        load_b = f_load[b0:b1][:, None]
        pw_b = f_pw[b0:b1][:, None]
        punch_b = f_punch[b0:b1][:, None]
        air_b = f_air[b0:b1][:, None]

        # Dynamic blade trailing-edge spectrum:
        # Clean & organic duct idle breeze; blossoms crisply under high load & propwash!
        c1 = np.log2(np.clip(bpf_b * np.float32(0.82), np.float32(125.0), np.float32(1100.0)))
        g1 = (np.float32(0.36) + np.float32(0.42) * duct_res + np.float32(0.65) * pw_b) * np.exp(
            np.float32(-0.5) * ((log_f[None, :] - c1) / np.float32(0.65)) ** 2
        )

        c2 = np.log2(np.clip(bpf_b * center_mul, np.float32(600.0), np.float32(4200.0)))
        g2 = (np.float32(0.30) + np.float32(0.84) * (load_b * load_b) + np.float32(0.56) * pw_b) * np.exp(
            np.float32(-0.5) * ((log_f[None, :] - c2) / np.float32(0.76)) ** 2
        )

        c3 = np.log2(np.clip(bpf_b * np.float32(6.4), np.float32(2300.0), np.float32(8000.0)))
        g3 = (np.float32(0.14) + np.float32(0.34) * (load_b * load_b) + np.float32(0.22) * pw_b) * np.exp(
            np.float32(-0.5) * ((log_f[None, :] - c3) / np.float32(0.74)) ** 2
        )

        H_blade = (g1 + g2 + g3) * edges[None, :]

        # Combined propwash + punch spectral filter per frame
        H_pwp = (
            (pw_b * pw_gain) * H_pw_low[None, :]
            + (pw_b * tear_gain) * H_pw_tear[None, :]
            + (punch_b * punch_gain) * H_thump[None, :]
        )
        H_w = (np.power(np.maximum(air_b, np.float32(0.0)), np.float32(1.45)) * wind_gain) * H_wind[None, :]

        for ch, (s_arr, p_arr) in enumerate(((src_L, pw_src_L), (src_R, pw_src_R))):
            fr_s = np.fft.rfft(s_arr[idx_mat] * win[None, :], axis=1)
            fr_p = np.fft.rfft(p_arr[idx_mat] * win[None, :], axis=1)

            rec_blade = np.fft.irfft(fr_s * H_blade, n=nfft, axis=1).astype(np.float32) * win[None, :]
            rec_wind = np.fft.irfft(fr_s * H_w, n=nfft, axis=1).astype(np.float32) * win[None, :]
            rec_pw = np.fft.irfft(fr_p * H_pwp, n=nfft, axis=1).astype(np.float32) * win[None, :]

            ob = out_blade[:, ch]
            ow = out_wind[:, ch]
            op = out_pw[:, ch]
            for ph in range(4):
                idxs = np.arange(ph, b1 - b0, 4)
                if len(idxs) == 0:
                    continue
                st0 = (b0 + ph) * hop
                ed0 = st0 + len(idxs) * nfft
                ob[st0:ed0] += rec_blade[idxs].reshape(-1)
                ow[st0:ed0] += rec_wind[idxs].reshape(-1)
                op[st0:ed0] += rec_pw[idxs].reshape(-1)

    blade_air = out_blade[pad_l : pad_l + n_samples] / ola_norm
    pw_layer = out_pw[pad_l : pad_l + n_samples] / ola_norm
    wind_layer = out_wind[pad_l : pad_l + n_samples] / ola_norm

    # Dynamic coupling: blade-air stays clean & tight at idle/hover, swells crisply on climb & chop!
    load_s = _upsample_ctrl_f32(load_ctrl, n_samples)
    pw_s = _upsample_ctrl_f32(pw_ctrl, n_samples)
    air_chop = np.float32(0.56) + np.float32(1.05) * blade_chop_env
    # Smooth idle floor keeps gentle duct air breath at idle without hissy rush
    air_gate = np.clip((load_s - np.float32(0.02)) / np.float32(0.18), np.float32(0.28), np.float32(1.0))
    air_env = (np.float32(0.09) + np.float32(0.91) * np.power(np.maximum(load_s, np.float32(0.0)), np.float32(0.88)) + np.float32(0.45) * pw_s) * air_gate * air_chop
    blade_air *= (air_env * np.float32(0.24 + 0.42 * float(tun["wind_air"])))[:, None]

    # Apply chaotic vortex-ring flutter modulation to propwash layer
    pw_layer[:, 0] *= flut_L
    pw_layer[:, 1] *= flut_R

    return blade_air + pw_layer + wind_layer


def _build_body_eq_curve(
    freqs: np.ndarray,
    cfg: Dict,
    prof: Dict,
    tuning: Dict[str, float],
    fingerprint: Optional[Dict] = None,
) -> np.ndarray:
    hz_pts = np.asarray(cfg["body_eq_hz"], dtype=np.float64)
    db_pts = np.asarray(cfg["body_eq_db"], dtype=np.float64)
    log_f = np.log2(np.maximum(freqs, 20.0))
    db = np.interp(log_f, np.log2(hz_pts), db_pts)

    warm_delta = (tuning["body_warmth"] - 0.5) * 2.0
    warm_bell = np.exp(-0.5 * ((log_f - math.log2(250.0)) / 0.85) ** 2)
    harsh_dip = np.exp(-0.5 * ((log_f - math.log2(4600.0)) / 0.85) ** 2)
    db = db + warm_delta * (3.2 * warm_bell - 2.2 * harsh_dip)

    hf_tilt = float(prof.get("hf_tilt_db", 0.0))
    tilt_shape = np.clip((log_f - math.log2(1600.0)) / 2.2, 0.0, 1.4)
    db = db + hf_tilt * tilt_shape

    if fingerprint and fingerprint.get("freqs_hz") and fingerprint.get("gain_db"):
        fp_hz = np.asarray(fingerprint["freqs_hz"], dtype=np.float64)
        fp_db = np.asarray(fingerprint["gain_db"], dtype=np.float64)
        fp_str = float(fingerprint.get("strength", 0.7))
        if len(fp_hz) >= 4 and len(fp_hz) == len(fp_db):
            fp_interp = np.interp(log_f, np.log2(np.maximum(fp_hz, 20.0)), fp_db)
            db = db + fp_str * np.clip(fp_interp, -12.0, 12.0)

    hpf = 1.0 / np.sqrt(1.0 + (35.0 / np.maximum(freqs, 1e-6)) ** 6)
    lpf = 1.0 / np.sqrt(1.0 + (freqs / 17500.0) ** 6)
    gain = np.power(10.0, db / 20.0) * hpf * lpf
    gain[0] = 0.0
    return gain


def extract_acoustic_fingerprint(wav_path: str, n_bands: int = 24) -> Dict:
    """Extension hook: extract log-frequency spectral envelope from a real onboard recording WAV."""
    with wave.open(wav_path, "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        nf = wf.getnframes()
        raw = np.frombuffer(wf.readframes(nf), dtype=np.int16).astype(np.float64) / 32768.0
    mono = np.mean(raw.reshape(-1, ch), axis=1)
    nfft = 4096
    hop = 2048
    win = np.hanning(nfft)
    nwin = max(1, (len(mono) - nfft) // hop)
    psd = np.zeros(nfft // 2 + 1, dtype=np.float64)
    for i in range(nwin):
        seg = mono[i * hop : i * hop + nfft] * win
        psd += np.abs(np.fft.rfft(seg)) ** 2
    psd /= float(nwin)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    edges = np.geomspace(50.0, min(16000.0, sr * 0.45), n_bands + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    band_db = []
    for f0, f1 in zip(edges[:-1], edges[1:]):
        m = (freqs >= f0) & (freqs < f1)
        val = float(np.mean(psd[m])) if np.any(m) else 1e-12
        band_db.append(10.0 * math.log10(max(val, 1e-15)))
    arr_db = np.array(band_db, dtype=np.float64)
    arr_db -= float(np.median(arr_db))
    return {
        "freqs_hz": [round(float(x), 1) for x in centers],
        "gain_db": [round(float(x), 2) for x in np.clip(arr_db, -12.0, 12.0)],
        "strength": 0.65,
    }


def _apply_fractional_delay_f32(sig: np.ndarray, delay_samples: float) -> np.ndarray:
    if delay_samples <= 0.0:
        return sig
    d_int = int(math.floor(delay_samples))
    frac = np.float32(delay_samples - d_int)
    out = np.zeros_like(sig, dtype=np.float32)
    if d_int < len(sig):
        out[d_int:] = sig[: len(sig) - d_int] * (np.float32(1.0) - frac)
    if d_int + 1 < len(sig):
        out[d_int + 1 :] += sig[: len(sig) - d_int - 1] * frac
    return out


def _cinematic_master_chain_f32(
    stereo: np.ndarray,
    sr: int,
    sat_drive: float,
    target_rms_dbfs: float,
    loudness_db: float,
) -> Tuple[np.ndarray, Dict]:
    env_hop = sr // 200  # 5 ms blocks
    n_blocks = max(1, len(stereo) // env_hop)
    trimmed0 = stereo[: n_blocks * env_hop].reshape(n_blocks, env_hop, 2)
    blk_rms0 = np.sqrt(np.mean(trimmed0 * trimmed0, axis=(1, 2), dtype=np.float64) + 1e-12)
    active_rms = float(np.percentile(blk_rms0, 70))
    if active_rms < 1e-9:
        return np.zeros_like(stereo, dtype=np.float32), {
            "rms_dbfs": -99.0,
            "peak_dbfs": -99.0,
            "crest_db": 0.0,
            "stereo_corr": 1.0,
        }

    x = stereo * np.float32(0.20 / active_rms)

    # 1) Mild warm analog saturation
    drive = max(0.8, float(sat_drive))
    x = np.tanh(np.float32(drive) * x) / np.float32(math.tanh(drive))

    # 2) Downward-only gentle compressor (preserves quiet idle contrast, tames full-throttle peaks)
    trimmed = x[: n_blocks * env_hop].reshape(n_blocks, env_hop, 2)
    blk_rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2), dtype=np.float64) + 1e-12)
    env = _asymmetric_smooth(blk_rms, 200.0, 0.012, 0.150)

    thresh = 0.20
    ratio = 2.5
    gain_blk = np.ones_like(env)
    above = env > thresh
    gain_blk[above] = np.power(env[above] / thresh, (1.0 / ratio) - 1.0)
    gain_blk = np.clip(gain_blk, 0.30, 1.00)
    gain_full = _upsample_ctrl_f32(gain_blk, len(x))
    x *= gain_full[:, None]

    # 3) Target RMS calibration
    desired_rms = 10.0 ** ((target_rms_dbfs + loudness_db) / 20.0)
    post_rms = float(np.sqrt(np.mean(x * x, dtype=np.float64)))
    x *= np.float32(desired_rms / max(post_rms, 1e-9))

    # 4) Transparent soft peak limiter ceiling at -1.5 dBFS
    ceiling = np.float32(10.0 ** (-1.5 / 20.0))
    knee = np.float32(float(ceiling) * 0.76)
    abs_x = np.abs(x)
    over = abs_x > knee
    if np.any(over):
        excess = (abs_x[over] - knee) / np.float32(max(1e-6, float(ceiling - knee)))
        shaped = knee + (ceiling - knee) * np.tanh(excess)
        x[over] = np.sign(x[over]) * shaped
    np.clip(x, -ceiling, ceiling, out=x)

    # 5) 12 ms click-free edge fades
    fade_n = min(int(0.012 * sr), len(x) // 4)
    if fade_n > 1:
        ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n)))).astype(np.float32)
        x[:fade_n] *= ramp[:, None]
        x[-fade_n:] *= ramp[::-1, None]

    f_rms = float(np.sqrt(np.mean(x * x, dtype=np.float64)))
    f_peak = float(np.max(np.abs(x)))
    corr = float(np.corrcoef(x[:, 0].astype(np.float64), x[:, 1].astype(np.float64))[0, 1]) if len(x) > 100 else 1.0
    metrics = {
        "rms_dbfs": round(20.0 * math.log10(max(f_rms, 1e-12)), 2),
        "peak_dbfs": round(20.0 * math.log10(max(f_peak, 1e-12)), 2),
        "crest_db": round(20.0 * math.log10(max(f_peak, 1e-12) / max(f_rms, 1e-12)), 2),
        "stereo_corr": round(corr, 3),
    }
    return x, metrics


# ---------------------------------------------------------------------------
# Core 6-Layer Synthesizer (Fast float32 + Chebyshev Harmonics)
# ---------------------------------------------------------------------------

def synthesize_telemetry_to_wav(
    tele: FlightTelemetry,
    out_wav_path: str,
    preset: str = "cinewhoop",
    style: str = "cinematic",
    tuning: Optional[Dict[str, float]] = None,
    fingerprint: Optional[Dict] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict:
    def emit(msg: str):
        if log_cb:
            log_cb(msg)

    t0 = time.perf_counter()
    cfg = DRONE_PRESETS.get(preset, DRONE_PRESETS["cinewhoop"])
    prof, tun = resolve_tuning(style, tuning)

    sr = SAMPLE_RATE
    n_samples = int(round(tele.duration_s * sr))
    if n_samples < sr // 4:
        raise RuntimeError("有效飞行时长过短（<0.25s），无法合成音频")

    seed = int((tele.duration_s * 1000.0 + float(np.sum(tele.motor_norm[:10])) * 997.0) % (2**31 - 1))
    rng = np.random.default_rng(seed)

    blades = float(cfg["blades"])
    rpm_idle = float(cfg["rpm_idle"])
    rpm_max = float(cfg["rpm_max"])
    rpm_curve = float(cfg["rpm_curve"])
    detune = cfg["detune"]
    h_base = cfg["harm_base"]
    h_boost = cfg["harm_load_boost"]
    p_skew = float(cfg["pulse_skew"])
    p_drive = float(cfg["pulse_drive"])
    esc_mul = float(cfg["esc_freq_mul"])
    esc_gain = float(tun["esc_whine"])
    pw_knob = float(tun["propwash"])
    sw = float(tun["stereo_width"])

    # -----------------------------------------------------------------------
    # Layer 1: 4 Independent Motors — Chebyshev Aerodynamic Blade-Strut Pulses
    # -----------------------------------------------------------------------
    pan_amt = 0.14 + 0.34 * sw
    motor_pans = [+pan_amt, +pan_amt * 0.85, -pan_amt, -pan_amt * 0.85]

    tonal_L = np.zeros(n_samples, dtype=np.float32)
    tonal_R = np.zeros(n_samples, dtype=np.float32)
    esc_L = np.zeros(n_samples, dtype=np.float32)
    esc_R = np.zeros(n_samples, dtype=np.float32)
    blade_chop_env = np.zeros(n_samples, dtype=np.float32)

    bpf_ctrl_avg = np.zeros(len(tele.t_s), dtype=np.float64)
    load_ctrl_avg = np.mean(tele.motor_norm, axis=1)

    two_pi_over_sr = 2.0 * math.pi / float(sr)

    for m_idx in range(4):
        m_ctrl = np.clip(tele.motor_norm[:, m_idx], 0.0, 1.0)
        if tele.rpm_mech is not None:
            rpm_c = np.maximum(rpm_idle * 0.65, tele.rpm_mech[:, m_idx])
        else:
            rpm_c = (rpm_idle + (rpm_max - rpm_idle) * np.power(m_ctrl, rpm_curve)) * tele.vbat_scale
        rpm_c = rpm_c * (1.0 + detune[m_idx])
        bpf_ctrl_avg += (rpm_c * blades / 60.0) * 0.25

        # Precompute expensive power curves at 250 Hz control rate before upsampling!
        jitter_c = 0.0078 + 0.0056 * m_ctrl + 0.022 * tele.propwash * (0.35 + 0.85 * pw_knob)
        am_depth_c = 0.11 + 0.22 * tele.propwash * pw_knob
        amp_base_c = 0.095 + 0.905 * np.power(m_ctrl, 0.78) + 0.18 * tele.punch
        load_nl_c = np.power(m_ctrl, 0.82) + 0.32 * tele.punch + 0.24 * tele.propwash
        slap_gain_c = (0.16 + 0.40 * load_nl_c) * np.clip((m_ctrl - 0.02) / 0.14, 0.20, 1.0)
        skew_c = p_skew * (0.50 + 0.70 * load_nl_c)
        drive_c = p_drive * (0.65 + 0.55 * load_nl_c)

        shaft_hz_s = _upsample_ctrl_f32(rpm_c / 60.0, n_samples)
        jitter_s = _upsample_ctrl_f32(jitter_c, n_samples)
        am_depth_s = _upsample_ctrl_f32(am_depth_c, n_samples)
        amp_base_s = _upsample_ctrl_f32(amp_base_c, n_samples)
        load_nl_s = _upsample_ctrl_f32(load_nl_c, n_samples)
        slap_gain_s = _upsample_ctrl_f32(slap_gain_c, n_samples)
        skew_s = _upsample_ctrl_f32(skew_c, n_samples)
        drive_s = _upsample_ctrl_f32(drive_c, n_samples)

        # Low-rate aerodynamic FM/AM organic turbulence
        fm_turb = _lowrate_bandlimited_noise_f32(rng, n_samples, sr, 9.0, 105.0, slope_db_per_oct=-1.8)
        am_turb = _lowrate_bandlimited_noise_f32(rng, n_samples, sr, 7.0, 80.0, slope_db_per_oct=-1.5)

        inst_shaft = shaft_hz_s * (np.float32(1.0) + jitter_s * fm_turb)

        # Accumulate phase in float64 for drift-free long-flight precision, wrap cleanly to float32
        phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
        phase_shaft64 = phi0 + np.cumsum(inst_shaft.astype(np.float64) * two_pi_over_sr)
        phase_shaft = np.mod(phase_shaft64, 2.0 * math.pi).astype(np.float32)
        phase_bpf = np.mod(phase_shaft64 * blades, 2.0 * math.pi).astype(np.float32)
        del phase_shaft64

        # Shaft 1x & 2x via single sin/cos pair
        ss1 = np.sin(phase_shaft)
        cs1 = np.cos(phase_shaft)
        ss2 = np.float32(2.0) * ss1 * cs1

        # Phase-skewed aerodynamic blade pulse + Chebyshev 1x..6x harmonic recurrence!
        warped = phase_bpf + skew_s * np.sin(phase_bpf)
        s1 = np.sin(warped)
        c1 = np.cos(warped)
        s2 = np.float32(2.0) * s1 * c1
        c2 = np.float32(2.0) * c1 * c1 - np.float32(1.0)
        s3 = s2 * c1 + c2 * s1
        c3 = c2 * c1 - s2 * s1
        s4 = np.float32(2.0) * s2 * c2
        c4 = np.float32(2.0) * c2 * c2 - np.float32(1.0)
        s5 = s4 * c1 + c4 * s1
        s6 = np.float32(2.0) * s3 * c3

        blade_pulse = np.tanh(drive_s * s1)
        pos_c = np.maximum(np.float32(0.0), c1)
        pos_c2 = pos_c * pos_c
        strut_slap = pos_c2 * pos_c2 - np.float32(0.1875)

        sig = (
            (np.float32(h_base[0]) + np.float32(h_boost[0]) * load_nl_s) * ss1
            + (np.float32(h_base[1]) + np.float32(h_boost[1]) * load_nl_s) * ss2
            + (np.float32(h_base[2]) + np.float32(h_boost[2]) * load_nl_s) * blade_pulse
            + (np.float32(h_base[3]) + np.float32(h_boost[3]) * load_nl_s) * s2
            + (np.float32(h_base[4]) + np.float32(h_boost[4]) * load_nl_s) * s3
            + (np.float32(h_base[5]) + np.float32(h_boost[5]) * load_nl_s) * s4
            + (np.float32(h_base[6]) + np.float32(h_boost[6]) * load_nl_s) * s5
            + (np.float32(h_base[7]) + np.float32(h_boost[7]) * load_nl_s) * s6
            + slap_gain_s * strut_slap
        )
        am_mod = np.clip(np.float32(1.0) + am_depth_s * am_turb, np.float32(0.45), np.float32(1.65))
        sig *= amp_base_s * am_mod

        # Blade chop envelope for Layer 2
        chop_h = np.float32(0.5) + np.float32(0.5) * c1
        blade_chop_env += np.float32(0.25) * (chop_h * chop_h)

        pan = motor_pans[m_idx]
        ang = (pan + 1.0) * (math.pi * 0.25)
        gL = np.float32(math.cos(ang))
        gR = np.float32(math.sin(ang))
        itd_samples = abs(pan) * 15.0
        if pan >= 0:
            tonal_L += _apply_fractional_delay_f32(sig * gL, itd_samples)
            tonal_R += sig * gR
        else:
            tonal_L += sig * gL
            tonal_R += _apply_fractional_delay_f32(sig * gR, itd_samples)

        if esc_gain > 0.005:
            esc_env_s = _upsample_ctrl_f32(0.08 + 0.92 * np.power(m_ctrl, 0.85), n_samples)
            pe = phase_shaft * np.float32(esc_mul)
            se1 = np.sin(pe)
            se2 = np.float32(2.0) * se1 * np.cos(pe)
            esc_sig = (np.float32(0.65) * se1 + np.float32(0.35) * se2) * esc_env_s
            esc_L += esc_sig * gL
            esc_R += esc_sig * gR

    tonal = np.stack([tonal_L, tonal_R], axis=1) * np.float32(0.30)
    esc_layer = np.stack([esc_L, esc_R], axis=1) * np.float32(0.030 * esc_gain)

    # -----------------------------------------------------------------------
    # Layer 2 & 3: Unified OLA Blade-Tip Air + Dual-Band Propwash + Wind Rush
    # -----------------------------------------------------------------------
    aero_mix = _ola_aerodynamic_layers_f32(
        rng,
        n_samples,
        sr,
        bpf_ctrl_avg,
        load_ctrl_avg,
        tele.propwash,
        tele.punch,
        tele.airflow,
        cfg,
        tun,
        blade_chop_env,
    )

    mix = tonal + aero_mix + esc_layer

    # -----------------------------------------------------------------------
    # Layer 4: Acoustic Duct/Frame Body Resonance H_body(f) (+ Fingerprint Hook)
    # -----------------------------------------------------------------------
    mix = _block_fft_filter_f32(
        mix,
        sr,
        lambda freqs: _build_body_eq_curve(freqs, cfg, prof, tun, fingerprint=fingerprint),
    )

    # -----------------------------------------------------------------------
    # Layer 5: Natural Near-Field Stereo Shift + Airframe Micro-Reflections
    # -----------------------------------------------------------------------
    shift_c = np.clip((tele.gyro_dps[:, 0] * 0.7 + tele.gyro_dps[:, 2] * 0.3) / 620.0, -0.22, 0.22) * sw
    shift_s = _upsample_ctrl_f32(shift_c, n_samples)
    mid = np.float32(0.5) * (mix[:, 0] + mix[:, 1])
    side = np.float32(0.5) * (mix[:, 0] - mix[:, 1]) * np.float32(0.35 + 0.85 * sw)
    stereo_L = mid * (np.float32(1.0) - np.float32(0.35) * shift_s) + side
    stereo_R = mid * (np.float32(1.0) + np.float32(0.35) * shift_s) - side

    refl_L = np.float32(0.09) * _apply_fractional_delay_f32(stereo_R, 0.0018 * sr) + np.float32(0.045) * _apply_fractional_delay_f32(stereo_L, 0.0034 * sr)
    refl_R = np.float32(0.09) * _apply_fractional_delay_f32(stereo_L, 0.0021 * sr) + np.float32(0.045) * _apply_fractional_delay_f32(stereo_R, 0.0037 * sr)
    stereo = np.stack([stereo_L + refl_L, stereo_R + refl_R], axis=1)

    # -----------------------------------------------------------------------
    # Layer 6: Cinematic Mastering Chain
    # -----------------------------------------------------------------------
    mastered, metrics = _cinematic_master_chain_f32(
        stereo,
        sr,
        sat_drive=float(prof["sat_drive"]),
        target_rms_dbfs=float(prof["target_rms_dbfs"]),
        loudness_db=float(tun["loudness_db"]),
    )

    # Write lossless 48 kHz / 16-bit Stereo PCM WAV (with tiny TPDF dither)
    dither = (
        rng.uniform(-0.5, 0.5, size=mastered.shape).astype(np.float32)
        + rng.uniform(-0.5, 0.5, size=mastered.shape).astype(np.float32)
    ) * np.float32(1.0 / 32768.0)
    pcm16 = np.clip(np.round((mastered + dither) * np.float32(32767.0)), -32768, 32767).astype(np.int16)

    os.makedirs(os.path.dirname(os.path.abspath(out_wav_path)), exist_ok=True)
    tmp_wav = out_wav_path + ".writing.wav"
    try:
        with wave.open(tmp_wav, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        os.replace(tmp_wav, out_wav_path)
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
    fusion_tag = " + O4 2000Hz 陀螺仪融合" if tele.o4_fused else ""
    emit(
        f"本地物理引擎合成完成 [{cfg['short']} · {prof['label']}{fusion_tag}] "
        f"48kHz 立体声 {tele.duration_s:.2f}s | RMS {metrics['rms_dbfs']} dBFS | 峰值 {metrics['peak_dbfs']} dBFS | 耗时 {elapsed_ms/1000:.2f}s"
    )
    return {
        "wav_path": out_wav_path,
        "sample_rate": sr,
        "channels": CHANNELS,
        "duration_s": round(tele.duration_s, 3),
        "render_ms": elapsed_ms,
        "preset": preset,
        "style": style,
        "o4_fused": tele.o4_fused,
        "metrics": metrics,
    }


def synthesize_from_bbl(
    bbl_path: str,
    out_wav_path: str,
    preset: str = "cinewhoop",
    style: str = "cinematic",
    tuning: Optional[Dict[str, float]] = None,
    fingerprint: Optional[Dict] = None,
    bbl_data: Optional[BBLData] = None,
    max_duration_s: Optional[float] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict:
    if bbl_data is None:
        if log_cb:
            log_cb(f"正在原生解码黑匣子 {os.path.basename(bbl_path)}...")
        bbl_data = parse_bbl(bbl_path)
    tele = telemetry_from_bbl(bbl_data, preset=preset, max_duration_s=max_duration_s)
    return synthesize_telemetry_to_wav(
        tele,
        out_wav_path,
        preset=preset,
        style=style,
        tuning=tuning,
        fingerprint=fingerprint,
        log_cb=log_cb,
    )


def synthesize_from_flylog(
    log_path: str,
    out_wav_path: str,
    preset: str = "cinewhoop",
    style: str = "cinematic",
    tuning: Optional[Dict[str, float]] = None,
    fingerprint: Optional[Dict] = None,
    o4_fusion: Optional[Dict] = None,
    max_duration_s: Optional[float] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict:
    if log_cb:
        tag = "（启用 O4 2000Hz 陀螺仪跨源融合）" if o4_fusion else ""
        log_cb(f"正在解析遥控器日志 {os.path.basename(log_path)}{tag}...")
    tele = telemetry_from_flylog(log_path, preset=preset, o4_fusion=o4_fusion, max_duration_s=max_duration_s)
    return synthesize_telemetry_to_wav(
        tele,
        out_wav_path,
        preset=preset,
        style=style,
        tuning=tuning,
        fingerprint=fingerprint,
        log_cb=log_cb,
    )
