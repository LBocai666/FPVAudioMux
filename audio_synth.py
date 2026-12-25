"""
Pure-NumPy v4 physically-grounded FPV quadcopter audio synthesis engine
("Clean Cinematic Engine" — Resonant Aero-Propeller Comb + Organic Blade Pulse).

Generates 48 kHz / 16-bit Stereo lossless WAV directly from Betaflight .bbl
or EdgeTX .log (+ optional aligned DJI O4 2000 Hz gyro fusion), requiring zero
external websites, zero browser automation, and zero dependencies beyond NumPy.

v4.2 Acoustic Architecture (Built for Video Creation & Musical Pairing):
  Layer 0: Unified FlightTelemetry (real physical RPM curves, gated propwash, active-clip finder)
  Layer 1A (Aero-Resonant Hero): 4 independent cyclostationary turbulence sources sculpted by
           real-time per-motor BPF harmonic resonator combs (1x..6x BPF, Q~10..15) — creates
           authentic physical spinning-prop air tone with crystal pitch tracking & zero synth beep
  Layer 1B (Crisp Blade Core): Subtle, softly phase-broadened 4-motor blade-pass harmonic pulses
           that lock pitch clarity and mechanical crispness (controlled by motor_crispness)
  Layer 2 (Accent, 0% capable): High-passed (>800 Hz) silky RPM-tracking blade-tip air rush
           that stays invisible at idle/hover and blooms cleanly on high-speed flight
  Layer 3 (Gated Accent, 0% capable): Threshold-gated vortex-ring propwash flutter & crisp
           punch transient — dead silent during smooth hover, snappy on hard turns & dives
  Layer 4: Acoustic body contour + dedicated 2.2-6.5 kHz de-harshness sculptor for
           long-listen comfort and seamless BGM mixing (+ real-drone fingerprint hook)
  Layer 5: Natural near-field quad stereo field (M1..M4 + subtle roll/yaw motion pan)
  Layer 6: Throttle-breathing dynamic envelope + transparent -1.5 dBFS soft limiter
"""

from dataclasses import dataclass
import hashlib
import math
import os
import time
import wave
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from bbl_parser import BBLData, parse_bbl

SAMPLE_RATE = 48000
CHANNELS = 2
_GAUSS_Q_FACTOR = 2.0 * math.sqrt(math.log(2.0))  # 1.665109222 -> standard -3 dB Gaussian FWHM Q


# ---------------------------------------------------------------------------
# Presets, 4 Video-Creator Styles & 9-Slider Tuning Schema (Single Source of Truth)
# ---------------------------------------------------------------------------

DRONE_PRESETS: Dict[str, Dict] = {
    "cinewhoop": {
        "label": "2–3.5 寸涵道机（Pavo20 Pro II）",
        "short": "2–3.5 寸涵道机",
        "blades": 3,
        # Calibrated 2" 4S ducted 3-blade aerodynamic sweep:
        # Idle ~4,800 RPM (BPF ~240 Hz) -> Hover (m~0.38) ~13,000 RPM (BPF ~650 Hz)
        # Climb (m~0.60) ~18,000 RPM (BPF ~900 Hz) -> Full ~26,500 RPM (BPF ~1,325 Hz)
        "rpm_idle": 4800.0,
        "rpm_max": 26500.0,
        "rpm_curve": 0.94,
        "motor_tau_up": 0.013,
        "motor_tau_down": 0.035,
        "detune": [-0.008, 0.006, -0.004, 0.009],
        # Resonant Aero-Comb harmonic weights [shaft(1/blades), 1x, 2x, 3x, 4x, 5x, 6x BPF]
        "comb_weights": [0.16, 1.00, 0.68, 0.42, 0.25, 0.14, 0.075],
        # Standard -3 dB Gaussian Q (converted from v4 sigma=fc/12.0 -> Q_3dB = 12.0 / 1.6651 = 7.20)
        "comb_q": 7.20,
        # Subtle crisp blade core weights [shaft_1x, bpf_1x, bpf_2x, bpf_3x, bpf_4x, bpf_5x]
        "pulse_weights": [0.06, 0.72, 0.56, 0.30, 0.15, 0.07],
        # Clean ducted acoustic body contour
        "body_eq_hz": [35, 80, 160, 260, 440, 780, 1400, 2400, 4200, 7500, 12500, 20000, 24000],
        "body_eq_db": [-16, -5.5, 0.2, 2.4, 1.6, 1.2, 0.6, -0.8, -2.4, -5.2, -9.5, -15.0, -21.0],
        "body_center_hz": 265.0,
        "pw_band_hz": (300.0, 2200.0),
        "punch_band_hz": (110.0, 260.0),
        "air_hpf_hz": 850.0,
        "air_center_mul": 3.0,
    },
    "tinywhoop": {
        "label": "65–75 mm 小圈机（Caddx P18）",
        "short": "65–75 mm 小圈机",
        "blades": 3,
        # Agile 1S 65-75mm high-KV RPM:
        # Idle ~6,800 RPM (BPF ~340 Hz) -> Hover ~16,800 RPM (BPF ~840 Hz) -> Full ~33,000 RPM
        "rpm_idle": 6800.0,
        "rpm_max": 33000.0,
        "rpm_curve": 0.96,
        "motor_tau_up": 0.011,
        "motor_tau_down": 0.028,
        "detune": [-0.010, 0.007, -0.005, 0.011],
        "comb_weights": [0.10, 1.00, 0.62, 0.36, 0.20, 0.11, 0.055],
        "comb_q": 7.80,
        "pulse_weights": [0.04, 0.70, 0.52, 0.26, 0.12, 0.05],
        "body_eq_hz": [35, 100, 200, 360, 650, 1150, 2000, 3400, 5600, 9000, 14000, 20000, 24000],
        "body_eq_db": [-20, -9.5, -3.0, 1.2, 1.8, 1.4, 0.6, -1.2, -3.2, -6.5, -11.0, -16.5, -22.0],
        "body_center_hz": 360.0,
        "pw_band_hz": (400.0, 2600.0),
        "punch_band_hz": (150.0, 320.0),
        "air_hpf_hz": 1050.0,
        "air_center_mul": 3.1,
    },
    "freestyle": {
        "label": "4–5 寸花飞机",
        "short": "4–5 寸花飞机",
        "blades": 3,
        # Authoritative 5" 6S prop sweep:
        # Idle ~3,200 RPM (BPF ~160 Hz) -> Hover ~9,800 RPM (BPF ~490 Hz) -> Full ~20,500 RPM
        "rpm_idle": 3200.0,
        "rpm_max": 20500.0,
        "rpm_curve": 0.92,
        "motor_tau_up": 0.017,
        "motor_tau_down": 0.044,
        "detune": [-0.007, 0.005, -0.0035, 0.0075],
        "comb_weights": [0.22, 1.00, 0.76, 0.50, 0.32, 0.18, 0.10],
        "comb_q": 6.30,
        "pulse_weights": [0.09, 0.74, 0.60, 0.34, 0.18, 0.09],
        "body_eq_hz": [30, 70, 140, 220, 400, 740, 1350, 2400, 4200, 7500, 12500, 20000, 24000],
        "body_eq_db": [-12, -2.5, 2.2, 3.2, 1.8, 1.2, 0.8, -0.6, -2.2, -5.5, -10.0, -15.5, -22.0],
        "body_center_hz": 210.0,
        "pw_band_hz": (220.0, 2000.0),
        "punch_band_hz": (90.0, 220.0),
        "air_hpf_hz": 720.0,
        "air_center_mul": 3.2,
    },
}

SOUND_PROFILES: Dict[str, Dict] = {
    "cinematic": {
        "label": "电影引擎（默认）",
        "desc": "以真实灵动的高转速桨叶共鸣为主角，只点缀轻盈丝滑切风与干脆洗桨，耐听且极易贴合 BGM 剪辑",
        "defaults": {
            "pitch_scale": 1.00,
            "motor_crispness": 0.50,
            "body_thickness": 0.38,
            "air_whoosh": 0.22,
            "propwash_rip": 0.38,
            "deharsh": 0.62,
            "dynamic_breath": 0.68,
            "stereo_width": 0.58,
            "loudness_db": 0.0,
        },
        "target_rms_dbfs": -16.1,
        "pulse_rel_db": -7.4,
        "comb_q_scale": 1.00,
    },
    "bgm_bed": {
        "label": "BGM 氛围打底",
        "desc": "专为配乐剪辑设计：强柔化 2.2–6.5 kHz 人声/旋律冲突区、清瘦低频让位鼓点、轻柔中频让位，默认降音量做电影速度感铺底",
        "defaults": {
            "pitch_scale": 0.98,
            "motor_crispness": 0.28,
            "body_thickness": 0.20,
            "air_whoosh": 0.18,
            "propwash_rip": 0.24,
            "deharsh": 0.84,
            "dynamic_breath": 0.74,
            "stereo_width": 0.50,
            "loudness_db": -4.0,
        },
        "target_rms_dbfs": -16.5,
        "pulse_rel_db": -10.6,
        "comb_q_scale": 0.86,
        "bgm_mid_center_hz": 720.0,
        "bgm_mid_width_oct": 0.76,
        "bgm_mid_cut_db": -2.4,
    },
    "realistic": {
        "label": "真实机载（GoPro 感）",
        "desc": "更清亮生猛的 4 电机微差拍频、更明显的切风速度感与洗桨撕裂瞬态，还原无破音的高清机载实拍感",
        "defaults": {
            "pitch_scale": 1.04,
            "motor_crispness": 0.76,
            "body_thickness": 0.46,
            "air_whoosh": 0.50,
            "propwash_rip": 0.72,
            "deharsh": 0.24,
            "dynamic_breath": 0.64,
            "stereo_width": 0.68,
            "loudness_db": 0.0,
        },
        "target_rms_dbfs": -15.4,
        "pulse_rel_db": -4.6,
        "comb_q_scale": 1.04,
    },
    "pure": {
        "label": "极简纯净跟手",
        "desc": "极低风噪与洗桨干扰、油门音高响应干净利落，适合偏爱超纯净马达线条感的飞手或快速 AB 对比",
        "defaults": {
            "pitch_scale": 1.02,
            "motor_crispness": 0.64,
            "body_thickness": 0.26,
            "air_whoosh": 0.04,
            "propwash_rip": 0.12,
            "deharsh": 0.46,
            "dynamic_breath": 0.70,
            "stereo_width": 0.48,
            "loudness_db": 0.0,
        },
        "target_rms_dbfs": -16.1,
        "pulse_rel_db": -5.6,
        "comb_q_scale": 1.05,
    },
}

TUNING_META: List[Dict] = [
    {
        "key": "pitch_scale",
        "label": "音高 / 转速倍率",
        "min": 0.66,
        "max": 1.46,
        "step": 0.02,
        "unit": "x",
        "what": "整体拉高或压低四只电机与螺旋桨的基准音调。",
        "left_right": "往左拉（<1.0×）：声音更低沉稳重，像大寸机；往右拉（>1.0×）：更轻盈高亢，像高 KV 敏捷小飞机。",
        "tip": "觉得声音发闷像大风扇时往右拉到 1.05×–1.20×；觉得太尖细时往左压到 0.85×–0.95×。",
    },
    {
        "key": "motor_crispness",
        "label": "电机音色清脆度",
        "min": 0.0,
        "max": 1.0,
        "step": 0.02,
        "unit": "%",
        "what": "控制螺旋桨气动共鸣与清脆机械谐波之间的质感平衡。",
        "left_right": "往左拉：更偏柔和丝滑的空气涡轮感；往右拉：桨叶切音与油门线条更清脆犀利、抓耳跟手。",
        "tip": "叠人声或抒情 BGM 建议 25%–45%；想突出穿越机酷炫引擎线条和推油爽感建议 50%–75%。",
    },
    {
        "key": "body_thickness",
        "label": "机身 / 低频厚度",
        "min": 0.0,
        "max": 1.0,
        "step": 0.02,
        "unit": "%",
        "what": "调节 160–440 Hz 机身与涵道腔体共鸣带来的厚实力量感。",
        "left_right": "往左拉：声音更清瘦轻快、彻底不闷；往右拉：中低频更饱满扎实、有大马力推背感。",
        "tip": "视频要配重鼓点/电音 BGM 时拉低到 15%–30% 避免低频打架；裸声出片 35%–55% 最自然。",
    },
    {
        "key": "air_whoosh",
        "label": "切风 / 空气感",
        "min": 0.0,
        "max": 1.0,
        "step": 0.02,
        "unit": "%",
        "what": "桨叶高速扫过空气时的丝滑高频风声（已做高通去浑浊，怠速几乎不响）。",
        "left_right": "拉到 0%：彻底零风噪，极致纯净引擎声；往右拉：增强高速冲刺的速度感与真实机载空气感。",
        "tip": "讨厌沙沙风声可直接降到 0%–20%；拍贴地穿行或俯冲时调到 25%–50% 很有临场感。",
    },
    {
        "key": "propwash_rip",
        "label": "洗桨 / 急转撕裂",
        "min": 0.0,
        "max": 1.0,
        "step": 0.02,
        "unit": "%",
        "what": "急转弯、俯冲拉起或急刹切入乱流时的“哒哒/唰”撕裂冲击（平稳飞行自动静默不误触发）。",
        "left_right": "拉到 0%：全程顺滑丝绸感；往右拉：急转弯和急拉油门的动作冲击力更生猛抓耳。",
        "tip": "平稳航拍或室内运镜建议 15%–35%；花飞翻滚、急弯甩尾调到 50%–75% 特别带感。",
    },
    {
        "key": "deharsh",
        "label": "高频去刺耳柔化",
        "min": 0.0,
        "max": 1.0,
        "step": 0.02,
        "unit": "%",
        "what": "专门柔化 2.2–6.5 kHz 最容易刮耳朵、听久发累的高频尖啸区。",
        "left_right": "往左拉：保留更多生猛明亮的高频细节（贴近 GoPro 直出）；往右拉：越温润丝滑、越久听不累。",
        "tip": "强烈建议出片保持 50%–70%；要叠 BGM 音乐或长时间播放拉到 75%–90% 瞬间顺耳高级。",
    },
    {
        "key": "dynamic_breath",
        "label": "油门呼吸反差",
        "min": 0.0,
        "max": 1.0,
        "step": 0.02,
        "unit": "%",
        "what": "控制怠速/收油门时的安静程度，与猛推油门爆发瞬间的音量落差。",
        "left_right": "往左拉：全程音量更平稳均匀；往右拉：收油门瞬间安静干净，一推油门爆发感十足。",
        "tip": "视频创作推荐 60%–80%，能完美放大俯冲收油→拉升爆发的电影节奏与画面呼吸感。",
    },
    {
        "key": "stereo_width",
        "label": "立体声宽度",
        "min": 0.0,
        "max": 1.0,
        "step": 0.02,
        "unit": "%",
        "what": "控制四只电机的左右声场开合度，以及翻滚/转向时的轻微声像流动。",
        "left_right": "拉到 0%：居中凝聚的单声道感；往右拉：左右声场更开阔，转向翻滚更有空间包裹感。",
        "tip": "手机外放与耳机兼顾推荐 45%–65%；不建议盲目拉满 100%，适中立体声最扎实不发虚。",
    },
    {
        "key": "loudness_db",
        "label": "输出响度微调",
        "min": -12.0,
        "max": 3.0,
        "step": 0.5,
        "unit": "dB",
        "what": "整体调大或调小最终合成音轨的输出音量（内置防爆音保护）。",
        "left_right": "往左拉（负 dB）：声音变轻，把主舞台让给配乐；往右拉（正 dB）：更饱满响亮。",
        "tip": "裸声成片保持 0 dB 左右；如果打算剪辑时直接铺 BGM，提前降到 -4 到 -8 dB 超级省事。",
    },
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
# Active Flight Window Finder (For Fast 20s Preview)
# ---------------------------------------------------------------------------

def find_active_flight_start(
    t_s: np.ndarray,
    throttle_01: np.ndarray,
    clip_duration_s: float = 20.0,
    gap_intervals: Optional[List[Tuple[float, float]]] = None,
) -> float:
    """
    Automatically pick an informative preview start time (seconds) that skips dead
    on-ground idle and recording pause gaps while capturing takeoff/hover/climb contrast.
    """
    if len(t_s) < 20:
        return 0.0
    t0_ref = float(t_s[0])
    total_dur = float(t_s[-1] - t0_ref)
    clip_d = float(clip_duration_s)
    if total_dur <= clip_d + 1.0:
        return 0.0

    fs_scan = 10.0
    t_grid = np.arange(0.0, total_dur, 1.0 / fs_scan, dtype=np.float64)
    thr = np.interp(t_grid, t_s - t0_ref, np.clip(throttle_01, 0.0, 1.0))
    win_n = max(10, int(round(clip_d * fs_scan)))
    if len(thr) <= win_n:
        return 0.0

    valid_grid = np.ones(len(t_grid), dtype=bool)
    if gap_intervals:
        for gs, ge in gap_intervals:
            if float(ge) - float(gs) > 0.15:
                valid_grid[(t_grid > float(gs) - t0_ref) & (t_grid < float(ge) - t0_ref)] = False
        thr[~valid_grid] = 0.0

    air_idxs = np.where(valid_grid & (thr > 0.22))[0]
    first_air_s = float(air_idxs[0] / fs_scan) if len(air_idxs) else 0.0

    step = 5  # 0.5 s
    best_clean_score = -1e9
    best_clean_start: Optional[float] = None
    best_fallback_score = -1e9
    best_fallback_start = max(0.0, first_air_s - 0.8)
    max_i = len(thr) - win_n

    dthr = np.abs(np.diff(thr, prepend=thr[0])) * fs_scan
    if gap_intervals:
        dthr[~valid_grid] = 0.0

    for i in range(0, max_i + 1, step):
        vseg = valid_grid[i : i + win_n]
        valid_frac = float(np.mean(vseg))
        if valid_frac < 0.20:
            continue
        seg = thr[i : i + win_n]
        dseg = dthr[i : i + win_n]
        air_frac = float(np.mean(vseg & (seg > 0.16)))
        valid_vals = seg[vseg]
        p95 = float(np.percentile(valid_vals, 95))
        p15 = float(np.percentile(valid_vals, 15))
        dyn_span = p95 - p15
        activity = float(np.std(valid_vals)) + 0.35 * float(np.mean(dseg[vseg]))
        t_cand = i / fs_scan
        early_bonus = 0.14 * math.exp(-max(0.0, t_cand - first_air_s) / 22.0)
        lead_idle_pen = 0.25 if (first_air_s - t_cand) > 2.0 else 0.0
        base_score = 0.65 * air_frac + 1.35 * dyn_span + 1.10 * activity + early_bonus - lead_idle_pen

        if valid_frac >= 0.995 and air_frac >= 0.45:
            if base_score > best_clean_score:
                best_clean_score = base_score
                best_clean_start = t_cand

        fb_score = base_score + 2.5 * valid_frac
        if fb_score > best_fallback_score:
            best_fallback_score = fb_score
            best_fallback_start = t_cand

    best_start = best_clean_start if best_clean_start is not None else best_fallback_start

    if abs(best_start - first_air_s) < 1.2 and first_air_s > 0.6:
        cand_shift = max(0.0, first_air_s - 0.6)
        i_shift = int(round(cand_shift * fs_scan))
        if best_clean_start is None or (
            i_shift + win_n <= len(valid_grid) and float(np.mean(valid_grid[i_shift : i_shift + win_n])) >= 0.995
        ):
            best_start = cand_shift

    best_start = min(best_start, max(0.0, total_dur - clip_d))
    return round(float(best_start), 2)


# ---------------------------------------------------------------------------
# Flight Telemetry Normalization & Cross-Source O4 Fusion (Layer 0)
# ---------------------------------------------------------------------------

@dataclass
class FlightTelemetry:
    """Uniform 250 Hz physical flight control state driving the v4.5 synth."""
    t_s: np.ndarray
    fs_ctrl: float
    duration_s: float
    motor_norm: np.ndarray          # (M, 4) [0, 1]
    rpm_mech: Optional[np.ndarray]  # (M, 4) optional real mechanical RPM from eRPM
    gyro_dps: np.ndarray            # (M, 3) [roll, pitch, yaw] deg/s
    propwash: np.ndarray            # (M,) [0, 1] gated propwash intensity
    punch: np.ndarray               # (M,) [0, 1] positive throttle punch transient
    airflow: np.ndarray             # (M,) [0, 1] forward/maneuver air velocity proxy
    vbat_scale: np.ndarray          # (M,)
    source_kind: str                # "bbl" | "log"
    o4_fused: bool = False
    trim_lead_s: float = 0.0
    trim_dur_s: Optional[float] = None
    trim_lead_n: int = 0
    trim_len_n: Optional[int] = None
    valid_mask: Optional[np.ndarray] = None  # (M,) float64 [0,1], 0 inside recording pause gaps
    gap_intervals: Optional[List[Tuple[float, float]]] = None
    ref_load_full: float = 0.42     # Full-log active-flight reference motor load (shared by preview & full render)
    stable_seed: int = 1337         # Stable log-derived seed independent of window/tuning


@dataclass
class MasteringContext:
    """Full-log shared mastering & layer-balance calibration context (ensures preview == full render)."""
    ref_load: float
    pulse_mix_gain: float
    pre_ref_rms: float
    post_comp_ref_rms: float
    measured_pulse_rel_db: float


MAX_SYNTH_DURATION_S = 1800.0  # 30 min guard against corrupted timestamp OOM
MAX_FLYLOG_COLS = 32


def _build_valid_mask_for_gaps(
    t_abs: np.ndarray,
    gap_intervals: Optional[List[Tuple[float, float]]],
    fade_s: float = 0.04,
) -> np.ndarray:
    mask = np.ones(len(t_abs), dtype=np.float64)
    if not gap_intervals:
        return mask
    for gs, ge in gap_intervals:
        if ge - gs <= 0.15:
            continue
        inner = (t_abs > gs + fade_s) & (t_abs < ge - fade_s)
        mask[inner] = 0.0
        left = (t_abs >= gs) & (t_abs <= gs + fade_s)
        if np.any(left):
            mask[left] = np.minimum(mask[left], np.clip(1.0 - (t_abs[left] - gs) / max(fade_s, 1e-4), 0.0, 1.0))
        right = (t_abs >= ge - fade_s) & (t_abs <= ge)
        if np.any(right):
            mask[right] = np.minimum(mask[right], np.clip((t_abs[right] - (ge - fade_s)) / max(fade_s, 1e-4), 0.0, 1.0))
    return mask


def _smooth_1d(x: np.ndarray, win_samples: int) -> np.ndarray:
    w = max(1, int(win_samples))
    if w <= 1 or len(x) < w:
        return x.copy()
    k = np.ones(w, dtype=np.float64) / float(w)
    pad_l = w // 2
    pad_r = w - 1 - pad_l
    xp = np.pad(x, (pad_l, pad_r), mode="edge")
    return np.convolve(xp, k, mode="valid")


def _fft_zero_phase_fir_1d(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Apply symmetric odd-length FIR filter h to 1D array x with exact zero phase (edge-padded)."""
    n = len(x)
    m = len(h)
    half = m // 2
    if n <= 1 or m <= 1:
        return x.copy()
    xp = np.pad(x, (half, half), mode="edge")
    if n <= 2048 or m <= 33:
        return np.convolve(xp, h, mode="valid")[:n]
    nfft = 1 << int(math.ceil(math.log2(len(xp) + m - 1)))
    y = np.fft.irfft(np.fft.rfft(xp, nfft) * np.fft.rfft(h, nfft), nfft)
    return y[m - 1 : m - 1 + n]


def resample_antialiased(
    t_src: np.ndarray,
    y_src: np.ndarray,
    t_dst: np.ndarray,
    fs_dst: float,
    cutoff_hz: Optional[float] = None,
    taps: Optional[int] = None,
) -> np.ndarray:
    """
    Anti-aliased zero-phase resampling from possibly non-uniform high-rate signal (t_src, y_src)
    onto target timestamps t_dst at rate fs_dst, using a pure-NumPy Kaiser-windowed sinc FIR.
    Prevents high-frequency frame vibration (200-500 Hz) from aliasing into 14-95 Hz propwash band.
    """
    t_s = np.asarray(t_src, dtype=np.float64)
    y_arr = np.asarray(y_src, dtype=np.float64)
    t_d = np.asarray(t_dst, dtype=np.float64)
    is_1d = y_arr.ndim == 1
    y2 = y_arr[:, None] if is_1d else y_arr

    if len(t_s) < 4 or len(t_d) == 0:
        out = np.stack([np.interp(t_d, t_s, y2[:, c]) for c in range(y2.shape[1])], axis=1)
        return out[:, 0] if is_1d else out

    dts = np.diff(t_s)
    valid_dts = dts[(dts > 1e-6) & (dts < 0.05)]
    med_dt = float(np.median(valid_dts)) if len(valid_dts) else float(np.median(dts[dts > 0]))
    fs_src = (1.0 / med_dt) if med_dt > 1e-6 else float(fs_dst)

    fc = float(cutoff_hz) if (cutoff_hz is not None and cutoff_hz > 0) else (0.43 * float(fs_dst))
    # Only apply anti-aliasing FIR when source Nyquist meaningfully exceeds cutoff
    if fs_src <= max(fs_dst * 1.15, fc * 2.15):
        out = np.stack([np.interp(t_d, t_s, y2[:, c]) for c in range(y2.shape[1])], axis=1)
        return out[:, 0] if is_1d else out

    fs_work = min(max(fs_src, fs_dst * 2.0), 2500.0)
    if taps is None:
        # Transition width ~0.18*fc -> Kaiser(beta=8.0) achieves >75 dB stopband attenuation
        auto_taps = int(round(5.5 * fs_work / max(fc, 10.0))) | 1
        k_len = max(129, min(513, auto_taps))
    else:
        k_len = max(31, int(taps) | 1)

    pad_s = max(0.20, (k_len / fs_work) * 1.5)
    t_lo = max(float(t_s[0]), float(np.min(t_d)) - pad_s)
    t_hi = min(float(t_s[-1]), float(np.max(t_d)) + pad_s)
    if t_hi <= t_lo + (4.0 / fs_work):
        out = np.stack([np.interp(t_d, t_s, y2[:, c]) for c in range(y2.shape[1])], axis=1)
        return out[:, 0] if is_1d else out

    # Slice relevant source interval for speed on preview clips
    i0 = max(0, int(np.searchsorted(t_s, t_lo, side="left")) - 2)
    i1 = min(len(t_s), int(np.searchsorted(t_s, t_hi, side="right")) + 2)
    t_sub = t_s[i0:i1]
    y_sub = y2[i0:i1]

    t_uni = np.arange(t_lo, t_hi + 0.5 / fs_work, 1.0 / fs_work, dtype=np.float64)
    n_idx = np.arange(k_len, dtype=np.float64) - 0.5 * (k_len - 1)
    h = (2.0 * fc / fs_work) * np.sinc(2.0 * fc / fs_work * n_idx)
    h *= np.kaiser(k_len, 8.0)
    h /= np.sum(h)

    out_cols = []
    for c in range(y2.shape[1]):
        u = np.interp(t_uni, t_sub, y_sub[:, c])
        u_filt = _fft_zero_phase_fir_1d(u, h)
        out_cols.append(np.interp(t_d, t_uni, u_filt))
    out = np.stack(out_cols, axis=1)
    return out[:, 0] if is_1d else out


def fit_o4_to_body_rotation(
    w_o4: np.ndarray,
    ref_body: np.ndarray,
    normalize_axes: bool = True,
) -> Tuple[np.ndarray, float]:
    """
    Fit a proper 3x3 orthogonal rotation matrix R (det=+1) mapping O4 IMU frame to
    Betaflight body frame [Roll (+right), Pitch (+nose-down), Yaw (+left/CCW)]:
        W_body = W_o4 @ R
    When fitting against sticks (different per-axis gain), normalize_axes=True strips
    rate gains before orthogonal Procrustes SVD and evaluates directional confidence.
    Returns (R, confidence in [0, 1]).
    """
    A = np.asarray(w_o4, dtype=np.float64)
    B = np.asarray(ref_body, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape != B.shape or A.shape[1] != 3 or len(A) < 40:
        return np.eye(3, dtype=np.float64), 0.0

    A0 = A - np.mean(A, axis=0, keepdims=True)
    B0 = B - np.mean(B, axis=0, keepdims=True)

    if normalize_axes:
        # Robust per-axis scaling so stick rates do not distort the rotation matrix
        a_norm = float(np.sqrt(np.mean(np.sum(A0 * A0, axis=1))))
        if a_norm < 1e-6:
            return np.eye(3, dtype=np.float64), 0.0
        A_fit = A0 / a_norm

        b_std = np.std(B0, axis=0)
        active_axes = b_std > max(1e-4, 0.08 * float(np.max(b_std)))
        if int(np.sum(active_axes)) < 2:
            # Need at least 2 excited body axes to determine unique 3D rotation
            return np.eye(3, dtype=np.float64), 0.0
        b_scale = np.where(active_axes, b_std, 1.0)
        B_fit = np.where(active_axes[None, :], B0 / b_scale[None, :], 0.0)
    else:
        A_fit = A0
        B_fit = B0
        active_axes = np.std(B0, axis=0) > 1e-4

    # First-pass Procrustes SVD (proper rotation det=+1)
    H = A_fit.T @ B_fit
    U, svals, Vt = np.linalg.svd(H)
    D = np.eye(3, dtype=np.float64)
    if float(np.linalg.det(U @ Vt)) < 0.0:
        D[-1, -1] = -1.0
    R = U @ D @ Vt

    # Iterative refinement for stick-to-gyro fitting: re-estimate per-axis linear rate gains
    # using current R, then re-solve orthogonal Procrustes with gain-matched body rates
    if normalize_axes:
        for _ in range(3):
            pred = A0 @ R
            B_matched = np.zeros_like(B0)
            for c in range(3):
                if not active_axes[c]:
                    continue
                denom = float(np.dot(B0[:, c], B0[:, c]))
                if denom > 1e-12:
                    g_c = max(0.0, float(np.dot(pred[:, c], B0[:, c]) / denom))
                    B_matched[:, c] = B0[:, c] * g_c
            if float(np.linalg.norm(B_matched)) < 1e-9:
                break
            H = A0.T @ B_matched
            U, svals, Vt = np.linalg.svd(H)
            D = np.eye(3, dtype=np.float64)
            if float(np.linalg.det(U @ Vt)) < 0.0:
                D[-1, -1] = -1.0
            R = U @ D @ Vt

    # Evaluate directional correlation on active axes
    rot_A = A0 @ R
    corrs = []
    for c in range(3):
        if not active_axes[c]:
            continue
        na = float(np.linalg.norm(rot_A[:, c]))
        nb = float(np.linalg.norm(B0[:, c]))
        if na > 1e-9 and nb > 1e-9:
            corrs.append(float(np.dot(rot_A[:, c], B0[:, c]) / (na * nb)))
    if len(corrs) < 2:
        return np.eye(3, dtype=np.float64), 0.0

    mean_r = float(np.mean(corrs))
    min_r = float(np.min(corrs))
    # Reject ill-conditioned or flipped fits; smoothly ramp confidence
    if min_r < 0.25 or mean_r < 0.45:
        return np.eye(3, dtype=np.float64), 0.0
    conf = float(np.clip((mean_r - 0.40) / 0.40, 0.0, 1.0))
    return R, conf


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


def _bandpass_rms_ctrl(x: np.ndarray, fs: float, f_lo: float, f_hi: float, env_win_s: float = 0.065) -> np.ndarray:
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


def _soft_gate_propwash(pw_raw: np.ndarray, threshold: float = 0.25, power: float = 1.35) -> np.ndarray:
    above = np.maximum(0.0, pw_raw - threshold) / max(1e-4, 1.0 - threshold)
    return np.clip(np.power(above, power), 0.0, 1.0)


def _compute_full_ref_load(
    t_s: np.ndarray,
    motor_mean_full: np.ndarray,
    gap_intervals: Optional[List[Tuple[float, float]]] = None,
) -> float:
    """
    Compute full-log active-flight reference throttle load (72nd percentile of airborne flight).
    Shared by both 20s previews and full renders so preview loudness matches the final export
    and pure-idle previews are never artificially boosted.
    """
    if len(motor_mean_full) < 10:
        return 0.42
    valid = np.isfinite(motor_mean_full)
    if gap_intervals:
        for gs, ge in gap_intervals:
            valid &= ~((t_s > gs) & (t_s < ge))
    active = valid & (motor_mean_full > 0.14)
    if int(np.sum(active)) >= max(10, int(0.02 * len(motor_mean_full))):
        ref = float(np.percentile(motor_mean_full[active], 72))
        return float(np.clip(ref, 0.24, 0.85))
    # Pure-idle or ground-only log: anchor to standard hover reference so idle stays realistically quiet
    return 0.40


def _compute_stable_log_seed(source_kind: str, t_s: np.ndarray, core_arr: np.ndarray) -> int:
    """Deterministic log identity seed decoupled from preview window start/length and tuning sliders."""
    h = hashlib.sha256()
    h.update(source_kind.encode("ascii"))
    n = len(t_s)
    h.update(f"|{n}|{round(float(t_s[-1]), 3) if n else 0.0}".encode("ascii"))
    if n > 0:
        idx = np.linspace(0, n - 1, min(64, n), dtype=np.int64)
        sample = np.round(np.asarray(core_arr[idx], dtype=np.float64), 4)
        h.update(sample.tobytes())
    return int.from_bytes(h.digest()[:4], "little") & 0x7FFFFFFF


def _compute_window_slice(
    full_dur: float,
    start_s: Optional[float],
    clip_duration_s: Optional[float],
    max_duration_s: Optional[float],
    sr: int = SAMPLE_RATE,
) -> Tuple[float, float, int, Optional[int], float]:
    """
    Compute buffered render window and exact integer sample trim indices.
    Returns (buf_start_s, buf_end_s, trim_lead_n, trim_len_n, exact_dur_s).
    """
    total_n = max(1, int(round(full_dur * sr)))
    st_s = max(0.0, float(start_s)) if start_s is not None else 0.0
    start_n = int(round(st_s * sr))
    if start_n >= total_n - int(round(0.3 * sr)):
        start_n = max(0, total_n - int(round(1.0 * sr)))

    req_d = clip_duration_s if (clip_duration_s is not None and clip_duration_s > 0) else max_duration_s
    if req_d is not None and req_d > 0:
        req_n = max(int(round(0.3 * sr)), int(round(float(req_d) * sr)))
        end_n = min(total_n, start_n + req_n)
    else:
        end_n = total_n

    exact_n = max(int(round(0.3 * sr)), end_n - start_n)
    exact_dur = exact_n / float(sr)

    if start_n == 0 and end_n >= total_n:
        return 0.0, full_dur, 0, total_n, exact_dur

    buf_start_n = max(0, start_n - int(round(0.60 * sr)))
    buf_end_n = min(total_n, end_n + int(round(0.30 * sr)))
    trim_lead_n = start_n - buf_start_n
    return buf_start_n / float(sr), buf_end_n / float(sr), trim_lead_n, exact_n, exact_dur


def telemetry_from_bbl(
    bbl_data: BBLData,
    preset: str = "cinewhoop",
    max_duration_s: Optional[float] = None,
    start_s: Optional[float] = None,
    clip_duration_s: Optional[float] = None,
) -> FlightTelemetry:
    cfg = DRONE_PRESETS.get(preset, DRONE_PRESETS["cinewhoop"])
    has_motors = getattr(bbl_data, "has_motor_data", True)
    has_valid_rpm = getattr(bbl_data, "has_valid_rpm", False)
    if not has_motors and not has_valid_rpm:
        raise RuntimeError(
            "黑匣子 .bbl 缺少四路电机字段（motor[0..3]）且无有效 eRPM 数据，无法合成真实飞行音效"
        )
    if has_motors and not has_valid_rpm and len(bbl_data.motor_norm) >= 50:
        if float(np.max(bbl_data.motor_norm)) <= 1e-5 and float(np.ptp(bbl_data.motor_raw)) <= 1e-5:
            raise RuntimeError(
                "黑匣子四路电机数据全程恒定为零，疑似未解锁或字段记录异常，已中止以避免生成虚假怠速声"
            )

    full_dur = float(bbl_data.duration_s)
    if not math.isfinite(full_dur) or full_dur <= 0.25 or full_dur > MAX_SYNTH_DURATION_S:
        raise RuntimeError(f"黑匣子有效时长异常 ({full_dur:.2f}s)，超出安全合成范围 (0.25–{MAX_SYNTH_DURATION_S:.0f}s)")
    gap_intervals = list(getattr(bbl_data, "gap_intervals", []) or [])

    # P0-03: Pre-validate eRPM at native BBL rate; for pure-eRPM logs (missing motor[]), invert
    # preset RPM curve into synthetic motor load so mastering/airflow/dynamics track real thrust.
    rpm_min_ok = max(400.0, cfg["rpm_idle"] * 0.35)
    rpm_max_ok = cfg["rpm_max"] * 1.85
    erpm_clean_src = None
    erpm_ok_src = None
    if bbl_data.erpm is not None and has_valid_rpm:
        erpm_clean_src = np.empty_like(bbl_data.erpm, dtype=np.float64)
        erpm_ok_src = np.zeros_like(bbl_data.erpm, dtype=np.float64)
        for c in range(4):
            ec = bbl_data.erpm[:, c]
            ok_c_src = np.isfinite(ec) & (ec >= rpm_min_ok) & (ec <= rpm_max_ok)
            erpm_ok_src[:, c] = ok_c_src.astype(np.float64)
            if np.all(ok_c_src):
                erpm_clean_src[:, c] = ec
            elif np.any(ok_c_src):
                erpm_clean_src[:, c] = np.interp(bbl_data.t_s, bbl_data.t_s[ok_c_src], ec[ok_c_src])
            else:
                erpm_clean_src[:, c] = cfg["rpm_idle"]

    if has_motors:
        motor_norm_src = bbl_data.motor_norm
    else:
        # Pure-eRPM fallback: invert preset RPM curve into equivalent [0, 1] motor load
        rpm_span = max(1.0, float(cfg["rpm_max"] - cfg["rpm_idle"]))
        inv_exp = 1.0 / max(0.1, float(cfg["rpm_curve"]))
        motor_norm_src = np.power(
            np.clip((erpm_clean_src - cfg["rpm_idle"]) / rpm_span, 0.0, 1.0),
            inv_exp,
        )

    full_m_mean = np.mean(motor_norm_src, axis=1)
    ref_load_full = _compute_full_ref_load(bbl_data.t_s, full_m_mean, gap_intervals)
    stable_seed = _compute_stable_log_seed("bbl", bbl_data.t_s, motor_norm_src)

    buf_start, buf_end, trim_lead_n, trim_len_n, exact_dur = _compute_window_slice(
        full_dur, start_s, clip_duration_s, max_duration_s
    )
    buf_dur = buf_end - buf_start
    fs_ctrl = 250.0
    t_abs = np.arange(buf_start, buf_end, 1.0 / fs_ctrl, dtype=np.float64)
    if len(t_abs) < 25:
        raise RuntimeError("黑匣子有效时长过短，无法合成音频")

    valid_mask = _build_valid_mask_for_gaps(t_abs, gap_intervals)

    m_raw = np.stack([np.interp(t_abs, bbl_data.t_s, motor_norm_src[:, c]) for c in range(4)], axis=1)
    # Anti-aliased downsample of BBL gyro (e.g. 500 Hz -> 250 Hz, cutoff 108 Hz)
    g_raw = resample_antialiased(bbl_data.t_s, bbl_data.gyro_dps, t_abs, fs_ctrl, cutoff_hz=108.0)
    m_raw *= valid_mask[:, None]
    g_raw *= valid_mask[:, None]

    # Per-motor validated eRPM: replace invalid dropouts/spikes BEFORE confidence smoothing
    # so 2-60 ms telemetry glitches can never leak into synthesized pitch.
    rpm_mech = None
    if erpm_clean_src is not None and erpm_ok_src is not None:
        rpm_model = cfg["rpm_idle"] + (cfg["rpm_max"] - cfg["rpm_idle"]) * np.power(
            np.clip(m_raw, 0.0, 1.0), cfg["rpm_curve"]
        )
        rpm_blended = np.empty((len(t_abs), 4), dtype=np.float64)
        for c in range(4):
            rc = np.interp(t_abs, bbl_data.t_s, erpm_clean_src[:, c])
            ok_interp = np.interp(t_abs, bbl_data.t_s, erpm_ok_src[:, c]) > 0.999
            dr = np.abs(np.gradient(rc, 1.0 / fs_ctrl))
            valid_c = ok_interp & np.isfinite(rc) & (rc >= rpm_min_ok) & (rc <= rpm_max_ok) & (dr <= 180_000.0)
            fallback_c = rpm_model[:, c]
            safe_rc = np.where(valid_c, rc, fallback_c)
            conf_c = _smooth_1d(valid_c.astype(np.float64), max(3, int(round(0.08 * fs_ctrl))))
            rpm_blended[:, c] = conf_c * safe_rc + (1.0 - conf_c) * fallback_c
        rpm_mech = rpm_blended

    m_smooth = _asymmetric_smooth(m_raw, fs_ctrl, cfg["motor_tau_up"], cfg["motor_tau_down"])

    if bbl_data.vbat is not None and len(bbl_data.vbat) > 10:
        vb = np.interp(t_abs, bbl_data.t_s, bbl_data.vbat)
        vb_ref = float(np.percentile(bbl_data.vbat, 92))
        if vb_ref > 2.5:
            vbat_scale = _smooth_1d(np.clip((vb / vb_ref) ** 0.72, 0.82, 1.05), int(0.4 * fs_ctrl))
        else:
            vbat_scale = np.ones_like(t_abs)
    else:
        vbat_scale = np.ones_like(t_abs)

    m_mean = np.mean(m_raw, axis=1, keepdims=True)
    m_diff = m_raw - m_mean
    hf_motor = _bandpass_rms_ctrl(m_diff, fs_ctrl, 18.0, 110.0, env_win_s=0.060)
    g_acc = np.linalg.norm(np.gradient(g_raw, 1.0 / fs_ctrl, axis=0), axis=1)
    g_acc_env = _smooth_1d(g_acc, int(0.065 * fs_ctrl))
    m_spread = _smooth_1d(np.std(m_raw, axis=1), int(0.065 * fs_ctrl))

    dthr = np.gradient(np.mean(m_smooth, axis=1), 1.0 / fs_ctrl)
    punch_raw = np.clip((dthr - 0.16) / 1.80, 0.0, 1.0)
    punch = _asymmetric_smooth(punch_raw, fs_ctrl, 0.010, 0.13)

    in_flight = np.clip((np.mean(m_smooth, axis=1) - 0.08) / 0.14, 0.0, 1.0)
    pw_raw = (
        0.50 * np.clip(hf_motor / 0.040, 0.0, 1.35)
        + 0.32 * np.clip(g_acc_env / 800.0, 0.0, 1.35)
        + 0.20 * np.clip(m_spread / 0.13, 0.0, 1.35)
        + 0.25 * punch
    ) * in_flight
    pw_gated = _soft_gate_propwash(pw_raw, threshold=0.25, power=1.35)
    propwash = np.clip(_asymmetric_smooth(pw_gated, fs_ctrl, 0.015, 0.11), 0.0, 1.0)

    tilt_proxy = np.zeros_like(t_abs)
    if bbl_data.quat is not None:
        q = np.stack([np.interp(t_abs, bbl_data.t_s, bbl_data.quat[:, c]) for c in range(4)], axis=1)
        q_norm = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.maximum(q_norm, 1e-9)
        cos_tilt = np.clip(1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1.0, 1.0)
        tilt_w = 1.0 if getattr(bbl_data, "quat_scale_confident", True) else 0.35
        tilt_proxy = np.clip(np.sqrt(np.maximum(0.0, 1.0 - cos_tilt * cos_tilt)), 0.0, 1.0) * tilt_w
    g_mag = np.linalg.norm(g_raw, axis=1)
    air_raw = (
        0.52 * np.mean(m_smooth, axis=1)
        + 0.28 * tilt_proxy * in_flight
        + 0.20 * np.clip(g_mag / 320.0, 0.0, 1.0) * in_flight
    )
    airflow = np.clip(_asymmetric_smooth(air_raw, fs_ctrl, 0.06, 0.18), 0.0, 1.0)

    return FlightTelemetry(
        t_s=t_abs - buf_start,
        fs_ctrl=fs_ctrl,
        duration_s=buf_dur,
        motor_norm=m_smooth,
        rpm_mech=rpm_mech,
        gyro_dps=g_raw,
        propwash=propwash * valid_mask,
        punch=punch * valid_mask,
        airflow=airflow * valid_mask,
        vbat_scale=vbat_scale,
        source_kind="bbl",
        o4_fused=False,
        trim_lead_s=trim_lead_n / float(SAMPLE_RATE),
        trim_dur_s=exact_dur,
        trim_lead_n=trim_lead_n,
        trim_len_n=trim_len_n,
        valid_mask=valid_mask,
        gap_intervals=gap_intervals,
        ref_load_full=ref_load_full,
        stable_seed=stable_seed,
    )


def parse_flylog_ext(log_path: str) -> Dict:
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
                    if len(col_names) > MAX_FLYLOG_COLS:
                        raise RuntimeError(f"遥控器 .log 表头列数异常 ({len(col_names)} > {MAX_FLYLOG_COLS})")
                    if len(col_names) < 5 or col_names[:5] != ["t", "thr", "yaw", "pitch", "roll"]:
                        raise RuntimeError(f"遥控器 .log 表头核心列不匹配（期望 t,thr,yaw,pitch,roll，实际 {col_names[:5]}）")
                continue
            parts = s.split(",")
            if len(parts) < 5:
                continue
            if len(parts) > MAX_FLYLOG_COLS:
                raise RuntimeError(f"遥控器 .log 行列数异常 ({len(parts)} > {MAX_FLYLOG_COLS})")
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
                        fv = float(ps)
                    except ValueError:
                        if idx < 5:
                            valid_core = False
                            break
                        vals.append(float("nan"))
                        continue
                    if not math.isfinite(fv):
                        if idx < 5:
                            raise RuntimeError("遥控器 .log 核心列包含 NaN/Inf 非有限数值，请检查日志是否损坏")
                        fv = float("nan")
                    vals.append(fv)
            if valid_core:
                rows.append(vals)

    if len(rows) < 20:
        raise RuntimeError("遥控器 .log 文件行数过少或格式异常")

    max_cols = max(len(r) for r in rows)
    padded = [r + [float("nan")] * (max_cols - len(r)) for r in rows]
    arr = np.array(padded, dtype=np.float64)
    if not np.all(np.isfinite(arr[:, :5])):
        raise RuntimeError("遥控器 .log 核心数据存在 NaN/Inf，已拒绝处理")

    t = arr[:, 0]
    dt = np.diff(t)
    if np.any(dt < 0):
        raise RuntimeError("遥控器 .log 时间列出现倒退或重置（非单调递增），请检查日志文件是否损坏")
    if np.any(dt == 0):
        keep = np.zeros(len(t), dtype=bool)
        last_t = -math.inf
        for i_t in range(len(t)):
            if t[i_t] > last_t:
                keep[i_t] = True
                last_t = float(t[i_t])
        arr = arr[keep]
        t = arr[:, 0]
    if len(t) < 20 or not np.all(np.diff(t) > 0):
        raise RuntimeError("遥控器 .log 有效递增时间点过少或格式异常")

    t = t - t[0]
    total_dur = float(t[-1])
    if not math.isfinite(total_dur) or total_dur <= 0.25 or total_dur > MAX_SYNTH_DURATION_S:
        raise RuntimeError(f"遥控器 .log 时长异常 ({total_dur:.2f}s)，超出安全合成范围 (0.25–{MAX_SYNTH_DURATION_S:.0f}s)")
    dt_post = np.diff(t)
    gap_intervals: List[Tuple[float, float]] = [
        (float(t[gi]), float(t[gi + 1]))
        for gi in np.where(dt_post > 0.50)[0]
    ]
    res: Dict = {
        "t_s": t,
        "sticks": arr[:, 1:5],
        "vbat": None,
        "curr": None,
        "fm": None,
        "gap_intervals": gap_intervals,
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
    start_s: Optional[float] = None,
    clip_duration_s: Optional[float] = None,
    parsed_log: Optional[Dict] = None,
) -> FlightTelemetry:
    cfg = DRONE_PRESETS.get(preset, DRONE_PRESETS["cinewhoop"])
    parsed = parsed_log if parsed_log is not None else parse_flylog_ext(log_path)
    t_log = parsed["t_s"]
    sticks = parsed["sticks"]

    full_dur = float(t_log[-1])
    gap_intervals = list(parsed.get("gap_intervals") or [])
    full_thr_01 = np.clip((sticks[:, 0] + 1024.0) / 2048.0, 0.0, 1.0)
    ref_load_full = _compute_full_ref_load(t_log, full_thr_01, gap_intervals)
    stable_seed = _compute_stable_log_seed("log", t_log, sticks)

    buf_start, buf_end, trim_lead_n, trim_len_n, exact_dur = _compute_window_slice(
        full_dur, start_s, clip_duration_s, max_duration_s
    )
    buf_dur = buf_end - buf_start
    fs_ctrl = 250.0
    t_abs = np.arange(buf_start, buf_end, 1.0 / fs_ctrl, dtype=np.float64)
    if len(t_abs) < 25:
        raise RuntimeError("遥控器日志有效时长过短，无法合成音频")

    log_valid_mask = _build_valid_mask_for_gaps(t_abs, gap_intervals)

    s_interp = np.stack([np.interp(t_abs, t_log, sticks[:, c]) for c in range(4)], axis=1)
    s_smooth = np.stack([_smooth_1d(s_interp[:, c], int(0.028 * fs_ctrl)) for c in range(4)], axis=1)

    thr = np.clip((s_smooth[:, 0] + 1024.0) / 2048.0, 0.0, 1.0) * log_valid_mask
    yaw = np.clip(s_smooth[:, 1] / 1024.0, -1.0, 1.0) * log_valid_mask
    pitch = np.clip(s_smooth[:, 2] / 1024.0, -1.0, 1.0) * log_valid_mask
    roll = np.clip(s_smooth[:, 3] / 1024.0, -1.0, 1.0) * log_valid_mask

    d_roll = np.clip(np.gradient(roll, 1.0 / fs_ctrl) / 8.0, -0.35, 0.35) * log_valid_mask
    d_pitch = np.clip(np.gradient(pitch, 1.0 / fs_ctrl) / 8.0, -0.35, 0.35) * log_valid_mask
    d_yaw = np.clip(np.gradient(yaw, 1.0 / fs_ctrl) / 8.0, -0.30, 0.30) * log_valid_mask

    in_flight = np.clip((thr - 0.07) / 0.14, 0.0, 1.0)
    r_eff = (0.12 * roll + 0.07 * d_roll) * in_flight
    p_eff = (0.12 * pitch + 0.07 * d_pitch) * in_flight
    y_eff = (0.09 * yaw + 0.05 * d_yaw) * in_flight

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
    # Unified Betaflight body frame: [Roll (+right), Pitch (+nose-down), Yaw (+left/CCW)]
    # Note: EdgeTX rud/yaw stick is +right, so body Yaw = -yaw.
    gyro_dps = np.stack([roll * 320.0, pitch * 320.0, -yaw * 240.0], axis=1)
    o4_hf_jitter = np.zeros_like(t_abs)
    o4_acc_env = np.zeros_like(t_abs)

    if o4_fusion and o4_fusion.get("t_o4") is not None and o4_fusion.get("w_o4") is not None:
        t_o4 = np.asarray(o4_fusion["t_o4"], dtype=np.float64)
        w_o4 = np.asarray(o4_fusion["w_o4"], dtype=np.float64)
        off_s = float(o4_fusion.get("offset_s", 0.0))
        t_query = t_abs - off_s
        o4_valid_mask = (t_query >= t_o4[0]) & (t_query <= t_o4[-1]) & (log_valid_mask > 0.5)
        if np.mean(o4_valid_mask) >= 0.25 and len(t_o4) > 100:
            o4_fused = True
            # P0-01: Zero-phase anti-aliased downsample (2000 Hz -> 250 Hz, cutoff 108 Hz)
            # eliminates frame vibration folding (200-500 Hz) into 14-95 Hz propwash band!
            t_q_clip = np.clip(t_query, t_o4[0], t_o4[-1])
            w_res_raw = resample_antialiased(t_o4, w_o4, t_q_clip, fs_ctrl, cutoff_hz=108.0)

            # P0-02: Rotate O4 camera IMU axes into unified Betaflight body frame [Roll, Pitch, Yaw]
            R_o4 = o4_fusion.get("R_o4_to_body")
            rot_conf = float(o4_fusion.get("rot_confidence", 0.0))
            if R_o4 is not None:
                R_mat = np.asarray(R_o4, dtype=np.float64)
                if R_mat.shape != (3, 3) or not np.all(np.isfinite(R_mat)):
                    R_mat = np.eye(3, dtype=np.float64)
                    rot_conf = 0.0
            else:
                # Fit orthogonal rotation directly on overlapping window if caller did not pass R
                ov = o4_valid_mask
                if int(np.sum(ov)) >= 60:
                    w_sm_fit = np.stack([_smooth_1d(w_res_raw[ov, c], int(0.05 * fs_ctrl)) for c in range(3)], axis=1)
                    st_body = np.stack([roll[ov], pitch[ov], -yaw[ov]], axis=1)
                    R_mat, rot_conf = fit_o4_to_body_rotation(w_sm_fit, st_body, normalize_axes=True)
                else:
                    R_mat, rot_conf = np.eye(3, dtype=np.float64), 0.0

            w_res_body = w_res_raw @ R_mat
            vm = _smooth_1d(o4_valid_mask.astype(np.float64), int(0.15 * fs_ctrl))

            # Directional fusion weighted by rotation confidence; rotation-invariant vibration always active!
            dir_w = vm * rot_conf
            gyro_dps = w_res_body * dir_w[:, None] + gyro_dps * (1.0 - dir_w[:, None])

            # Rotation-invariant 14-95 Hz aerodynamic propwash jitter & angular acceleration
            o4_hf_jitter = _bandpass_rms_ctrl(w_res_raw, fs_ctrl, 14.0, 95.0, env_win_s=0.060) * vm
            w_acc = np.linalg.norm(np.gradient(w_res_raw, 1.0 / fs_ctrl, axis=0), axis=1)
            o4_acc_env = _smooth_1d(w_acc, int(0.065 * fs_ctrl)) * vm

            if rot_conf > 0.15:
                w_hp = w_res_body - np.stack(
                    [_smooth_1d(w_res_body[:, c], int(0.12 * fs_ctrl)) for c in range(3)], axis=1
                )
                # Body Roll (+right), Pitch (+nose-down), Yaw (+left -> negate to match +right y_eff)
                gx = np.clip(w_hp[:, 0] / 380.0, -0.14, 0.14) * dir_w * in_flight
                gy = np.clip(w_hp[:, 1] / 380.0, -0.14, 0.14) * dir_w * in_flight
                gz = np.clip(-w_hp[:, 2] / 340.0, -0.11, 0.11) * dir_w * in_flight
                m_virt[:, 0] += -gx + gy - gz
                m_virt[:, 1] += -gx - gy + gz
                m_virt[:, 2] += gx + gy + gz
                m_virt[:, 3] += gx - gy - gz

    m_virt = np.clip(m_virt, 0.0, 1.0) * log_valid_mask[:, None]
    gyro_dps *= log_valid_mask[:, None]
    m_smooth = _asymmetric_smooth(m_virt, fs_ctrl, cfg["motor_tau_up"], cfg["motor_tau_down"])

    vbat_scale = np.ones_like(t_abs)
    if parsed.get("vbat") is not None:
        vb = np.interp(t_abs, t_log, parsed["vbat"])
        vb_ref = float(np.percentile(parsed["vbat"], 92))
        if vb_ref > 2.5:
            vbat_scale = _smooth_1d(np.clip((vb / vb_ref) ** 0.72, 0.82, 1.05), int(0.4 * fs_ctrl))

    curr_load = np.zeros_like(t_abs)
    if parsed.get("curr") is not None:
        cr = np.interp(t_abs, t_log, parsed["curr"])
        cr_p95 = max(5.0, float(np.percentile(parsed["curr"], 95)))
        curr_load = np.clip(cr / cr_p95, 0.0, 1.2)

    dthr = np.gradient(thr, 1.0 / fs_ctrl)
    punch = _asymmetric_smooth(np.clip((dthr - 0.16) / 1.80, 0.0, 1.0), fs_ctrl, 0.010, 0.13)
    stick_activity = np.sqrt(roll * roll + pitch * pitch + 0.7 * yaw * yaw)
    stick_jerk = np.sqrt(d_roll * d_roll + d_pitch * d_pitch + d_yaw * d_yaw)

    if o4_fused:
        # Calibrated against anti-aliased 2000->250 Hz O4 angular rate (no HF vibration aliasing):
        # Smooth hover stays below soft gate (0.25); sharp turns/dives match BBL propwash P90/P95.
        pw_raw = (
            0.42 * np.clip(o4_hf_jitter / 2.35, 0.0, 1.35)
            + 0.32 * np.clip(o4_acc_env / 640.0, 0.0, 1.35)
            + 0.24 * punch
            + 0.14 * np.clip(stick_jerk / 0.28, 0.0, 1.0)
            + 0.10 * curr_load
        ) * in_flight
    else:
        pw_raw = (
            0.46 * np.clip(stick_jerk / 0.22, 0.0, 1.3)
            + 0.30 * punch
            + 0.24 * stick_activity
            + 0.12 * curr_load
        ) * in_flight
    pw_gated = _soft_gate_propwash(pw_raw, threshold=0.25, power=1.35)
    propwash = np.clip(_asymmetric_smooth(pw_gated, fs_ctrl, 0.015, 0.12), 0.0, 1.0)

    g_mag = np.linalg.norm(gyro_dps, axis=1)
    air_raw = (
        0.54 * thr
        + 0.26 * np.clip(g_mag / 320.0, 0.0, 1.0) * in_flight
        + 0.20 * np.maximum(stick_activity, curr_load) * in_flight
    )
    airflow = np.clip(_asymmetric_smooth(air_raw, fs_ctrl, 0.06, 0.18), 0.0, 1.0)

    return FlightTelemetry(
        t_s=t_abs - buf_start,
        fs_ctrl=fs_ctrl,
        duration_s=buf_dur,
        motor_norm=m_smooth,
        rpm_mech=None,
        gyro_dps=gyro_dps,
        propwash=propwash * log_valid_mask,
        punch=punch * log_valid_mask,
        airflow=airflow * log_valid_mask,
        vbat_scale=vbat_scale,
        source_kind="log",
        o4_fused=o4_fused,
        trim_lead_s=trim_lead_n / float(SAMPLE_RATE),
        trim_dur_s=exact_dur,
        trim_lead_n=trim_lead_n,
        trim_len_n=trim_len_n,
        valid_mask=log_valid_mask,
        gap_intervals=gap_intervals,
        ref_load_full=ref_load_full,
        stable_seed=stable_seed,
    )


# ---------------------------------------------------------------------------
# Fast Pure-NumPy float32 DSP Building Blocks (Exact-Ratio Upsampling + COLA)
# ---------------------------------------------------------------------------

_OLA_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.float32, np.ndarray, np.ndarray]] = {}
_RATIO_FRAC_CACHE: Dict[int, np.ndarray] = {}


def _get_ola_constants(nfft: int, sr: int) -> Tuple[np.ndarray, np.float32, np.ndarray, np.ndarray]:
    """Cached periodic Hann window (exact COLA), normalization scalar, freqs, and log2(freqs)."""
    key = (nfft, sr)
    cached = _OLA_CACHE.get(key)
    if cached is not None:
        return cached
    hop = nfft // 4
    win = np.hanning(nfft + 1)[:-1].astype(np.float32)
    ola_norm = np.float32(float(np.sum(win * win)) / float(hop))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr).astype(np.float32)
    log_f = np.log2(np.maximum(freqs, np.float32(20.0))).astype(np.float32)
    res = (win, ola_norm, freqs, log_f)
    _OLA_CACHE[key] = res
    return res


def _upsample_ctrl_f32(
    arr_ctrl: np.ndarray,
    n_audio: int,
    fs_ctrl: Optional[float] = 250.0,
    sr_audio: int = SAMPLE_RATE,
) -> np.ndarray:
    """
    Time-accurate, low-memory linear upsampling from control rate to audio rate.
    Uses block-broadcast fixed integer ratio (e.g. 48000/250 = 192, 48000/200 = 240)
    to eliminate the ~4 ms end-stretch and avoid huge float64/int64 index arrays.
    """
    m = len(arr_ctrl)
    if n_audio <= 0:
        return np.zeros(0, dtype=np.float32)
    if m <= 1:
        return np.full(n_audio, float(arr_ctrl[0]) if m else 0.0, dtype=np.float32)

    a32 = np.asarray(arr_ctrl, dtype=np.float32)
    out = np.empty(n_audio, dtype=np.float32)

    # Fast exact integer ratio path (e.g. 192x for 250 Hz, 240x for 200 Hz)
    if fs_ctrl is not None and fs_ctrl > 0.0:
        ratio_f = float(sr_audio) / float(fs_ctrl)
        ratio = int(round(ratio_f))
        if ratio >= 2 and abs(ratio_f - ratio) < 1e-6:
            frac = _RATIO_FRAC_CACHE.get(ratio)
            if frac is None:
                frac = (np.arange(ratio, dtype=np.float32) / np.float32(ratio))
                _RATIO_FRAC_CACHE[ratio] = frac
            n_segs = min(m - 1, (n_audio + ratio - 1) // ratio)
            batch_segs = max(256, 262144 // ratio)
            for s0 in range(0, n_segs, batch_segs):
                s1 = min(n_segs, s0 + batch_segs)
                a0 = a32[s0:s1, None]
                da = (a32[s0 + 1 : s1 + 1] - a32[s0:s1])[:, None]
                blk = a0 + da * frac[None, :]
                flat = blk.reshape(-1)
                o0 = s0 * ratio
                o1 = min(n_audio, o0 + len(flat))
                out[o0:o1] = flat[: o1 - o0]
            filled = n_segs * ratio
            if filled < n_audio:
                out[filled:] = a32[min(n_segs, m - 1)]
            return out

    # Generic chunked path (for arbitrary fs_ctrl or non-integer rate noise modulation)
    step = (float(fs_ctrl) / float(sr_audio)) if (fs_ctrl is not None and fs_ctrl > 0.0) else (
        float(m - 1) / max(1.0, float(n_audio - 1))
    )
    chunk_n = 262144
    max_idx = m - 1
    for o0 in range(0, n_audio, chunk_n):
        o1 = min(n_audio, o0 + chunk_n)
        pos = np.arange(o0, o1, dtype=np.float64) * step
        np.clip(pos, 0.0, float(max_idx), out=pos)
        i0 = pos.astype(np.int64)
        i1 = np.minimum(i0 + 1, max_idx)
        frac = (pos - i0).astype(np.float32)
        out[o0:o1] = a32[i0] + (a32[i1] - a32[i0]) * frac
    return out


def _lowrate_bandlimited_noise_f32(
    rng: np.random.Generator,
    n_audio: int,
    sr_audio: int,
    f_lo: float,
    f_hi: float,
    slope_db_per_oct: float = -2.0,
) -> np.ndarray:
    fs_low = max(400.0, f_hi * 4.5)
    n_low = max(64, int(math.ceil(n_audio * fs_low / float(sr_audio))) + 2)
    nfft = 1 << int(math.ceil(math.log2(n_low)))
    w = rng.standard_normal(n_low, dtype=np.float32)
    W = np.fft.rfft(w, nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs_low)
    lo = 1.0 / np.sqrt(1.0 + (f_lo / np.maximum(freqs, 1e-6)) ** 6) if f_lo > 0 else np.ones_like(freqs)
    hi = 1.0 / np.sqrt(1.0 + (freqs / max(f_hi, 1.0)) ** 6)
    slope = np.power(np.maximum(freqs, 4.0) / 30.0, slope_db_per_oct / 6.0206) if slope_db_per_oct != 0.0 else 1.0
    H = lo * hi * slope
    H[0] = 0.0
    y_low = np.fft.irfft(W * H, nfft)[:n_low].astype(np.float32)
    std = float(np.std(y_low))
    if std > 1e-9:
        y_low /= np.float32(std)
    return _upsample_ctrl_f32(y_low, n_audio, fs_ctrl=fs_low, sr_audio=sr_audio)


def _block_fft_filter_f32(x: np.ndarray, sr: int, gain_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Zero-phase block Overlap-Add FFT filter in float32 (N=2048, hop=512, periodic Hann COLA)."""
    is_1d = x.ndim == 1
    x2 = x[:, None] if is_1d else x
    n_samples, n_ch = x2.shape

    nfft = 2048
    hop = 512
    win, ola_norm, freqs, _ = _get_ola_constants(nfft, sr)
    H = gain_fn(freqs.astype(np.float64)).astype(np.float32)

    pad_l = nfft
    n_frames = (n_samples + pad_l + hop - 1) // hop + 2
    total_len = (n_frames - 1) * hop + nfft
    pad_r = total_len - pad_l - n_samples

    out = np.empty((n_samples, n_ch), dtype=np.float32)
    batch_sz = 512
    inv_norm = np.float32(1.0 / float(ola_norm))

    for c in range(n_ch):
        xc = np.pad(x2[:, c].astype(np.float32, copy=False), (pad_l, pad_r), mode="constant")
        oc = np.zeros(total_len, dtype=np.float32)
        frames_view = np.lib.stride_tricks.sliding_window_view(xc, nfft)[::hop]
        for b0 in range(0, n_frames, batch_sz):
            b1 = min(n_frames, b0 + batch_sz)
            frames = frames_view[b0:b1] * win[None, :]
            recon = np.fft.irfft(np.fft.rfft(frames, axis=1) * H[None, :], n=nfft, axis=1).astype(np.float32)
            recon *= win[None, :]
            for ph in range(4):
                idxs = np.arange(ph, b1 - b0, 4)
                if len(idxs) == 0:
                    continue
                st0 = (b0 + ph) * hop
                ed0 = st0 + len(idxs) * nfft
                oc[st0:ed0] += recon[idxs].reshape(-1)
        np.multiply(oc[pad_l : pad_l + n_samples], inv_norm, out=out[:, c])
        del xc, oc, frames_view

    return out[:, 0] if is_1d else out


def _render_single_motor_comb_and_pulse_f32(
    m_idx: int,
    rng: np.random.Generator,
    n_samples: int,
    sr: int,
    fs_ctrl: float,
    m_ctrl: np.ndarray,
    rpm_c: np.ndarray,
    amp_base_c: np.ndarray,
    pw_ctrl: np.ndarray,
    punch_ctrl: np.ndarray,
    f_pw_frames: np.ndarray,
    ctrl_pos_frames: np.ndarray,
    ctrl_idx: np.ndarray,
    motor_pan: float,
    pan_gains: Tuple[float, float],
    blades: float,
    crisp: float,
    pw_strength: float,
    pw_w: List[float],
    eff_comb_w: np.ndarray,
    harm_muls: np.ndarray,
    q_eff: np.float32,
    comb_acc: np.ndarray,
    pulse_acc: np.ndarray,
    blade_chop_avg: np.ndarray,
) -> np.ndarray:
    """
    Render a single motor's blade-pass pulse core AND its Aero-Resonant Comb stream in one scoped
    call so all per-motor full-length arrays are freed immediately before moving to the next motor.
    Uses standard -3 dB Gaussian Q (sigma = fc / (2*sqrt(ln2)*Q)) and continuous zero-at-0% propwash.
    Returns f_bpf_m (per-frame BPF Hz) for average BPF tracking.
    """
    nfft = 2048
    hop = 512
    win, _, freqs, _ = _get_ola_constants(nfft, sr)
    f_row = freqs[None, :]
    sub_rolloff = (freqs / np.sqrt(freqs * freqs + np.float32(85.0 * 85.0)))[None, :]

    pad_l = nfft
    n_frames = len(ctrl_pos_frames)
    total_len = (n_frames - 1) * hop + nfft
    pad_r = total_len - pad_l - n_samples

    bpf_ctrl_m = rpm_c * blades / 60.0
    f_bpf_m = np.interp(ctrl_pos_frames, ctrl_idx, bpf_ctrl_m).astype(np.float32)
    f_amp_m = np.interp(ctrl_pos_frames, ctrl_idx, amp_base_c).astype(np.float32)

    flight_gate = np.clip((m_ctrl - 0.04) / 0.18, 0.0, 1.0)
    # Keep steady-state hover subtle while letting rapid throttle punches bite crisply
    core_env_c = amp_base_c * (0.08 + 0.92 * (flight_gate * flight_gate)) * (0.88 + 0.42 * punch_ctrl)
    # Continuous propwash FM jitter (strictly zero added propwash jitter when pw_knob == 0%)
    jitter_c = 0.0055 + 0.0040 * m_ctrl + 0.016 * pw_ctrl * pw_strength
    am_depth_c = 0.14 + 0.12 * m_ctrl + 0.22 * pw_ctrl * pw_strength

    shaft_hz_s = _upsample_ctrl_f32(rpm_c / 60.0, n_samples, fs_ctrl=fs_ctrl, sr_audio=sr)
    jitter_s = _upsample_ctrl_f32(jitter_c, n_samples, fs_ctrl=fs_ctrl, sr_audio=sr)
    fm_turb = _lowrate_bandlimited_noise_f32(rng, n_samples, sr, 8.0, 95.0, slope_db_per_oct=-1.6)
    fm_turb *= jitter_s
    fm_turb += np.float32(1.0)
    shaft_hz_s *= fm_turb
    del jitter_s, fm_turb

    two_pi_over_sr = 2.0 * math.pi / float(sr)
    phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
    phase_shaft64 = phi0 + np.cumsum(shaft_hz_s.astype(np.float64) * two_pi_over_sr)
    del shaft_hz_s
    phase_shaft = np.mod(phase_shaft64, 2.0 * math.pi).astype(np.float32)
    phase_bpf = np.mod(phase_shaft64 * blades, 2.0 * math.pi).astype(np.float32)
    del phase_shaft64

    # Cyclostationary blade chop envelope -> feed Layer 1A immediately and accumulate 0.25x average
    c_bpf = np.cos(phase_bpf)
    chop_m = np.float32(0.5) + np.float32(0.5) * c_bpf
    chop_m *= chop_m
    blade_chop_avg += np.float32(0.25) * chop_m

    # --- Layer 1B: Organic blade-pass pulse core (with gentle slow upper-harmonic phase wander) ---
    t_c = np.arange(len(m_ctrl), dtype=np.float64) / fs_ctrl
    f_w2 = float(rng.uniform(0.35, 0.95))
    f_w3 = float(rng.uniform(0.55, 1.35))
    ph_w2 = float(rng.uniform(0.0, 2.0 * math.pi))
    ph_w3 = float(rng.uniform(0.0, 2.0 * math.pi))
    off2 = float(rng.uniform(0.0, 2.0 * math.pi)) + 0.32 * np.sin(2.0 * math.pi * f_w2 * t_c + ph_w2)
    off3 = float(rng.uniform(0.0, 2.0 * math.pi)) + 0.42 * np.sin(2.0 * math.pi * f_w3 * t_c + ph_w3)
    d2_s = _upsample_ctrl_f32(off2, n_samples, fs_ctrl=fs_ctrl, sr_audio=sr)
    d3_s = _upsample_ctrl_f32(off3, n_samples, fs_ctrl=fs_ctrl, sr_audio=sr)

    s1 = np.sin(phase_bpf)
    s2 = np.sin(np.float32(2.0) * phase_bpf + d2_s)
    s3 = np.sin(np.float32(3.0) * phase_bpf + d3_s)
    s4 = np.sin(np.float32(4.0) * phase_bpf + np.float32(1.4) * d2_s)
    s5 = np.sin(np.float32(5.0) * phase_bpf + np.float32(1.5) * d3_s)
    del phase_bpf, c_bpf, d2_s, d3_s

    load_s = _upsample_ctrl_f32(m_ctrl, n_samples, fs_ctrl=fs_ctrl, sr_audio=sr)
    hi_mul = (np.float32(0.45) + np.float32(0.55) * load_s) * np.float32(0.35 + 0.85 * crisp)
    del load_s

    sig = np.float32(pw_w[0]) * np.sin(phase_shaft)
    del phase_shaft
    sig += np.float32(pw_w[1]) * s1
    sig += (np.float32(pw_w[2]) * s2 + np.float32(pw_w[3]) * s3 + np.float32(pw_w[4]) * s4 + np.float32(pw_w[5]) * s5) * hi_mul
    del s1, s2, s3, s4, s5, hi_mul

    am_depth_s = _upsample_ctrl_f32(am_depth_c, n_samples, fs_ctrl=fs_ctrl, sr_audio=sr)
    am_turb = _lowrate_bandlimited_noise_f32(rng, n_samples, sr, 6.0, 80.0, slope_db_per_oct=-1.6)
    am_turb *= am_depth_s
    am_turb += np.float32(1.0)
    np.clip(am_turb, np.float32(0.45), np.float32(1.60), out=am_turb)
    del am_depth_s
    core_env_s = _upsample_ctrl_f32(core_env_c, n_samples, fs_ctrl=fs_ctrl, sr_audio=sr)
    sig *= core_env_s
    sig *= am_turb
    del core_env_s, am_turb

    gL, gR = np.float32(pan_gains[0]), np.float32(pan_gains[1])
    itd_samples = abs(motor_pan) * 10.0
    if motor_pan >= 0:
        pulse_acc[:, 0] += _apply_fractional_delay_f32(sig * gL, itd_samples)
        pulse_acc[:, 1] += sig * gR
    else:
        pulse_acc[:, 0] += sig * gL
        pulse_acc[:, 1] += _apply_fractional_delay_f32(sig * gR, itd_samples)
    del sig

    # --- Layer 1A: Cyclostationary Aero-Resonant Comb for this motor ---
    raw_w = rng.standard_normal(n_samples, dtype=np.float32)
    chop_m *= np.float32(0.62)
    chop_m += np.float32(0.58)
    raw_w *= chop_m
    del chop_m
    exc_pad = np.pad(raw_w, (pad_l, pad_r), mode="constant")
    del raw_w

    frames_view = np.lib.stride_tricks.sliding_window_view(exc_pad, nfft)[::hop]
    m_out = np.zeros(total_len, dtype=np.float32)
    batch_sz = 256
    q_denom = np.float32(float(q_eff) * _GAUSS_Q_FACTOR)

    for b0 in range(0, n_frames, batch_sz):
        b1 = min(n_frames, b0 + batch_sz)
        frames = frames_view[b0:b1] * win[None, :]
        F_in = np.fft.rfft(frames, axis=1)

        bpf_b = np.maximum(f_bpf_m[b0:b1], np.float32(110.0))[:, None]
        amp_b = f_amp_m[b0:b1][:, None]
        pw_b = f_pw_frames[b0:b1][:, None]
        bw_scale = (np.float32(1.0) + np.float32(0.45 * pw_strength) * pw_b) / q_denom

        H_comb = np.zeros((b1 - b0, len(freqs)), dtype=np.float32)
        for h_idx in range(len(harm_muls)):
            fc = bpf_b * harm_muls[h_idx]
            sigma = np.maximum(np.float32(18.0), fc * bw_scale)
            norm_h = eff_comb_w[h_idx] * np.sqrt(np.float32(65.0) / sigma)
            z = (f_row - fc) / sigma
            H_comb += norm_h * np.exp(np.float32(-0.5) * (z * z))

        H_comb *= sub_rolloff
        H_comb[:, 0] = 0.0
        H_comb *= amp_b

        recon = np.fft.irfft(F_in * H_comb, n=nfft, axis=1).astype(np.float32)
        recon *= win[None, :]
        for ph in range(4):
            idxs = np.arange(ph, b1 - b0, 4)
            if len(idxs) == 0:
                continue
            st0 = (b0 + ph) * hop
            ed0 = st0 + len(idxs) * nfft
            m_out[st0:ed0] += recon[idxs].reshape(-1)

    comb_acc[:, 0] += m_out * gL
    comb_acc[:, 1] += m_out * gR
    del exc_pad, frames_view, m_out
    return f_bpf_m


def _ola_accents_f32(
    air_rng: np.random.Generator,
    pw_rng: np.random.Generator,
    n_samples: int,
    sr: int,
    fs_ctrl: float,
    f_bpf_avg: np.ndarray,
    f_pw: np.ndarray,
    f_punch: np.ndarray,
    f_air: np.ndarray,
    load_ctrl: np.ndarray,
    blade_chop_avg: np.ndarray,
    cfg: Dict,
    tun: Dict[str, float],
    out_mix: np.ndarray,
) -> None:
    """
    Layer 2 (Silky High-Air) + Layer 3 (Gated Propwash) accumulated directly into out_mix (in-place).
    Uses independent layer RNGs, continuous zero-at-0% propwash, sliding_window_view, and periodic Hann COLA.
    """
    air_knob = float(tun["air_whoosh"])
    pw_knob = float(tun["propwash_rip"])
    need_air = air_knob > 0.005
    need_pw = pw_knob > 0.005
    if not need_air and not need_pw:
        return

    nfft = 2048
    hop = 512
    win, ola_norm, freqs, log_f = _get_ola_constants(nfft, sr)
    inv_norm = np.float32(1.0 / float(ola_norm))
    pad_l = nfft
    n_frames = len(f_bpf_avg)
    total_len = (n_frames - 1) * hop + nfft

    sw = float(tun["stereo_width"])
    body_knob = float(tun["body_thickness"])
    side_mix = np.float32(0.14 + 0.24 * sw)
    mid_mix = np.float32(math.sqrt(max(0.2, 1.0 - float(side_mix) ** 2)))
    batch_sz = 256

    if need_air:
        n_mid = air_rng.standard_normal(total_len, dtype=np.float32)
        n_s1 = air_rng.standard_normal(total_len, dtype=np.float32)
        n_s2 = air_rng.standard_normal(total_len, dtype=np.float32)
        src_L = n_mid * mid_mix + n_s1 * side_mix
        src_R = n_mid * mid_mix + n_s2 * side_mix
        del n_mid, n_s1, n_s2

        air_hpf = float(cfg["air_hpf_hz"])
        H_air_edges = (
            (1.0 / np.sqrt(1.0 + (air_hpf / np.maximum(freqs, 1.0)) ** 6))
            * (1.0 / np.sqrt(1.0 + (freqs / 11800.0) ** 4))
        ).astype(np.float32)
        H_air_edges[0] = 0.0

        out_air = np.zeros((total_len, 2), dtype=np.float32)
        center_mul = np.float32(cfg["air_center_mul"])
        views_a = (
            np.lib.stride_tricks.sliding_window_view(src_L, nfft)[::hop],
            np.lib.stride_tricks.sliding_window_view(src_R, nfft)[::hop],
        )
        for b0 in range(0, n_frames, batch_sz):
            b1 = min(n_frames, b0 + batch_sz)
            bpf_b = np.maximum(f_bpf_avg[b0:b1], np.float32(140.0))[:, None]
            air_b = f_air[b0:b1][:, None]
            c_air1 = np.log2(np.clip(bpf_b * center_mul, np.float32(1200.0), np.float32(5400.0)))
            c_air2 = np.log2(np.clip(bpf_b * np.float32(5.4), np.float32(2800.0), np.float32(9500.0)))
            spd = np.power(np.maximum(air_b, np.float32(0.0)), np.float32(1.45))
            g_a1 = (np.float32(0.24) + np.float32(1.15) * spd) * np.exp(
                np.float32(-0.5) * ((log_f[None, :] - c_air1) / np.float32(0.62)) ** 2
            )
            g_a2 = (np.float32(0.10) + np.float32(0.52) * spd) * np.exp(
                np.float32(-0.5) * ((log_f[None, :] - c_air2) / np.float32(0.68)) ** 2
            )
            H_a = np.float32(air_knob) * (g_a1 + g_a2) * H_air_edges[None, :]
            for ch in range(2):
                fr_s = np.fft.rfft(views_a[ch][b0:b1] * win[None, :], axis=1)
                rec_a = np.fft.irfft(fr_s * H_a, n=nfft, axis=1).astype(np.float32)
                rec_a *= win[None, :]
                oa = out_air[:, ch]
                for ph in range(4):
                    idxs = np.arange(ph, b1 - b0, 4)
                    if len(idxs) == 0:
                        continue
                    st0 = (b0 + ph) * hop
                    ed0 = st0 + len(idxs) * nfft
                    oa[st0:ed0] += rec_a[idxs].reshape(-1)
        del src_L, src_R, views_a

        air_sig = out_air[pad_l : pad_l + n_samples]
        air_sig *= inv_norm
        load_s = _upsample_ctrl_f32(load_ctrl, n_samples, fs_ctrl=fs_ctrl, sr_audio=sr)
        air_env = np.float32(0.03) + np.float32(0.97) * np.power(np.maximum(load_s, np.float32(0.0)), np.float32(1.30))
        air_env *= np.float32(0.75) + np.float32(0.35) * blade_chop_avg
        air_env *= np.float32(0.30)
        del load_s
        out_mix[:, 0] += air_sig[:, 0] * air_env
        out_mix[:, 1] += air_sig[:, 1] * air_env
        del out_air, air_sig, air_env

    if need_pw:
        n_mid = pw_rng.standard_normal(total_len, dtype=np.float32)
        n_s1 = pw_rng.standard_normal(total_len, dtype=np.float32)
        n_s2 = pw_rng.standard_normal(total_len, dtype=np.float32)
        src_L = n_mid * mid_mix + n_s1 * side_mix
        src_R = n_mid * mid_mix + n_s2 * side_mix
        del n_mid, n_s1, n_s2

        pw_lo, pw_hi = cfg["pw_band_hz"]
        p_lo, p_hi = cfg["punch_band_hz"]
        H_pw = (
            (1.0 / np.sqrt(1.0 + (pw_lo / np.maximum(freqs, 1.0)) ** 6))
            * (1.0 / np.sqrt(1.0 + (freqs / pw_hi) ** 6))
            * np.power(np.maximum(freqs, 80.0) / 800.0, -1.5 / 6.0206)
        ).astype(np.float32)
        H_punch = (
            (1.0 / np.sqrt(1.0 + (p_lo / np.maximum(freqs, 1.0)) ** 6))
            * (1.0 / np.sqrt(1.0 + (freqs / p_hi) ** 6))
        ).astype(np.float32)
        for h in (H_pw, H_punch):
            h[0] = 0.0
            nrm = float(np.sqrt(np.mean(h * h)))
            if nrm > 1e-6:
                h /= np.float32(nrm)

        out_pw = np.zeros((total_len, 2), dtype=np.float32)
        # P1-05: Continuous monotonic curve from 0% (no jump at 2%)
        pw_strength = pw_knob ** 1.15
        pw_gain = np.float32(0.55 * pw_strength)
        punch_gain = np.float32((0.12 + 0.18 * body_knob) * pw_strength)

        views_p = (
            np.lib.stride_tricks.sliding_window_view(src_L, nfft)[::hop],
            np.lib.stride_tricks.sliding_window_view(src_R, nfft)[::hop],
        )
        for b0 in range(0, n_frames, batch_sz):
            b1 = min(n_frames, b0 + batch_sz)
            pw_b = f_pw[b0:b1][:, None]
            punch_b = f_punch[b0:b1][:, None]
            H_pwp = (pw_b * pw_gain) * H_pw[None, :] + (punch_b * punch_gain) * H_punch[None, :]
            for ch in range(2):
                fr_s = np.fft.rfft(views_p[ch][b0:b1] * win[None, :], axis=1)
                rec_p = np.fft.irfft(fr_s * H_pwp, n=nfft, axis=1).astype(np.float32)
                rec_p *= win[None, :]
                op = out_pw[:, ch]
                for ph in range(4):
                    idxs = np.arange(ph, b1 - b0, 4)
                    if len(idxs) == 0:
                        continue
                    st0 = (b0 + ph) * hop
                    ed0 = st0 + len(idxs) * nfft
                    op[st0:ed0] += rec_p[idxs].reshape(-1)
        del src_L, src_R, views_p

        pw_sig = out_pw[pad_l : pad_l + n_samples]
        pw_sig *= inv_norm
        flut_L = _lowrate_bandlimited_noise_f32(pw_rng, n_samples, sr, 26.0, 74.0, -1.0)
        np.abs(flut_L, out=flut_L)
        flut_L *= np.float32(1.15)
        flut_L += np.float32(0.30)
        np.clip(flut_L, np.float32(0.08), np.float32(2.4), out=flut_L)

        flut_R = _lowrate_bandlimited_noise_f32(pw_rng, n_samples, sr, 24.0, 70.0, -1.0)
        np.abs(flut_R, out=flut_R)
        flut_R *= np.float32(1.15)
        flut_R += np.float32(0.30)
        np.clip(flut_R, np.float32(0.08), np.float32(2.4), out=flut_R)

        pw_chop = (np.float32(0.65) + np.float32(0.60) * blade_chop_avg) * np.float32(0.34)
        out_mix[:, 0] += pw_sig[:, 0] * flut_L * pw_chop
        out_mix[:, 1] += pw_sig[:, 1] * flut_R * pw_chop
        del out_pw, pw_sig, flut_L, flut_R, pw_chop


def _build_body_deharsh_eq(
    freqs: np.ndarray,
    cfg: Dict,
    tuning: Dict[str, float],
    fingerprint: Optional[Dict] = None,
    prof: Optional[Dict] = None,
    include_bgm_cut: bool = True,
) -> np.ndarray:
    hz_pts = np.asarray(cfg["body_eq_hz"], dtype=np.float64)
    db_pts = np.asarray(cfg["body_eq_db"], dtype=np.float64)
    log_f = np.log2(np.maximum(freqs, 20.0))
    db = np.interp(log_f, np.log2(hz_pts), db_pts)

    body_c = float(cfg.get("body_center_hz", 265.0))
    body_delta = (float(tuning["body_thickness"]) - 0.38) * 1.65
    body_bell = np.exp(-0.5 * ((log_f - math.log2(body_c)) / 0.80) ** 2)
    sub_clean = np.exp(-0.5 * ((log_f - math.log2(125.0)) / 0.65) ** 2)
    db = db + body_delta * (5.2 * body_bell + 1.8 * sub_clean)

    dh = float(tuning["deharsh"])
    harsh_bell = np.exp(-0.5 * ((log_f - math.log2(3600.0)) / 0.85) ** 2)
    presence_shelf = np.clip((log_f - math.log2(1650.0)) / 2.3, 0.0, 1.4)
    db = db + (1.5 - 9.8 * dh) * harsh_bell + (1.4 - 4.4 * dh) * presence_shelf

    # P1-04: BGM-friendly gentle mid-pocket carve (440-1000 Hz vocal/instrument space)
    if include_bgm_cut and prof and prof.get("bgm_mid_cut_db"):
        mid_c = float(prof.get("bgm_mid_center_hz", 720.0))
        mid_w = float(prof.get("bgm_mid_width_oct", 0.76))
        mid_cut = float(prof["bgm_mid_cut_db"])
        mid_bell = np.exp(-0.5 * ((log_f - math.log2(mid_c)) / max(0.2, mid_w)) ** 2)
        db = db + mid_cut * mid_bell

    if fingerprint and fingerprint.get("freqs_hz") and fingerprint.get("gain_db"):
        fp_hz = np.asarray(fingerprint["freqs_hz"], dtype=np.float64)
        fp_db = np.asarray(fingerprint["gain_db"], dtype=np.float64)
        fp_str = float(fingerprint.get("strength", 0.50))
        if len(fp_hz) >= 4 and len(fp_hz) == len(fp_db):
            fp_interp = np.interp(log_f, np.log2(np.maximum(fp_hz, 20.0)), fp_db)
            db = db + fp_str * np.clip(fp_interp, -6.0, 6.0)

    lpf_hz = 14800.0 * ((6600.0 / 14800.0) ** dh)
    hpf_hz = 95.0 - 47.0 * float(tuning["body_thickness"])

    hpf = 1.0 / np.sqrt(1.0 + (hpf_hz / np.maximum(freqs, 1e-6)) ** 6)
    lpf = 1.0 / np.sqrt(1.0 + (freqs / lpf_hz) ** 4)
    gain = np.power(10.0, db / 20.0) * hpf * lpf
    gain[0] = 0.0
    return gain


def _read_wav_mono_f64(wav_path: str) -> Tuple[int, np.ndarray]:
    with wave.open(wav_path, "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nf = wf.getnframes()
        raw_bytes = wf.readframes(nf)
    if nf <= 0 or ch <= 0:
        raise RuntimeError(f"WAV 文件为空或通道异常: {wav_path}")
    if sw == 2:
        arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 3)
        v = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        v = np.where(v >= 0x800000, v - 0x1000000, v)
        arr = v.astype(np.float64) / 8388608.0
    elif sw == 4:
        arr = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise RuntimeError(f"暂不支持 {sw*8}-bit WAV 指纹读取（仅支持 16/24/32-bit PCM）")
    return sr, np.mean(arr.reshape(-1, ch), axis=1)


def _compute_log_band_amp(mono: np.ndarray, sr: int, edges: np.ndarray) -> np.ndarray:
    nfft = 4096
    hop = 2048
    if len(mono) < nfft:
        mono = np.pad(mono, (0, nfft - len(mono)), mode="constant")
    win = np.hanning(nfft + 1)[:-1]
    nwin = max(1, (len(mono) - nfft) // hop + 1)
    psd_frames = []
    for i in range(nwin):
        seg = mono[i * hop : i * hop + nfft] * win
        psd_frames.append(np.abs(np.fft.rfft(seg)) ** 2)
    psd = np.median(np.asarray(psd_frames, dtype=np.float64), axis=0)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    amps = []
    for f0, f1 in zip(edges[:-1], edges[1:]):
        m = (freqs >= f0) & (freqs < f1)
        val = float(np.mean(psd[m])) if np.any(m) else 1e-12
        amps.append(math.sqrt(max(val, 1e-15)))
    return np.array(amps, dtype=np.float64)


def extract_acoustic_fingerprint(
    real_wav_path: str,
    synth_ref_wav_path: Optional[str] = None,
    n_bands: int = 24,
) -> Dict:
    """
    Extension hook (P2-05): extract differential log-frequency spectral calibration EQ
    20*log10((A_real + eps)/(A_synth + eps)) when a matched synthetic reference is provided
    (safe for 16/24/32-bit PCM and short clips).
    """
    sr_r, mono_r = _read_wav_mono_f64(real_wav_path)
    edges = np.geomspace(50.0, min(16000.0, sr_r * 0.45), n_bands + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    amp_r = _compute_log_band_amp(mono_r, sr_r, edges)
    if synth_ref_wav_path:
        sr_s, mono_s = _read_wav_mono_f64(synth_ref_wav_path)
        amp_s = _compute_log_band_amp(mono_s, sr_s, edges)
        arr_db = 20.0 * np.log10((amp_r + 1e-9) / (amp_s + 1e-9))
        arr_db -= float(np.median(arr_db))
    else:
        arr_db = 20.0 * np.log10(amp_r + 1e-9)
        arr_db -= float(np.median(arr_db))
    return {
        "freqs_hz": [round(float(x), 1) for x in centers],
        "gain_db": [round(float(x), 2) for x in np.clip(arr_db, -6.0, 6.0)],
        "strength": 0.45,
        "differential": bool(synth_ref_wav_path),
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


def _estimate_mastering_context(
    cfg: Dict,
    prof: Dict,
    tun: Dict[str, float],
    fingerprint: Optional[Dict],
    ref_load: float,
    sr: int = SAMPLE_RATE,
) -> MasteringContext:
    """
    Fast (~18 ms) deterministic 0.45s steady-state probe at the full-log active reference throttle
    `ref_load`. Simultaneously calibrates:
      1) Exact pulse-to-comb layer energy ratio (P1-02) matching style target dB after EQ.
      2) Full-log shared mastering gain context (P1-01) so 20s previews and full renders match
         within < 0.2 dB and pure-idle clips stay realistically quiet.
    Note: Probe intentionally excludes `bgm_mid_cut_db` so mastering never undoes BGM mid-carve.
    """
    n_probe = int(round(0.45 * sr))
    nfft = 2048
    hop = 512
    win, ola_norm, freqs, _ = _get_ola_constants(nfft, sr)
    pad_l = nfft
    n_frames = (n_probe + pad_l + hop - 1) // hop + 2
    total_len = (n_frames - 1) * hop + nfft
    pad_r = total_len - pad_l - n_probe

    blades = float(cfg["blades"])
    pitch_scale = float(tun["pitch_scale"])
    crisp = float(tun["motor_crispness"])
    breath = float(tun["dynamic_breath"])
    sw = float(tun["stereo_width"])
    body_knob = float(tun["body_thickness"])

    rpm_idle = float(cfg["rpm_idle"]) * pitch_scale
    rpm_max = float(cfg["rpm_max"]) * pitch_scale
    rpm_curve = float(cfg["rpm_curve"])
    detune = cfg["detune"]
    pw_w = cfg["pulse_weights"]

    amp_floor = 0.18 - 0.155 * breath
    amp_exp = 0.62 + 1.10 * breath
    amp_ref = amp_floor + (1.0 - amp_floor) * (ref_load ** amp_exp)
    fg = max(0.0, min(1.0, (ref_load - 0.04) / 0.18))
    core_env_ref = amp_ref * (0.08 + 0.92 * fg * fg) * 0.88

    pan_amt = 0.62 * sw
    motor_pans = [+pan_amt, +pan_amt * 0.86, -pan_amt, -pan_amt * 0.86]
    pan_gains = [(math.cos((p + 1.0) * math.pi * 0.25), math.sin((p + 1.0) * math.pi * 0.25)) for p in motor_pans]

    comb_w = np.asarray(cfg["comb_weights"], dtype=np.float32)
    harm_muls = np.asarray([1.0 / blades, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
    q_eff = float(cfg["comb_q"]) * float(prof.get("comb_q_scale", 1.0)) * (0.74 + 0.72 * crisp)
    q_denom = np.float32(q_eff * _GAUSS_Q_FACTOR)
    crisp_harm_tilt = np.asarray(
        [
            0.70 + 0.45 * body_knob,
            1.00,
            0.55 + 0.72 * crisp,
            0.35 + 0.95 * crisp,
            0.22 + 1.05 * crisp,
            0.15 + 1.05 * crisp,
            0.10 + 1.00 * crisp,
        ],
        dtype=np.float32,
    )
    eff_comb_w = comb_w * crisp_harm_tilt
    sub_rolloff = (freqs / np.sqrt(freqs * freqs + np.float32(85.0 * 85.0)))

    # Exclude bgm_mid_cut_db during loudness anchor so BGM mid-cut is genuinely preserved
    H_eq = _build_body_deharsh_eq(
        freqs.astype(np.float64), cfg, tun, fingerprint=fingerprint, prof=prof, include_bgm_cut=False
    ).astype(np.float32)

    probe_rng = np.random.default_rng(2026045)
    t_s = np.arange(n_probe, dtype=np.float64) / float(sr)

    comb_st = np.zeros((n_probe, 2), dtype=np.float32)
    pulse_st = np.zeros((n_probe, 2), dtype=np.float32)
    hi_mul = np.float32((0.45 + 0.55 * ref_load) * (0.35 + 0.85 * crisp))

    for m_idx in range(4):
        rpm_m = (rpm_idle + (rpm_max - rpm_idle) * (ref_load ** rpm_curve)) * (1.0 + detune[m_idx])
        bpf_m = max(110.0, rpm_m * blades / 60.0)
        gL, gR = np.float32(pan_gains[m_idx][0]), np.float32(pan_gains[m_idx][1])

        phi0 = float(probe_rng.uniform(0.0, 2.0 * math.pi))
        ph_sh = np.mod(phi0 + 2.0 * math.pi * (rpm_m / 60.0) * t_s, 2.0 * math.pi).astype(np.float32)
        ph_bp = np.mod(phi0 * blades + 2.0 * math.pi * bpf_m * t_s, 2.0 * math.pi).astype(np.float32)
        chop_m = np.float32(0.5) + np.float32(0.5) * np.cos(ph_bp)
        chop_m *= chop_m

        # Pulse core
        sig_p = (
            np.float32(pw_w[0]) * np.sin(ph_sh)
            + np.float32(pw_w[1]) * np.sin(ph_bp)
            + (
                np.float32(pw_w[2]) * np.sin(np.float32(2.0) * ph_bp + np.float32(0.7 * m_idx))
                + np.float32(pw_w[3]) * np.sin(np.float32(3.0) * ph_bp + np.float32(1.3 * m_idx))
                + np.float32(pw_w[4]) * np.sin(np.float32(4.0) * ph_bp + np.float32(2.1 * m_idx))
                + np.float32(pw_w[5]) * np.sin(np.float32(5.0) * ph_bp + np.float32(0.5 * m_idx))
            )
            * hi_mul
        ) * np.float32(core_env_ref)
        pulse_st[:, 0] += sig_p * gL
        pulse_st[:, 1] += sig_p * gR

        # Aero-comb steady-state filter (time-invariant at ref_load -> single static H_comb * H_eq!)
        H_comb = np.zeros_like(freqs, dtype=np.float32)
        for h_idx in range(len(harm_muls)):
            fc = np.float32(bpf_m) * harm_muls[h_idx]
            sigma = np.maximum(np.float32(18.0), fc / q_denom)
            norm_h = eff_comb_w[h_idx] * np.sqrt(np.float32(65.0) / sigma)
            z = (freqs - fc) / sigma
            H_comb += norm_h * np.exp(np.float32(-0.5) * (z * z))
        H_comb *= sub_rolloff
        H_comb[0] = 0.0
        H_comb *= np.float32(amp_ref)

        exc = probe_rng.standard_normal(n_probe, dtype=np.float32) * (np.float32(0.58) + np.float32(0.62) * chop_m)
        exc_pad = np.pad(exc, (pad_l, pad_r), mode="constant")
        fv = np.lib.stride_tricks.sliding_window_view(exc_pad, nfft)[::hop]
        fr = fv * win[None, :]
        rec = np.fft.irfft(np.fft.rfft(fr, axis=1) * (H_comb * H_eq)[None, :], n=nfft, axis=1).astype(np.float32)
        rec *= win[None, :]
        m_out = np.zeros(total_len, dtype=np.float32)
        for ph in range(4):
            idxs = np.arange(ph, n_frames, 4)
            if len(idxs) == 0:
                continue
            st0 = ph * hop
            ed0 = st0 + len(idxs) * nfft
            m_out[st0:ed0] += rec[idxs].reshape(-1)
        m_sig = m_out[pad_l : pad_l + n_probe] * np.float32(0.54 / float(ola_norm))
        comb_st[:, 0] += m_sig * gL
        comb_st[:, 1] += m_sig * gR

    pulse_eq = _block_fft_filter_f32(
        pulse_st,
        sr,
        lambda f: _build_body_deharsh_eq(f, cfg, tun, fingerprint=fingerprint, prof=prof, include_bgm_cut=False),
    )

    # Measure steady interior RMS (skip edge fade-in)
    sl = slice(int(0.06 * sr), int(0.39 * sr))
    comb_rms = float(np.sqrt(np.mean(comb_st[sl] * comb_st[sl], dtype=np.float64) + 1e-15))
    pulse_rms = float(np.sqrt(np.mean(pulse_eq[sl] * pulse_eq[sl], dtype=np.float64) + 1e-15))

    # Calibrate pulse_mix_gain to hit style's target pulse-to-comb dB, modulated cleanly by motor_crispness
    base_rel_db = float(prof.get("pulse_rel_db", -7.2))
    def_crisp = float(prof["defaults"]["motor_crispness"])
    if crisp <= 0.01:
        target_rel_db = -20.0
    else:
        target_rel_db = max(-16.0, min(-2.5, base_rel_db + (crisp - def_crisp) * 10.5))
    target_ratio = 10.0 ** (target_rel_db / 20.0)
    pulse_mix_gain = float(np.clip((comb_rms / max(pulse_rms, 1e-8)) * target_ratio, 0.002, 0.25))

    # Measure combined stereo RMS through Layer 5 stereo field
    tot = comb_st[sl] + pulse_eq[sl] * np.float32(pulse_mix_gain)
    mid_p = np.float32(0.5) * (tot[:, 0] + tot[:, 1])
    side_p = np.float32(0.5) * (tot[:, 0] - tot[:, 1]) * np.float32(sw * 1.45)
    st_L = mid_p + side_p
    st_R = mid_p - side_p
    pre_ref_rms = float(np.sqrt(0.5 * (np.mean(st_L * st_L, dtype=np.float64) + np.mean(st_R * st_R, dtype=np.float64)) + 1e-15))
    pre_ref_rms = max(pre_ref_rms, 1e-6)

    # Compute deterministic steady-state gain of Layer 6 dynamics at reference level 0.18
    drive = 1.06
    lvl_after_sat = math.tanh(drive * 0.18) / math.tanh(drive)
    ratio = 3.2 - 2.05 * breath
    thresh = 0.13 + 0.24 * breath
    if lvl_after_sat > thresh:
        g_ref = (lvl_after_sat / thresh) ** ((1.0 / ratio) - 1.0)
    elif breath < 0.35 and lvl_after_sat > 0.015:
        up_str = (0.35 - breath) / 0.35
        g_ref = min(1.85, (thresh / lvl_after_sat) ** (0.32 * up_str))
    else:
        g_ref = 1.0
    g_ref = max(0.32, min(1.85, g_ref))
    post_comp_ref_rms = max(1e-6, lvl_after_sat * g_ref)

    return MasteringContext(
        ref_load=ref_load,
        pulse_mix_gain=pulse_mix_gain,
        pre_ref_rms=pre_ref_rms,
        post_comp_ref_rms=post_comp_ref_rms,
        measured_pulse_rel_db=round(target_rel_db, 2),
    )


def _stereo_linked_lookahead_limiter_f32(
    x: np.ndarray,
    sr: int,
    ceiling_db: float = -1.5,
    lookahead_ms: float = 2.0,
    release_ms: float = 60.0,
) -> Tuple[np.ndarray, float, float]:
    """
    Lightweight stereo-linked lookahead peak control + soft safety ceiling (P1-11).
    Prevents harsh sample-wise waveshaping distortion and preserves stereo image.
    Returns (limited_stereo, max_gr_db, active_pct).
    """
    ceiling = float(10.0 ** (ceiling_db / 20.0))
    thresh = ceiling * 0.88  # start gentle linked gain reduction ~1.1 dB below ceiling
    peak_lr = np.maximum(np.abs(x[:, 0]), np.abs(x[:, 1]))
    max_raw = float(np.max(peak_lr)) if len(peak_lr) else 0.0
    if max_raw <= thresh:
        return x, 0.0, 0.0

    # Block-level ~0.5 ms lookahead peak envelope (fast, zero large intermediate allocations)
    blk = max(1, int(round(sr * 0.0005)))  # 24 samples = 0.5 ms
    n_blk = (len(peak_lr) + blk - 1) // blk
    pad_n = n_blk * blk - len(peak_lr)
    p_pad = np.pad(peak_lr, (0, pad_n), mode="constant") if pad_n else peak_lr
    blk_pk = np.max(p_pad.reshape(n_blk, blk), axis=1).astype(np.float64)

    # 2 ms lookahead max window (4 blocks)
    la_blks = max(1, int(round(lookahead_ms / 0.5)))
    if la_blks > 1 and n_blk > la_blks:
        pk_pad = np.pad(blk_pk, (0, la_blks - 1), mode="edge")
        la_pk = np.max(np.lib.stride_tricks.sliding_window_view(pk_pad, la_blks), axis=1)
    else:
        la_pk = blk_pk

    need_gr = np.minimum(1.0, thresh / np.maximum(la_pk, 1e-9))
    # Smooth fast attack (1.5 ms) / gentle release (60 ms) at 2000 Hz block rate
    g_smooth = _asymmetric_smooth(need_gr, 1000.0 / 0.5, tau_up=release_ms / 1000.0, tau_down=0.0015)
    g_full = _upsample_ctrl_f32(g_smooth, len(x), fs_ctrl=2000.0, sr_audio=sr)
    x *= g_full[:, None]

    # Final soft safety guard at -1.5 dBFS for rare sub-ms transients
    c32 = np.float32(ceiling)
    knee = np.float32(ceiling * 0.92)
    abs_x = np.abs(x)
    over = abs_x > knee
    if np.any(over):
        excess = (abs_x[over] - knee) / np.float32(max(1e-6, float(c32 - knee)))
        x[over] = np.sign(x[over]) * (knee + (c32 - knee) * np.tanh(excess))
    np.clip(x, -c32, c32, out=x)

    min_g = float(np.min(g_smooth))
    max_gr_db = round(-20.0 * math.log10(max(min_g, 1e-6)), 2)
    active_pct = round(100.0 * float(np.mean(g_smooth < 0.995)), 2)
    return x, max_gr_db, active_pct


def _cinematic_master_chain_f32(
    stereo: np.ndarray,
    sr: int,
    breath_knob: float,
    target_rms_dbfs: float,
    loudness_db: float,
    master_ctx: MasteringContext,
    trim_lead_n: int = 0,
    trim_len_n: Optional[int] = None,
) -> Tuple[np.ndarray, Dict]:
    # 1) Full-log shared pre-normalization (P1-01: no window-local percentile drift!)
    # Guard maximum upward gain so dead silence/zero-signal stays silent
    pre_gain = min(120.0, 0.18 / max(master_ctx.pre_ref_rms, 1e-6))
    x = stereo * np.float32(pre_gain)

    # 2) Ultra-clean subtle analog polish (lowered drive 1.18 -> 1.06 for less harmonic distortion)
    drive = 1.06
    x = np.tanh(np.float32(drive) * x) / np.float32(math.tanh(drive))

    # 3) Breath-aware gentle dynamics
    env_hop = sr // 200  # 5 ms blocks
    n_blocks = max(1, len(x) // env_hop)
    trimmed = x[: n_blocks * env_hop].reshape(n_blocks, env_hop, 2)
    blk_rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2), dtype=np.float64) + 1e-12)
    env = _asymmetric_smooth(blk_rms, 200.0, 0.012, 0.140)

    ratio = 3.2 - 2.05 * breath_knob
    thresh = 0.13 + 0.24 * breath_knob
    gain_blk = np.ones_like(env)
    above = env > thresh
    gain_blk[above] = np.power(env[above] / thresh, (1.0 / ratio) - 1.0)
    if breath_knob < 0.35:
        up_strength = (0.35 - breath_knob) / 0.35
        below = (env < thresh) & (env > 0.015)
        up_gain = np.power(thresh / np.maximum(env, 0.015), 0.32 * up_strength)
        gain_blk[below] = np.minimum(up_gain[below], 1.85)
    gain_blk = np.clip(gain_blk, 0.32, 1.85)
    gain_full = _upsample_ctrl_f32(gain_blk, len(x), fs_ctrl=200.0, sr_audio=sr)
    x *= gain_full[:, None]
    del gain_full

    # 4) Exact integer-sample preview window trim (P1-13)
    if trim_len_n is not None:
        end_n = min(len(x), trim_lead_n + trim_len_n)
        x = x[trim_lead_n:end_n].copy()

    # 5) Full-log shared loudness calibration (P1-01: preview & full render share identical gain!)
    desired_rms = 10.0 ** ((target_rms_dbfs + loudness_db) / 20.0)
    out_gain = desired_rms / max(master_ctx.post_comp_ref_rms, 1e-6)
    x *= np.float32(out_gain)

    # 6) Stereo-linked lookahead peak protection + -1.5 dBFS soft ceiling (P1-11)
    x, max_gr_db, lim_active_pct = _stereo_linked_lookahead_limiter_f32(
        x, sr, ceiling_db=-1.5, lookahead_ms=2.0, release_ms=60.0
    )

    # 7) 15 ms click-free edge fades
    fade_n = min(int(0.015 * sr), len(x) // 4)
    if fade_n > 1:
        ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n)))).astype(np.float32)
        x[:fade_n] *= ramp[:, None]
        x[-fade_n:] *= ramp[::-1, None]

    f_rms = float(np.sqrt(np.mean(x * x, dtype=np.float64)))
    f_peak = float(np.max(np.abs(x))) if len(x) else 0.0
    corr = float(np.corrcoef(x[:, 0].astype(np.float64), x[:, 1].astype(np.float64))[0, 1]) if len(x) > 100 else 1.0
    if not math.isfinite(corr):
        corr = 1.0
    metrics = {
        "rms_dbfs": round(20.0 * math.log10(max(f_rms, 1e-12)), 2),
        "peak_dbfs": round(20.0 * math.log10(max(f_peak, 1e-12)), 2),
        "crest_db": round(20.0 * math.log10(max(f_peak, 1e-12) / max(f_rms, 1e-12)), 2),
        "stereo_corr": round(corr, 3),
        "limiter_gr_max_db": max_gr_db,
        "limiter_active_pct": lim_active_pct,
        "pulse_rel_db": master_ctx.measured_pulse_rel_db,
    }
    return x, metrics


# ---------------------------------------------------------------------------
# Core v4.5 Synthesizer (Aero-Resonant Comb + Calibrated Organic Blade Pulse)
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

    # P1-07: Stable log-derived SeedSequence with independent per-layer random streams
    ss = np.random.SeedSequence(int(tele.stable_seed))
    child_seeds = ss.spawn(7)
    motor_rngs = [np.random.default_rng(child_seeds[i]) for i in range(4)]
    air_rng = np.random.default_rng(child_seeds[4])
    pw_rng = np.random.default_rng(child_seeds[5])
    dither_rng = np.random.default_rng(child_seeds[6])

    blades = float(cfg["blades"])
    pitch_scale = float(tun["pitch_scale"])
    rpm_idle = float(cfg["rpm_idle"]) * pitch_scale
    rpm_max = float(cfg["rpm_max"]) * pitch_scale
    rpm_curve = float(cfg["rpm_curve"])
    detune = cfg["detune"]
    pw_w = cfg["pulse_weights"]

    crisp = float(tun["motor_crispness"])
    pw_knob = float(tun["propwash_rip"])
    pw_strength = pw_knob ** 1.15
    breath = float(tun["dynamic_breath"])
    sw = float(tun["stereo_width"])

    # Full-log shared mastering & layer-balance calibration context (P1-01 + P1-02)
    master_ctx = _estimate_mastering_context(
        cfg=cfg,
        prof=prof,
        tun=tun,
        fingerprint=fingerprint,
        ref_load=float(tele.ref_load_full),
        sr=sr,
    )

    # 4-motor natural near-field stereo layout (M1=RR, M2=FR, M3=RL, M4=FL)
    pan_amt = 0.62 * sw
    motor_pans = [+pan_amt, +pan_amt * 0.86, -pan_amt, -pan_amt * 0.86]
    motor_pan_gains: List[Tuple[float, float]] = []
    for p in motor_pans:
        ang = (p + 1.0) * (math.pi * 0.25)
        motor_pan_gains.append((math.cos(ang), math.sin(ang)))

    amp_floor = 0.18 - 0.155 * breath
    amp_exp = 0.62 + 1.10 * breath
    punch_amp_w = 0.08 + 0.38 * breath

    nfft_ola = 2048
    hop_ola = 512
    _, ola_norm, _, _ = _get_ola_constants(nfft_ola, sr)
    pad_l = nfft_ola
    n_frames = (n_samples + pad_l + hop_ola - 1) // hop_ola + 2
    total_len = (n_frames - 1) * hop_ola + nfft_ola

    # Exact time-mapped frame centers -> control-grid positions (no 4 ms stretch)
    frame_centers = np.arange(n_frames, dtype=np.float64) * hop_ola + (nfft_ola // 2) - pad_l
    ctrl_pos_frames = np.clip(frame_centers * (tele.fs_ctrl / float(sr)), 0.0, float(len(tele.t_s) - 1))
    ctrl_idx = np.arange(len(tele.t_s), dtype=np.float64)

    f_pw_frames = np.interp(ctrl_pos_frames, ctrl_idx, tele.propwash).astype(np.float32)
    f_punch_frames = np.interp(ctrl_pos_frames, ctrl_idx, tele.punch).astype(np.float32)
    f_air_frames = np.interp(ctrl_pos_frames, ctrl_idx, tele.airflow).astype(np.float32)

    body_knob = float(tun["body_thickness"])
    comb_w = np.asarray(cfg["comb_weights"], dtype=np.float32)
    # P1-03: True shaft harmonic = 1 / blades (e.g. BPF/3 for 3-blade props)
    harm_muls = np.asarray([1.0 / blades, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
    q_eff = np.float32(float(cfg["comb_q"]) * float(prof.get("comb_q_scale", 1.0)) * (0.74 + 0.72 * crisp))
    crisp_harm_tilt = np.asarray(
        [
            0.70 + 0.45 * body_knob,
            1.00,
            0.55 + 0.72 * crisp,
            0.35 + 0.95 * crisp,
            0.22 + 1.05 * crisp,
            0.15 + 1.05 * crisp,
            0.10 + 1.00 * crisp,
        ],
        dtype=np.float32,
    )
    eff_comb_w = comb_w * crisp_harm_tilt

    # -----------------------------------------------------------------------
    # Layer 1A (Aero-Resonant Comb) + Layer 1B (Blade-Pass Core):
    # Rendered motor-by-motor so per-motor full-length arrays are freed immediately!
    # -----------------------------------------------------------------------
    comb_acc = np.zeros((total_len, 2), dtype=np.float32)
    pulse_acc = np.zeros((n_samples, 2), dtype=np.float32)
    blade_chop_avg = np.zeros(n_samples, dtype=np.float32)
    f_bpf_sum = np.zeros(n_frames, dtype=np.float32)

    for m_idx in range(4):
        m_ctrl = np.clip(tele.motor_norm[:, m_idx], 0.0, 1.0)
        if tele.rpm_mech is not None:
            rpm_c = np.maximum(rpm_idle * 0.65, tele.rpm_mech[:, m_idx] * pitch_scale) * (1.0 + 0.15 * detune[m_idx])
        else:
            rpm_c = (rpm_idle + (rpm_max - rpm_idle) * np.power(m_ctrl, rpm_curve)) * tele.vbat_scale * (1.0 + detune[m_idx])
        amp_base_c = amp_floor + (1.0 - amp_floor) * np.power(m_ctrl, amp_exp) + punch_amp_w * tele.punch

        f_bpf_m = _render_single_motor_comb_and_pulse_f32(
            m_idx=m_idx,
            rng=motor_rngs[m_idx],
            n_samples=n_samples,
            sr=sr,
            fs_ctrl=tele.fs_ctrl,
            m_ctrl=m_ctrl,
            rpm_c=rpm_c,
            amp_base_c=amp_base_c,
            pw_ctrl=tele.propwash,
            punch_ctrl=tele.punch,
            f_pw_frames=f_pw_frames,
            ctrl_pos_frames=ctrl_pos_frames,
            ctrl_idx=ctrl_idx,
            motor_pan=motor_pans[m_idx],
            pan_gains=motor_pan_gains[m_idx],
            blades=blades,
            crisp=crisp,
            pw_strength=pw_strength,
            pw_w=pw_w,
            eff_comb_w=eff_comb_w,
            harm_muls=harm_muls,
            q_eff=q_eff,
            comb_acc=comb_acc,
            pulse_acc=pulse_acc,
            blade_chop_avg=blade_chop_avg,
        )
        f_bpf_sum += f_bpf_m

    f_bpf_avg = f_bpf_sum * np.float32(0.25)
    del f_bpf_sum

    mix = comb_acc[pad_l : pad_l + n_samples].copy()
    del comb_acc
    mix *= np.float32(0.54 / float(ola_norm))

    # P1-02: Calibrated subordinate blade-pass core (eliminates steady-state synth/organ whistle)
    pulse_acc *= np.float32(master_ctx.pulse_mix_gain)
    mix += pulse_acc
    del pulse_acc

    # -----------------------------------------------------------------------
    # Layer 2 (Silky High-Air) + Layer 3 (Gated Propwash) accumulated in place
    # -----------------------------------------------------------------------
    load_ctrl_avg = np.mean(tele.motor_norm, axis=1)
    _ola_accents_f32(
        air_rng=air_rng,
        pw_rng=pw_rng,
        n_samples=n_samples,
        sr=sr,
        fs_ctrl=tele.fs_ctrl,
        f_bpf_avg=f_bpf_avg,
        f_pw=f_pw_frames,
        f_punch=f_punch_frames,
        f_air=f_air_frames,
        load_ctrl=load_ctrl_avg,
        blade_chop_avg=blade_chop_avg,
        cfg=cfg,
        tun=tun,
        out_mix=mix,
    )
    del blade_chop_avg

    # -----------------------------------------------------------------------
    # Layer 4: Acoustic Body Contour + Dedicated 2.2-6.5 kHz De-Harsh + BGM Mid-Pocket
    # -----------------------------------------------------------------------
    mix = _block_fft_filter_f32(
        mix,
        sr,
        lambda freqs: _build_body_deharsh_eq(freqs, cfg, tun, fingerprint=fingerprint, prof=prof, include_bgm_cut=True),
    )

    # -----------------------------------------------------------------------
    # Layer 5: Healthy Near-Field Stereo Field + Subtle Attitude Motion Pan
    # -----------------------------------------------------------------------
    shift_c = np.clip((tele.gyro_dps[:, 0] * 0.72 + tele.gyro_dps[:, 2] * 0.28) / 620.0, -0.24, 0.24) * sw
    shift_s = _upsample_ctrl_f32(shift_c, n_samples, fs_ctrl=tele.fs_ctrl, sr_audio=sr)
    mid = np.float32(0.5) * (mix[:, 0] + mix[:, 1])
    side = np.float32(0.5) * (mix[:, 0] - mix[:, 1]) * np.float32(sw * 1.45)
    del mix
    stereo_L = mid * (np.float32(1.0) - np.float32(0.36) * shift_s) + side
    stereo_R = mid * (np.float32(1.0) + np.float32(0.36) * shift_s) - side
    del mid, side, shift_s

    if sw > 0.02:
        r_g = np.float32(0.065 * sw)
        refl_L = _apply_fractional_delay_f32(stereo_R, 0.0014 * sr)
        refl_L *= r_g
        refl_R = _apply_fractional_delay_f32(stereo_L, 0.0018 * sr)
        refl_R *= r_g
        stereo_L += refl_L
        stereo_R += refl_R
        del refl_L, refl_R
    stereo = np.stack([stereo_L, stereo_R], axis=1)
    del stereo_L, stereo_R

    if tele.valid_mask is not None and np.any(tele.valid_mask < 0.999):
        vm_s = _upsample_ctrl_f32(tele.valid_mask, n_samples, fs_ctrl=tele.fs_ctrl, sr_audio=sr)
        stereo *= vm_s[:, None]
        del vm_s

    # -----------------------------------------------------------------------
    # Layer 6: Shared-Context Throttle-Breathing Master Chain + Exact Sample Trim
    # -----------------------------------------------------------------------
    trim_lead_n = int(tele.trim_lead_n)
    trim_len_n = tele.trim_len_n
    mastered, metrics = _cinematic_master_chain_f32(
        stereo,
        sr,
        breath_knob=breath,
        target_rms_dbfs=float(prof["target_rms_dbfs"]),
        loudness_db=float(tun["loudness_db"]),
        master_ctx=master_ctx,
        trim_lead_n=trim_lead_n,
        trim_len_n=trim_len_n,
    )
    del stereo

    out_dur_s = len(mastered) / float(sr)

    dither = (
        dither_rng.uniform(-0.5, 0.5, size=mastered.shape).astype(np.float32)
        + dither_rng.uniform(-0.5, 0.5, size=mastered.shape).astype(np.float32)
    ) * np.float32(1.0 / 32768.0)
    pcm16 = np.clip(np.round((mastered + dither) * np.float32(32767.0)), -32768, 32767).astype(np.int16)
    del mastered, dither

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
        f"本地物理引擎 v4.5 合成完成 [{cfg['short']} · {prof['label']}{fusion_tag}] "
        f"48kHz 立体声 {out_dur_s:.2f}s | RMS {metrics['rms_dbfs']} dBFS | 峰值 {metrics['peak_dbfs']} dBFS | 耗时 {elapsed_ms/1000:.2f}s"
    )
    return {
        "wav_path": out_wav_path,
        "sample_rate": sr,
        "channels": CHANNELS,
        "duration_s": round(out_dur_s, 3),
        "frames": len(pcm16),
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
    start_s: Optional[float] = None,
    clip_duration_s: Optional[float] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict:
    if bbl_data is None:
        if log_cb:
            log_cb(f"正在原生解码黑匣子 {os.path.basename(bbl_path)}...")
        bbl_data = parse_bbl(bbl_path)
    tele = telemetry_from_bbl(
        bbl_data,
        preset=preset,
        max_duration_s=max_duration_s,
        start_s=start_s,
        clip_duration_s=clip_duration_s,
    )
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
    start_s: Optional[float] = None,
    clip_duration_s: Optional[float] = None,
    parsed_log: Optional[Dict] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict:
    if log_cb:
        tag = "（启用 O4 2000Hz 陀螺仪跨源融合）" if o4_fusion else ""
        log_cb(f"正在解析遥控器日志 {os.path.basename(log_path)}{tag}...")
    tele = telemetry_from_flylog(
        log_path,
        preset=preset,
        o4_fusion=o4_fusion,
        max_duration_s=max_duration_s,
        start_s=start_s,
        clip_duration_s=clip_duration_s,
        parsed_log=parsed_log,
    )
    return synthesize_telemetry_to_wav(
        tele,
        out_wav_path,
        preset=preset,
        style=style,
        tuning=tuning,
        fingerprint=fingerprint,
        log_cb=log_cb,
    )
