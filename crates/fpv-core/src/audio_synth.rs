//! Pure-Rust v4.5 "电影引擎" (Clean Cinematic Engine) physically-grounded FPV quadcopter
//! audio synthesis engine (48 kHz / 16-bit Stereo lossless).
//!
//! Parallelized per-motor via `rayon` with deterministic SHA-256-seeded `Xoshiro256++`
//! per layer/motor, achieving bit-stable reproducibility and >10x speedup over Python NumPy.

use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::alac::{read_wav_pcm16_stereo, write_wav_pcm16_stereo};
use crate::bbl_parser::{BblData, parse_bbl};
use crate::dsp::{
    asymmetric_smooth_1d, asymmetric_smooth_nd, bandpass_rms_ctrl_cols, fit_o4_to_body_rotation,
    gradient_1d, interp_1d, interp_nd, mat_mul_row, resample_antialiased_3d, smooth_1d,
};
use crate::error::{FpvError, Result};
use crate::flylog::{FlylogData, MAX_SYNTH_DURATION_S, parse_flylog};
use crate::o4_imu::O4OmegaData;

pub const SAMPLE_RATE: u32 = 48_000;
pub const CHANNELS: u16 = 2;
const GAUSS_Q_FACTOR: f64 = 1.665_109_222_315_395_4; // 2 * sqrt(ln 2)

// ---------------------------------------------------------------------------
// Presets, 4 Styles & 9-Slider Tuning Schema (Single Source of Truth)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DronePresetId {
    Cinewhoop,
    Tinywhoop,
    Freestyle,
}

impl DronePresetId {
    pub const ALL: [Self; 3] = [Self::Cinewhoop, Self::Tinywhoop, Self::Freestyle];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cinewhoop => "cinewhoop",
            Self::Tinywhoop => "tinywhoop",
            Self::Freestyle => "freestyle",
        }
    }

    pub fn parse_id(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "tinywhoop" => Self::Tinywhoop,
            "freestyle" => Self::Freestyle,
            _ => Self::Cinewhoop,
        }
    }

    pub fn config(self) -> &'static DronePresetConfig {
        match self {
            Self::Cinewhoop => &PRESET_CINEWHOOP,
            Self::Tinywhoop => &PRESET_TINYWHOOP,
            Self::Freestyle => &PRESET_FREESTYLE,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoundStyleId {
    Cinematic,
    BgmBed,
    Realistic,
    Pure,
}

impl SoundStyleId {
    pub const ALL: [Self; 4] = [Self::Cinematic, Self::BgmBed, Self::Realistic, Self::Pure];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cinematic => "cinematic",
            Self::BgmBed => "bgm_bed",
            Self::Realistic => "realistic",
            Self::Pure => "pure",
        }
    }

    pub fn parse_id(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "bgm_bed" => Self::BgmBed,
            "realistic" => Self::Realistic,
            "pure" => Self::Pure,
            _ => Self::Cinematic,
        }
    }

    pub fn profile(self) -> &'static SoundProfileConfig {
        match self {
            Self::Cinematic => &STYLE_CINEMATIC,
            Self::BgmBed => &STYLE_BGM_BED,
            Self::Realistic => &STYLE_REALISTIC,
            Self::Pure => &STYLE_PURE,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DronePresetConfig {
    pub label: &'static str,
    pub short: &'static str,
    pub blades: f64,
    pub rpm_idle: f64,
    pub rpm_max: f64,
    pub rpm_curve: f64,
    pub motor_tau_up: f64,
    pub motor_tau_down: f64,
    pub detune: [f64; 4],
    pub comb_weights: [f32; 7],
    pub comb_q: f64,
    pub pulse_weights: [f32; 6],
    pub body_eq_hz: [f64; 13],
    pub body_eq_db: [f64; 13],
    pub body_center_hz: f64,
    pub pw_band_hz: (f64, f64),
    pub punch_band_hz: (f64, f64),
    pub air_hpf_hz: f64,
    pub air_center_mul: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TuningParams {
    pub pitch_scale: f64,
    pub motor_crispness: f64,
    pub body_thickness: f64,
    pub air_whoosh: f64,
    pub propwash_rip: f64,
    pub deharsh: f64,
    pub dynamic_breath: f64,
    pub stereo_width: f64,
    pub loudness_db: f64,
}

impl Default for TuningParams {
    fn default() -> Self {
        STYLE_CINEMATIC.defaults
    }
}

impl TuningParams {
    pub fn clamped(mut self) -> Self {
        self.pitch_scale = self.pitch_scale.clamp(0.66, 1.46);
        self.motor_crispness = self.motor_crispness.clamp(0.0, 1.0);
        self.body_thickness = self.body_thickness.clamp(0.0, 1.0);
        self.air_whoosh = self.air_whoosh.clamp(0.0, 1.0);
        self.propwash_rip = self.propwash_rip.clamp(0.0, 1.0);
        self.deharsh = self.deharsh.clamp(0.0, 1.0);
        self.dynamic_breath = self.dynamic_breath.clamp(0.0, 1.0);
        self.stereo_width = self.stereo_width.clamp(0.0, 1.0);
        self.loudness_db = self.loudness_db.clamp(-12.0, 3.0);
        self
    }

    pub fn get_by_key(&self, key: &str) -> f64 {
        match key {
            "pitch_scale" => self.pitch_scale,
            "motor_crispness" => self.motor_crispness,
            "body_thickness" => self.body_thickness,
            "air_whoosh" => self.air_whoosh,
            "propwash_rip" => self.propwash_rip,
            "deharsh" => self.deharsh,
            "dynamic_breath" => self.dynamic_breath,
            "stereo_width" => self.stereo_width,
            "loudness_db" => self.loudness_db,
            _ => 0.0,
        }
    }

    pub fn set_by_key(&mut self, key: &str, val: f64) {
        if !val.is_finite() {
            return;
        }
        match key {
            "pitch_scale" => self.pitch_scale = val.clamp(0.66, 1.46),
            "motor_crispness" => self.motor_crispness = val.clamp(0.0, 1.0),
            "body_thickness" => self.body_thickness = val.clamp(0.0, 1.0),
            "air_whoosh" => self.air_whoosh = val.clamp(0.0, 1.0),
            "propwash_rip" => self.propwash_rip = val.clamp(0.0, 1.0),
            "deharsh" => self.deharsh = val.clamp(0.0, 1.0),
            "dynamic_breath" => self.dynamic_breath = val.clamp(0.0, 1.0),
            "stereo_width" => self.stereo_width = val.clamp(0.0, 1.0),
            "loudness_db" => self.loudness_db = val.clamp(-12.0, 3.0),
            _ => {}
        }
    }

    pub fn modified_count_vs(&self, base: &Self) -> usize {
        TUNING_META
            .iter()
            .filter(|m| (self.get_by_key(m.key) - base.get_by_key(m.key)).abs() > 1e-4)
            .count()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SoundProfileConfig {
    pub label: &'static str,
    pub desc: &'static str,
    pub defaults: TuningParams,
    pub target_rms_dbfs: f64,
    pub pulse_rel_db: f64,
    pub comb_q_scale: f64,
    pub bgm_mid_center_hz: f64,
    pub bgm_mid_width_oct: f64,
    pub bgm_mid_cut_db: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct TuningSliderMeta {
    pub key: &'static str,
    pub label: &'static str,
    pub min: f64,
    pub max: f64,
    pub step: f64,
    pub unit: &'static str,
    pub what: &'static str,
    pub left_right: &'static str,
    pub tip: &'static str,
}

pub const PRESET_CINEWHOOP: DronePresetConfig = DronePresetConfig {
    label: "2–3.5 寸涵道机（Pavo20 Pro II）",
    short: "2–3.5 寸涵道机",
    blades: 3.0,
    rpm_idle: 4800.0,
    rpm_max: 26500.0,
    rpm_curve: 0.94,
    motor_tau_up: 0.013,
    motor_tau_down: 0.035,
    detune: [-0.008, 0.006, -0.004, 0.009],
    comb_weights: [0.16, 1.00, 0.68, 0.42, 0.25, 0.14, 0.075],
    comb_q: 7.20,
    pulse_weights: [0.06, 0.72, 0.56, 0.30, 0.15, 0.07],
    body_eq_hz: [
        35.0, 80.0, 160.0, 260.0, 440.0, 780.0, 1400.0, 2400.0, 4200.0, 7500.0, 12500.0, 20000.0,
        24000.0,
    ],
    body_eq_db: [
        -16.0, -5.5, 0.2, 2.4, 1.6, 1.2, 0.6, -0.8, -2.4, -5.2, -9.5, -15.0, -21.0,
    ],
    body_center_hz: 265.0,
    pw_band_hz: (300.0, 2200.0),
    punch_band_hz: (110.0, 260.0),
    air_hpf_hz: 850.0,
    air_center_mul: 3.0,
};

pub const PRESET_TINYWHOOP: DronePresetConfig = DronePresetConfig {
    label: "65–75 mm 小圈机（Caddx P18）",
    short: "65–75 mm 小圈机",
    blades: 3.0,
    rpm_idle: 6800.0,
    rpm_max: 33000.0,
    rpm_curve: 0.96,
    motor_tau_up: 0.011,
    motor_tau_down: 0.028,
    detune: [-0.010, 0.007, -0.005, 0.011],
    comb_weights: [0.10, 1.00, 0.62, 0.36, 0.20, 0.11, 0.055],
    comb_q: 7.80,
    pulse_weights: [0.04, 0.70, 0.52, 0.26, 0.12, 0.05],
    body_eq_hz: [
        35.0, 100.0, 200.0, 360.0, 650.0, 1150.0, 2000.0, 3400.0, 5600.0, 9000.0, 14000.0, 20000.0,
        24000.0,
    ],
    body_eq_db: [
        -20.0, -9.5, -3.0, 1.2, 1.8, 1.4, 0.6, -1.2, -3.2, -6.5, -11.0, -16.5, -22.0,
    ],
    body_center_hz: 360.0,
    pw_band_hz: (400.0, 2600.0),
    punch_band_hz: (150.0, 320.0),
    air_hpf_hz: 1050.0,
    air_center_mul: 3.1,
};

pub const PRESET_FREESTYLE: DronePresetConfig = DronePresetConfig {
    label: "4–5 寸花飞机",
    short: "4–5 寸花飞机",
    blades: 3.0,
    rpm_idle: 3200.0,
    rpm_max: 20500.0,
    rpm_curve: 0.92,
    motor_tau_up: 0.017,
    motor_tau_down: 0.044,
    detune: [-0.007, 0.005, -0.0035, 0.0075],
    comb_weights: [0.22, 1.00, 0.76, 0.50, 0.32, 0.18, 0.10],
    comb_q: 6.30,
    pulse_weights: [0.09, 0.74, 0.60, 0.34, 0.18, 0.09],
    body_eq_hz: [
        30.0, 70.0, 140.0, 220.0, 400.0, 740.0, 1350.0, 2400.0, 4200.0, 7500.0, 12500.0, 20000.0,
        24000.0,
    ],
    body_eq_db: [
        -12.0, -2.5, 2.2, 3.2, 1.8, 1.2, 0.8, -0.6, -2.2, -5.5, -10.0, -15.5, -22.0,
    ],
    body_center_hz: 210.0,
    pw_band_hz: (220.0, 2000.0),
    punch_band_hz: (90.0, 220.0),
    air_hpf_hz: 720.0,
    air_center_mul: 3.2,
};

pub const STYLE_CINEMATIC: SoundProfileConfig = SoundProfileConfig {
    label: "电影引擎（默认）",
    desc: "以真实灵动的高转速桨叶共鸣为主角，只点缀轻盈丝滑切风与干脆洗桨，耐听且极易贴合 BGM 剪辑",
    defaults: TuningParams {
        pitch_scale: 1.00,
        motor_crispness: 0.50,
        body_thickness: 0.38,
        air_whoosh: 0.22,
        propwash_rip: 0.38,
        deharsh: 0.62,
        dynamic_breath: 0.68,
        stereo_width: 0.58,
        loudness_db: 0.0,
    },
    target_rms_dbfs: -16.1,
    pulse_rel_db: -7.4,
    comb_q_scale: 1.00,
    bgm_mid_center_hz: 720.0,
    bgm_mid_width_oct: 0.76,
    bgm_mid_cut_db: 0.0,
};

pub const STYLE_BGM_BED: SoundProfileConfig = SoundProfileConfig {
    label: "BGM 氛围打底",
    desc: "专为配乐剪辑设计：强柔化 2.2–6.5 kHz 人声/旋律冲突区、清瘦低频让位鼓点、轻柔中频让位，默认降音量做电影速度感铺底",
    defaults: TuningParams {
        pitch_scale: 0.98,
        motor_crispness: 0.28,
        body_thickness: 0.20,
        air_whoosh: 0.18,
        propwash_rip: 0.24,
        deharsh: 0.84,
        dynamic_breath: 0.74,
        stereo_width: 0.50,
        loudness_db: -4.0,
    },
    target_rms_dbfs: -16.5,
    pulse_rel_db: -10.6,
    comb_q_scale: 0.86,
    bgm_mid_center_hz: 720.0,
    bgm_mid_width_oct: 0.76,
    bgm_mid_cut_db: -2.4,
};

pub const STYLE_REALISTIC: SoundProfileConfig = SoundProfileConfig {
    label: "真实机载（GoPro 感）",
    desc: "更清亮生猛的 4 电机微差拍频、更明显的切风速度感与洗桨撕裂瞬态，还原无破音的高清机载实拍感",
    defaults: TuningParams {
        pitch_scale: 1.04,
        motor_crispness: 0.76,
        body_thickness: 0.46,
        air_whoosh: 0.50,
        propwash_rip: 0.72,
        deharsh: 0.24,
        dynamic_breath: 0.64,
        stereo_width: 0.68,
        loudness_db: 0.0,
    },
    target_rms_dbfs: -15.4,
    pulse_rel_db: -4.6,
    comb_q_scale: 1.04,
    bgm_mid_center_hz: 720.0,
    bgm_mid_width_oct: 0.76,
    bgm_mid_cut_db: 0.0,
};

pub const STYLE_PURE: SoundProfileConfig = SoundProfileConfig {
    label: "极简纯净跟手",
    desc: "极低风噪与洗桨干扰、油门音高响应干净利落，适合偏爱超纯净马达线条感的飞手或快速 AB 对比",
    defaults: TuningParams {
        pitch_scale: 1.02,
        motor_crispness: 0.64,
        body_thickness: 0.26,
        air_whoosh: 0.04,
        propwash_rip: 0.12,
        deharsh: 0.46,
        dynamic_breath: 0.70,
        stereo_width: 0.48,
        loudness_db: 0.0,
    },
    target_rms_dbfs: -16.1,
    pulse_rel_db: -5.6,
    comb_q_scale: 1.05,
    bgm_mid_center_hz: 720.0,
    bgm_mid_width_oct: 0.76,
    bgm_mid_cut_db: 0.0,
};

pub const TUNING_META: [TuningSliderMeta; 9] = [
    TuningSliderMeta {
        key: "pitch_scale",
        label: "音高 / 转速倍率",
        min: 0.66,
        max: 1.46,
        step: 0.02,
        unit: "x",
        what: "整体拉高或压低四只电机与螺旋桨的基准音调。",
        left_right: "往左拉（<1.0×）：声音更低沉稳重，像大寸机；往右拉（>1.0×）：更轻盈高亢，像高 KV 敏捷小飞机。",
        tip: "觉得声音发闷像大风扇时往右拉到 1.05×–1.20×；觉得太尖细时往左压到 0.85×–0.95×。",
    },
    TuningSliderMeta {
        key: "motor_crispness",
        label: "电机音色清脆度",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "%",
        what: "控制螺旋桨气动共鸣与清脆机械谐波之间的质感平衡。",
        left_right: "往左拉：更偏柔和丝滑的空气涡轮感；往右拉：桨叶切音与油门线条更清脆犀利、抓耳跟手。",
        tip: "叠人声或抒情 BGM 建议 25%–45%；想突出穿越机酷炫引擎线条和推油爽感建议 50%–75%。",
    },
    TuningSliderMeta {
        key: "body_thickness",
        label: "机身 / 低频厚度",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "%",
        what: "调节 160–440 Hz 机身与涵道腔体共鸣带来的厚实力量感。",
        left_right: "往左拉：声音更清瘦轻快、彻底不闷；往右拉：中低频更饱满扎实、有大马力推背感。",
        tip: "视频要配重鼓点/电音 BGM 时拉低到 15%–30% 避免低频打架；裸声出片 35%–55% 最自然。",
    },
    TuningSliderMeta {
        key: "air_whoosh",
        label: "切风 / 空气感",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "%",
        what: "桨叶高速扫过空气时的丝滑高频风声（已做高通去浑浊，怠速几乎不响）。",
        left_right: "拉到 0%：彻底零风噪，极致纯净引擎声；往右拉：增强高速冲刺的速度感与真实机载空气感。",
        tip: "讨厌沙沙风声可直接降到 0%–20%；拍贴地穿行或俯冲时调到 25%–50% 很有临场感。",
    },
    TuningSliderMeta {
        key: "propwash_rip",
        label: "洗桨 / 急转撕裂",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "%",
        what: "急转弯、俯冲拉起或急刹切入乱流时的“哒哒/唰”撕裂冲击（平稳飞行自动静默不误触发）。",
        left_right: "拉到 0%：全程顺滑丝绸感；往右拉：急转弯和急拉油门的动作冲击力更生猛抓耳。",
        tip: "平稳航拍或室内运镜建议 15%–35%；花飞翻滚、急弯甩尾调到 50%–75% 特别带感。",
    },
    TuningSliderMeta {
        key: "deharsh",
        label: "高频去刺耳柔化",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "%",
        what: "专门柔化 2.2–6.5 kHz 最容易刮耳朵、听久发累的高频尖啸区。",
        left_right: "往左拉：保留更多生猛明亮的高频细节（贴近 GoPro 直出）；往右拉：越温润丝滑、越久听不累。",
        tip: "强烈建议出片保持 50%–70%；要叠 BGM 音乐或长时间播放拉到 75%–90% 瞬间顺耳高级。",
    },
    TuningSliderMeta {
        key: "dynamic_breath",
        label: "油门呼吸反差",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "%",
        what: "控制怠速/收油门时的安静程度，与猛推油门爆发瞬间的音量落差。",
        left_right: "往左拉：全程音量更平稳均匀；往右拉：收油门瞬间安静干净，一推油门爆发感十足。",
        tip: "视频创作推荐 60%–80%，能完美放大俯冲收油→拉升爆发的电影节奏与画面呼吸感。",
    },
    TuningSliderMeta {
        key: "stereo_width",
        label: "立体声宽度",
        min: 0.0,
        max: 1.0,
        step: 0.02,
        unit: "%",
        what: "控制四只电机的左右声场开合度，以及翻滚/转向时的轻微声像流动。",
        left_right: "拉到 0%：居中凝聚的单声道感；往右拉：左右声场更开阔，转向翻滚更有空间包裹感。",
        tip: "手机外放与耳机兼顾推荐 45%–65%；不建议盲目拉满 100%，适中立体声最扎实不发虚。",
    },
    TuningSliderMeta {
        key: "loudness_db",
        label: "输出响度微调",
        min: -12.0,
        max: 3.0,
        step: 0.5,
        unit: "dB",
        what: "整体调大或调小最终合成音轨的输出音量（内置防爆音保护）。",
        left_right: "往左拉（负 dB）：声音变轻，把主舞台让给配乐；往右拉（正 dB）：更饱满响亮。",
        tip: "裸声成片保持 0 dB 左右；如果打算剪辑时直接铺 BGM，提前降到 -4 到 -8 dB 超级省事。",
    },
];

// ---------------------------------------------------------------------------
// Data Structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcousticFingerprint {
    pub freqs_hz: Vec<f64>,
    pub gain_db: Vec<f64>,
    pub strength: f64,
    pub differential: bool,
}

#[derive(Debug, Clone)]
pub struct O4FusionInput<'a> {
    pub o4: &'a O4OmegaData,
    pub offset_s: f64,
    pub r_o4_to_body: Option<[[f64; 3]; 3]>,
    pub rot_confidence: f64,
}

#[derive(Debug, Clone)]
pub struct FlightTelemetry {
    pub t_s: Vec<f64>,
    pub fs_ctrl: f64,
    pub duration_s: f64,
    pub motor_norm: Vec<[f64; 4]>,
    pub rpm_mech: Option<Vec<[f64; 4]>>,
    pub gyro_dps: Vec<[f64; 3]>,
    pub propwash: Vec<f64>,
    pub punch: Vec<f64>,
    pub airflow: Vec<f64>,
    pub vbat_scale: Vec<f64>,
    pub source_kind: &'static str,
    pub o4_fused: bool,
    pub trim_lead_n: usize,
    pub trim_len_n: Option<usize>,
    pub valid_mask: Option<Vec<f64>>,
    pub gap_intervals: Vec<(f64, f64)>,
    pub ref_load_full: f64,
    pub stable_seed: u64,
}

#[derive(Debug, Clone, Copy)]
struct MasteringContext {
    pulse_mix_gain: f64,
    pre_ref_rms: f64,
    post_comp_ref_rms: f64,
    measured_pulse_rel_db: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthMetrics {
    pub rms_dbfs: f64,
    pub peak_dbfs: f64,
    pub crest_db: f64,
    pub stereo_corr: f64,
    pub limiter_gr_max_db: f64,
    pub limiter_active_pct: f64,
    pub pulse_rel_db: f64,
}

#[derive(Debug, Clone)]
pub struct SynthOutput {
    pub pcm16: Vec<[i16; 2]>,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_s: f64,
    pub frames: usize,
    pub render_ms: u64,
    pub preset: DronePresetId,
    pub style: SoundStyleId,
    pub o4_fused: bool,
    pub metrics: SynthMetrics,
}

// ---------------------------------------------------------------------------
// Deterministic RNG Helpers (SHA-256 Seeded Xoshiro256++ + Marsaglia Polar)
// ---------------------------------------------------------------------------

struct FastRng {
    s: [u64; 4],
    spare: Option<f32>,
}

impl FastRng {
    fn from_tag(stable_seed: u64, tag: &str) -> Self {
        let mut h = Sha256::new();
        h.update(stable_seed.to_le_bytes());
        h.update(tag.as_bytes());
        let dig: [u8; 32] = h.finalize().into();
        let mut s = [
            u64::from_le_bytes(dig[0..8].try_into().unwrap()),
            u64::from_le_bytes(dig[8..16].try_into().unwrap()),
            u64::from_le_bytes(dig[16..24].try_into().unwrap()),
            u64::from_le_bytes(dig[24..32].try_into().unwrap()),
        ];
        if s == [0; 4] {
            s[0] = 0x9E37_79B9_7F4A_7C15;
        }
        Self { s, spare: None }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let res = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    #[inline(always)]
    fn uniform_01_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    #[inline(always)]
    fn uniform_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform_01_f64()
    }

    /// Fast zero-trig Marsaglia polar Gaussian in float32 (exact N(0,1)).
    #[inline(always)]
    fn next_gauss_f32(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        const SCALE: f32 = 2.0 / ((1u32 << 24) as f32);
        loop {
            let r = self.next_u64();
            let u = ((r & 0x00FF_FFFF) as f32) * SCALE - 1.0;
            let v = (((r >> 24) & 0x00FF_FFFF) as f32) * SCALE - 1.0;
            let s2 = u * u + v * v;
            if s2 > 1e-12 && s2 < 1.0 {
                let m = (-2.0 * s2.ln() / s2).sqrt();
                self.spare = Some(v * m);
                return u * m;
            }
        }
    }

    /// Fast 1-LSB stereo TPDF dither pair from a single u64 draw.
    #[inline(always)]
    fn next_tpdf_pair(&mut self) -> (f32, f32) {
        let r = self.next_u64();
        const INV: f32 = 1.0 / (65536.0 * 32768.0);
        let a = (r & 0xFFFF) as i32 - 32768;
        let b = ((r >> 16) & 0xFFFF) as i32 - 32768;
        let c = ((r >> 32) & 0xFFFF) as i32 - 32768;
        let d = ((r >> 48) & 0xFFFF) as i32 - 32768;
        ((a + b) as f32 * INV, (c + d) as f32 * INV)
    }

    fn fill_gauss_f32(&mut self, buf: &mut [f32]) {
        for v in buf.iter_mut() {
            *v = self.next_gauss_f32();
        }
    }
}

// ---------------------------------------------------------------------------
// Active Flight Window Finder (Fast 20s Preview)
// ---------------------------------------------------------------------------

fn percentile_sorted_slice(vals: &[f64], pct: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let pos = (pct / 100.0).clamp(0.0, 1.0) * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(s.len() - 1);
    let frac = pos - lo as f64;
    s[lo] + (s[hi] - s[lo]) * frac
}

pub fn find_active_flight_start(
    t_s: &[f64],
    throttle_01: &[f64],
    clip_duration_s: f64,
    gap_intervals: &[(f64, f64)],
) -> f64 {
    if t_s.len() < 20 {
        return 0.0;
    }
    let t0_ref = t_s[0];
    let total_dur = t_s[t_s.len() - 1] - t0_ref;
    if total_dur <= clip_duration_s + 1.0 {
        return 0.0;
    }

    let fs_scan = 10.0;
    let n_grid = (total_dur * fs_scan).ceil() as usize;
    let t_grid: Vec<f64> = (0..n_grid).map(|k| k as f64 / fs_scan).collect();
    let t_rel: Vec<f64> = t_s.iter().map(|&t| t - t0_ref).collect();
    let thr_clamped: Vec<f64> = throttle_01.iter().map(|&v| v.clamp(0.0, 1.0)).collect();
    let mut thr = interp_1d(&t_grid, &t_rel, &thr_clamped);
    let win_n = ((clip_duration_s * fs_scan).round() as usize).max(10);
    if thr.len() <= win_n {
        return 0.0;
    }

    let mut valid_grid = vec![true; t_grid.len()];
    for &(gs, ge) in gap_intervals {
        if ge - gs > 0.15 {
            let gs_r = gs - t0_ref;
            let ge_r = ge - t0_ref;
            for (i, &tg) in t_grid.iter().enumerate() {
                if tg > gs_r && tg < ge_r {
                    valid_grid[i] = false;
                    thr[i] = 0.0;
                }
            }
        }
    }

    let first_air_s = valid_grid
        .iter()
        .zip(&thr)
        .position(|(&v, &th)| v && th > 0.22)
        .map(|i| i as f64 / fs_scan)
        .unwrap_or(0.0);

    let mut dthr = vec![0.0; thr.len()];
    for i in 1..thr.len() {
        dthr[i] = if valid_grid[i] {
            (thr[i] - thr[i - 1]).abs() * fs_scan
        } else {
            0.0
        };
    }

    let step = 5usize; // 0.5 s
    let mut best_clean_score = -1e9f64;
    let mut best_clean_start: Option<f64> = None;
    let mut best_fb_score = -1e9f64;
    let mut best_fb_start = (first_air_s - 0.8).max(0.0);
    let max_i = thr.len() - win_n;

    let mut i = 0usize;
    while i <= max_i {
        let vseg = &valid_grid[i..i + win_n];
        let v_cnt = vseg.iter().filter(|&&v| v).count();
        let valid_frac = v_cnt as f64 / win_n as f64;
        if valid_frac >= 0.20 {
            let seg = &thr[i..i + win_n];
            let dseg = &dthr[i..i + win_n];
            let air_cnt = vseg
                .iter()
                .zip(seg)
                .filter(|&(&v, &s)| v && s > 0.16)
                .count();
            let air_frac = air_cnt as f64 / win_n as f64;
            let valid_vals: Vec<f64> = vseg
                .iter()
                .zip(seg)
                .filter_map(|(&v, &s)| if v { Some(s) } else { None })
                .collect();
            let p95 = percentile_sorted_slice(&valid_vals, 95.0);
            let p15 = percentile_sorted_slice(&valid_vals, 15.0);
            let dyn_span = p95 - p15;
            let mean_v = valid_vals.iter().sum::<f64>() / valid_vals.len() as f64;
            let std_v = (valid_vals
                .iter()
                .map(|&x| (x - mean_v).powi(2))
                .sum::<f64>()
                / valid_vals.len() as f64)
                .sqrt();
            let mean_d: f64 = vseg
                .iter()
                .zip(dseg)
                .filter_map(|(&v, &d)| if v { Some(d) } else { None })
                .sum::<f64>()
                / v_cnt as f64;
            let activity = std_v + 0.35 * mean_d;
            let t_cand = i as f64 / fs_scan;
            let early_bonus = 0.14 * (-(t_cand - first_air_s).max(0.0) / 22.0).exp();
            let lead_idle_pen = if first_air_s - t_cand > 2.0 {
                0.25
            } else {
                0.0
            };
            let base_score =
                0.65 * air_frac + 1.35 * dyn_span + 1.10 * activity + early_bonus - lead_idle_pen;

            if valid_frac >= 0.995 && air_frac >= 0.45 && base_score > best_clean_score {
                best_clean_score = base_score;
                best_clean_start = Some(t_cand);
            }
            let fb_score = base_score + 2.5 * valid_frac;
            if fb_score > best_fb_score {
                best_fb_score = fb_score;
                best_fb_start = t_cand;
            }
        }
        i += step;
    }

    let mut best_start = best_clean_start.unwrap_or(best_fb_start);
    if (best_start - first_air_s).abs() < 1.2 && first_air_s > 0.6 {
        let cand_shift = (first_air_s - 0.6).max(0.0);
        let i_shift = (cand_shift * fs_scan).round() as usize;
        if best_clean_start.is_none()
            || (i_shift + win_n <= valid_grid.len()
                && valid_grid[i_shift..i_shift + win_n]
                    .iter()
                    .filter(|&&v| v)
                    .count() as f64
                    / win_n as f64
                    >= 0.995)
        {
            best_start = cand_shift;
        }
    }
    best_start = best_start.min((total_dur - clip_duration_s).max(0.0));
    (best_start * 100.0).round() / 100.0
}

// ---------------------------------------------------------------------------
// Layer 0: Flight Telemetry Construction (BBL & EdgeTX LOG + O4 Fusion)
// ---------------------------------------------------------------------------

fn build_valid_mask_for_gaps(t_abs: &[f64], gap_intervals: &[(f64, f64)], fade_s: f64) -> Vec<f64> {
    let mut mask = vec![1.0f64; t_abs.len()];
    for &(gs, ge) in gap_intervals {
        if ge - gs <= 0.15 {
            continue;
        }
        let inv_f = 1.0 / fade_s.max(1e-4);
        for (i, &t) in t_abs.iter().enumerate() {
            if t > gs + fade_s && t < ge - fade_s {
                mask[i] = 0.0;
            } else if t >= gs && t <= gs + fade_s {
                mask[i] = mask[i].min((1.0 - (t - gs) * inv_f).clamp(0.0, 1.0));
            } else if t >= ge - fade_s && t <= ge {
                mask[i] = mask[i].min(((t - (ge - fade_s)) * inv_f).clamp(0.0, 1.0));
            }
        }
    }
    mask
}

fn soft_gate_propwash(pw_raw: &[f64], threshold: f64, power: f64) -> Vec<f64> {
    let inv = 1.0 / (1.0 - threshold).max(1e-4);
    pw_raw
        .iter()
        .map(|&v| (((v - threshold).max(0.0) * inv).powf(power)).clamp(0.0, 1.0))
        .collect()
}

fn compute_full_ref_load(
    t_s: &[f64],
    motor_mean_full: &[f64],
    gap_intervals: &[(f64, f64)],
) -> f64 {
    if motor_mean_full.len() < 10 {
        return 0.42;
    }
    let mut active = Vec::new();
    for (&t, &m) in t_s.iter().zip(motor_mean_full) {
        if !m.is_finite() || m <= 0.14 {
            continue;
        }
        let in_gap = gap_intervals.iter().any(|&(gs, ge)| t > gs && t < ge);
        if !in_gap {
            active.push(m);
        }
    }
    let min_req = 10usize.max((0.02 * motor_mean_full.len() as f64) as usize);
    if active.len() >= min_req {
        percentile_sorted_slice(&active, 72.0).clamp(0.24, 0.85)
    } else {
        0.40
    }
}

fn compute_stable_log_seed(source_kind: &str, t_s: &[f64], core: &[[f64; 4]]) -> u64 {
    let mut h = Sha256::new();
    h.update(source_kind.as_bytes());
    let n = t_s.len();
    let last_r = if n > 0 {
        (t_s[n - 1] * 1000.0).round() / 1000.0
    } else {
        0.0
    };
    h.update(format!("|{n}|{last_r}").as_bytes());
    if n > 0 {
        let m = n.min(64);
        for k in 0..m {
            let idx = if m > 1 { (k * (n - 1)) / (m - 1) } else { 0 };
            for &v in &core[idx] {
                let r = (v * 10000.0).round() / 10000.0;
                h.update(r.to_le_bytes());
            }
        }
    }
    let dig = h.finalize();
    u64::from(u32::from_le_bytes([dig[0], dig[1], dig[2], dig[3]]) & 0x7FFF_FFFF)
}

fn compute_window_slice(
    full_dur: f64,
    start_s: Option<f64>,
    clip_duration_s: Option<f64>,
    sr: u32,
) -> (f64, f64, usize, Option<usize>) {
    let sr_f = f64::from(sr);
    let total_n = ((full_dur * sr_f).round() as usize).max(1);
    let st_s = start_s.unwrap_or(0.0).max(0.0);
    let mut start_n = (st_s * sr_f).round() as usize;
    let min_tail = (0.3 * sr_f).round() as usize;
    if start_n >= total_n.saturating_sub(min_tail) {
        start_n = total_n.saturating_sub(sr as usize);
    }

    let end_n = if let Some(req_d) = clip_duration_s.filter(|&d| d > 0.0) {
        let req_n = ((req_d * sr_f).round() as usize).max(min_tail);
        (start_n + req_n).min(total_n)
    } else {
        total_n
    };
    let exact_n = end_n.saturating_sub(start_n).max(min_tail);

    if start_n == 0 && end_n >= total_n {
        return (0.0, full_dur, 0, Some(total_n));
    }
    let lead_pad = (0.60 * sr_f).round() as usize;
    let tail_pad = (0.30 * sr_f).round() as usize;
    let buf_start_n = start_n.saturating_sub(lead_pad);
    let buf_end_n = (end_n + tail_pad).min(total_n);
    let trim_lead_n = start_n - buf_start_n;
    (
        buf_start_n as f64 / sr_f,
        buf_end_n as f64 / sr_f,
        trim_lead_n,
        Some(exact_n),
    )
}

pub fn telemetry_from_bbl(
    bbl: &BblData,
    preset: DronePresetId,
    start_s: Option<f64>,
    clip_duration_s: Option<f64>,
) -> Result<FlightTelemetry> {
    let cfg = preset.config();
    if !bbl.has_motor_data && !bbl.has_valid_rpm {
        return Err(FpvError::Synth(
            "黑匣子 .bbl 缺少四路电机字段（motor[0..3]）且无有效 eRPM 数据，无法合成真实飞行音效"
                .into(),
        ));
    }
    if bbl.has_motor_data && !bbl.has_valid_rpm && bbl.motor_norm.len() >= 50 {
        let max_n = bbl
            .motor_norm
            .iter()
            .flat_map(|r| r.iter())
            .copied()
            .fold(0.0f64, f64::max);
        let min_raw = bbl
            .motor_raw
            .iter()
            .flat_map(|r| r.iter())
            .copied()
            .fold(f64::INFINITY, f64::min);
        let max_raw = bbl
            .motor_raw
            .iter()
            .flat_map(|r| r.iter())
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if max_n <= 1e-5 && (max_raw - min_raw) <= 1e-5 {
            return Err(FpvError::Synth(
                "黑匣子四路电机数据全程恒定为零，疑似未解锁或字段记录异常，已中止以避免生成虚假怠速声"
                    .into(),
            ));
        }
    }

    let full_dur = bbl.duration_s;
    if !full_dur.is_finite() || full_dur <= 0.25 || full_dur > MAX_SYNTH_DURATION_S {
        return Err(FpvError::Synth(format!(
            "黑匣子有效时长异常 ({full_dur:.2}s)，超出安全合成范围 (0.25–{MAX_SYNTH_DURATION_S:.0}s)"
        )));
    }

    let rpm_min_ok = (cfg.rpm_idle * 0.35).max(400.0);
    let rpm_max_ok = cfg.rpm_max * 1.85;

    let mut erpm_clean_src: Option<Vec<[f64; 4]>> = None;
    let mut erpm_ok_src: Option<Vec<[f64; 4]>> = None;
    if let Some(ref erpm_raw) = bbl.erpm
        && bbl.has_valid_rpm
    {
        let n = erpm_raw.len();
        let mut clean = vec![[0.0; 4]; n];
        let mut ok_arr = vec![[0.0; 4]; n];
        for c in 0..4 {
            let mut good_t = Vec::new();
            let mut good_v = Vec::new();
            for i in 0..n {
                let v = erpm_raw[i][c];
                if v.is_finite() && v >= rpm_min_ok && v <= rpm_max_ok {
                    ok_arr[i][c] = 1.0;
                    good_t.push(bbl.t_s[i]);
                    good_v.push(v);
                }
            }
            if good_v.len() == n {
                for i in 0..n {
                    clean[i][c] = erpm_raw[i][c];
                }
            } else if !good_v.is_empty() {
                let interp_c = interp_1d(&bbl.t_s, &good_t, &good_v);
                for i in 0..n {
                    clean[i][c] = interp_c[i];
                }
            } else {
                for row in &mut clean {
                    row[c] = cfg.rpm_idle;
                }
            }
        }
        erpm_clean_src = Some(clean);
        erpm_ok_src = Some(ok_arr);
    }

    let motor_norm_src: Vec<[f64; 4]> = if bbl.has_motor_data {
        bbl.motor_norm.clone()
    } else {
        let rpm_span = (cfg.rpm_max - cfg.rpm_idle).max(1.0);
        let inv_exp = 1.0 / cfg.rpm_curve.max(0.1);
        erpm_clean_src
            .as_ref()
            .unwrap()
            .iter()
            .map(|r| {
                [
                    ((r[0] - cfg.rpm_idle) / rpm_span)
                        .clamp(0.0, 1.0)
                        .powf(inv_exp),
                    ((r[1] - cfg.rpm_idle) / rpm_span)
                        .clamp(0.0, 1.0)
                        .powf(inv_exp),
                    ((r[2] - cfg.rpm_idle) / rpm_span)
                        .clamp(0.0, 1.0)
                        .powf(inv_exp),
                    ((r[3] - cfg.rpm_idle) / rpm_span)
                        .clamp(0.0, 1.0)
                        .powf(inv_exp),
                ]
            })
            .collect()
    };

    let full_m_mean: Vec<f64> = motor_norm_src
        .iter()
        .map(|r| 0.25 * (r[0] + r[1] + r[2] + r[3]))
        .collect();
    let ref_load_full = compute_full_ref_load(&bbl.t_s, &full_m_mean, &bbl.gap_intervals);
    let stable_seed = compute_stable_log_seed("bbl", &bbl.t_s, &motor_norm_src);

    let (buf_start, buf_end, trim_lead_n, trim_len_n) =
        compute_window_slice(full_dur, start_s, clip_duration_s, SAMPLE_RATE);
    let buf_dur = buf_end - buf_start;
    let fs_ctrl = 250.0;
    let dt_ctrl = 1.0 / fs_ctrl;
    let mut t_abs = Vec::new();
    let mut k = 0usize;
    loop {
        let t = buf_start + k as f64 * dt_ctrl;
        if t >= buf_end {
            break;
        }
        t_abs.push(t);
        k += 1;
    }
    if t_abs.len() < 25 {
        return Err(FpvError::Synth("黑匣子有效时长过短，无法合成音频".into()));
    }

    let valid_mask = build_valid_mask_for_gaps(&t_abs, &bbl.gap_intervals, 0.04);
    let mut m_raw = interp_nd(&t_abs, &bbl.t_s, &motor_norm_src);
    let mut g_raw =
        resample_antialiased_3d(&bbl.t_s, &bbl.gyro_dps, &t_abs, fs_ctrl, Some(108.0), None);
    for i in 0..t_abs.len() {
        let vm = valid_mask[i];
        for v in &mut m_raw[i] {
            *v *= vm;
        }
        for v in &mut g_raw[i] {
            *v *= vm;
        }
    }

    let mut rpm_mech = None;
    if let (Some(ec_src), Some(eo_src)) = (&erpm_clean_src, &erpm_ok_src) {
        let n = t_abs.len();
        let mut blended = vec![[0.0; 4]; n];
        let sm_win = ((0.08 * fs_ctrl).round() as usize).max(3);
        let ec_res = interp_nd(&t_abs, &bbl.t_s, ec_src);
        let eo_res = interp_nd(&t_abs, &bbl.t_s, eo_src);
        for c in 0..4 {
            let rc: Vec<f64> = ec_res.iter().map(|r| r[c]).collect();
            let dr = gradient_1d(&rc, dt_ctrl);
            let mut valid_f = vec![0.0; n];
            let mut safe_rc = vec![0.0; n];
            let mut fallback = vec![0.0; n];
            for i in 0..n {
                let fb = cfg.rpm_idle
                    + (cfg.rpm_max - cfg.rpm_idle)
                        * m_raw[i][c].clamp(0.0, 1.0).powf(cfg.rpm_curve);
                fallback[i] = fb;
                let ok = eo_res[i][c] > 0.999
                    && rc[i].is_finite()
                    && rc[i] >= rpm_min_ok
                    && rc[i] <= rpm_max_ok
                    && dr[i].abs() <= 180_000.0;
                if ok {
                    valid_f[i] = 1.0;
                    safe_rc[i] = rc[i];
                } else {
                    safe_rc[i] = fb;
                }
            }
            let conf = smooth_1d(&valid_f, sm_win);
            for i in 0..n {
                blended[i][c] = conf[i] * safe_rc[i] + (1.0 - conf[i]) * fallback[i];
            }
        }
        rpm_mech = Some(blended);
    }

    let m_smooth = asymmetric_smooth_nd(&m_raw, fs_ctrl, cfg.motor_tau_up, cfg.motor_tau_down);

    let vbat_scale = if let Some(ref vb_src) = bbl.vbat
        && vb_src.len() > 10
    {
        let vb_ref = percentile_sorted_slice(vb_src, 92.0);
        if vb_ref > 2.5 {
            let vb_i = interp_1d(&t_abs, &bbl.t_s, vb_src);
            let scaled: Vec<f64> = vb_i
                .into_iter()
                .map(|v| (v / vb_ref).max(0.0).powf(0.72).clamp(0.82, 1.05))
                .collect();
            smooth_1d(&scaled, (0.4 * fs_ctrl) as usize)
        } else {
            vec![1.0; t_abs.len()]
        }
    } else {
        vec![1.0; t_abs.len()]
    };

    let n = t_abs.len();
    let mut m_diff_cols = vec![vec![0.0; n]; 4];
    let mut m_spread_raw = vec![0.0; n];
    for i in 0..n {
        let mean = 0.25 * (m_raw[i][0] + m_raw[i][1] + m_raw[i][2] + m_raw[i][3]);
        let mut var = 0.0;
        for c in 0..4 {
            let d = m_raw[i][c] - mean;
            m_diff_cols[c][i] = d;
            var += d * d;
        }
        m_spread_raw[i] = (0.25 * var).sqrt();
    }
    let hf_motor = bandpass_rms_ctrl_cols(&m_diff_cols, fs_ctrl, 18.0, 110.0, 0.060);
    let m_spread = smooth_1d(&m_spread_raw, (0.065 * fs_ctrl) as usize);

    let g_cols: Vec<Vec<f64>> = (0..3)
        .map(|c| g_raw.iter().map(|r| r[c]).collect())
        .collect();
    let dg0 = gradient_1d(&g_cols[0], dt_ctrl);
    let dg1 = gradient_1d(&g_cols[1], dt_ctrl);
    let dg2 = gradient_1d(&g_cols[2], dt_ctrl);
    let g_acc: Vec<f64> = (0..n)
        .map(|i| (dg0[i] * dg0[i] + dg1[i] * dg1[i] + dg2[i] * dg2[i]).sqrt())
        .collect();
    let g_acc_env = smooth_1d(&g_acc, (0.065 * fs_ctrl) as usize);

    let m_smooth_mean: Vec<f64> = m_smooth
        .iter()
        .map(|r| 0.25 * (r[0] + r[1] + r[2] + r[3]))
        .collect();
    let dthr = gradient_1d(&m_smooth_mean, dt_ctrl);
    let punch_raw: Vec<f64> = dthr
        .iter()
        .map(|&d| ((d - 0.16) / 1.80).clamp(0.0, 1.0))
        .collect();
    let punch_sm = asymmetric_smooth_1d(&punch_raw, fs_ctrl, 0.010, 0.13);

    let mut pw_raw = vec![0.0; n];
    let mut in_flight = vec![0.0; n];
    for i in 0..n {
        let inf = ((m_smooth_mean[i] - 0.08) / 0.14).clamp(0.0, 1.0);
        in_flight[i] = inf;
        pw_raw[i] = (0.50 * (hf_motor[i] / 0.040).clamp(0.0, 1.35)
            + 0.32 * (g_acc_env[i] / 800.0).clamp(0.0, 1.35)
            + 0.20 * (m_spread[i] / 0.13).clamp(0.0, 1.35)
            + 0.25 * punch_sm[i])
            * inf;
    }
    let pw_gated = soft_gate_propwash(&pw_raw, 0.25, 1.35);
    let pw_sm = asymmetric_smooth_1d(&pw_gated, fs_ctrl, 0.015, 0.11);

    let mut tilt_proxy = vec![0.0; n];
    if let Some(ref q_src) = bbl.quat {
        let q_res = interp_nd(&t_abs, &bbl.t_s, q_src);
        let tilt_w = if bbl.quat_scale_confident { 1.0 } else { 0.35 };
        for i in 0..n {
            let q = q_res[i];
            let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
                .sqrt()
                .max(1e-9);
            let q1 = q[1] / norm;
            let q2 = q[2] / norm;
            let cos_t = (1.0 - 2.0 * (q1 * q1 + q2 * q2)).clamp(-1.0, 1.0);
            tilt_proxy[i] = (1.0 - cos_t * cos_t).max(0.0).sqrt().clamp(0.0, 1.0) * tilt_w;
        }
    }
    let mut air_raw = vec![0.0; n];
    for i in 0..n {
        let g_mag = (g_raw[i][0].powi(2) + g_raw[i][1].powi(2) + g_raw[i][2].powi(2)).sqrt();
        air_raw[i] = 0.52 * m_smooth_mean[i]
            + 0.28 * tilt_proxy[i] * in_flight[i]
            + 0.20 * (g_mag / 320.0).clamp(0.0, 1.0) * in_flight[i];
    }
    let air_sm = asymmetric_smooth_1d(&air_raw, fs_ctrl, 0.06, 0.18);

    let t_s: Vec<f64> = t_abs.iter().map(|&t| t - buf_start).collect();
    let propwash: Vec<f64> = pw_sm
        .iter()
        .zip(&valid_mask)
        .map(|(&p, &vm)| p.clamp(0.0, 1.0) * vm)
        .collect();
    let punch: Vec<f64> = punch_sm
        .iter()
        .zip(&valid_mask)
        .map(|(&p, &vm)| p * vm)
        .collect();
    let airflow: Vec<f64> = air_sm
        .iter()
        .zip(&valid_mask)
        .map(|(&a, &vm)| a.clamp(0.0, 1.0) * vm)
        .collect();

    Ok(FlightTelemetry {
        t_s,
        fs_ctrl,
        duration_s: buf_dur,
        motor_norm: m_smooth,
        rpm_mech,
        gyro_dps: g_raw,
        propwash,
        punch,
        airflow,
        vbat_scale,
        source_kind: "bbl",
        o4_fused: false,
        trim_lead_n,
        trim_len_n,
        valid_mask: Some(valid_mask),
        gap_intervals: bbl.gap_intervals.clone(),
        ref_load_full,
        stable_seed,
    })
}

pub fn telemetry_from_flylog(
    parsed: &FlylogData,
    preset: DronePresetId,
    o4_fusion: Option<O4FusionInput<'_>>,
    start_s: Option<f64>,
    clip_duration_s: Option<f64>,
) -> Result<FlightTelemetry> {
    let cfg = preset.config();
    let full_dur = parsed.duration_s;
    let full_thr_01: Vec<f64> = parsed
        .sticks
        .iter()
        .map(|s| ((s[0] + 1024.0) / 2048.0).clamp(0.0, 1.0))
        .collect();
    let ref_load_full = compute_full_ref_load(&parsed.t_s, &full_thr_01, &parsed.gap_intervals);
    let stable_seed = compute_stable_log_seed("log", &parsed.t_s, &parsed.sticks);

    let (buf_start, buf_end, trim_lead_n, trim_len_n) =
        compute_window_slice(full_dur, start_s, clip_duration_s, SAMPLE_RATE);
    let buf_dur = buf_end - buf_start;
    let fs_ctrl = 250.0;
    let dt_ctrl = 1.0 / fs_ctrl;
    let mut t_abs = Vec::new();
    let mut k = 0usize;
    loop {
        let t = buf_start + k as f64 * dt_ctrl;
        if t >= buf_end {
            break;
        }
        t_abs.push(t);
        k += 1;
    }
    if t_abs.len() < 25 {
        return Err(FpvError::Synth(
            "遥控器日志有效时长过短，无法合成音频".into(),
        ));
    }
    let n = t_abs.len();
    let log_valid_mask = build_valid_mask_for_gaps(&t_abs, &parsed.gap_intervals, 0.04);

    let s_interp = interp_nd(&t_abs, &parsed.t_s, &parsed.sticks);
    let sm_w = (0.028 * fs_ctrl) as usize;
    let mut s_cols = vec![vec![0.0; n]; 4];
    for c in 0..4 {
        let col: Vec<f64> = s_interp.iter().map(|r| r[c]).collect();
        s_cols[c] = smooth_1d(&col, sm_w);
    }

    let thr: Vec<f64> = (0..n)
        .map(|i| ((s_cols[0][i] + 1024.0) / 2048.0).clamp(0.0, 1.0) * log_valid_mask[i])
        .collect();
    let yaw: Vec<f64> = (0..n)
        .map(|i| (s_cols[1][i] / 1024.0).clamp(-1.0, 1.0) * log_valid_mask[i])
        .collect();
    let pitch: Vec<f64> = (0..n)
        .map(|i| (s_cols[2][i] / 1024.0).clamp(-1.0, 1.0) * log_valid_mask[i])
        .collect();
    let roll: Vec<f64> = (0..n)
        .map(|i| (s_cols[3][i] / 1024.0).clamp(-1.0, 1.0) * log_valid_mask[i])
        .collect();

    let d_roll: Vec<f64> = gradient_1d(&roll, dt_ctrl)
        .into_iter()
        .zip(&log_valid_mask)
        .map(|(v, &m)| (v / 8.0).clamp(-0.35, 0.35) * m)
        .collect();
    let d_pitch: Vec<f64> = gradient_1d(&pitch, dt_ctrl)
        .into_iter()
        .zip(&log_valid_mask)
        .map(|(v, &m)| (v / 8.0).clamp(-0.35, 0.35) * m)
        .collect();
    let d_yaw: Vec<f64> = gradient_1d(&yaw, dt_ctrl)
        .into_iter()
        .zip(&log_valid_mask)
        .map(|(v, &m)| (v / 8.0).clamp(-0.30, 0.30) * m)
        .collect();

    let mut in_flight = vec![0.0; n];
    let mut m_virt = vec![[0.0; 4]; n];
    let mut gyro_dps = vec![[0.0; 3]; n];
    for i in 0..n {
        let inf = ((thr[i] - 0.07) / 0.14).clamp(0.0, 1.0);
        in_flight[i] = inf;
        let r_eff = (0.12 * roll[i] + 0.07 * d_roll[i]) * inf;
        let p_eff = (0.12 * pitch[i] + 0.07 * d_pitch[i]) * inf;
        let y_eff = (0.09 * yaw[i] + 0.05 * d_yaw[i]) * inf;
        m_virt[i] = [
            thr[i] - r_eff + p_eff - y_eff,
            thr[i] - r_eff - p_eff + y_eff,
            thr[i] + r_eff + p_eff + y_eff,
            thr[i] + r_eff - p_eff - y_eff,
        ];
        // Unified Betaflight body frame: [Roll(+R), Pitch(+F), Yaw(+L/CCW)]
        gyro_dps[i] = [roll[i] * 320.0, pitch[i] * 320.0, -yaw[i] * 240.0];
    }

    let mut o4_fused = false;
    let mut o4_hf_jitter = vec![0.0; n];
    let mut o4_acc_env = vec![0.0; n];

    if let Some(fuse) = o4_fusion
        && fuse.o4.t_s.len() > 100
    {
        let t_o4_first = fuse.o4.t_s[0];
        let t_o4_last = *fuse.o4.t_s.last().unwrap();
        let mut valid_o4_f = vec![0.0; n];
        let mut t_q_clip = vec![0.0; n];
        let mut ov_cnt = 0usize;
        for i in 0..n {
            let tq = t_abs[i] - fuse.offset_s;
            if tq >= t_o4_first && tq <= t_o4_last && log_valid_mask[i] > 0.5 {
                valid_o4_f[i] = 1.0;
                ov_cnt += 1;
            }
            t_q_clip[i] = tq.clamp(t_o4_first, t_o4_last);
        }
        if (ov_cnt as f64 / n as f64) >= 0.25 {
            o4_fused = true;
            let w_res_raw = resample_antialiased_3d(
                &fuse.o4.t_s,
                &fuse.o4.w_dps,
                &t_q_clip,
                fs_ctrl,
                Some(108.0),
                None,
            );
            let (r_mat, rot_conf) = if let Some(r) = fuse.r_o4_to_body {
                (r, fuse.rot_confidence)
            } else if ov_cnt >= 60 {
                let w_sm_cols: Vec<Vec<f64>> = (0..3)
                    .map(|c| {
                        let col: Vec<f64> = w_res_raw.iter().map(|r| r[c]).collect();
                        smooth_1d(&col, (0.05 * fs_ctrl) as usize)
                    })
                    .collect();
                let mut w_ov = Vec::with_capacity(ov_cnt);
                let mut st_ov = Vec::with_capacity(ov_cnt);
                for i in 0..n {
                    if valid_o4_f[i] > 0.5 {
                        w_ov.push([w_sm_cols[0][i], w_sm_cols[1][i], w_sm_cols[2][i]]);
                        st_ov.push([roll[i], pitch[i], -yaw[i]]);
                    }
                }
                fit_o4_to_body_rotation(&w_ov, &st_ov, true)
            } else {
                ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.0)
            };

            let w_res_body: Vec<[f64; 3]> =
                w_res_raw.iter().map(|&v| mat_mul_row(v, &r_mat)).collect();
            let vm = smooth_1d(&valid_o4_f, (0.15 * fs_ctrl) as usize);

            for i in 0..n {
                let dw = vm[i] * rot_conf;
                for c in 0..3 {
                    gyro_dps[i][c] = w_res_body[i][c] * dw + gyro_dps[i][c] * (1.0 - dw);
                }
            }

            let raw_cols: Vec<Vec<f64>> = (0..3)
                .map(|c| w_res_raw.iter().map(|r| r[c]).collect())
                .collect();
            let bp_o4 = bandpass_rms_ctrl_cols(&raw_cols, fs_ctrl, 14.0, 95.0, 0.060);
            let dg0 = gradient_1d(&raw_cols[0], dt_ctrl);
            let dg1 = gradient_1d(&raw_cols[1], dt_ctrl);
            let dg2 = gradient_1d(&raw_cols[2], dt_ctrl);
            let w_acc: Vec<f64> = (0..n)
                .map(|i| (dg0[i] * dg0[i] + dg1[i] * dg1[i] + dg2[i] * dg2[i]).sqrt())
                .collect();
            let w_acc_sm = smooth_1d(&w_acc, (0.065 * fs_ctrl) as usize);
            for i in 0..n {
                o4_hf_jitter[i] = bp_o4[i] * vm[i];
                o4_acc_env[i] = w_acc_sm[i] * vm[i];
            }

            if rot_conf > 0.15 {
                let b_sm: Vec<Vec<f64>> = (0..3)
                    .map(|c| {
                        let col: Vec<f64> = w_res_body.iter().map(|r| r[c]).collect();
                        smooth_1d(&col, (0.12 * fs_ctrl) as usize)
                    })
                    .collect();
                for i in 0..n {
                    let dw = vm[i] * rot_conf * in_flight[i];
                    let gx = ((w_res_body[i][0] - b_sm[0][i]) / 380.0).clamp(-0.14, 0.14) * dw;
                    let gy = ((w_res_body[i][1] - b_sm[1][i]) / 380.0).clamp(-0.14, 0.14) * dw;
                    let gz = (-(w_res_body[i][2] - b_sm[2][i]) / 340.0).clamp(-0.11, 0.11) * dw;
                    m_virt[i][0] += -gx + gy - gz;
                    m_virt[i][1] += -gx - gy + gz;
                    m_virt[i][2] += gx + gy + gz;
                    m_virt[i][3] += gx - gy - gz;
                }
            }
        }
    }

    for i in 0..n {
        let m = log_valid_mask[i];
        for v in &mut m_virt[i] {
            *v = v.clamp(0.0, 1.0) * m;
        }
        for v in &mut gyro_dps[i] {
            *v *= m;
        }
    }
    let m_smooth = asymmetric_smooth_nd(&m_virt, fs_ctrl, cfg.motor_tau_up, cfg.motor_tau_down);

    let vbat_scale = if let Some(ref vb_src) = parsed.vbat {
        let vb_ref = percentile_sorted_slice(vb_src, 92.0);
        if vb_ref > 2.5 {
            let vb_i = interp_1d(&t_abs, &parsed.t_s, vb_src);
            let sc: Vec<f64> = vb_i
                .into_iter()
                .map(|v| (v / vb_ref).max(0.0).powf(0.72).clamp(0.82, 1.05))
                .collect();
            smooth_1d(&sc, (0.4 * fs_ctrl) as usize)
        } else {
            vec![1.0; n]
        }
    } else {
        vec![1.0; n]
    };

    let curr_load = if let Some(ref cr_src) = parsed.curr {
        let cr_p95 = percentile_sorted_slice(cr_src, 95.0).max(5.0);
        interp_1d(&t_abs, &parsed.t_s, cr_src)
            .into_iter()
            .map(|c| (c / cr_p95).clamp(0.0, 1.2))
            .collect()
    } else {
        vec![0.0; n]
    };

    let dthr = gradient_1d(&thr, dt_ctrl);
    let punch_raw: Vec<f64> = dthr
        .iter()
        .map(|&d| ((d - 0.16) / 1.80).clamp(0.0, 1.0))
        .collect();
    let punch_sm = asymmetric_smooth_1d(&punch_raw, fs_ctrl, 0.010, 0.13);

    let mut pw_raw = vec![0.0; n];
    let mut air_raw = vec![0.0; n];
    for i in 0..n {
        let st_act = (roll[i] * roll[i] + pitch[i] * pitch[i] + 0.7 * yaw[i] * yaw[i]).sqrt();
        let st_jrk = (d_roll[i] * d_roll[i] + d_pitch[i] * d_pitch[i] + d_yaw[i] * d_yaw[i]).sqrt();
        pw_raw[i] = if o4_fused {
            (0.42 * (o4_hf_jitter[i] / 2.35).clamp(0.0, 1.35)
                + 0.32 * (o4_acc_env[i] / 640.0).clamp(0.0, 1.35)
                + 0.24 * punch_sm[i]
                + 0.14 * (st_jrk / 0.28).clamp(0.0, 1.0)
                + 0.10 * curr_load[i])
                * in_flight[i]
        } else {
            (0.46 * (st_jrk / 0.22).clamp(0.0, 1.3)
                + 0.30 * punch_sm[i]
                + 0.24 * st_act
                + 0.12 * curr_load[i])
                * in_flight[i]
        };
        let g_mag =
            (gyro_dps[i][0].powi(2) + gyro_dps[i][1].powi(2) + gyro_dps[i][2].powi(2)).sqrt();
        air_raw[i] = 0.54 * thr[i]
            + 0.26 * (g_mag / 320.0).clamp(0.0, 1.0) * in_flight[i]
            + 0.20 * st_act.max(curr_load[i]) * in_flight[i];
    }

    let pw_gated = soft_gate_propwash(&pw_raw, 0.25, 1.35);
    let pw_sm = asymmetric_smooth_1d(&pw_gated, fs_ctrl, 0.015, 0.12);
    let air_sm = asymmetric_smooth_1d(&air_raw, fs_ctrl, 0.06, 0.18);

    Ok(FlightTelemetry {
        t_s: t_abs.iter().map(|&t| t - buf_start).collect(),
        fs_ctrl,
        duration_s: buf_dur,
        motor_norm: m_smooth,
        rpm_mech: None,
        gyro_dps,
        propwash: pw_sm
            .iter()
            .zip(&log_valid_mask)
            .map(|(&p, &m)| p.clamp(0.0, 1.0) * m)
            .collect(),
        punch: punch_sm
            .iter()
            .zip(&log_valid_mask)
            .map(|(&p, &m)| p * m)
            .collect(),
        airflow: air_sm
            .iter()
            .zip(&log_valid_mask)
            .map(|(&a, &m)| a.clamp(0.0, 1.0) * m)
            .collect(),
        vbat_scale,
        source_kind: "log",
        o4_fused,
        trim_lead_n,
        trim_len_n,
        valid_mask: Some(log_valid_mask),
        gap_intervals: parsed.gap_intervals.clone(),
        ref_load_full,
        stable_seed,
    })
}

// ---------------------------------------------------------------------------
// Fast float32 DSP Primitives (Exact-Ratio Upsample + Periodic Hann COLA)
// ---------------------------------------------------------------------------

struct OlaConstants {
    nfft: usize,
    hop: usize,
    win: Vec<f32>,
    win_inv_ola: Vec<f32>,
    ola_norm: f32,
    freqs: Vec<f32>,
    log_f: Vec<f32>,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
}

impl OlaConstants {
    fn new(nfft: usize, sr: u32) -> Self {
        let hop = nfft / 4;
        let win: Vec<f32> = (0..nfft)
            .map(|n| (0.5 * (1.0 - (2.0 * PI * n as f64 / nfft as f64).cos())) as f32)
            .collect();
        let w2_sum: f64 = win.iter().map(|&w| f64::from(w) * f64::from(w)).sum();
        let ola_norm = (w2_sum / hop as f64) as f32;
        let inv_scale = 1.0f32 / (nfft as f32 * ola_norm);
        let win_inv_ola: Vec<f32> = win.iter().map(|&w| w * inv_scale).collect();
        let n_bins = nfft / 2 + 1;
        let df = f64::from(sr) / nfft as f64;
        let freqs: Vec<f32> = (0..n_bins).map(|k| (k as f64 * df) as f32).collect();
        let log_f: Vec<f32> = freqs.iter().map(|&f| f.max(20.0).log2()).collect();
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(nfft);
        let c2r = planner.plan_fft_inverse(nfft);
        Self {
            nfft,
            hop,
            win,
            win_inv_ola,
            ola_norm,
            freqs,
            log_f,
            r2c,
            c2r,
        }
    }
}

fn upsample_ctrl_f32(arr_ctrl: &[f64], n_audio: usize, fs_ctrl: f64, sr_audio: u32) -> Vec<f32> {
    let m = arr_ctrl.len();
    if n_audio == 0 {
        return Vec::new();
    }
    if m <= 1 {
        return vec![arr_ctrl.first().copied().unwrap_or(0.0) as f32; n_audio];
    }
    let mut out = vec![0.0f32; n_audio];
    let ratio_f = f64::from(sr_audio) / fs_ctrl;
    let ratio = ratio_f.round() as usize;
    if ratio >= 2 && (ratio_f - ratio as f64).abs() < 1e-6 {
        let inv_r = 1.0f32 / ratio as f32;
        let n_segs = (m - 1).min(n_audio.div_ceil(ratio));
        for s in 0..n_segs {
            let a0 = arr_ctrl[s] as f32;
            let da = (arr_ctrl[s + 1] as f32 - a0) * inv_r;
            let o0 = s * ratio;
            let o1 = (o0 + ratio).min(n_audio);
            for (k, slot) in out[o0..o1].iter_mut().enumerate() {
                *slot = a0 + da * k as f32;
            }
        }
        let filled = n_segs * ratio;
        if filled < n_audio {
            let last_v = arr_ctrl[n_segs.min(m - 1)] as f32;
            out[filled..].fill(last_v);
        }
        return out;
    }

    let step = fs_ctrl / f64::from(sr_audio);
    let max_idx = m - 1;
    for (o, slot) in out.iter_mut().enumerate() {
        let pos = (o as f64 * step).clamp(0.0, max_idx as f64);
        let i0 = pos as usize;
        let i1 = (i0 + 1).min(max_idx);
        let frac = (pos - i0 as f64) as f32;
        let a0 = arr_ctrl[i0] as f32;
        let a1 = arr_ctrl[i1] as f32;
        *slot = a0 + (a1 - a0) * frac;
    }
    out
}

fn lowrate_bandlimited_noise_f32(
    rng: &mut FastRng,
    n_audio: usize,
    sr_audio: u32,
    f_lo: f64,
    f_hi: f64,
    slope_db_per_oct: f64,
) -> Vec<f32> {
    let fs_low = (f_hi * 4.5).max(400.0);
    let n_low = (((n_audio as f64 * fs_low / f64::from(sr_audio)).ceil() as usize) + 2).max(64);
    let nfft = n_low.next_power_of_two();
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(nfft);
    let c2r = planner.plan_fft_inverse(nfft);

    let mut w = vec![0.0f32; nfft];
    rng.fill_gauss_f32(&mut w[..n_low]);
    let mut spec = r2c.make_output_vec();
    r2c.process(&mut w, &mut spec).expect("fft");

    let df = fs_low / nfft as f64;
    let inv_n = 1.0 / nfft as f64;
    for (k, bin) in spec.iter_mut().enumerate() {
        if k == 0 {
            bin.re = 0.0;
            bin.im = 0.0;
            continue;
        }
        let f = k as f64 * df;
        let lo = if f_lo > 0.0 {
            1.0 / (1.0 + (f_lo / f.max(1e-6)).powi(6)).sqrt()
        } else {
            1.0
        };
        let hi = 1.0 / (1.0 + (f / f_hi.max(1.0)).powi(6)).sqrt();
        let slope = if slope_db_per_oct != 0.0 {
            (f.max(4.0) / 30.0).powf(slope_db_per_oct / 6.0206)
        } else {
            1.0
        };
        let g = (lo * hi * slope * inv_n) as f32;
        bin.re *= g;
        bin.im *= g;
    }

    let mut y_buf = c2r.make_output_vec();
    c2r.process(&mut spec, &mut y_buf).expect("ifft");
    let y_slice = &y_buf[..n_low];
    let mean = y_slice.iter().map(|&v| f64::from(v)).sum::<f64>() / n_low as f64;
    let var = y_slice
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n_low as f64;
    let std = var.sqrt();
    let y_norm: Vec<f64> = if std > 1e-9 {
        y_slice.iter().map(|&v| f64::from(v) / std).collect()
    } else {
        y_slice.iter().map(|&v| f64::from(v)).collect()
    };
    upsample_ctrl_f32(&y_norm, n_audio, fs_low, sr_audio)
}

fn apply_fractional_delay_f32(sig: &[f32], delay_samples: f64) -> Vec<f32> {
    if delay_samples <= 0.0 {
        return sig.to_vec();
    }
    let n = sig.len();
    let d_int = delay_samples.floor() as usize;
    let frac = (delay_samples - d_int as f64) as f32;
    let one_m = 1.0f32 - frac;
    let mut out = vec![0.0f32; n];
    if d_int < n {
        for i in d_int..n {
            out[i] = sig[i - d_int] * one_m;
        }
    }
    if d_int + 1 < n {
        for i in (d_int + 1)..n {
            out[i] += sig[i - d_int - 1] * frac;
        }
    }
    out
}

fn apply_fractional_delay_in_place_f32(buf: &mut [f32], delay_samples: f64) {
    if delay_samples <= 0.0 || buf.is_empty() {
        return;
    }
    let n = buf.len();
    let d_int = delay_samples.floor() as usize;
    let frac = (delay_samples - d_int as f64) as f32;
    let one_m = 1.0f32 - frac;
    if d_int >= n {
        buf.fill(0.0);
        return;
    }
    for i in ((d_int + 1)..n).rev() {
        buf[i] = buf[i - d_int] * one_m + buf[i - d_int - 1] * frac;
    }
    buf[d_int] = buf[0] * one_m;
    buf[..d_int].fill(0.0);
}

fn block_fft_filter_stereo_f32(
    left: &[f32],
    right: &[f32],
    ola: &OlaConstants,
    h_gain: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let n_samples = left.len();
    if n_samples == 0 {
        return (Vec::new(), Vec::new());
    }
    let nfft = ola.nfft;
    let hop = ola.hop;
    let pad_l = nfft;
    let n_frames = (n_samples + pad_l).div_ceil(hop) + 2;
    let total_len = (n_frames - 1) * hop + nfft;
    let mut pad_l_buf = vec![0.0f32; total_len];
    let mut pad_r_buf = vec![0.0f32; total_len];
    pad_l_buf[pad_l..pad_l + n_samples].copy_from_slice(left);
    pad_r_buf[pad_l..pad_l + n_samples].copy_from_slice(right);

    let chunk_frames = 256usize;
    let n_chunks = n_frames.div_ceil(chunk_frames);
    let chunks: Vec<(usize, Vec<f32>, Vec<f32>)> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let fr0 = c * chunk_frames;
            let fr1 = (fr0 + chunk_frames).min(n_frames);
            let local_len = (fr1 - fr0 - 1) * hop + nfft;
            let mut out_l = vec![0.0f32; local_len];
            let mut out_r = vec![0.0f32; local_len];
            let mut frame = vec![0.0f32; nfft];
            let mut spec = ola.r2c.make_output_vec();
            let mut recon = ola.c2r.make_output_vec();
            let mut r2c_scratch = ola.r2c.make_scratch_vec();
            let mut c2r_scratch = ola.c2r.make_scratch_vec();

            for fr in fr0..fr1 {
                let st = fr * hop;
                let lst = (fr - fr0) * hop;
                // Left channel
                let p_l = &pad_l_buf[st..st + nfft];
                for i in 0..nfft {
                    frame[i] = p_l[i] * ola.win[i];
                }
                ola.r2c
                    .process_with_scratch(&mut frame, &mut spec, &mut r2c_scratch)
                    .expect("fft");
                for (s, &g) in spec.iter_mut().zip(h_gain) {
                    s.re *= g;
                    s.im *= g;
                }
                ola.c2r
                    .process_with_scratch(&mut spec, &mut recon, &mut c2r_scratch)
                    .expect("ifft");
                let ol = &mut out_l[lst..lst + nfft];
                for i in 0..nfft {
                    ol[i] += recon[i] * ola.win_inv_ola[i];
                }
                // Right channel
                let p_r = &pad_r_buf[st..st + nfft];
                for i in 0..nfft {
                    frame[i] = p_r[i] * ola.win[i];
                }
                ola.r2c
                    .process_with_scratch(&mut frame, &mut spec, &mut r2c_scratch)
                    .expect("fft");
                for (s, &g) in spec.iter_mut().zip(h_gain) {
                    s.re *= g;
                    s.im *= g;
                }
                ola.c2r
                    .process_with_scratch(&mut spec, &mut recon, &mut c2r_scratch)
                    .expect("ifft");
                let or = &mut out_r[lst..lst + nfft];
                for i in 0..nfft {
                    or[i] += recon[i] * ola.win_inv_ola[i];
                }
            }
            (fr0 * hop, out_l, out_r)
        })
        .collect();

    let mut res_l = vec![0.0f32; n_samples];
    let mut res_r = vec![0.0f32; n_samples];
    let g_end_max = pad_l + n_samples;
    for (g0, cl, cr) in &chunks {
        let lo = (*g0).max(pad_l);
        let hi = (g0 + cl.len()).min(g_end_max);
        if lo < hi {
            let dst0 = lo - pad_l;
            let src0 = lo - g0;
            let len = hi - lo;
            for k in 0..len {
                res_l[dst0 + k] += cl[src0 + k];
                res_r[dst0 + k] += cr[src0 + k];
            }
        }
    }
    (res_l, res_r)
}

fn build_body_deharsh_eq(
    freqs: &[f32],
    cfg: &DronePresetConfig,
    tun: &TuningParams,
    fingerprint: Option<&AcousticFingerprint>,
    prof: &SoundProfileConfig,
    include_bgm_cut: bool,
) -> Vec<f32> {
    let log_hz_pts: Vec<f64> = cfg.body_eq_hz.iter().map(|&f| f.log2()).collect();
    let log_f: Vec<f64> = freqs
        .iter()
        .map(|&f| f64::from(f).max(20.0).log2())
        .collect();
    let base_db = interp_1d(&log_f, &log_hz_pts, &cfg.body_eq_db);

    let body_c_log = cfg.body_center_hz.log2();
    let sub_c_log = 125.0f64.log2();
    let harsh_c_log = 3600.0f64.log2();
    let pres_c_log = 1650.0f64.log2();
    let body_delta = (tun.body_thickness - 0.38) * 1.65;
    let dh = tun.deharsh;

    let lpf_hz = 14800.0 * (6600.0 / 14800.0f64).powf(dh);
    let hpf_hz = 95.0 - 47.0 * tun.body_thickness;

    let fp_interp = fingerprint.and_then(|fp| {
        if fp.freqs_hz.len() >= 4 && fp.freqs_hz.len() == fp.gain_db.len() {
            let fp_log: Vec<f64> = fp.freqs_hz.iter().map(|&f| f.max(20.0).log2()).collect();
            Some((interp_1d(&log_f, &fp_log, &fp.gain_db), fp.strength))
        } else {
            None
        }
    });

    let mut gain = vec![0.0f32; freqs.len()];
    for i in 1..freqs.len() {
        let lf = log_f[i];
        let f = f64::from(freqs[i]);
        let body_bell = (-0.5 * ((lf - body_c_log) / 0.80).powi(2)).exp();
        let sub_clean = (-0.5 * ((lf - sub_c_log) / 0.65).powi(2)).exp();
        let harsh_bell = (-0.5 * ((lf - harsh_c_log) / 0.85).powi(2)).exp();
        let pres_shelf = ((lf - pres_c_log) / 2.3).clamp(0.0, 1.4);

        let mut db = base_db[i]
            + body_delta * (5.2 * body_bell + 1.8 * sub_clean)
            + (1.5 - 9.8 * dh) * harsh_bell
            + (1.4 - 4.4 * dh) * pres_shelf;

        if include_bgm_cut && prof.bgm_mid_cut_db != 0.0 {
            let mid_bell = (-0.5
                * ((lf - prof.bgm_mid_center_hz.log2()) / prof.bgm_mid_width_oct.max(0.2)).powi(2))
            .exp();
            db += prof.bgm_mid_cut_db * mid_bell;
        }
        if let Some((ref fpi, strength)) = fp_interp {
            db += strength * fpi[i].clamp(-6.0, 6.0);
        }

        let hpf = 1.0 / (1.0 + (hpf_hz / f.max(1e-6)).powi(6)).sqrt();
        let lpf = 1.0 / (1.0 + (f / lpf_hz).powi(4)).sqrt();
        gain[i] = (10.0f64.powf(db / 20.0) * hpf * lpf) as f32;
    }
    gain
}

// ---------------------------------------------------------------------------
// Per-Motor Unified Render (Layer 1A Comb + Layer 1B Blade Pulse)
// ---------------------------------------------------------------------------

struct MotorRenderOut {
    mix_l: Vec<f32>,
    mix_r: Vec<f32>,
    chop: Vec<f32>,
    f_bpf: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn render_single_motor_f32(
    m_idx: usize,
    stable_seed: u64,
    n_samples: usize,
    sr: u32,
    fs_ctrl: f64,
    m_ctrl: &[f64],
    rpm_c: &[f64],
    amp_base_c: &[f64],
    pw_ctrl: &[f64],
    punch_ctrl: &[f64],
    f_pw_frames: &[f32],
    ctrl_pos_frames: &[f64],
    ctrl_idx: &[f64],
    motor_pan: f64,
    pan_gains: (f32, f32),
    blades: f64,
    crisp: f64,
    pw_strength: f64,
    pulse_mix_gain: f32,
    pw_w: &[f32; 6],
    eff_comb_w: &[f32; 7],
    harm_muls: &[f32; 7],
    q_eff: f32,
    ola: &OlaConstants,
) -> MotorRenderOut {
    let mut rng = FastRng::from_tag(stable_seed, &format!("motor_{m_idx}"));
    let n_ctrl = m_ctrl.len();
    let nfft = ola.nfft;
    let hop = ola.hop;
    let pad_l = nfft;
    let n_frames = ctrl_pos_frames.len();
    let total_len = (n_frames - 1) * hop + nfft;

    let bpf_ctrl: Vec<f64> = rpm_c.iter().map(|&r| r * blades / 60.0).collect();
    let f_bpf_m: Vec<f32> = interp_1d(ctrl_pos_frames, ctrl_idx, &bpf_ctrl)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let f_amp_m: Vec<f32> = interp_1d(ctrl_pos_frames, ctrl_idx, amp_base_c)
        .into_iter()
        .map(|v| v as f32)
        .collect();

    let mut core_env_c = vec![0.0; n_ctrl];
    let mut jitter_c = vec![0.0; n_ctrl];
    let mut am_depth_c = vec![0.0; n_ctrl];
    let mut shaft_hz_c = vec![0.0; n_ctrl];
    for i in 0..n_ctrl {
        let fg = ((m_ctrl[i] - 0.04) / 0.18).clamp(0.0, 1.0);
        core_env_c[i] = amp_base_c[i] * (0.08 + 0.92 * fg * fg) * (0.88 + 0.42 * punch_ctrl[i]);
        jitter_c[i] = 0.0055 + 0.0040 * m_ctrl[i] + 0.016 * pw_ctrl[i] * pw_strength;
        am_depth_c[i] = 0.14 + 0.12 * m_ctrl[i] + 0.22 * pw_ctrl[i] * pw_strength;
        shaft_hz_c[i] = rpm_c[i] / 60.0;
    }

    let fm_turb = lowrate_bandlimited_noise_f32(&mut rng, n_samples, sr, 8.0, 95.0, -1.6);

    let two_pi = 2.0 * PI;
    let two_pi_over_sr = two_pi / f64::from(sr);
    let phi0 = rng.uniform_range(0.0, two_pi);

    let f_w2 = rng.uniform_range(0.35, 0.95);
    let f_w3 = rng.uniform_range(0.55, 1.35);
    let ph_w2 = rng.uniform_range(0.0, two_pi);
    let ph_w3 = rng.uniform_range(0.0, two_pi);
    let off2_base = rng.uniform_range(0.0, two_pi);
    let off3_base = rng.uniform_range(0.0, two_pi);
    // Evaluate slow LFO (0.35-1.35 Hz) trig at 250 Hz control rate; interpolate on-the-fly in
    // registers per control segment to avoid allocating 12 full-length 48 kHz vectors per motor.
    let mut cd2_c = Vec::with_capacity(n_ctrl);
    let mut sd2_c = Vec::with_capacity(n_ctrl);
    let mut cd3_c = Vec::with_capacity(n_ctrl);
    let mut sd3_c = Vec::with_capacity(n_ctrl);
    let mut cd4_c = Vec::with_capacity(n_ctrl);
    let mut sd4_c = Vec::with_capacity(n_ctrl);
    let mut cd5_c = Vec::with_capacity(n_ctrl);
    let mut sd5_c = Vec::with_capacity(n_ctrl);
    for i in 0..n_ctrl {
        let t = i as f64 / fs_ctrl;
        let d2 = off2_base + 0.32 * (two_pi * f_w2 * t + ph_w2).sin();
        let d3 = off3_base + 0.42 * (two_pi * f_w3 * t + ph_w3).sin();
        let (s2, c2) = d2.sin_cos();
        let (s3, c3) = d3.sin_cos();
        let (s4, c4) = (1.4 * d2).sin_cos();
        let (s5, c5) = (1.5 * d3).sin_cos();
        cd2_c.push(c2);
        sd2_c.push(s2);
        cd3_c.push(c3);
        sd3_c.push(s3);
        cd4_c.push(c4);
        sd4_c.push(s4);
        cd5_c.push(c5);
        sd5_c.push(s5);
    }

    let am_turb = lowrate_bandlimited_noise_f32(&mut rng, n_samples, sr, 6.0, 80.0, -1.6);

    let crisp_scale = (0.35 + 0.85 * crisp) as f32;
    let is_three_blade = (blades - 3.0).abs() < 1e-6;
    let (g_l, g_r) = pan_gains;
    let pmg_l = pulse_mix_gain * g_l;
    let pmg_r = pulse_mix_gain * g_r;
    let mut chop = vec![0.0f32; n_samples];
    let mut mix_l = vec![0.0f32; n_samples];
    let mut mix_r = vec![0.0f32; n_samples];
    let mut ph_acc = phi0;
    let (w0, w1, w2, w3, w4, w5) = (pw_w[0], pw_w[1], pw_w[2], pw_w[3], pw_w[4], pw_w[5]);

    let ratio_f = f64::from(sr) / fs_ctrl;
    let ratio = ratio_f.round() as usize;
    let exact_ratio = n_ctrl > 1 && ratio >= 2 && (ratio_f - ratio as f64).abs() < 1e-6;

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn synth_pulse_sample(
        ph_acc: &mut f64,
        two_pi: f64,
        two_pi_over_sr: f64,
        is_three_blade: bool,
        blades: f64,
        shaft_hz: f32,
        load_v: f32,
        core_env_v: f32,
        am_depth_v: f32,
        am_turb_v: f32,
        cd2: f32,
        sd2: f32,
        cd3: f32,
        sd3: f32,
        cd4: f32,
        sd4: f32,
        cd5: f32,
        sd5: f32,
        crisp_scale: f32,
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
        w4: f32,
        w5: f32,
    ) -> (f32, f32) {
        *ph_acc += f64::from(shaft_hz) * two_pi_over_sr;
        if *ph_acc >= two_pi {
            *ph_acc -= two_pi * (*ph_acc / two_pi).floor();
        }
        let ph_sh = *ph_acc as f32;
        let (s_sh, s1, c1) = if is_three_blade {
            let (ss, cs) = ph_sh.sin_cos();
            let sb = ss * (3.0 - 4.0 * ss * ss);
            let cb = cs * (4.0 * cs * cs - 3.0);
            (ss, sb, cb)
        } else {
            let ph_bp = ((*ph_acc * blades) % two_pi) as f32;
            let (sb, cb) = ph_bp.sin_cos();
            (ph_sh.sin(), sb, cb)
        };
        let c_bp = 0.5 + 0.5 * c1;
        let ch = c_bp * c_bp;

        let s2 = 2.0 * s1 * c1;
        let c2 = 2.0 * c1 * c1 - 1.0;
        let s3 = s1 * (3.0 - 4.0 * s1 * s1);
        let c3 = c1 * (4.0 * c1 * c1 - 3.0);
        let s4 = 2.0 * s2 * c2;
        let c4 = 2.0 * c2 * c2 - 1.0;
        let s5 = s4 * c1 + c4 * s1;
        let c5 = c4 * c1 - s4 * s1;

        let hi_mul = (0.45 + 0.55 * load_v) * crisp_scale;
        let s = w0 * s_sh
            + w1 * s1
            + (w2 * (s2 * cd2 + c2 * sd2)
                + w3 * (s3 * cd3 + c3 * sd3)
                + w4 * (s4 * cd4 + c4 * sd4)
                + w5 * (s5 * cd5 + c5 * sd5))
                * hi_mul;
        let am = (1.0 + am_turb_v * am_depth_v).clamp(0.45, 1.60);
        (ch, s * core_env_v * am)
    }

    if exact_ratio {
        let inv_r = 1.0f32 / ratio as f32;
        let n_segs = (n_ctrl - 1).min(n_samples.div_ceil(ratio));
        for seg in 0..n_segs {
            let sh0 = shaft_hz_c[seg] as f32;
            let dsh = (shaft_hz_c[seg + 1] as f32 - sh0) * inv_r;
            let j0 = jitter_c[seg] as f32;
            let dj = (jitter_c[seg + 1] as f32 - j0) * inv_r;
            let ld0 = m_ctrl[seg] as f32;
            let dld = (m_ctrl[seg + 1] as f32 - ld0) * inv_r;
            let ce0 = core_env_c[seg] as f32;
            let dce = (core_env_c[seg + 1] as f32 - ce0) * inv_r;
            let ad0 = am_depth_c[seg] as f32;
            let dad = (am_depth_c[seg + 1] as f32 - ad0) * inv_r;
            let c20 = cd2_c[seg] as f32;
            let dc2 = (cd2_c[seg + 1] as f32 - c20) * inv_r;
            let s20 = sd2_c[seg] as f32;
            let ds2 = (sd2_c[seg + 1] as f32 - s20) * inv_r;
            let c30 = cd3_c[seg] as f32;
            let dc3 = (cd3_c[seg + 1] as f32 - c30) * inv_r;
            let s30 = sd3_c[seg] as f32;
            let ds3 = (sd3_c[seg + 1] as f32 - s30) * inv_r;
            let c40 = cd4_c[seg] as f32;
            let dc4 = (cd4_c[seg + 1] as f32 - c40) * inv_r;
            let s40 = sd4_c[seg] as f32;
            let ds4 = (sd4_c[seg + 1] as f32 - s40) * inv_r;
            let c50 = cd5_c[seg] as f32;
            let dc5 = (cd5_c[seg + 1] as f32 - c50) * inv_r;
            let s50 = sd5_c[seg] as f32;
            let ds5 = (sd5_c[seg + 1] as f32 - s50) * inv_r;

            let o0 = seg * ratio;
            let o1 = (o0 + ratio).min(n_samples);
            for k in 0..(o1 - o0) {
                let i = o0 + k;
                let kf = k as f32;
                let sh = (sh0 + dsh * kf) * (1.0 + fm_turb[i] * (j0 + dj * kf));
                let (ch, v) = synth_pulse_sample(
                    &mut ph_acc,
                    two_pi,
                    two_pi_over_sr,
                    is_three_blade,
                    blades,
                    sh,
                    ld0 + dld * kf,
                    ce0 + dce * kf,
                    ad0 + dad * kf,
                    am_turb[i],
                    c20 + dc2 * kf,
                    s20 + ds2 * kf,
                    c30 + dc3 * kf,
                    s30 + ds3 * kf,
                    c40 + dc4 * kf,
                    s40 + ds4 * kf,
                    c50 + dc5 * kf,
                    s50 + ds5 * kf,
                    crisp_scale,
                    w0,
                    w1,
                    w2,
                    w3,
                    w4,
                    w5,
                );
                chop[i] = ch;
                mix_l[i] = v * pmg_l;
                mix_r[i] = v * pmg_r;
            }
        }
        let filled = n_segs * ratio;
        if filled < n_samples {
            let idx = n_segs.min(n_ctrl - 1);
            let sh0 = shaft_hz_c[idx] as f32;
            let j0 = jitter_c[idx] as f32;
            let ld0 = m_ctrl[idx] as f32;
            let ce0 = core_env_c[idx] as f32;
            let ad0 = am_depth_c[idx] as f32;
            let c20 = cd2_c[idx] as f32;
            let s20 = sd2_c[idx] as f32;
            let c30 = cd3_c[idx] as f32;
            let s30 = sd3_c[idx] as f32;
            let c40 = cd4_c[idx] as f32;
            let s40 = sd4_c[idx] as f32;
            let c50 = cd5_c[idx] as f32;
            let s50 = sd5_c[idx] as f32;
            for i in filled..n_samples {
                let sh = sh0 * (1.0 + fm_turb[i] * j0);
                let (ch, v) = synth_pulse_sample(
                    &mut ph_acc,
                    two_pi,
                    two_pi_over_sr,
                    is_three_blade,
                    blades,
                    sh,
                    ld0,
                    ce0,
                    ad0,
                    am_turb[i],
                    c20,
                    s20,
                    c30,
                    s30,
                    c40,
                    s40,
                    c50,
                    s50,
                    crisp_scale,
                    w0,
                    w1,
                    w2,
                    w3,
                    w4,
                    w5,
                );
                chop[i] = ch;
                mix_l[i] = v * pmg_l;
                mix_r[i] = v * pmg_r;
            }
        }
    } else {
        let step = fs_ctrl / f64::from(sr);
        let max_idx = n_ctrl.saturating_sub(1);
        #[inline(always)]
        fn lerp_arr(a: &[f64], i0: usize, i1: usize, frac: f32) -> f32 {
            let v0 = a[i0] as f32;
            v0 + (a[i1] as f32 - v0) * frac
        }
        for i in 0..n_samples {
            let pos = (i as f64 * step).clamp(0.0, max_idx as f64);
            let i0 = pos as usize;
            let i1 = (i0 + 1).min(max_idx);
            let frac = (pos - i0 as f64) as f32;
            let sh = lerp_arr(&shaft_hz_c, i0, i1, frac)
                * (1.0 + fm_turb[i] * lerp_arr(&jitter_c, i0, i1, frac));
            let (ch, v) = synth_pulse_sample(
                &mut ph_acc,
                two_pi,
                two_pi_over_sr,
                is_three_blade,
                blades,
                sh,
                lerp_arr(m_ctrl, i0, i1, frac),
                lerp_arr(&core_env_c, i0, i1, frac),
                lerp_arr(&am_depth_c, i0, i1, frac),
                am_turb[i],
                lerp_arr(&cd2_c, i0, i1, frac),
                lerp_arr(&sd2_c, i0, i1, frac),
                lerp_arr(&cd3_c, i0, i1, frac),
                lerp_arr(&sd3_c, i0, i1, frac),
                lerp_arr(&cd4_c, i0, i1, frac),
                lerp_arr(&sd4_c, i0, i1, frac),
                lerp_arr(&cd5_c, i0, i1, frac),
                lerp_arr(&sd5_c, i0, i1, frac),
                crisp_scale,
                w0,
                w1,
                w2,
                w3,
                w4,
                w5,
            );
            chop[i] = ch;
            mix_l[i] = v * pmg_l;
            mix_r[i] = v * pmg_r;
        }
    }
    drop(fm_turb);
    drop(am_turb);

    let itd = motor_pan.abs() * 10.0;
    if motor_pan >= 0.0 {
        apply_fractional_delay_in_place_f32(&mut mix_l, itd);
    } else {
        apply_fractional_delay_in_place_f32(&mut mix_r, itd);
    }

    // --- Layer 1A: Cyclostationary Aero-Resonant Comb (parallel deterministic OLA + exact Gaussian recurrence) ---
    let mut exc_pad = vec![0.0f32; total_len];
    for i in 0..n_samples {
        exc_pad[pad_l + i] = rng.next_gauss_f32() * (0.58 + 0.62 * chop[i]);
    }

    let n_bins = ola.freqs.len();
    let sub_rolloff: Vec<f32> = ola
        .freqs
        .iter()
        .map(|&f| f / (f * f + 85.0 * 85.0).sqrt())
        .collect();
    let q_denom = f64::from(q_eff) * GAUSS_Q_FACTOR;
    let pw_bw_mul = 0.45 * pw_strength;
    let inv_nfft = 1.0f32 / nfft as f32;
    let df64 = f64::from(ola.freqs[1]);
    let inv_df64 = 1.0 / df64;

    let chunk_frames = 512usize;
    let n_chunks = n_frames.div_ceil(chunk_frames);
    let comb_chunks: Vec<(usize, Vec<f32>)> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let fr0 = c * chunk_frames;
            let fr1 = (fr0 + chunk_frames).min(n_frames);
            let local_len = (fr1 - fr0 - 1) * hop + nfft;
            let mut local_out = vec![0.0f32; local_len];
            let mut frame_buf = vec![0.0f32; nfft];
            let mut spec = ola.r2c.make_output_vec();
            let mut recon = ola.c2r.make_output_vec();
            let mut r2c_scratch = ola.r2c.make_scratch_vec();
            let mut c2r_scratch = ola.c2r.make_scratch_vec();
            let mut h_comb = vec![0.0f32; n_bins];

            for fr in fr0..fr1 {
                let st = fr * hop;
                let lst = (fr - fr0) * hop;
                let e_sl = &exc_pad[st..st + nfft];
                for i in 0..nfft {
                    frame_buf[i] = e_sl[i] * ola.win[i];
                }
                ola.r2c
                    .process_with_scratch(&mut frame_buf, &mut spec, &mut r2c_scratch)
                    .expect("fft");

                let bpf64 = f64::from(f_bpf_m[fr].max(110.0));
                let amp = f_amp_m[fr];
                let bw_scale = (1.0 + pw_bw_mul * f64::from(f_pw_frames[fr])) / q_denom;

                h_comb.fill(0.0);
                let mut max_hi_bin = 1usize;
                for h_idx in 0..7 {
                    let fc64 = bpf64 * f64::from(harm_muls[h_idx]);
                    let sigma64 = (fc64 * bw_scale).max(18.0);
                    let inv_sig = 1.0 / sigma64;
                    let a = 0.5 * inv_sig * inv_sig;
                    let norm_h = f64::from(eff_comb_w[h_idx]) * (65.0 * inv_sig).sqrt();
                    let f_lo_bin = (((fc64 - 5.5 * sigma64).max(0.0)) * inv_df64).floor() as usize;
                    let f_hi_bin =
                        (((fc64 + 5.5 * sigma64) * inv_df64).ceil() as usize).min(n_bins - 1);
                    if f_hi_bin > max_hi_bin {
                        max_hi_bin = f_hi_bin;
                    }
                    if f_lo_bin <= f_hi_bin {
                        // Exact peak-centered geometric Gaussian recurrence in f64 (3 exp vs ~200 exp/harmonic)
                        let k0 = ((fc64 * inv_df64).round() as usize).clamp(f_lo_bin, f_hi_bin);
                        let d0 = k0 as f64 * df64 - fc64;
                        let g_peak = norm_h * (-a * d0 * d0).exp();
                        let q = (-2.0 * a * df64 * df64).exp();
                        let r_fwd = (-a * (2.0 * d0 * df64 + df64 * df64)).exp();
                        let mut g = g_peak;
                        let mut r = r_fwd;
                        for hc_slot in &mut h_comb[k0..=f_hi_bin] {
                            *hc_slot += g as f32;
                            g *= r;
                            r *= q;
                        }
                        if k0 > f_lo_bin {
                            let r_back = q / r_fwd;
                            let mut gb = g_peak * r_back;
                            let mut rb = r_back * q;
                            for hc_slot in h_comb[f_lo_bin..k0].iter_mut().rev() {
                                *hc_slot += gb as f32;
                                gb *= rb;
                                rb *= q;
                            }
                        }
                    }
                }

                spec[0].re = 0.0;
                spec[0].im = 0.0;
                let amp_n = amp * inv_nfft;
                for k in 1..=max_hi_bin {
                    let g = h_comb[k] * sub_rolloff[k] * amp_n;
                    spec[k].re *= g;
                    spec[k].im *= g;
                }
                for s in &mut spec[(max_hi_bin + 1)..n_bins] {
                    s.re = 0.0;
                    s.im = 0.0;
                }
                ola.c2r
                    .process_with_scratch(&mut spec, &mut recon, &mut c2r_scratch)
                    .expect("ifft");
                let o_sl = &mut local_out[lst..lst + nfft];
                for i in 0..nfft {
                    o_sl[i] += recon[i] * ola.win[i];
                }
            }
            (fr0 * hop, local_out)
        })
        .collect();

    let comb_scale_l = (0.54f32 / ola.ola_norm) * g_l;
    let comb_scale_r = (0.54f32 / ola.ola_norm) * g_r;
    let g_end_max = pad_l + n_samples;
    for (g0, local) in &comb_chunks {
        let lo = (*g0).max(pad_l);
        let hi = (g0 + local.len()).min(g_end_max);
        if lo < hi {
            let dst0 = lo - pad_l;
            let src0 = lo - g0;
            let len = hi - lo;
            for k in 0..len {
                let v = local[src0 + k];
                mix_l[dst0 + k] += v * comb_scale_l;
                mix_r[dst0 + k] += v * comb_scale_r;
            }
        }
    }

    MotorRenderOut {
        mix_l,
        mix_r,
        chop,
        f_bpf: f_bpf_m,
    }
}

// ---------------------------------------------------------------------------
// Layer 2 (Air Whoosh) + Layer 3 (Gated Propwash) — Parallelized via Rayon
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn add_ola_accents_f32(
    stable_seed: u64,
    n_samples: usize,
    sr: u32,
    fs_ctrl: f64,
    f_bpf_avg: &[f32],
    f_pw: &[f32],
    f_punch: &[f32],
    f_air: &[f32],
    load_ctrl: &[f64],
    blade_chop_avg: &[f32],
    cfg: &DronePresetConfig,
    tun: &TuningParams,
    ola: &OlaConstants,
    mix_l: &mut [f32],
    mix_r: &mut [f32],
) {
    let air_knob = tun.air_whoosh;
    let pw_knob = tun.propwash_rip;
    let need_air = air_knob > 0.005;
    let need_pw = pw_knob > 0.005;
    if !need_air && !need_pw {
        return;
    }

    let nfft = ola.nfft;
    let hop = ola.hop;
    let pad_l = nfft;
    let n_frames = f_bpf_avg.len();
    let total_len = (n_frames - 1) * hop + nfft;
    let n_bins = ola.freqs.len();

    let sw = tun.stereo_width;
    let body_knob = tun.body_thickness;
    let side_mix = (0.14 + 0.24 * sw) as f32;
    let mid_mix = (1.0 - f64::from(side_mix).powi(2)).max(0.2).sqrt() as f32;

    let run_air = || -> Option<(Vec<f32>, Vec<f32>)> {
        if !need_air {
            return None;
        }
        let mut air_rng = FastRng::from_tag(stable_seed, "air_layer");
        let mut src_l = vec![0.0f32; total_len];
        let mut src_r = vec![0.0f32; total_len];
        for i in 0..total_len {
            let nm = air_rng.next_gauss_f32() * mid_mix;
            src_l[i] = nm + air_rng.next_gauss_f32() * side_mix;
            src_r[i] = nm + air_rng.next_gauss_f32() * side_mix;
        }
        let air_hpf = cfg.air_hpf_hz;
        let mut h_edges = vec![0.0f32; n_bins];
        let mut k_lo = n_bins;
        let mut k_hi = 0usize;
        for k in 1..n_bins {
            let f = f64::from(ola.freqs[k]);
            let lo = 1.0 / (1.0 + (air_hpf / f.max(1.0)).powi(6)).sqrt();
            let hi = 1.0 / (1.0 + (f / 11800.0).powi(4)).sqrt();
            let val = (lo * hi) as f32;
            h_edges[k] = val;
            if val > 1e-4 {
                if k < k_lo {
                    k_lo = k;
                }
                k_hi = k;
            }
        }
        let air_knob_f = air_knob as f32;
        let center_mul = cfg.air_center_mul;
        const INV_W1_2: f32 = -0.5 / (0.62 * 0.62);
        const INV_W2_2: f32 = -0.5 / (0.68 * 0.68);

        let chunk_frames = 256usize;
        let n_chunks = n_frames.div_ceil(chunk_frames);
        let air_chunks: Vec<(usize, Vec<f32>, Vec<f32>)> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let fr0 = c * chunk_frames;
                let fr1 = (fr0 + chunk_frames).min(n_frames);
                let local_len = (fr1 - fr0 - 1) * hop + nfft;
                let mut out_l = vec![0.0f32; local_len];
                let mut out_r = vec![0.0f32; local_len];
                let mut frame = vec![0.0f32; nfft];
                let mut spec = ola.r2c.make_output_vec();
                let mut recon = ola.c2r.make_output_vec();
                let mut r2c_scratch = ola.r2c.make_scratch_vec();
                let mut c2r_scratch = ola.c2r.make_scratch_vec();
                let mut h_air = vec![0.0f32; n_bins];

                for fr in fr0..fr1 {
                    let st = fr * hop;
                    let lst = (fr - fr0) * hop;
                    let bpf = f_bpf_avg[fr].max(140.0);
                    let spd = f_air[fr].max(0.0).powf(1.45);
                    let c1 = (bpf * center_mul).clamp(1200.0, 5400.0).log2();
                    let c2 = (bpf * 5.4).clamp(2800.0, 9500.0).log2();
                    let a1 = (0.24 + 1.15 * spd) * air_knob_f;
                    let a2 = (0.10 + 0.52 * spd) * air_knob_f;
                    // Compute shared stereo air transfer function ONCE per frame for both L & R
                    for k in k_lo..=k_hi {
                        let lf = ola.log_f[k];
                        let d1 = lf - c1;
                        let d2 = lf - c2;
                        let g1 = a1 * (d1 * d1 * INV_W1_2).exp();
                        let g2 = a2 * (d2 * d2 * INV_W2_2).exp();
                        h_air[k] = (g1 + g2) * h_edges[k];
                    }

                    // Left channel
                    let sl = &src_l[st..st + nfft];
                    for i in 0..nfft {
                        frame[i] = sl[i] * ola.win[i];
                    }
                    ola.r2c
                        .process_with_scratch(&mut frame, &mut spec, &mut r2c_scratch)
                        .expect("fft");
                    for s in &mut spec[..k_lo.min(n_bins)] {
                        s.re = 0.0;
                        s.im = 0.0;
                    }
                    for k in k_lo..=k_hi {
                        let h = h_air[k];
                        spec[k].re *= h;
                        spec[k].im *= h;
                    }
                    for s in &mut spec[(k_hi + 1).min(n_bins)..n_bins] {
                        s.re = 0.0;
                        s.im = 0.0;
                    }
                    ola.c2r
                        .process_with_scratch(&mut spec, &mut recon, &mut c2r_scratch)
                        .expect("ifft");
                    let ol = &mut out_l[lst..lst + nfft];
                    for i in 0..nfft {
                        ol[i] += recon[i] * ola.win_inv_ola[i];
                    }

                    // Right channel
                    let sr_sl = &src_r[st..st + nfft];
                    for i in 0..nfft {
                        frame[i] = sr_sl[i] * ola.win[i];
                    }
                    ola.r2c
                        .process_with_scratch(&mut frame, &mut spec, &mut r2c_scratch)
                        .expect("fft");
                    for s in &mut spec[..k_lo.min(n_bins)] {
                        s.re = 0.0;
                        s.im = 0.0;
                    }
                    for k in k_lo..=k_hi {
                        let h = h_air[k];
                        spec[k].re *= h;
                        spec[k].im *= h;
                    }
                    for s in &mut spec[(k_hi + 1).min(n_bins)..n_bins] {
                        s.re = 0.0;
                        s.im = 0.0;
                    }
                    ola.c2r
                        .process_with_scratch(&mut spec, &mut recon, &mut c2r_scratch)
                        .expect("ifft");
                    let or = &mut out_r[lst..lst + nfft];
                    for i in 0..nfft {
                        or[i] += recon[i] * ola.win_inv_ola[i];
                    }
                }
                (fr0 * hop, out_l, out_r)
            })
            .collect();

        let mut air_l = vec![0.0f32; n_samples];
        let mut air_r = vec![0.0f32; n_samples];
        let g_end_max = pad_l + n_samples;
        for (g0, cl, cr) in &air_chunks {
            let lo = (*g0).max(pad_l);
            let hi = (g0 + cl.len()).min(g_end_max);
            if lo < hi {
                let dst0 = lo - pad_l;
                let src0 = lo - g0;
                let len = hi - lo;
                for k in 0..len {
                    air_l[dst0 + k] += cl[src0 + k];
                    air_r[dst0 + k] += cr[src0 + k];
                }
            }
        }
        let load_s = upsample_ctrl_f32(load_ctrl, n_samples, fs_ctrl, sr);
        for i in 0..n_samples {
            let env = (0.03 + 0.97 * load_s[i].max(0.0).powf(1.30))
                * (0.75 + 0.35 * blade_chop_avg[i])
                * 0.30;
            air_l[i] *= env;
            air_r[i] *= env;
        }
        Some((air_l, air_r))
    };

    let run_pw = || -> Option<(Vec<f32>, Vec<f32>)> {
        if !need_pw {
            return None;
        }
        let mut pw_rng = FastRng::from_tag(stable_seed, "pw_layer");
        let mut src_l = vec![0.0f32; total_len];
        let mut src_r = vec![0.0f32; total_len];
        for i in 0..total_len {
            let nm = pw_rng.next_gauss_f32() * mid_mix;
            src_l[i] = nm + pw_rng.next_gauss_f32() * side_mix;
            src_r[i] = nm + pw_rng.next_gauss_f32() * side_mix;
        }
        let (pw_lo, pw_hi) = cfg.pw_band_hz;
        let (p_lo, p_hi) = cfg.punch_band_hz;
        let mut h_pw = vec![0.0f32; n_bins];
        let mut h_punch = vec![0.0f32; n_bins];
        for k in 1..n_bins {
            let f = f64::from(ola.freqs[k]);
            h_pw[k] = ((1.0 / (1.0 + (pw_lo / f.max(1.0)).powi(6)).sqrt())
                * (1.0 / (1.0 + (f / pw_hi).powi(6)).sqrt())
                * (f.max(80.0) / 800.0).powf(-1.5 / 6.0206)) as f32;
            h_punch[k] = ((1.0 / (1.0 + (p_lo / f.max(1.0)).powi(6)).sqrt())
                * (1.0 / (1.0 + (f / p_hi).powi(6)).sqrt())) as f32;
        }
        for h in [&mut h_pw, &mut h_punch] {
            let nrm = (h.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
                / h.len() as f64)
                .sqrt();
            if nrm > 1e-6 {
                let inv = 1.0 / nrm as f32;
                for v in h.iter_mut() {
                    *v *= inv;
                }
            }
        }

        let pw_strength = pw_knob.powf(1.15);
        let pw_gain = (0.55 * pw_strength) as f32;
        let punch_gain = ((0.12 + 0.18 * body_knob) * pw_strength) as f32;

        let chunk_frames = 256usize;
        let n_chunks = n_frames.div_ceil(chunk_frames);
        let pw_chunks: Vec<(usize, Vec<f32>, Vec<f32>)> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let fr0 = c * chunk_frames;
                let fr1 = (fr0 + chunk_frames).min(n_frames);
                let local_len = (fr1 - fr0 - 1) * hop + nfft;
                let mut out_l = vec![0.0f32; local_len];
                let mut out_r = vec![0.0f32; local_len];
                let mut frame = vec![0.0f32; nfft];
                let mut spec = ola.r2c.make_output_vec();
                let mut recon = ola.c2r.make_output_vec();
                let mut r2c_scratch = ola.r2c.make_scratch_vec();
                let mut c2r_scratch = ola.c2r.make_scratch_vec();
                let mut h_mix = vec![0.0f32; n_bins];

                for fr in fr0..fr1 {
                    let g1 = f_pw[fr] * pw_gain;
                    let g2 = f_punch[fr] * punch_gain;
                    if g1 <= 1e-6 && g2 <= 1e-6 {
                        continue;
                    }
                    let st = fr * hop;
                    let lst = (fr - fr0) * hop;
                    for k in 1..n_bins {
                        h_mix[k] = g1 * h_pw[k] + g2 * h_punch[k];
                    }

                    // Left channel
                    let sl = &src_l[st..st + nfft];
                    for i in 0..nfft {
                        frame[i] = sl[i] * ola.win[i];
                    }
                    ola.r2c
                        .process_with_scratch(&mut frame, &mut spec, &mut r2c_scratch)
                        .expect("fft");
                    spec[0].re = 0.0;
                    spec[0].im = 0.0;
                    for k in 1..n_bins {
                        let h = h_mix[k];
                        spec[k].re *= h;
                        spec[k].im *= h;
                    }
                    ola.c2r
                        .process_with_scratch(&mut spec, &mut recon, &mut c2r_scratch)
                        .expect("ifft");
                    let ol = &mut out_l[lst..lst + nfft];
                    for i in 0..nfft {
                        ol[i] += recon[i] * ola.win_inv_ola[i];
                    }

                    // Right channel
                    let sr_sl = &src_r[st..st + nfft];
                    for i in 0..nfft {
                        frame[i] = sr_sl[i] * ola.win[i];
                    }
                    ola.r2c
                        .process_with_scratch(&mut frame, &mut spec, &mut r2c_scratch)
                        .expect("fft");
                    spec[0].re = 0.0;
                    spec[0].im = 0.0;
                    for k in 1..n_bins {
                        let h = h_mix[k];
                        spec[k].re *= h;
                        spec[k].im *= h;
                    }
                    ola.c2r
                        .process_with_scratch(&mut spec, &mut recon, &mut c2r_scratch)
                        .expect("ifft");
                    let or = &mut out_r[lst..lst + nfft];
                    for i in 0..nfft {
                        or[i] += recon[i] * ola.win_inv_ola[i];
                    }
                }
                (fr0 * hop, out_l, out_r)
            })
            .collect();

        let mut pw_l = vec![0.0f32; n_samples];
        let mut pw_r = vec![0.0f32; n_samples];
        let g_end_max = pad_l + n_samples;
        for (g0, cl, cr) in &pw_chunks {
            let lo = (*g0).max(pad_l);
            let hi = (g0 + cl.len()).min(g_end_max);
            if lo < hi {
                let dst0 = lo - pad_l;
                let src0 = lo - g0;
                let len = hi - lo;
                for k in 0..len {
                    pw_l[dst0 + k] += cl[src0 + k];
                    pw_r[dst0 + k] += cr[src0 + k];
                }
            }
        }
        let flut_l = lowrate_bandlimited_noise_f32(&mut pw_rng, n_samples, sr, 26.0, 74.0, -1.0);
        let flut_r = lowrate_bandlimited_noise_f32(&mut pw_rng, n_samples, sr, 24.0, 70.0, -1.0);
        for i in 0..n_samples {
            let fl = (flut_l[i].abs() * 1.15 + 0.30).clamp(0.08, 2.4);
            let fr_v = (flut_r[i].abs() * 1.15 + 0.30).clamp(0.08, 2.4);
            let ch = (0.65 + 0.60 * blade_chop_avg[i]) * 0.34;
            pw_l[i] *= fl * ch;
            pw_r[i] *= fr_v * ch;
        }
        Some((pw_l, pw_r))
    };

    let (air_opt, pw_opt) = rayon::join(run_air, run_pw);
    if let Some((air_l, air_r)) = air_opt {
        for i in 0..n_samples {
            mix_l[i] += air_l[i];
            mix_r[i] += air_r[i];
        }
    }
    if let Some((pw_l, pw_r)) = pw_opt {
        for i in 0..n_samples {
            mix_l[i] += pw_l[i];
            mix_r[i] += pw_r[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Analytical Parseval MasteringContext Calibration (Zero RNG Variance, <0.05ms)
// ---------------------------------------------------------------------------

fn estimate_mastering_context(
    cfg: &DronePresetConfig,
    prof: &SoundProfileConfig,
    tun: &TuningParams,
    fingerprint: Option<&AcousticFingerprint>,
    ref_load: f64,
    sr: u32,
    ola: &OlaConstants,
) -> MasteringContext {
    // Exact E[(0.58 + 0.62 * (0.5 + 0.5 cos θ)^2)^2] over [0, 2π] = 0.711209375
    const EXC_VAR: f64 = 0.58 * 0.58 + 2.0 * 0.58 * 0.62 * 0.375 + 0.62 * 0.62 * (35.0 / 128.0);

    let nfft = ola.nfft;
    let n_bins = ola.freqs.len();
    let nyq = 0.5 * f64::from(sr);

    let blades = cfg.blades;
    let pitch_scale = tun.pitch_scale;
    let crisp = tun.motor_crispness;
    let breath = tun.dynamic_breath;
    let sw = tun.stereo_width;
    let body_knob = tun.body_thickness;

    let rpm_idle = cfg.rpm_idle * pitch_scale;
    let rpm_max = cfg.rpm_max * pitch_scale;
    let amp_floor = 0.18 - 0.155 * breath;
    let amp_exp = 0.62 + 1.10 * breath;
    let amp_ref = amp_floor + (1.0 - amp_floor) * ref_load.powf(amp_exp);
    let fg = ((ref_load - 0.04) / 0.18).clamp(0.0, 1.0);
    let core_env_ref = amp_ref * (0.08 + 0.92 * fg * fg) * 0.88;

    let pan_amt = 0.62 * sw;
    let motor_pans = [pan_amt, pan_amt * 0.86, -pan_amt, -pan_amt * 0.86];
    let harm_muls: [f64; 7] = [1.0 / blades, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let q_eff = cfg.comb_q * prof.comb_q_scale * (0.74 + 0.72 * crisp);
    let q_denom = q_eff * GAUSS_Q_FACTOR;
    let crisp_tilt: [f64; 7] = [
        0.70 + 0.45 * body_knob,
        1.00,
        0.55 + 0.72 * crisp,
        0.35 + 0.95 * crisp,
        0.22 + 1.05 * crisp,
        0.15 + 1.05 * crisp,
        0.10 + 1.00 * crisp,
    ];
    let mut eff_comb_w = [0.0f64; 7];
    for i in 0..7 {
        eff_comb_w[i] = f64::from(cfg.comb_weights[i]) * crisp_tilt[i];
    }
    let freqs64: Vec<f64> = ola.freqs.iter().map(|&f| f64::from(f)).collect();
    let sub_rolloff: Vec<f64> = freqs64
        .iter()
        .map(|&f| f / (f * f + 85.0 * 85.0).sqrt())
        .collect();

    // Intentionally exclude bgm_mid_cut_db during loudness anchor
    let h_eq: Vec<f64> = build_body_deharsh_eq(&ola.freqs, cfg, tun, fingerprint, prof, false)
        .into_iter()
        .map(f64::from)
        .collect();
    let hi_mul = (0.45 + 0.55 * ref_load) * (0.35 + 0.85 * crisp);
    let sw_mul = sw * 1.45;
    let df = f64::from(sr) / nfft as f64;

    let interp_heq = |f_hz: f64| -> f64 {
        let pos = (f_hz / df).clamp(0.0, (n_bins - 1) as f64);
        let i0 = pos as usize;
        let i1 = (i0 + 1).min(n_bins - 1);
        let frac = pos - i0 as f64;
        h_eq[i0] + (h_eq[i1] - h_eq[i0]) * frac
    };

    let mut comb_e_lr = 0.0f64;
    let mut pulse_e_lr = 0.0f64;
    let mut comb_st_e = 0.0f64;
    let mut pulse_st_e = 0.0f64;

    for m_idx in 0..4 {
        let rpm_m = (rpm_idle + (rpm_max - rpm_idle) * ref_load.powf(cfg.rpm_curve))
            * (1.0 + cfg.detune[m_idx]);
        let bpf_m = (rpm_m * blades / 60.0).max(110.0);
        let ang = (motor_pans[m_idx] + 1.0) * (PI * 0.25);
        let (g_l, g_r) = (ang.cos(), ang.sin());
        let lr_w = 0.5 * (g_l * g_l + g_r * g_r);
        let mid_g = 0.5 * (g_l + g_r);
        let side_g = 0.5 * (g_l - g_r) * sw_mul;
        let st_w = mid_g * mid_g + side_g * side_g;

        // Parseval integral of static motor comb * body EQ
        let mut h2_sum = 0.0f64;
        for k in 1..n_bins {
            let f = freqs64[k];
            let mut hc = 0.0;
            for h_idx in 0..7 {
                let fc = bpf_m * harm_muls[h_idx];
                let sigma = (fc / q_denom).max(18.0);
                let z = (f - fc) / sigma;
                if z.abs() < 6.5 {
                    hc += eff_comb_w[h_idx] * (65.0 / sigma).sqrt() * (-0.5 * z * z).exp();
                }
            }
            let ht = hc * sub_rolloff[k] * h_eq[k] * amp_ref;
            let weight = if k == n_bins - 1 { 1.0 } else { 2.0 };
            h2_sum += weight * ht * ht;
        }
        let var_m_comb = (0.54 * 0.54) * EXC_VAR * (h2_sum / nfft as f64);
        comb_e_lr += var_m_comb * lr_w;
        comb_st_e += var_m_comb * st_w;

        // Exact harmonic variance of blade-pass pulse core through body EQ
        let freqs_p = [
            rpm_m / 60.0,
            bpf_m,
            2.0 * bpf_m,
            3.0 * bpf_m,
            4.0 * bpf_m,
            5.0 * bpf_m,
        ];
        let amps_p = [
            f64::from(cfg.pulse_weights[0]),
            f64::from(cfg.pulse_weights[1]),
            f64::from(cfg.pulse_weights[2]) * hi_mul,
            f64::from(cfg.pulse_weights[3]) * hi_mul,
            f64::from(cfg.pulse_weights[4]) * hi_mul,
            f64::from(cfg.pulse_weights[5]) * hi_mul,
        ];
        let mut var_m_pulse = 0.0;
        for (&fp, &ap) in freqs_p.iter().zip(&amps_p) {
            if fp < nyq {
                let he = interp_heq(fp);
                let a = ap * core_env_ref * he;
                var_m_pulse += 0.5 * a * a;
            }
        }
        pulse_e_lr += var_m_pulse * lr_w;
        pulse_st_e += var_m_pulse * st_w;
    }

    let comb_rms = (comb_e_lr + 1e-15).sqrt();
    let pulse_rms = (pulse_e_lr + 1e-15).sqrt();

    let def_crisp = prof.defaults.motor_crispness;
    let target_rel_db = if crisp <= 0.01 {
        -20.0
    } else {
        (prof.pulse_rel_db + (crisp - def_crisp) * 10.5).clamp(-16.0, -2.5)
    };
    let target_ratio = 10.0f64.powf(target_rel_db / 20.0);
    let pulse_mix_gain = ((comb_rms / pulse_rms.max(1e-8)) * target_ratio).clamp(0.002, 0.25);

    let pre_ref_rms = (comb_st_e + pulse_mix_gain * pulse_mix_gain * pulse_st_e + 1e-15)
        .sqrt()
        .max(1e-6);

    let drive = 1.06f64;
    let lvl_after_sat = (drive * 0.18).tanh() / drive.tanh();
    let ratio = 3.2 - 2.05 * breath;
    let thresh = 0.13 + 0.24 * breath;
    let g_ref = if lvl_after_sat > thresh {
        (lvl_after_sat / thresh).powf((1.0 / ratio) - 1.0)
    } else if breath < 0.35 && lvl_after_sat > 0.015 {
        let up_str = (0.35 - breath) / 0.35;
        (thresh / lvl_after_sat).powf(0.32 * up_str).min(1.85)
    } else {
        1.0
    }
    .clamp(0.32, 1.85);
    let post_comp_ref_rms = (lvl_after_sat * g_ref).max(1e-6);

    MasteringContext {
        pulse_mix_gain,
        pre_ref_rms,
        post_comp_ref_rms,
        measured_pulse_rel_db: (target_rel_db * 100.0).round() / 100.0,
    }
}

fn stereo_linked_lookahead_limiter_f32(
    left: &mut [f32],
    right: &mut [f32],
    sr: u32,
    ceiling_db: f64,
    lookahead_ms: f64,
    release_ms: f64,
) -> (f64, f64) {
    let n = left.len();
    let ceiling = 10.0f64.powf(ceiling_db / 20.0);
    let thresh = ceiling * 0.88;
    let max_raw = left
        .iter()
        .zip(right.iter())
        .fold(0.0f32, |acc, (&l, &r)| acc.max(l.abs().max(r.abs())));
    if f64::from(max_raw) <= thresh || n == 0 {
        return (0.0, 0.0);
    }

    let blk = ((f64::from(sr) * 0.0005).round() as usize).max(1);
    let n_blk = n.div_ceil(blk);
    let mut blk_pk = vec![0.0f64; n_blk];
    for (b, slot) in blk_pk.iter_mut().enumerate() {
        let s0 = b * blk;
        let s1 = (s0 + blk).min(n);
        let mut pk = 0.0f32;
        for i in s0..s1 {
            pk = pk.max(left[i].abs().max(right[i].abs()));
        }
        *slot = f64::from(pk);
    }

    let la_blks = ((lookahead_ms / 0.5).round() as usize).max(1);
    let mut la_pk = vec![0.0f64; n_blk];
    for b in 0..n_blk {
        let mut mx = blk_pk[b];
        for d in 1..la_blks {
            let idx = (b + d).min(n_blk - 1);
            mx = mx.max(blk_pk[idx]);
        }
        la_pk[b] = mx;
    }

    let need_gr: Vec<f64> = la_pk
        .iter()
        .map(|&p| (thresh / p.max(1e-9)).min(1.0))
        .collect();
    let g_smooth = asymmetric_smooth_1d(&need_gr, 2000.0, release_ms / 1000.0, 0.0015);
    let g_full = upsample_ctrl_f32(&g_smooth, n, 2000.0, sr);

    let c32 = ceiling as f32;
    let knee = (ceiling * 0.92) as f32;
    let span = (c32 - knee).max(1e-6);
    for i in 0..n {
        let g = g_full[i];
        let mut l = left[i] * g;
        let mut r = right[i] * g;
        if l.abs() > knee {
            l = l.signum() * (knee + span * ((l.abs() - knee) / span).tanh());
        }
        if r.abs() > knee {
            r = r.signum() * (knee + span * ((r.abs() - knee) / span).tanh());
        }
        left[i] = l.clamp(-c32, c32);
        right[i] = r.clamp(-c32, c32);
    }

    let min_g = g_smooth.iter().copied().fold(1.0f64, f64::min);
    let max_gr_db = ((-20.0 * min_g.max(1e-6).log10()) * 100.0).round() / 100.0;
    let active_pct = ((100.0 * g_smooth.iter().filter(|&&g| g < 0.995).count() as f64
        / g_smooth.len().max(1) as f64)
        * 100.0)
        .round()
        / 100.0;
    (max_gr_db, active_pct)
}

#[allow(clippy::too_many_arguments)]
fn cinematic_master_chain_f32(
    left_in: &[f32],
    right_in: &[f32],
    sr: u32,
    breath_knob: f64,
    target_rms_dbfs: f64,
    loudness_db: f64,
    master_ctx: &MasteringContext,
    trim_lead_n: usize,
    trim_len_n: Option<usize>,
) -> (Vec<f32>, Vec<f32>, SynthMetrics) {
    let n = left_in.len();
    let pre_gain = (0.18 / master_ctx.pre_ref_rms.max(1e-6)).min(120.0) as f32;
    let drive = 1.06f32;
    let inv_tanh_d = 1.0f32 / drive.tanh();

    let (mut l_buf, mut r_buf) = rayon::join(
        || {
            left_in
                .par_iter()
                .map(|&v| (drive * (v * pre_gain)).tanh() * inv_tanh_d)
                .collect::<Vec<f32>>()
        },
        || {
            right_in
                .par_iter()
                .map(|&v| (drive * (v * pre_gain)).tanh() * inv_tanh_d)
                .collect::<Vec<f32>>()
        },
    );

    let env_hop = (sr / 200) as usize;
    let n_blocks = (n / env_hop).max(1);
    let mut blk_rms = vec![0.0f64; n_blocks];
    for (b, slot) in blk_rms.iter_mut().enumerate() {
        let s0 = b * env_hop;
        let s1 = (s0 + env_hop).min(n);
        let mut sum2 = 0.0f64;
        for i in s0..s1 {
            sum2 += f64::from(l_buf[i]).powi(2) + f64::from(r_buf[i]).powi(2);
        }
        *slot = (sum2 / (2.0 * (s1 - s0) as f64) + 1e-12).sqrt();
    }
    let env = asymmetric_smooth_1d(&blk_rms, 200.0, 0.012, 0.140);

    let ratio = 3.2 - 2.05 * breath_knob;
    let thresh = 0.13 + 0.24 * breath_knob;
    let mut gain_blk = vec![1.0f64; n_blocks];
    for i in 0..n_blocks {
        let e = env[i];
        let mut g = 1.0;
        if e > thresh {
            g = (e / thresh).powf((1.0 / ratio) - 1.0);
        } else if breath_knob < 0.35 && e > 0.015 {
            let up_str = (0.35 - breath_knob) / 0.35;
            g = (thresh / e.max(0.015)).powf(0.32 * up_str).min(1.85);
        }
        gain_blk[i] = g.clamp(0.32, 1.85);
    }
    let gain_full = upsample_ctrl_f32(&gain_blk, n, 200.0, sr);
    for i in 0..n {
        let g = gain_full[i];
        l_buf[i] *= g;
        r_buf[i] *= g;
    }

    let (mut xl, mut xr) = if let Some(tlen) = trim_len_n {
        let end_n = (trim_lead_n + tlen).min(n);
        let start_n = trim_lead_n.min(end_n);
        (
            l_buf[start_n..end_n].to_vec(),
            r_buf[start_n..end_n].to_vec(),
        )
    } else {
        (l_buf, r_buf)
    };

    let desired_rms = 10.0f64.powf((target_rms_dbfs + loudness_db) / 20.0);
    let out_gain = (desired_rms / master_ctx.post_comp_ref_rms.max(1e-6)) as f32;
    for i in 0..xl.len() {
        xl[i] *= out_gain;
        xr[i] *= out_gain;
    }

    let (max_gr_db, lim_active_pct) =
        stereo_linked_lookahead_limiter_f32(&mut xl, &mut xr, sr, -1.5, 2.0, 60.0);

    let out_n = xl.len();
    let fade_n = ((0.015 * f64::from(sr)) as usize).min(out_n / 4);
    if fade_n > 1 {
        for i in 0..fade_n {
            let ramp = (0.5 * (1.0 - (PI * i as f64 / (fade_n - 1) as f64).cos())) as f32;
            xl[i] *= ramp;
            xr[i] *= ramp;
            let ri = out_n - 1 - i;
            xl[ri] *= ramp;
            xr[ri] *= ramp;
        }
    }

    // Metrics
    let mut sum2 = 0.0f64;
    let mut peak = 0.0f64;
    let mut ml = 0.0f64;
    let mut mr = 0.0f64;
    for i in 0..out_n {
        let lv = f64::from(xl[i]);
        let rv = f64::from(xr[i]);
        sum2 += lv * lv + rv * rv;
        peak = peak.max(lv.abs().max(rv.abs()));
        ml += lv;
        mr += rv;
    }
    let f_rms = (sum2 / (2.0 * out_n.max(1) as f64)).sqrt();
    let corr = if out_n > 100 {
        ml /= out_n as f64;
        mr /= out_n as f64;
        let mut cov = 0.0;
        let mut vl = 0.0;
        let mut vr = 0.0;
        for i in 0..out_n {
            let dl = f64::from(xl[i]) - ml;
            let dr = f64::from(xr[i]) - mr;
            cov += dl * dr;
            vl += dl * dl;
            vr += dr * dr;
        }
        let den = (vl * vr).sqrt();
        if den > 1e-12 { cov / den } else { 1.0 }
    } else {
        1.0
    };

    let metrics = SynthMetrics {
        rms_dbfs: (20.0 * f_rms.max(1e-12).log10() * 100.0).round() / 100.0,
        peak_dbfs: (20.0 * peak.max(1e-12).log10() * 100.0).round() / 100.0,
        crest_db: (20.0 * (peak.max(1e-12) / f_rms.max(1e-12)).log10() * 100.0).round() / 100.0,
        stereo_corr: (corr * 1000.0).round() / 1000.0,
        limiter_gr_max_db: max_gr_db,
        limiter_active_pct: lim_active_pct,
        pulse_rel_db: master_ctx.measured_pulse_rel_db,
    };
    (xl, xr, metrics)
}

// ---------------------------------------------------------------------------
// Top-Level v4.5 Synthesis Entry Points
// ---------------------------------------------------------------------------

pub fn synthesize_telemetry(
    tele: &FlightTelemetry,
    preset: DronePresetId,
    style: SoundStyleId,
    tuning_opt: Option<TuningParams>,
    fingerprint: Option<&AcousticFingerprint>,
    mut emit: impl FnMut(&str),
) -> Result<SynthOutput> {
    let t0 = Instant::now();
    let cfg = preset.config();
    let prof = style.profile();
    let tun = tuning_opt.unwrap_or(prof.defaults).clamped();

    let sr = SAMPLE_RATE;
    let n_samples = (tele.duration_s * f64::from(sr)).round() as usize;
    if n_samples < (sr / 4) as usize {
        return Err(FpvError::Synth(
            "有效飞行时长过短（<0.25s），无法合成音频".into(),
        ));
    }

    let ola = OlaConstants::new(2048, sr);
    let master_ctx =
        estimate_mastering_context(cfg, prof, &tun, fingerprint, tele.ref_load_full, sr, &ola);

    let blades = cfg.blades;
    let pitch_scale = tun.pitch_scale;
    let rpm_idle = cfg.rpm_idle * pitch_scale;
    let rpm_max = cfg.rpm_max * pitch_scale;
    let crisp = tun.motor_crispness;
    let pw_knob = tun.propwash_rip;
    let pw_strength = pw_knob.powf(1.15);
    let breath = tun.dynamic_breath;
    let sw = tun.stereo_width;
    let body_knob = tun.body_thickness;

    let pan_amt = 0.62 * sw;
    let motor_pans = [pan_amt, pan_amt * 0.86, -pan_amt, -pan_amt * 0.86];
    let motor_pan_gains: [(f32, f32); 4] = motor_pans.map(|p| {
        let ang = (p + 1.0) * (PI * 0.25);
        (ang.cos() as f32, ang.sin() as f32)
    });

    let amp_floor = 0.18 - 0.155 * breath;
    let amp_exp = 0.62 + 1.10 * breath;
    let punch_amp_w = 0.08 + 0.38 * breath;

    let pad_l = ola.nfft;
    let n_frames = (n_samples + pad_l).div_ceil(ola.hop) + 2;
    let max_ctrl_f = (tele.t_s.len() - 1) as f64;
    let ctrl_pos_frames: Vec<f64> = (0..n_frames)
        .map(|fr| {
            let center = (fr * ola.hop + ola.nfft / 2) as f64 - pad_l as f64;
            (center * (tele.fs_ctrl / f64::from(sr))).clamp(0.0, max_ctrl_f)
        })
        .collect();
    let ctrl_idx: Vec<f64> = (0..tele.t_s.len()).map(|i| i as f64).collect();

    let f_pw_frames: Vec<f32> = interp_1d(&ctrl_pos_frames, &ctrl_idx, &tele.propwash)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let f_punch_frames: Vec<f32> = interp_1d(&ctrl_pos_frames, &ctrl_idx, &tele.punch)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let f_air_frames: Vec<f32> = interp_1d(&ctrl_pos_frames, &ctrl_idx, &tele.airflow)
        .into_iter()
        .map(|v| v as f32)
        .collect();

    let harm_muls: [f32; 7] = [(1.0 / blades) as f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let q_eff = (cfg.comb_q * prof.comb_q_scale * (0.74 + 0.72 * crisp)) as f32;
    let crisp_tilt: [f32; 7] = [
        (0.70 + 0.45 * body_knob) as f32,
        1.00,
        (0.55 + 0.72 * crisp) as f32,
        (0.35 + 0.95 * crisp) as f32,
        (0.22 + 1.05 * crisp) as f32,
        (0.15 + 1.05 * crisp) as f32,
        (0.10 + 1.00 * crisp) as f32,
    ];
    let mut eff_comb_w = [0.0f32; 7];
    for i in 0..7 {
        eff_comb_w[i] = cfg.comb_weights[i] * crisp_tilt[i];
    }

    let pmg = master_ctx.pulse_mix_gain as f32;
    // Parallelize all 4 motors via rayon (100% deterministic via per-motor seed!)
    let motor_outs: Vec<MotorRenderOut> = (0..4usize)
        .into_par_iter()
        .map(|m_idx| {
            let n_c = tele.t_s.len();
            let mut m_ctrl = Vec::with_capacity(n_c);
            let mut rpm_c = Vec::with_capacity(n_c);
            let mut amp_base_c = Vec::with_capacity(n_c);
            for i in 0..n_c {
                let mc = tele.motor_norm[i][m_idx].clamp(0.0, 1.0);
                m_ctrl.push(mc);
                let rpm = if let Some(ref rm) = tele.rpm_mech {
                    (rm[i][m_idx] * pitch_scale).max(rpm_idle * 0.65)
                        * (1.0 + 0.15 * cfg.detune[m_idx])
                } else {
                    (rpm_idle + (rpm_max - rpm_idle) * mc.powf(cfg.rpm_curve))
                        * tele.vbat_scale[i]
                        * (1.0 + cfg.detune[m_idx])
                };
                rpm_c.push(rpm);
                amp_base_c.push(
                    amp_floor + (1.0 - amp_floor) * mc.powf(amp_exp) + punch_amp_w * tele.punch[i],
                );
            }
            render_single_motor_f32(
                m_idx,
                tele.stable_seed,
                n_samples,
                sr,
                tele.fs_ctrl,
                &m_ctrl,
                &rpm_c,
                &amp_base_c,
                &tele.propwash,
                &tele.punch,
                &f_pw_frames,
                &ctrl_pos_frames,
                &ctrl_idx,
                motor_pans[m_idx],
                motor_pan_gains[m_idx],
                blades,
                crisp,
                pw_strength,
                pmg,
                &cfg.pulse_weights,
                &eff_comb_w,
                &harm_muls,
                q_eff,
                &ola,
            )
        })
        .collect();

    let mut mix_l = vec![0.0f32; n_samples];
    let mut mix_r = vec![0.0f32; n_samples];
    let mut blade_chop_avg = vec![0.0f32; n_samples];
    let mut f_bpf_avg = vec![0.0f32; n_frames];

    for mo in &motor_outs {
        for i in 0..n_samples {
            mix_l[i] += mo.mix_l[i];
            mix_r[i] += mo.mix_r[i];
            blade_chop_avg[i] += 0.25 * mo.chop[i];
        }
        for fr in 0..n_frames {
            f_bpf_avg[fr] += 0.25 * mo.f_bpf[fr];
        }
    }
    drop(motor_outs);

    // Layer 2 (Air) + Layer 3 (Propwash)
    let load_ctrl_avg: Vec<f64> = tele
        .motor_norm
        .iter()
        .map(|r| 0.25 * (r[0] + r[1] + r[2] + r[3]))
        .collect();
    add_ola_accents_f32(
        tele.stable_seed,
        n_samples,
        sr,
        tele.fs_ctrl,
        &f_bpf_avg,
        &f_pw_frames,
        &f_punch_frames,
        &f_air_frames,
        &load_ctrl_avg,
        &blade_chop_avg,
        cfg,
        &tun,
        &ola,
        &mut mix_l,
        &mut mix_r,
    );
    drop(blade_chop_avg);

    // Layer 4: Acoustic Body Contour + DeHarsh + BGM Mid-Pocket
    let h_eq_full = build_body_deharsh_eq(&ola.freqs, cfg, &tun, fingerprint, prof, true);
    let (eq_l, eq_r) = block_fft_filter_stereo_f32(&mix_l, &mix_r, &ola, &h_eq_full);
    drop(mix_l);
    drop(mix_r);

    // Layer 5: Healthy Near-Field Stereo Field + Attitude Motion Pan
    let shift_c: Vec<f64> = tele
        .gyro_dps
        .iter()
        .map(|g| ((g[0] * 0.72 + g[2] * 0.28) / 620.0).clamp(-0.24, 0.24) * sw)
        .collect();
    let shift_s = upsample_ctrl_f32(&shift_c, n_samples, tele.fs_ctrl, sr);
    let sw_mul = (sw * 1.45) as f32;
    let mut stereo_l = vec![0.0f32; n_samples];
    let mut stereo_r = vec![0.0f32; n_samples];
    for i in 0..n_samples {
        let mid = 0.5 * (eq_l[i] + eq_r[i]);
        let side = 0.5 * (eq_l[i] - eq_r[i]) * sw_mul;
        let sh = 0.36 * shift_s[i];
        stereo_l[i] = mid * (1.0 - sh) + side;
        stereo_r[i] = mid * (1.0 + sh) - side;
    }
    drop(eq_l);
    drop(eq_r);
    drop(shift_s);

    if sw > 0.02 {
        let r_g = (0.065 * sw) as f32;
        let refl_l = apply_fractional_delay_f32(&stereo_r, 0.0014 * f64::from(sr));
        let refl_r = apply_fractional_delay_f32(&stereo_l, 0.0018 * f64::from(sr));
        for i in 0..n_samples {
            stereo_l[i] += refl_l[i] * r_g;
            stereo_r[i] += refl_r[i] * r_g;
        }
    }

    if let Some(ref vm) = tele.valid_mask
        && vm.iter().any(|&v| v < 0.999)
    {
        let vm_s = upsample_ctrl_f32(vm, n_samples, tele.fs_ctrl, sr);
        for i in 0..n_samples {
            stereo_l[i] *= vm_s[i];
            stereo_r[i] *= vm_s[i];
        }
    }

    // Layer 6: Shared-Context Mastering + Exact Sample Trim + TPDF Dither
    let (mast_l, mast_r, metrics) = cinematic_master_chain_f32(
        &stereo_l,
        &stereo_r,
        sr,
        breath,
        prof.target_rms_dbfs,
        tun.loudness_db,
        &master_ctx,
        tele.trim_lead_n,
        tele.trim_len_n,
    );

    let out_n = mast_l.len();
    let mut dither_rng = FastRng::from_tag(tele.stable_seed, "tpdf_dither");
    let mut pcm16 = Vec::with_capacity(out_n);
    for i in 0..out_n {
        let (dl, dr) = dither_rng.next_tpdf_pair();
        let ql = ((mast_l[i] + dl) * 32767.0)
            .round()
            .clamp(-32768.0, 32767.0) as i16;
        let qr = ((mast_r[i] + dr) * 32767.0)
            .round()
            .clamp(-32768.0, 32767.0) as i16;
        pcm16.push([ql, qr]);
    }

    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let out_dur_s = out_n as f64 / f64::from(sr);
    let fusion_tag = if tele.o4_fused {
        " + O4 2000Hz 陀螺仪融合"
    } else {
        ""
    };
    emit(&format!(
        "本地物理引擎 v4.5 (Rust) 合成完成 [{} · {}{fusion_tag}] 48kHz 立体声 {out_dur_s:.2}s | RMS {} dBFS | 峰值 {} dBFS | 耗时 {:.2}s",
        cfg.short,
        prof.label,
        metrics.rms_dbfs,
        metrics.peak_dbfs,
        elapsed_ms as f64 / 1000.0
    ));

    Ok(SynthOutput {
        pcm16,
        sample_rate: sr,
        channels: CHANNELS,
        duration_s: (out_dur_s * 1000.0).round() / 1000.0,
        frames: out_n,
        render_ms: elapsed_ms,
        preset,
        style,
        o4_fused: tele.o4_fused,
        metrics,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize_from_bbl(
    bbl_path: &Path,
    preset: DronePresetId,
    style: SoundStyleId,
    tuning: Option<TuningParams>,
    bbl_opt: Option<&BblData>,
    start_s: Option<f64>,
    clip_duration_s: Option<f64>,
    mut emit: impl FnMut(&str),
) -> Result<SynthOutput> {
    let owned;
    let bbl = match bbl_opt {
        Some(b) => b,
        None => {
            owned = parse_bbl(bbl_path)?;
            &owned
        }
    };
    let tele = telemetry_from_bbl(bbl, preset, start_s, clip_duration_s)?;
    synthesize_telemetry(&tele, preset, style, tuning, None, &mut emit)
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize_from_flylog(
    log_path: &Path,
    preset: DronePresetId,
    style: SoundStyleId,
    tuning: Option<TuningParams>,
    o4_fusion: Option<O4FusionInput<'_>>,
    parsed_opt: Option<&FlylogData>,
    start_s: Option<f64>,
    clip_duration_s: Option<f64>,
    mut emit: impl FnMut(&str),
) -> Result<SynthOutput> {
    let owned;
    let parsed = match parsed_opt {
        Some(p) => p,
        None => {
            owned = parse_flylog(log_path)?;
            &owned
        }
    };
    let tele = telemetry_from_flylog(parsed, preset, o4_fusion, start_s, clip_duration_s)?;
    synthesize_telemetry(&tele, preset, style, tuning, None, &mut emit)
}

pub fn synthesize_to_wav_file(output: &SynthOutput, out_wav: &Path) -> Result<()> {
    write_wav_pcm16_stereo(out_wav, &output.pcm16, output.sample_rate)
}

/// Differential acoustic fingerprint extraction hook (matches `extract_acoustic_fingerprint` in Python).
pub fn extract_acoustic_fingerprint(
    real_wav_path: &Path,
    synth_ref_wav_path: Option<&Path>,
    n_bands: usize,
) -> Result<AcousticFingerprint> {
    let (sr_r, pcm_r) = read_wav_pcm16_stereo(real_wav_path)?;
    let mono_r: Vec<f64> = pcm_r
        .iter()
        .map(|&[l, r]| 0.5 * (f64::from(l) + f64::from(r)) / 32768.0)
        .collect();
    let f_hi = (f64::from(sr_r) * 0.45).min(16000.0);
    let f_lo = 50.0f64;
    let ratio = (f_hi / f_lo).powf(1.0 / n_bands as f64);
    let edges: Vec<f64> = (0..=n_bands).map(|i| f_lo * ratio.powi(i as i32)).collect();
    let centers: Vec<f64> = (0..n_bands)
        .map(|i| (edges[i] * edges[i + 1]).sqrt())
        .collect();

    let compute_bands = |mono: &[f64], sr: u32| -> Vec<f64> {
        let nfft = 4096usize;
        let hop = 2048usize;
        let mut padded = mono.to_vec();
        if padded.len() < nfft {
            padded.resize(nfft, 0.0);
        }
        let win: Vec<f64> = (0..nfft)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / nfft as f64).cos()))
            .collect();
        let nwin = ((padded.len() - nfft) / hop + 1).max(1);
        let mut planner = RealFftPlanner::<f64>::new();
        let r2c = planner.plan_fft_forward(nfft);
        let mut frame = vec![0.0; nfft];
        let mut spec = r2c.make_output_vec();
        let n_bins = nfft / 2 + 1;
        let mut per_bin: Vec<Vec<f64>> = vec![Vec::with_capacity(nwin); n_bins];
        for w_i in 0..nwin {
            let st = w_i * hop;
            for i in 0..nfft {
                frame[i] = padded[st + i] * win[i];
            }
            r2c.process(&mut frame, &mut spec).expect("fft");
            for (k, c) in spec.iter().enumerate() {
                per_bin[k].push(c.norm_sqr());
            }
        }
        let psd: Vec<f64> = per_bin
            .iter()
            .map(|v| percentile_sorted_slice(v, 50.0))
            .collect();
        let df = f64::from(sr) / nfft as f64;
        (0..n_bands)
            .map(|b| {
                let (e0, e1) = (edges[b], edges[b + 1]);
                let mut sum = 0.0;
                let mut cnt = 0usize;
                for (k, &p) in psd.iter().enumerate() {
                    let f = k as f64 * df;
                    if f >= e0 && f < e1 {
                        sum += p;
                        cnt += 1;
                    }
                }
                let val = if cnt > 0 { sum / cnt as f64 } else { 1e-12 };
                val.max(1e-15).sqrt()
            })
            .collect()
    };

    let amp_r = compute_bands(&mono_r, sr_r);
    let mut arr_db = if let Some(sp) = synth_ref_wav_path {
        let (sr_s, pcm_s) = read_wav_pcm16_stereo(sp)?;
        let mono_s: Vec<f64> = pcm_s
            .iter()
            .map(|&[l, r]| 0.5 * (f64::from(l) + f64::from(r)) / 32768.0)
            .collect();
        let amp_s = compute_bands(&mono_s, sr_s);
        amp_r
            .iter()
            .zip(&amp_s)
            .map(|(&r, &s)| 20.0 * ((r + 1e-9) / (s + 1e-9)).log10())
            .collect::<Vec<f64>>()
    } else {
        amp_r.iter().map(|&r| 20.0 * (r + 1e-9).log10()).collect()
    };
    let med = percentile_sorted_slice(&arr_db, 50.0);
    for v in &mut arr_db {
        *v = ((*v - med).clamp(-6.0, 6.0) * 100.0).round() / 100.0;
    }

    Ok(AcousticFingerprint {
        freqs_hz: centers
            .into_iter()
            .map(|x| (x * 10.0).round() / 10.0)
            .collect(),
        gain_db: arr_db,
        strength: 0.45,
        differential: synth_ref_wav_path.is_some(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn rms_db_pcm(pcm: &[[i16; 2]]) -> f64 {
        let e: f64 = pcm
            .iter()
            .map(|&[l, r]| (f64::from(l) / 32768.0).powi(2) + (f64::from(r) / 32768.0).powi(2))
            .sum::<f64>()
            / (2.0 * pcm.len().max(1) as f64);
        20.0 * e.sqrt().max(1e-12).log10()
    }

    #[test]
    fn auto_preview_avoids_pause_gap_and_gap_outputs_silence() {
        let mut t_all = Vec::new();
        for k in 0..500 {
            t_all.push(k as f64 * 0.05);
        }
        for k in 0..500 {
            t_all.push(50.0 + k as f64 * 0.05);
        }
        let thr_all: Vec<f64> = t_all
            .iter()
            .map(|&t| 0.45 + 0.15 * (0.9 * t).sin())
            .collect();
        let st = find_active_flight_start(&t_all, &thr_all, 20.0, &[(25.0, 50.0)]);
        let ov_gap = ((st + 20.0).min(50.0) - st.max(25.0)).max(0.0);
        assert_eq!(ov_gap, 0.0, "st={st}");

        // LOG with 20s pause gap outputs true silence inside gap
        let mut lines = Vec::new();
        for k in 0..200 {
            lines.push(format!("{:.2},0,0,0,0", k as f64 * 0.05));
        }
        for k in 0..200 {
            lines.push(format!("{:.2},0,0,0,0", 30.0 + k as f64 * 0.05));
        }
        let parsed = crate::flylog::parse_flylog_str(&lines.join("\n")).unwrap();
        let tele =
            telemetry_from_flylog(&parsed, DronePresetId::Cinewhoop, None, None, None).unwrap();
        let out = synthesize_telemetry(
            &tele,
            DronePresetId::Cinewhoop,
            SoundStyleId::Cinematic,
            None,
            None,
            |_| {},
        )
        .unwrap();
        let sr = SAMPLE_RATE as usize;
        let gap_rms = rms_db_pcm(&out.pcm16[12 * sr..28 * sr]);
        let act_rms = rms_db_pcm(&out.pcm16[2 * sr..8 * sr]);
        assert!(gap_rms < -70.0, "gap_rms={gap_rms}");
        assert!(act_rms > -25.0, "act_rms={act_rms}");
    }

    #[test]
    fn erpm_dropout_rejection_and_pure_erpm_loudness() {
        let fs = 500.0;
        let n = 2000usize;
        let t_s: Vec<f64> = (0..n).map(|i| i as f64 / fs).collect();
        let cfg = DronePresetId::Cinewhoop.config();
        let rpm_const = 13500.0;
        let m_val =
            ((rpm_const - cfg.rpm_idle) / (cfg.rpm_max - cfg.rpm_idle)).powf(1.0 / cfg.rpm_curve);
        let mut erpm = vec![[rpm_const; 4]; n];
        erpm[250][0] = 0.0;
        for row in &mut erpm[500..510] {
            row[0] = 0.0;
        }
        for row in &mut erpm[900..930] {
            row[0] = 0.0;
        }
        for row in &mut erpm[1300..1310] {
            row[0] = 65000.0;
        }
        let bbl = BblData {
            t_s: t_s.clone(),
            gyro_dps: vec![[0.0; 3]; n],
            motor_norm: vec![[m_val; 4]; n],
            motor_raw: vec![[m_val * 2000.0; 4]; n],
            erpm: Some(erpm),
            rc_cmd: None,
            quat: None,
            vbat: None,
            curr: None,
            sample_rate_hz: fs,
            duration_s: t_s[n - 1],
            frame_count: n,
            headers: HashMap::new(),
            has_motor_data: true,
            has_gyro_data: true,
            has_valid_rpm: true,
            quat_scale_confident: true,
            dropped_frames: 0,
            resync_count: 0,
            truncated_tail: false,
            gap_intervals: Vec::new(),
        };
        let tele = telemetry_from_bbl(&bbl, DronePresetId::Cinewhoop, None, None).unwrap();
        let rm = tele.rpm_mech.as_ref().unwrap();
        let min0 = rm.iter().map(|r| r[0]).fold(f64::INFINITY, f64::min);
        let max0 = rm.iter().map(|r| r[0]).fold(f64::NEG_INFINITY, f64::max);
        assert!(min0 > 12500.0 && max0 < 14500.0, "min0={min0} max0={max0}");

        // Pure eRPM (no motor[0..3]) ramp 4800 -> 24800 must raise loudness > 6 dB
        let mut ramp = vec![[4800.0; 4]; n];
        for row in &mut ramp[n / 2..] {
            *row = [24800.0; 4];
        }
        let bbl_pure = BblData {
            has_motor_data: false,
            motor_norm: vec![[0.0; 4]; n],
            motor_raw: vec![[0.0; 4]; n],
            erpm: Some(ramp),
            ..bbl
        };
        let tele_p = telemetry_from_bbl(&bbl_pure, DronePresetId::Cinewhoop, None, None).unwrap();
        let out_p = synthesize_telemetry(
            &tele_p,
            DronePresetId::Cinewhoop,
            SoundStyleId::Cinematic,
            None,
            None,
            |_| {},
        )
        .unwrap();
        let sr = SAMPLE_RATE as usize;
        let lo_db =
            rms_db_pcm(&out_p.pcm16[(0.3 * sr as f64) as usize..(1.7 * sr as f64) as usize]);
        let hi_db =
            rms_db_pcm(&out_p.pcm16[(2.3 * sr as f64) as usize..(3.7 * sr as f64) as usize]);
        assert!(hi_db - lo_db > 6.0, "lo={lo_db} hi={hi_db}");
    }

    #[test]
    fn upsample_exact_ratio_and_ola_unity_and_determinism() {
        let arr: Vec<f64> = (0..2500).map(|i| i as f64 * (10.0 / 2499.0)).collect();
        let u = upsample_ctrl_f32(&arr, 480_000, 250.0, 48_000);
        let t_a: Vec<f64> = (0..480_000).map(|i| i as f64 / 48_000.0).collect();
        let t_c: Vec<f64> = (0..2500).map(|i| i as f64 / 250.0).collect();
        let ref_u = interp_1d(&t_a, &t_c, &arr);
        let max_err = u
            .iter()
            .zip(&ref_u)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-5, "max_err={max_err}");

        let ola = OlaConstants::new(2048, 48_000);
        let ones = vec![1.0f32; ola.freqs.len()];
        let mut rng = FastRng::from_tag(3, "ola_unity");
        let mut x = vec![0.0f32; 50_003];
        rng.fill_gauss_f32(&mut x);
        let (yl, _) = block_fft_filter_stereo_f32(&x, &x, &ola, &ones);
        let ola_err = x
            .iter()
            .zip(&yl)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(ola_err < 1e-5, "ola_err={ola_err}");

        // Verify FastRng Marsaglia polar Gaussian has mean ~0 and std ~1
        let mut grng = FastRng::from_tag(42, "gauss_check");
        let n = 50_000usize;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        for _ in 0..n {
            let v = f64::from(grng.next_gauss_f32());
            s1 += v;
            s2 += v * v;
        }
        let mean = s1 / n as f64;
        let std = (s2 / n as f64 - mean * mean).sqrt();
        assert!(mean.abs() < 0.03, "mean={mean}");
        assert!((std - 1.0).abs() < 0.03, "std={std}");

        // Verify analytical Parseval mastering context across all 12 preset x style combos
        for preset in DronePresetId::ALL {
            for style in SoundStyleId::ALL {
                let cfg = preset.config();
                let prof = style.profile();
                let ctx = estimate_mastering_context(
                    cfg,
                    prof,
                    &prof.defaults,
                    None,
                    0.42,
                    SAMPLE_RATE,
                    &ola,
                );
                assert!(
                    ctx.pre_ref_rms.is_finite() && ctx.pre_ref_rms > 1e-4,
                    "{preset:?} {style:?}: {:?}",
                    ctx
                );
                assert!(
                    ctx.pulse_mix_gain >= 0.002 && ctx.pulse_mix_gain <= 0.25,
                    "{preset:?} {style:?}: {:?}",
                    ctx
                );
            }
        }
    }

    #[test]
    fn flylog_o4_rotated_mount_pan_curve_matches_body_gyro() {
        // Synthesize 12s body angular rates & matching 20 Hz sticks + arbitrarily rotated 2000 Hz O4 IMU
        let dur = 12.0;
        let fs_log = 20.0;
        let n_log = (dur * fs_log) as usize;
        let mut lines = Vec::with_capacity(n_log);
        for i in 0..n_log {
            let t = i as f64 / fs_log;
            let roll = 0.65 * (2.0 * PI * 0.45 * t).sin() + 0.25 * (2.0 * PI * 1.1 * t).cos();
            let pitch = 0.55 * (2.0 * PI * 0.35 * t + 0.7).sin();
            let yaw = 0.50 * (2.0 * PI * 0.25 * t + 1.3).cos();
            lines.push(format!(
                "{t:.3},{:.1},{:.1},{:.1},{:.1}",
                100.0 + 300.0 * (0.5 * t).sin(),
                yaw * 1024.0,
                pitch * 1024.0,
                roll * 1024.0
            ));
        }
        let parsed = crate::flylog::parse_flylog_str(&lines.join("\n")).unwrap();

        // Arbitrary orthogonal rotation matrix R_body_to_o4 (90 deg Z + 30 deg X)
        let c = (30.0f64.to_radians()).cos();
        let s = (30.0f64.to_radians()).sin();
        let r_b2o = [[0.0, 1.0, 0.0], [-c, 0.0, s], [s, 0.0, c]];
        let fs_o4 = 1000.0;
        let n_o4 = (dur * fs_o4) as usize;
        let mut t_o4 = Vec::with_capacity(n_o4);
        let mut w_o4 = Vec::with_capacity(n_o4);
        for i in 0..n_o4 {
            let t = i as f64 / fs_o4;
            let roll = 0.65 * (2.0 * PI * 0.45 * t).sin() + 0.25 * (2.0 * PI * 1.1 * t).cos();
            let pitch = 0.55 * (2.0 * PI * 0.35 * t + 0.7).sin();
            let yaw = 0.50 * (2.0 * PI * 0.25 * t + 1.3).cos();
            // Body gyro: [+Roll, +Pitch, -Yaw]
            let wb = [roll * 320.0, pitch * 320.0, -yaw * 240.0];
            t_o4.push(t);
            w_o4.push(mat_mul_row(wb, &r_b2o));
        }
        let o4 = O4OmegaData {
            t_s: t_o4,
            w_dps: w_o4,
            camera_model: "O4P".into(),
            quaternion_count: n_o4,
            total_video_duration_s: dur,
        };
        let tele = telemetry_from_flylog(
            &parsed,
            DronePresetId::Cinewhoop,
            Some(O4FusionInput {
                o4: &o4,
                offset_s: 0.0,
                r_o4_to_body: None,
                rot_confidence: 0.0,
            }),
            None,
            None,
        )
        .unwrap();
        assert!(tele.o4_fused);

        // Compute pan curve correlation against exact true body gyro pan
        let mut x = Vec::with_capacity(tele.t_s.len());
        let mut y = Vec::with_capacity(tele.t_s.len());
        for (i, &t) in tele.t_s.iter().enumerate() {
            let roll = 0.65 * (2.0 * PI * 0.45 * t).sin() + 0.25 * (2.0 * PI * 1.1 * t).cos();
            let yaw = 0.50 * (2.0 * PI * 0.25 * t + 1.3).cos();
            let true_pan = roll * 320.0 * 0.72 + (-yaw * 240.0) * 0.28;
            let fused_pan = tele.gyro_dps[i][0] * 0.72 + tele.gyro_dps[i][2] * 0.28;
            x.push(true_pan);
            y.push(fused_pan);
        }
        let mx = x.iter().sum::<f64>() / x.len() as f64;
        let my = y.iter().sum::<f64>() / y.len() as f64;
        let mut cov = 0.0;
        let mut vx = 0.0;
        let mut vy = 0.0;
        for (&a, &b) in x.iter().zip(&y) {
            cov += (a - mx) * (b - my);
            vx += (a - mx).powi(2);
            vy += (b - my).powi(2);
        }
        let corr = cov / (vx * vy).sqrt();
        assert!(corr > 0.99, "rotated O4 pan corr={corr}");
    }
}
