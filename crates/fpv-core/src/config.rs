//! Persistent user configuration (`%APPDATA%\FPVAudioMux\config.json`),
//! per-style tuning memory, and custom named user presets with atomic saves.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::Local;
use serde::{Deserialize, Serialize};

use crate::align::DEFAULT_RESPONSE_COMP_MS;
use crate::audio_synth::{DronePresetId, SoundStyleId, TuningParams};
use crate::error::{FpvError, Result};
use crate::pipeline::RouteMode;

static CFG_TMP_SEQ: AtomicU64 = AtomicU64::new(1);
const MAX_CUSTOM_PRESETS: usize = 50;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomPreset {
    pub id: String,
    pub name: String,
    pub preset: DronePresetId,
    pub style: SoundStyleId,
    pub tuning: TuningParams,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub version: u32,
    pub preset: DronePresetId,
    pub style: SoundStyleId,
    pub tuning: TuningParams,
    pub style_memory: HashMap<String, TuningParams>,
    pub custom_presets: Vec<CustomPreset>,
    pub route_mode: RouteMode,
    pub keep_versions: bool,
    pub response_comp_ms: f64,
    pub last_folder: Option<String>,
    pub last_bbl_dir: Option<String>,
    pub last_log_dir: Option<String>,
    pub last_fc_export_dir: Option<String>,
    pub last_output_dir: Option<String>,
}

impl Default for AppConfig {
    fn default() -> Self {
        let style = SoundStyleId::Cinematic;
        Self {
            version: 1,
            preset: DronePresetId::Cinewhoop,
            style,
            tuning: style.profile().defaults,
            style_memory: HashMap::new(),
            custom_presets: Vec::new(),
            route_mode: RouteMode::Bbl,
            keep_versions: false,
            response_comp_ms: DEFAULT_RESPONSE_COMP_MS,
            last_folder: None,
            last_bbl_dir: None,
            last_log_dir: None,
            last_fc_export_dir: None,
            last_output_dir: None,
        }
    }
}

impl AppConfig {
    /// Default persistent config location: `%APPDATA%\FPVAudioMux\config.json` on Windows.
    pub fn default_path() -> PathBuf {
        if let Some(appdata) = std::env::var_os("APPDATA").filter(|s| !s.is_empty()) {
            return PathBuf::from(appdata)
                .join("FPVAudioMux")
                .join("config.json");
        }
        if let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) {
            return PathBuf::from(home)
                .join(".config")
                .join("FPVAudioMux")
                .join("config.json");
        }
        PathBuf::from("FPVAudioMux_config.json")
    }

    /// Clamp numeric fields so corrupt or manually edited files never break audio rendering.
    pub fn sanitized(mut self) -> Self {
        self.tuning = self.tuning.clamped();
        for val in self.style_memory.values_mut() {
            *val = val.clamped();
        }
        for cp in &mut self.custom_presets {
            cp.tuning = cp.tuning.clamped();
            cp.name = cp.name.trim().chars().take(40).collect();
        }
        self.custom_presets.retain(|cp| !cp.name.is_empty());
        if self.custom_presets.len() > MAX_CUSTOM_PRESETS {
            self.custom_presets.truncate(MAX_CUSTOM_PRESETS);
        }
        if !self.response_comp_ms.is_finite() {
            self.response_comp_ms = DEFAULT_RESPONSE_COMP_MS;
        } else {
            self.response_comp_ms = self.response_comp_ms.clamp(-50.0, 100.0);
        }
        self
    }

    /// Load from `path`, gracefully falling back to defaults when missing or unreadable.
    pub fn load_from_path(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        serde_json::from_str::<Self>(&raw)
            .map(Self::sanitized)
            .unwrap_or_default()
    }

    pub fn load_default() -> Self {
        Self::load_from_path(&Self::default_path())
    }

    /// Atomically write JSON configuration via temp file + sync + rename.
    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let clean = self.clone().sanitized();
        let json = serde_json::to_string_pretty(&clean)
            .map_err(|e| FpvError::InvalidArgument(format!("序列化配置失败: {e}")))?;

        let seq = CFG_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(".config_{}_{}.tmp", std::process::id(), seq);
        let tmp_path = path.with_file_name(tmp_name);
        {
            let mut f = File::create(&tmp_path)?;
            f.write_all(json.as_bytes())?;
            f.flush()?;
            f.sync_all()?;
        }
        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e.into());
        }
        Ok(())
    }

    pub fn save_default(&self) -> Result<()> {
        self.save_to_path(&Self::default_path())
    }

    /// Switch sound style while remembering any user tweaks made to the previous style.
    pub fn switch_style(&mut self, new_style: SoundStyleId) {
        if self.style == new_style {
            return;
        }
        let old_key = self.style.as_str().to_string();
        let old_defaults = self.style.profile().defaults;
        if self.tuning.modified_count_vs(&old_defaults) > 0 {
            self.style_memory.insert(old_key, self.tuning.clamped());
        } else {
            self.style_memory.remove(&old_key);
        }

        self.style = new_style;
        let new_key = new_style.as_str();
        self.tuning = self
            .style_memory
            .get(new_key)
            .copied()
            .unwrap_or_else(|| new_style.profile().defaults)
            .clamped();
    }

    /// Reset all 9 sliders back to the active style's built-in defaults and forget style tweaks.
    pub fn reset_current_style(&mut self) {
        self.tuning = self.style.profile().defaults;
        self.style_memory.remove(self.style.as_str());
    }

    /// Reset one slider back to the active style's built-in default (used on double-click).
    pub fn reset_slider(&mut self, key: &str) {
        let def_val = self.style.profile().defaults.get_by_key(key);
        self.tuning.set_by_key(key, def_val);
        self.sync_active_style_memory();
    }

    /// Record active tuning into per-style memory (or remove entry if matching defaults).
    pub fn sync_active_style_memory(&mut self) {
        let def = self.style.profile().defaults;
        let key = self.style.as_str().to_string();
        if self.tuning.modified_count_vs(&def) > 0 {
            self.style_memory.insert(key, self.tuning.clamped());
        } else {
            self.style_memory.remove(&key);
        }
    }

    /// Save (or update by name) a user-named custom preset.
    pub fn save_custom_preset(&mut self, raw_name: &str) -> Result<CustomPreset> {
        let name: String = raw_name.trim().chars().take(40).collect();
        if name.is_empty() {
            return Err(FpvError::InvalidArgument("预设名称不能为空".into()));
        }
        let now_str = Local::now().format("%Y-%m-%d %H:%M").to_string();
        if let Some(existing) = self
            .custom_presets
            .iter_mut()
            .find(|p| p.name.eq_ignore_ascii_case(&name))
        {
            existing.name = name;
            existing.preset = self.preset;
            existing.style = self.style;
            existing.tuning = self.tuning.clamped();
            existing.created_at = now_str;
            return Ok(existing.clone());
        }
        if self.custom_presets.len() >= MAX_CUSTOM_PRESETS {
            return Err(FpvError::InvalidArgument(format!(
                "最多保存 {MAX_CUSTOM_PRESETS} 套自定义预设，请先删除不常用的预设"
            )));
        }
        let id = format!(
            "usr_{}_{}",
            Local::now().timestamp_millis(),
            CFG_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let cp = CustomPreset {
            id,
            name,
            preset: self.preset,
            style: self.style,
            tuning: self.tuning.clamped(),
            created_at: now_str,
        };
        self.custom_presets.push(cp.clone());
        Ok(cp)
    }

    pub fn apply_custom_preset(&mut self, id: &str) -> bool {
        let Some(cp) = self.custom_presets.iter().find(|p| p.id == id).cloned() else {
            return false;
        };
        self.preset = cp.preset;
        self.style = cp.style;
        self.tuning = cp.tuning.clamped();
        self.sync_active_style_memory();
        true
    }

    pub fn delete_custom_preset(&mut self, id: &str) -> bool {
        let before = self.custom_presets.len();
        self.custom_presets.retain(|p| p.id != id);
        self.custom_presets.len() != before
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_cfg_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "fpv_cfg_test_{}_{}_{}",
            tag,
            std::process::id(),
            CFG_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        dir.join("config.json")
    }

    #[test]
    fn atomic_save_load_sanitizes_and_recovers_corrupt_json() {
        let path = temp_cfg_path("roundtrip");
        let mut cfg = AppConfig {
            preset: DronePresetId::Freestyle,
            keep_versions: true,
            response_comp_ms: 14.5,
            ..Default::default()
        };
        cfg.tuning.pitch_scale = 1.18;
        cfg.tuning.deharsh = 0.80;
        let saved_cp = cfg.save_custom_preset("我的花飞常用").unwrap();
        cfg.save_to_path(&path).unwrap();

        let loaded = AppConfig::load_from_path(&path);
        assert_eq!(loaded.preset, DronePresetId::Freestyle);
        assert!((loaded.tuning.pitch_scale - 1.18).abs() < 1e-9);
        assert!(loaded.keep_versions);
        assert_eq!(loaded.custom_presets.len(), 1);
        assert_eq!(loaded.custom_presets[0].id, saved_cp.id);

        // Corrupt JSON recovers safely to default without panicking
        fs::write(&path, "{not valid json!!!").unwrap();
        let recovered = AppConfig::load_from_path(&path);
        assert_eq!(recovered, AppConfig::default());

        // Out-of-range values are clamped on load
        fs::write(
            &path,
            r#"{"tuning":{"pitch_scale":99.0,"motor_crispness":-5.0,"body_thickness":2.0,"air_whoosh":0.5,"propwash_rip":0.5,"deharsh":0.5,"dynamic_breath":0.5,"stereo_width":0.5,"loudness_db":42.0},"response_comp_ms":999.0}"#,
        )
        .unwrap();
        let clamped = AppConfig::load_from_path(&path);
        assert_eq!(clamped.tuning.pitch_scale, 1.46);
        assert_eq!(clamped.tuning.motor_crispness, 0.0);
        assert_eq!(clamped.tuning.body_thickness, 1.0);
        assert_eq!(clamped.tuning.loudness_db, 3.0);
        assert_eq!(clamped.response_comp_ms, 100.0);

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn style_memory_slider_reset_and_custom_presets() {
        let mut cfg = AppConfig::default();
        assert_eq!(cfg.style, SoundStyleId::Cinematic);
        cfg.tuning.air_whoosh = 0.77;
        cfg.sync_active_style_memory();

        // Switching to BgmBed loads BgmBed defaults while remembering Cinematic tweak
        cfg.switch_style(SoundStyleId::BgmBed);
        assert_eq!(cfg.style, SoundStyleId::BgmBed);
        assert_eq!(cfg.tuning, SoundStyleId::BgmBed.profile().defaults);

        // Switching back restores Cinematic tweak
        cfg.switch_style(SoundStyleId::Cinematic);
        assert!((cfg.tuning.air_whoosh - 0.77).abs() < 1e-9);

        // Double-click single slider reset
        cfg.reset_slider("air_whoosh");
        assert!(
            (cfg.tuning.air_whoosh - SoundStyleId::Cinematic.profile().defaults.air_whoosh).abs()
                < 1e-9
        );

        // Save, update by same name, apply, delete
        cfg.preset = DronePresetId::Tinywhoop;
        cfg.tuning.loudness_db = -3.5;
        let cp1 = cfg.save_custom_preset("小圈机轻音").unwrap();
        cfg.tuning.loudness_db = -5.0;
        let cp2 = cfg.save_custom_preset("小圈机轻音").unwrap();
        assert_eq!(cp1.id, cp2.id);
        assert_eq!(cfg.custom_presets.len(), 1);

        cfg.preset = DronePresetId::Cinewhoop;
        cfg.reset_current_style();
        assert!(cfg.apply_custom_preset(&cp1.id));
        assert_eq!(cfg.preset, DronePresetId::Tinywhoop);
        assert_eq!(cfg.tuning.loudness_db, -5.0);
        assert!(cfg.delete_custom_preset(&cp1.id));
        assert!(cfg.custom_presets.is_empty());
    }

    #[test]
    fn backward_compatible_json_and_dir_fields_roundtrip() {
        let path = temp_cfg_path("compat_dirs");
        // Legacy config.json without last_bbl_dir / last_log_dir loads cleanly
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            r#"{"version":1,"route_mode":"bbl","last_folder":"H:\\videos"}"#,
        )
        .unwrap();
        let loaded = AppConfig::load_from_path(&path);
        assert_eq!(loaded.last_folder.as_deref(), Some(r"H:\videos"));
        assert_eq!(loaded.last_bbl_dir, None);
        assert_eq!(loaded.last_log_dir, None);

        // Saving and reloading preserves last_bbl_dir / last_log_dir
        let mut updated = loaded;
        updated.last_bbl_dir = Some(r"H:\bbls".into());
        updated.last_log_dir = Some(r"F:\LOGS".into());
        updated.save_to_path(&path).unwrap();

        let reloaded = AppConfig::load_from_path(&path);
        assert_eq!(reloaded.last_bbl_dir.as_deref(), Some(r"H:\bbls"));
        assert_eq!(reloaded.last_log_dir.as_deref(), Some(r"F:\LOGS"));

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
