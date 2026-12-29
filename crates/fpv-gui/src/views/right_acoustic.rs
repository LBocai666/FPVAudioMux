//! Right pane — Acoustic Design (prop tiles, style chips, custom presets),
//! Instant Preview Player (80px compact waveform + 4px locator strip),
//! Pro Tuning Drawer (9 sliders with 3-part hover guide & double-click reset),
//! and Advanced Options Drawer (keep_versions _v02/_v03, 12.0ms comp, WAV, output dir).

use std::path::PathBuf;

use eframe::egui::{
    self, Align, Color32, CornerRadius, Frame, Layout, Margin, RichText, Sense, Stroke, Vec2,
};
use fpv_core::audio_synth::{DronePresetId, SoundStyleId, TUNING_META};
use fpv_core::pipeline::{FusionStatus, PreviewSource, RouteMode};

use crate::app::FpvAudioMuxApp;
use crate::helpers::{
    ToastMessage, format_slider_val, format_timecode_mmss, format_timecode_tenths,
    short_slider_hint, short_style_label,
};
use crate::theme::{
    ACCENT, ACCENT_DIM, BG_1, BG_2, BG_3, FS_M, FS_S, FS_XS, OK, R_2, R_4, R_5, TX_1, TX_2, TX_3,
    WARN, WARN_DIM, bold_font, bold_text, mono_font, mono_text,
};
use crate::widgets::{
    accent_checkbox, accent_slider, btn_ghost, btn_secondary, custom_preset_chip, drawer_header,
    mono_tag, play_circle_button, prop_drone_tile, section_header, segmented_control, style_chip,
    toggle_switch, waveform_view,
};

impl FpvAudioMuxApp {
    pub(crate) fn render_right_acoustic(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let avail_w = ui.available_width();
        let narrow = avail_w < 540.0;

        section_header(ui, "声学设计", "物理引擎 v4.5");
        ui.add_space(6.0);

        // 3 proportional vector prop tiles
        let tile_gap = 8.0;
        let tile_w = ((avail_w - tile_gap * 2.0) / 3.0).max(80.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = tile_gap;
            for p in DronePresetId::ALL {
                let selected = self.config.preset == p;
                if prop_drone_tile(ui, selected, p, narrow, tile_w).clicked() && !selected {
                    self.config.preset = p;
                    self.mark_audio_params_changed();
                }
            }
        });

        ui.add_space(16.0);
        ui.label(RichText::new("听感风格").color(TX_3).size(FS_S));
        ui.add_space(6.0);

        // 4 sound style chips
        let mut style_clicked = None;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
            for s in SoundStyleId::ALL {
                let prof = s.profile();
                let selected = self.config.style == s;
                let tweaked = if selected {
                    self.config.tuning.modified_count_vs(&prof.defaults) > 0
                } else {
                    self.config.style_memory.contains_key(s.as_str())
                };
                if style_chip(
                    ui,
                    selected,
                    short_style_label(s),
                    s == SoundStyleId::Cinematic,
                    tweaked,
                    prof.desc,
                )
                .clicked()
                    && !selected
                {
                    style_clicked = Some(s);
                }
            }
        });
        if let Some(s) = style_clicked {
            self.config.switch_style(s);
            self.mark_audio_params_changed();
        }

        // My custom presets (only shown when user has saved at least 1)
        if !self.config.custom_presets.is_empty() {
            ui.add_space(10.0);
            let mut apply_id = None;
            let mut del_id = None;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
                ui.label(RichText::new("我的预设").color(TX_3).size(FS_S));
                for cp in &self.config.custom_presets {
                    let tip = format!(
                        "{} · {} · 保存于 {}",
                        cp.preset.config().short,
                        cp.style.profile().label,
                        cp.created_at
                    );
                    let (apply, del) = custom_preset_chip(ui, &cp.name, &tip);
                    if apply {
                        apply_id = Some(cp.id.clone());
                    }
                    if del {
                        del_id = Some(cp.id.clone());
                    }
                }
            });
            if let Some(id) = apply_id {
                let applied_name = self
                    .config
                    .custom_presets
                    .iter()
                    .find(|p| p.id == id)
                    .map(|p| p.name.clone());
                if self.config.apply_custom_preset(&id) {
                    self.mark_audio_params_changed();
                    if let Some(name) = applied_name {
                        self.toast = Some(ToastMessage::info(format!("已应用预设：{name}")));
                    }
                }
            }
            if let Some(id) = del_id
                && self.config.delete_custom_preset(&id)
            {
                self.save_config_quietly();
            }
        }

        ui.add_space(16.0);
        self.render_player_card(ui, ctx, narrow);

        ui.add_space(10.0);
        self.render_pro_tuning_drawer(ui, avail_w);

        ui.add_space(10.0);
        self.render_advanced_drawer(ui, avail_w);
    }

    fn render_player_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, narrow: bool) {
        let can_preview = !self.preview_in_flight
            && !self.job_running
            && !self.single_match_running
            && !self.batch_gyro_running;

        Frame::new()
            .fill(BG_2)
            .corner_radius(CornerRadius::same(R_5))
            .inner_margin(Margin::symmetric(16, 14))
            .show(ui, |ui| {
                // Header row: cleanly separated left group + right volume (no horizontal_wrapped + RTL nesting)
                let card_w = ui.available_width();
                let dual_in_header = self.config.route_mode == RouteMode::Both && card_w >= 470.0;
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let mut vol = self.player.volume() as f64;
                        let vol_w = if narrow { 72.0 } else { 90.0 };
                        let vol_out = accent_slider(ui, &mut vol, 0.0..=1.0, 0.01, vol_w);
                        if vol_out.changed {
                            self.player.set_volume(vol as f32);
                        }
                        vol_out
                            .response
                            .on_hover_text("试听监控音量（不影响成片输出响度）");
                        ui.label(RichText::new("音量").color(TX_3).size(FS_S));

                        if dual_in_header
                            && let Some(src) = segmented_control(
                                ui,
                                BG_1,
                                &[
                                    (PreviewSource::Bbl, "BBL 源"),
                                    (PreviewSource::Log, "LOG 源"),
                                ],
                                self.preview_source_both,
                                false,
                            )
                        {
                            self.preview_source_both = src;
                            self.preview_stale = self.preview_output.is_some();
                        }

                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 10.0;
                            let playing = self.player.is_playing();
                            let play_resp = play_circle_button(ui, playing).on_hover_text(
                                if self.player.has_track() {
                                    "播放 / 暂停 (Space)"
                                } else {
                                    "生成并播放 20s 活跃段试听 (Space)"
                                },
                            );
                            if play_resp.clicked() {
                                if self.player.has_track() {
                                    self.player.toggle_play_pause();
                                } else if can_preview {
                                    self.trigger_preview(false, ctx);
                                }
                            }

                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.label(bold_text("即时试听", FS_M, TX_1));
                                let sub = if self.preview_in_flight {
                                    if self.preview_full_mode {
                                        "正在渲染整片试听…".into()
                                    } else {
                                        "正在渲染 20s 活跃段…".into()
                                    }
                                } else if let Some(ref out) = self.preview_output {
                                    if out.is_partial {
                                        format!(
                                            "活跃段 {} – {}",
                                            format_timecode_mmss(out.start_s),
                                            format_timecode_mmss(out.end_s)
                                        )
                                    } else {
                                        format!("整片 {}", format_timecode_tenths(out.duration_s))
                                    }
                                } else {
                                    "点击下方按钮生成波形试听".into()
                                };
                                ui.add(
                                    egui::Label::new(RichText::new(sub).color(TX_3).size(FS_S))
                                        .truncate(),
                                );
                            });

                            if !narrow {
                                mono_tag(ui, "Space", false);
                            }
                        });
                    });
                });

                if self.config.route_mode == RouteMode::Both && !dual_in_header {
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("试听音源").color(TX_3).size(FS_S));
                        if let Some(src) = segmented_control(
                            ui,
                            BG_1,
                            &[
                                (PreviewSource::Bbl, "BBL 源"),
                                (PreviewSource::Log, "LOG 源"),
                            ],
                            self.preview_source_both,
                            false,
                        ) {
                            self.preview_source_both = src;
                            self.preview_stale = self.preview_output.is_some();
                        }
                    });
                }

                ui.add_space(12.0);

                // Waveform canvas area
                if let Some(out) = self.preview_output.clone() {
                    waveform_view(ui, &mut self.player, &out);
                } else {
                    let w = ui.available_width().max(180.0);
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 80.0), Sense::hover());
                    let p = ui.painter_at(rect);
                    p.rect_filled(rect, CornerRadius::same(R_2), BG_1);
                    let hint = if self.preview_in_flight {
                        "正在合成物理引擎试听音频..."
                    } else {
                        "点击「试听 20s 活跃段」生成可拖动声波 · Space 播放/暂停"
                    };
                    let g = p.layout(
                        hint.to_string(),
                        egui::FontId::proportional(FS_S),
                        TX_3,
                        w - 24.0,
                    );
                    p.galley(rect.center() - g.size() * 0.5, g, TX_3);
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(mono_text("00:00.0", FS_S, TX_3));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(mono_text("−00:00.0", FS_S, TX_3));
                        });
                    });
                }

                if let Some(ref err) = self.preview_error {
                    ui.add_space(6.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!("试听提示：{err}"))
                                .color(crate::theme::ERR)
                                .size(FS_S),
                        )
                        .wrap(),
                    );
                }

                ui.add_space(12.0);

                // Preview mode controls row
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
                    let is_20_active = self.preview_output.is_some() && !self.preview_full_mode;
                    let is_stale_20 = self.preview_stale && !self.preview_in_flight;

                    let pv20_resp = preview_mode_button(
                        ui,
                        if self.preview_in_flight && !self.preview_full_mode {
                            "合成 20s 中…"
                        } else {
                            "试听 20s 活跃段"
                        },
                        is_20_active,
                        is_stale_20,
                        can_preview,
                    );
                    if pv20_resp.clicked() && can_preview {
                        self.trigger_preview(false, ctx);
                    }

                    let pv_all_active = self.preview_output.is_some() && self.preview_full_mode;
                    let pv_all_resp = preview_mode_button(
                        ui,
                        if self.preview_in_flight && self.preview_full_mode {
                            "合成整片中…"
                        } else {
                            "试听整片"
                        },
                        pv_all_active,
                        false,
                        can_preview,
                    )
                    .on_hover_text("渲染整段飞行日志的完整音轨用于试听");
                    if pv_all_resp.clicked() && can_preview {
                        self.trigger_preview(true, ctx);
                    }

                    if accent_checkbox(ui, &mut self.preview_use_custom_start, "起点")
                        .on_hover_text(
                            "默认自动挑选最活跃的 20s 片段（避开停录缺口）；勾选后可指定起点秒数",
                        )
                        .changed()
                        && self.preview_output.is_some()
                    {
                        self.preview_stale = true;
                    }

                    if self.preview_use_custom_start {
                        Frame::new()
                            .fill(BG_3)
                            .corner_radius(CornerRadius::same(R_2))
                            .inner_margin(Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut self.preview_custom_start_s)
                                            .speed(1.0)
                                            .range(0.0..=3600.0)
                                            .suffix("s"),
                                    )
                                    .changed()
                                    && self.preview_output.is_some()
                                {
                                    self.preview_stale = true;
                                }
                            });
                    }

                    if self.preview_in_flight {
                        ui.spinner();
                    }
                });

                // Metrics footer separated by 1px BG_3 line
                if let Some(out) = self.preview_output.as_ref() {
                    ui.add_space(12.0);
                    let sep_w = ui.available_width();
                    let (sep_r, _) = ui.allocate_exact_size(Vec2::new(sep_w, 1.0), Sense::hover());
                    ui.painter().rect_filled(sep_r, CornerRadius::ZERO, BG_3);
                    ui.add_space(10.0);

                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(12.0, 4.0);
                        let (src_lbl, src_col) = match out.source_kind {
                            PreviewSource::Bbl => ("BBL 物理合成", OK),
                            PreviewSource::Log if out.o4_fused => ("陀螺仪 + 油门", OK),
                            PreviewSource::Log => ("纯遥控器试听", WARN),
                        };
                        metric_item(ui, "融合", src_lbl, src_col);

                        let rg = if out.is_partial {
                            format!(
                                "{} – {}",
                                format_timecode_mmss(out.start_s),
                                format_timecode_mmss(out.end_s)
                            )
                        } else {
                            format!("00:00 – {}", format_timecode_mmss(out.full_duration_s))
                        };
                        metric_item(ui, "区间", &rg, TX_2);
                        metric_item(
                            ui,
                            "RMS",
                            &format!("{:.1} dBFS", out.metrics.rms_dbfs),
                            TX_2,
                        );
                        metric_item(
                            ui,
                            "峰值",
                            &format!("{:.1} dBFS", out.metrics.peak_dbfs),
                            TX_2,
                        );
                        let speed = if out.cache_hit {
                            format!("缓存 {} ms", out.total_ms)
                        } else {
                            format!("{:.2} s", out.render_ms as f64 / 1000.0)
                        };
                        metric_item(ui, "耗时", &speed, TX_2);
                    });

                    if !out.fusion_message.is_empty()
                        && out.fusion_status != FusionStatus::NotApplicable
                    {
                        ui.add_space(4.0);
                        let col = match out.fusion_status {
                            FusionStatus::Active => OK,
                            FusionStatus::AlignmentFailed => WARN,
                            _ => TX_3,
                        };
                        ui.add(
                            egui::Label::new(
                                RichText::new(&out.fusion_message).color(col).size(FS_XS),
                            )
                            .wrap(),
                        );
                    }
                }
            });
    }

    fn render_pro_tuning_drawer(&mut self, ui: &mut egui::Ui, avail_w: f32) {
        let style_defaults = self.config.style.profile().defaults;
        let mod_cnt = self.config.tuning.modified_count_vs(&style_defaults);
        let hint = if mod_cnt > 0 {
            format!("已微调 {mod_cnt} 项 · 双击滑块复位")
        } else {
            "9 项 · 双击滑块复位".to_string()
        };

        Frame::new()
            .fill(BG_2)
            .corner_radius(CornerRadius::same(R_4))
            .inner_margin(Margin::ZERO)
            .show(ui, |ui| {
                drawer_header(ui, &mut self.pro_drawer_open, "专业调音", &hint);
                if !self.pro_drawer_open {
                    return;
                }

                Frame::new()
                    .inner_margin(Margin {
                        left: 14,
                        right: 14,
                        top: 2,
                        bottom: 14,
                    })
                    .show(ui, |ui| {
                        let inner_w = (avail_w - 28.0).max(220.0);
                        let two_cols = inner_w >= 440.0;
                        let col_gap = 26.0;
                        let col_w = if two_cols {
                            (inner_w - col_gap) * 0.5
                        } else {
                            inner_w
                        };

                        let mut changed_any = false;
                        let mut reset_key: Option<&'static str> = None;

                        let render_slider_item =
                            |ui: &mut egui::Ui,
                             meta: &fpv_core::audio_synth::TuningSliderMeta,
                             tuning: &mut fpv_core::audio_synth::TuningParams,
                             changed_any: &mut bool,
                             reset_key: &mut Option<&'static str>| {
                                let def_v = style_defaults.get_by_key(meta.key);
                                let mut val = tuning.get_by_key(meta.key);
                                let is_mod = (val - def_v).abs() > 1e-4;

                                ui.vertical(|ui| {
                                    ui.set_width(col_w);
                                    ui.spacing_mut().item_spacing.y = 4.0;
                                    ui.horizontal(|ui| {
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                let fmt = format_slider_val(val, meta.unit);
                                                ui.label(mono_text(
                                                    &fmt,
                                                    FS_S,
                                                    if is_mod { ACCENT } else { TX_1 },
                                                ));
                                                ui.with_layout(
                                                    Layout::left_to_right(Align::Center),
                                                    |ui| {
                                                        let lbl = ui
                                                            .add(
                                                                egui::Label::new(
                                                                    RichText::new(meta.label)
                                                                        .color(if is_mod {
                                                                            TX_1
                                                                        } else {
                                                                            TX_2
                                                                        })
                                                                        .size(FS_S),
                                                                )
                                                                .sense(Sense::click()),
                                                            )
                                                            .on_hover_cursor(
                                                                egui::CursorIcon::PointingHand,
                                                            )
                                                            .on_hover_ui(|ui| {
                                                                ui.set_max_width(340.0);
                                                                ui.label(bold_text(
                                                                    meta.label, FS_M, ACCENT,
                                                                ));
                                                                ui.add_space(3.0);
                                                                ui.label(
                                                                    RichText::new(format!(
                                                                        "作用：{}",
                                                                        meta.what
                                                                    ))
                                                                    .color(TX_1)
                                                                    .size(FS_S),
                                                                );
                                                                ui.add_space(2.0);
                                                                ui.label(
                                                                    RichText::new(format!(
                                                                        "手感：{}",
                                                                        meta.left_right
                                                                    ))
                                                                    .color(TX_2)
                                                                    .size(FS_S),
                                                                );
                                                                ui.add_space(2.0);
                                                                ui.label(
                                                                    RichText::new(format!(
                                                                        "建议：{}",
                                                                        meta.tip
                                                                    ))
                                                                    .color(OK)
                                                                    .size(FS_S),
                                                                );
                                                                ui.add_space(3.0);
                                                                ui.label(
                                                        RichText::new(format!(
                                                            "{} · 双击名称或滑块恢复默认",
                                                            short_slider_hint(meta.key)
                                                        ))
                                                        .color(TX_3)
                                                        .size(FS_XS),
                                                    );
                                                            });
                                                        if lbl.double_clicked() {
                                                            *reset_key = Some(meta.key);
                                                        }
                                                    },
                                                );
                                            },
                                        );
                                    });

                                    let out = accent_slider(
                                        ui,
                                        &mut val,
                                        meta.min..=meta.max,
                                        meta.step,
                                        col_w,
                                    );
                                    out.response
                                        .on_hover_text("拖动调节 · 双击恢复当前风格默认");
                                    if out.double_clicked {
                                        *reset_key = Some(meta.key);
                                    } else if out.changed {
                                        tuning.set_by_key(meta.key, val);
                                        *changed_any = true;
                                    }
                                });
                            };

                        if two_cols {
                            for chunk in TUNING_META.chunks(2) {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = col_gap;
                                    for meta in chunk {
                                        render_slider_item(
                                            ui,
                                            meta,
                                            &mut self.config.tuning,
                                            &mut changed_any,
                                            &mut reset_key,
                                        );
                                    }
                                });
                                ui.add_space(10.0);
                            }
                        } else {
                            for meta in TUNING_META {
                                render_slider_item(
                                    ui,
                                    &meta,
                                    &mut self.config.tuning,
                                    &mut changed_any,
                                    &mut reset_key,
                                );
                                ui.add_space(10.0);
                            }
                        }

                        if let Some(k) = reset_key {
                            self.config.reset_slider(k);
                            changed_any = true;
                        }
                        if changed_any {
                            self.mark_audio_params_changed();
                        }

                        ui.add_space(6.0);
                        let mut save_preset_req = false;
                        if two_cols {
                            ui.horizontal(|ui| {
                                if btn_ghost(ui, "恢复默认", true).clicked() {
                                    self.config.reset_current_style();
                                    self.mark_audio_params_changed();
                                    self.toast = Some(ToastMessage::info("9 项已恢复当前风格默认"));
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if btn_secondary(ui, "保存为自定义预设", true).clicked()
                                    {
                                        save_preset_req = true;
                                    }
                                    if preset_name_input(ui, &mut self.new_preset_name, 170.0) {
                                        save_preset_req = true;
                                    }
                                });
                            });
                        } else {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                if preset_name_input(
                                    ui,
                                    &mut self.new_preset_name,
                                    (inner_w - 140.0).max(110.0),
                                ) {
                                    save_preset_req = true;
                                }
                                if btn_secondary(ui, "保存为自定义预设", true).clicked() {
                                    save_preset_req = true;
                                }
                            });
                            ui.add_space(6.0);
                            if btn_ghost(ui, "恢复默认", true).clicked() {
                                self.config.reset_current_style();
                                self.mark_audio_params_changed();
                                self.toast = Some(ToastMessage::info("9 项已恢复当前风格默认"));
                            }
                        }

                        if save_preset_req {
                            match self.config.save_custom_preset(&self.new_preset_name) {
                                Ok(cp) => {
                                    self.new_preset_name.clear();
                                    self.save_config_quietly();
                                    self.toast = Some(ToastMessage::success(format!(
                                        "已保存为「{}」",
                                        cp.name
                                    )));
                                }
                                Err(e) => {
                                    self.toast = Some(ToastMessage::warn(e.to_string()));
                                }
                            }
                        }
                    });
            });
    }

    fn render_advanced_drawer(&mut self, ui: &mut egui::Ui, _avail_w: f32) {
        Frame::new()
            .fill(BG_2)
            .corner_radius(CornerRadius::same(R_4))
            .inner_margin(Margin::ZERO)
            .show(ui, |ui| {
                drawer_header(
                    ui,
                    &mut self.adv_drawer_open,
                    "高级选项",
                    "偏移 · 补偿 · 外部音频 · 输出",
                );
                if !self.adv_drawer_open {
                    return;
                }

                Frame::new()
                    .inner_margin(Margin {
                        left: 14,
                        right: 14,
                        top: 2,
                        bottom: 14,
                    })
                    .show(ui, |ui| {
                        // Row 1: keep_versions
                        adv_row(
                            ui,
                            false,
                            "保留旧成片",
                            "存在同名成片时自动追加 _v02 / _v03，不覆盖旧文件",
                            |ui| {
                                if toggle_switch(ui, &mut self.config.keep_versions).changed() {
                                    self.save_config_quietly();
                                }
                            },
                        );

                        // Row 2: manual_offset_ms
                        let mut offset = self.manual_offset_ms;
                        adv_row(
                            ui,
                            true,
                            "手动偏移微调",
                            "叠加在 3D 自动对齐之上（正值 = 音频延后）",
                            |ui| {
                                if offset.abs() > 0.01 && btn_ghost(ui, "归零", true).clicked() {
                                    offset = 0.0;
                                }
                                ui.label(RichText::new("ms").color(TX_3).size(FS_S));
                                Frame::new()
                                    .fill(BG_3)
                                    .corner_radius(CornerRadius::same(R_2))
                                    .inner_margin(Margin::symmetric(6, 2))
                                    .show(ui, |ui| {
                                        ui.add(
                                            egui::DragValue::new(&mut offset)
                                                .speed(1.0)
                                                .range(-5000.0..=5000.0),
                                        );
                                    });
                            },
                        );
                        self.manual_offset_ms = offset;

                        // Row 3: response_comp_ms (REAL default = 12.0 ms)
                        adv_row(
                            ui,
                            true,
                            "遥控响应补偿",
                            "仅 LOG 路线 · 实测默认 12.0 ms",
                            |ui| {
                                if (self.config.response_comp_ms - 12.0).abs() > 0.05
                                    && btn_ghost(ui, "默认 12ms", true).clicked()
                                {
                                    self.config.response_comp_ms = 12.0;
                                    self.save_config_quietly();
                                }
                                ui.label(RichText::new("ms").color(TX_3).size(FS_S));
                                Frame::new()
                                    .fill(BG_3)
                                    .corner_radius(CornerRadius::same(R_2))
                                    .inner_margin(Margin::symmetric(6, 2))
                                    .show(ui, |ui| {
                                        if ui
                                            .add(
                                                egui::DragValue::new(
                                                    &mut self.config.response_comp_ms,
                                                )
                                                .speed(0.5)
                                                .range(-50.0..=100.0),
                                            )
                                            .changed()
                                        {
                                            self.save_config_quietly();
                                        }
                                    });
                            },
                        );

                        // Row 4: external WAV (Single mode)
                        let mut pick_wav: Option<PathBuf> = None;
                        let mut clear_wav = false;
                        let wav_sub = if let Some(ref p) = self.single_external_wav {
                            p.file_name()
                                .map(|s| format!("已选 {}", s.to_string_lossy()))
                                .unwrap_or_else(|| "已选外部 WAV".into())
                        } else {
                            "跳过合成，仅对齐无损注入（单条生效）".into()
                        };
                        adv_row(ui, true, "外部 WAV 替换", &wav_sub, |ui| {
                            if btn_secondary(ui, "选择 WAV", true).clicked() {
                                pick_wav = rfd::FileDialog::new()
                                    .set_title("选择外部 16-bit WAV 音频")
                                    .add_filter("WAV 音频", &["wav"])
                                    .pick_file();
                            }
                            if self.single_external_wav.is_some()
                                && btn_ghost(ui, "清除", true).clicked()
                            {
                                clear_wav = true;
                            }
                        });
                        if let Some(f) = pick_wav {
                            self.single_external_wav = Some(f);
                        }
                        if clear_wav {
                            self.single_external_wav = None;
                        }

                        // Row 5: custom output directory
                        let mut out_dir_changed = false;
                        let mut out_pick_dir: Option<PathBuf> = None;
                        let mut out_reset = false;
                        let out_sub = if self.custom_output_dir.trim().is_empty() {
                            "默认 原素材\\output_video\\".into()
                        } else {
                            self.custom_output_dir.trim().to_string()
                        };
                        adv_row(ui, true, "输出目录", &out_sub, |ui| {
                            if btn_secondary(ui, "自定义", true).clicked() {
                                out_pick_dir = rfd::FileDialog::new()
                                    .set_title("选择输出文件夹")
                                    .pick_folder();
                            }
                            if !self.custom_output_dir.trim().is_empty()
                                && btn_ghost(ui, "恢复默认", true).clicked()
                            {
                                out_reset = true;
                            }
                            let te_id = ui.make_persistent_id("adv_custom_output_dir");
                            let has_focus = ui.memory(|m| m.has_focus(te_id));
                            let is_empty = self.custom_output_dir.trim().is_empty();
                            Frame::new()
                                .fill(BG_1)
                                .stroke(if has_focus {
                                    Stroke::new(1.0, ACCENT)
                                } else {
                                    Stroke::NONE
                                })
                                .corner_radius(CornerRadius::same(R_2))
                                .inner_margin(Margin::symmetric(8, 4))
                                .show(ui, |ui| {
                                    let te = ui.add(
                                        egui::TextEdit::singleline(&mut self.custom_output_dir)
                                            .id(te_id)
                                            .frame(Frame::NONE)
                                            .desired_width(130.0)
                                            .font(mono_font(FS_S))
                                            .text_color(if is_empty { TX_3 } else { TX_1 })
                                            .hint_text(
                                                RichText::new("默认输出").color(TX_3).size(FS_S),
                                            ),
                                    );
                                    if te.changed() {
                                        out_dir_changed = true;
                                    }
                                });
                        });
                        if out_dir_changed {
                            let tr = self.custom_output_dir.trim();
                            self.config.last_output_dir = if tr.is_empty() {
                                None
                            } else {
                                Some(tr.to_string())
                            };
                            self.save_config_quietly();
                        }
                        if let Some(d) = out_pick_dir {
                            self.custom_output_dir = d.to_string_lossy().to_string();
                            self.config.last_output_dir = Some(self.custom_output_dir.clone());
                            self.save_config_quietly();
                        }
                        if out_reset {
                            self.custom_output_dir.clear();
                            self.config.last_output_dir = None;
                            self.save_config_quietly();
                        }
                    });
            });
    }
}

fn preview_mode_button(
    ui: &mut egui::Ui,
    text: &str,
    active: bool,
    stale: bool,
    enabled: bool,
) -> egui::Response {
    let g_main = ui.painter().layout_no_wrap(
        text.to_string(),
        if active && !stale {
            bold_font(FS_S)
        } else {
            egui::FontId::proportional(FS_S)
        },
        if stale {
            TX_1
        } else if active {
            ACCENT
        } else {
            TX_1
        },
    );
    let g_stale = if stale {
        Some(ui.painter().layout_no_wrap(
            "  参数已改·建议刷新".to_string(),
            egui::FontId::proportional(FS_XS),
            WARN,
        ))
    } else {
        None
    };
    let w = g_main.size().x + g_stale.as_ref().map_or(0.0, |g| g.size().x) + 20.0;
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 26.0), sense);
    if ui.is_rect_visible(rect) {
        let bg = if stale {
            WARN_DIM
        } else if active {
            ACCENT_DIM
        } else if enabled && resp.hovered() {
            crate::theme::BG_4
        } else {
            BG_3
        };
        ui.painter().rect_filled(rect, CornerRadius::same(R_2), bg);
        let mut x = rect.left() + 10.0;
        let cy = rect.center().y;
        let fg = if stale {
            TX_1
        } else if active {
            ACCENT
        } else {
            TX_1
        };
        ui.painter().galley(
            egui::Pos2::new(x, cy - g_main.size().y * 0.5),
            g_main.clone(),
            fg,
        );
        x += g_main.size().x;
        if let Some(gs) = g_stale {
            ui.painter()
                .galley(egui::Pos2::new(x, cy - gs.size().y * 0.5), gs, WARN);
        }
    }
    if enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        resp
    }
}

fn metric_item(ui: &mut egui::Ui, key: &str, val: &str, val_col: Color32) {
    let mut job = egui::text::LayoutJob::default();
    let font = mono_font(FS_S);
    job.append(
        key,
        0.0,
        egui::TextFormat {
            font_id: font.clone(),
            color: TX_3,
            ..Default::default()
        },
    );
    job.append(
        val,
        5.0,
        egui::TextFormat {
            font_id: font,
            color: val_col,
            ..Default::default()
        },
    );
    ui.label(job);
}

fn preset_name_input(ui: &mut egui::Ui, buf: &mut String, desired_w: f32) -> bool {
    let te_id = ui.make_persistent_id("new_preset_name_input");
    let has_focus = ui.memory(|m| m.has_focus(te_id));
    let stroke = if has_focus {
        Stroke::new(1.0, ACCENT)
    } else {
        Stroke::NONE
    };
    let te_resp = Frame::new()
        .fill(BG_1)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(R_2))
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.add(
                egui::TextEdit::singleline(buf)
                    .id(te_id)
                    .frame(Frame::NONE)
                    .font(egui::FontId::proportional(FS_S))
                    .text_color(TX_1)
                    .hint_text(
                        RichText::new("预设名称（如 晨间公园）")
                            .color(TX_3)
                            .size(FS_S),
                    )
                    .desired_width(desired_w),
            )
        })
        .inner;
    te_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))
}

fn adv_row(
    ui: &mut egui::Ui,
    top_border: bool,
    title: &str,
    sub: &str,
    right_controls: impl FnOnce(&mut egui::Ui),
) {
    if top_border {
        let w = ui.available_width();
        let (sep, _) = ui.allocate_exact_size(Vec2::new(w, 1.0), Sense::hover());
        ui.painter().rect_filled(sep, CornerRadius::ZERO, BG_3);
    }
    let stack = ui.available_width() < 430.0;
    Frame::new()
        .inner_margin(Margin::symmetric(0, 9))
        .show(ui, |ui| {
            if stack {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 2.0);
                    ui.label(RichText::new(title).color(TX_1).size(FS_M));
                    ui.add(egui::Label::new(RichText::new(sub).color(TX_3).size(FS_S)).wrap());
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        right_controls(ui);
                    });
                });
            } else {
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        right_controls(ui);
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(10.0, 2.0);
                                ui.label(RichText::new(title).color(TX_1).size(FS_M));
                                ui.add(
                                    egui::Label::new(RichText::new(sub).color(TX_3).size(FS_S))
                                        .wrap(),
                                );
                            });
                        });
                    });
                });
            }
        });
}
