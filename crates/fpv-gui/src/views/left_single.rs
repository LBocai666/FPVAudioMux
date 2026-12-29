//! Left pane — Single-flight mode: dashed empty onboarding state & loaded media/log slots.

use std::path::PathBuf;
use std::sync::atomic::Ordering;

use eframe::egui::{
    self, Align, Color32, CornerRadius, Frame, Layout, Margin, RichText, Sense, Vec2,
};
use fpv_core::gyro_match::SingleGyroCandidate;
use fpv_core::pairing::is_dji_split_continuation;
use fpv_core::pipeline::RouteMode;

use crate::app::{AppMode, FpvAudioMuxApp};
use crate::helpers::{ToastMessage, format_timecode_tenths, paths_equal_ci};
use crate::theme::{
    ACCENT, BG_0, BG_1, BG_3, BG_4, FS_L, FS_M, FS_S, FS_XS, INFO, OK, R_2, TX_1, TX_2, TX_3, TX_4,
    bold_text, format_bytes, format_duration, mono_text, slot_frame,
};
use crate::widgets::{
    PillTone, btn_ghost, btn_ghost_chevron, btn_primary, btn_secondary, dashed_drop_zone,
    icon_close_button, mono_tag, progress_bar, section_header, segmented_control, status_pill,
};

struct LogSlotAction {
    clear: bool,
    pick_file: Option<PathBuf>,
    pick_dir: Option<PathBuf>,
    select_cand: Option<usize>,
}

impl FpvAudioMuxApp {
    pub(crate) fn is_single_empty(&self) -> bool {
        self.single_videos.is_empty()
            && self.single_bbl.is_none()
            && self.single_log.is_none()
            && self.single_external_wav.is_none()
    }

    pub(crate) fn is_single_ready(&self) -> bool {
        !self.single_videos.is_empty()
            && (self.single_external_wav.is_some()
                || match self.config.route_mode {
                    RouteMode::Bbl => self.single_bbl.is_some(),
                    RouteMode::Log => self.single_log.is_some(),
                    RouteMode::Both => self.single_bbl.is_some() || self.single_log.is_some(),
                })
    }

    pub(crate) fn render_left_single(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if self.is_single_empty() {
            self.render_single_empty(ui, ctx);
        } else {
            self.render_single_loaded(ui, ctx);
        }
    }

    fn render_single_empty(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        section_header(ui, "素材", "单条");
        ui.add_space(6.0);

        let hovered_files = ctx.input(|i| !i.raw.hovered_files.is_empty());
        let mut action_pick_videos: Option<Vec<PathBuf>> = None;
        let mut action_pick_dir: Option<PathBuf> = None;
        let mut action_pick_single: Option<PathBuf> = None;

        dashed_drop_zone(ui, hovered_files, |ui| {
            ui.label(bold_text("拖入 DJI 原片、日志或整个目录", FS_L, TX_1));
            ui.label(
                RichText::new("自动识别同场次视频与 .bbl / .log 并完成配对")
                    .color(TX_2)
                    .size(FS_S),
            );
            ui.add_space(4.0);
            centered_row(ui, 184.0, |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for tag in [".MP4", ".bbl", ".log", "目录"] {
                    mono_tag(ui, tag, false);
                }
            });
            ui.add_space(6.0);
            centered_row(ui, 168.0, |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if btn_primary(ui, "选择视频", false).clicked() {
                    let mut dlg = rfd::FileDialog::new()
                        .set_title("选择 DJI O3/O4 天空端原片（可多选 >4GB 分段）")
                        .add_filter("DJI 视频", &["mp4", "mov"]);
                    if let Some(d) = self.best_dir_for_video_dialog() {
                        dlg = dlg.set_directory(d);
                    }
                    action_pick_videos = dlg.pick_files();
                }
                if btn_secondary(ui, "选择目录", false).clicked() {
                    let mut dlg = rfd::FileDialog::new().set_title("选择飞行素材文件夹");
                    if let Some(d) = self.best_dir_for_video_dialog() {
                        dlg = dlg.set_directory(d);
                    }
                    action_pick_dir = dlg.pick_folder();
                }
            });
            centered_row(ui, 152.0, |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if btn_ghost(ui, "选择 .bbl", true).clicked() {
                    let mut dlg = rfd::FileDialog::new()
                        .set_title("选择 Betaflight 黑匣子日志")
                        .add_filter("Betaflight Blackbox", &["bbl", "bfl"]);
                    if let Some(d) = self.best_dir_for_bbl_dialog() {
                        dlg = dlg.set_directory(d);
                    }
                    action_pick_single = dlg.pick_file();
                }
                if btn_ghost(ui, "选择 .log", true).clicked() {
                    let mut dlg = rfd::FileDialog::new()
                        .set_title("选择 EdgeTX 遥控器飞行日志")
                        .add_filter("EdgeTX Flylog", &["log"]);
                    if let Some(d) = self.best_dir_for_log_dialog() {
                        dlg = dlg.set_directory(d);
                    }
                    action_pick_single = dlg.pick_file();
                }
            });
        });

        if let Some(files) = action_pick_videos {
            self.add_single_videos_with_toast(&files);
        }
        if let Some(dir) = action_pick_dir {
            self.mode = AppMode::Batch;
            self.batch_folder = dir.to_string_lossy().to_string();
            self.config.last_folder = Some(self.batch_folder.clone());
            self.save_config_quietly();
            self.start_batch_scan(ctx);
        }
        if let Some(file) = action_pick_single {
            self.ingest_dropped_paths(&[file], ctx);
        }

        ui.add_space(14.0);
        for tip in [
            "超过 4 GB 的多段 DJI_xxxx_D.MP4 自动合并为一组",
            "画面与 djmd 陀螺仪轨 100% 保留，可直接进 Gyroflow",
            "原片永不覆盖，成片写入 原素材\\output_video\\",
        ] {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(RichText::new("—").color(TX_4).size(FS_S));
                ui.add(egui::Label::new(RichText::new(tip).color(TX_2).size(FS_S)).wrap());
            });
            ui.add_space(2.0);
        }
    }

    fn render_single_loaded(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let ready = self.is_single_ready();
        let mut do_reset = false;
        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if btn_ghost(ui, "重置", true).clicked() {
                    do_reset = true;
                }
                if ready {
                    status_pill(ui, "已就绪", PillTone::Ok);
                } else {
                    status_pill(ui, "还差一项", PillTone::Warn);
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    section_header(ui, "素材", "单条");
                });
            });
        });

        if do_reset {
            self.single_videos.clear();
            self.single_bbl = None;
            self.single_log = None;
            self.single_external_wav = None;
            self.invalidate_single_matches();
            self.preview_req_id = self.preview_req_id.wrapping_add(1);
            self.preview_in_flight = false;
            self.preview_output = None;
            self.preview_error = None;
            self.preview_stale = false;
            self.player.stop();
            self.toast = Some(ToastMessage::info("已清空素材，原片未改动"));
            return;
        }

        ui.add_space(6.0);

        // Video slot
        slot_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if btn_ghost(ui, "+ 添加分段", true).clicked()
                        && let Some(files) = rfd::FileDialog::new()
                            .set_title("选择 DJI O3/O4 原片")
                            .add_filter("DJI 视频", &["mp4", "mov"])
                            .pick_files()
                    {
                        self.add_single_videos_with_toast(&files);
                    }
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        ui.label(RichText::new("视频").color(TX_3).size(FS_S));
                        if self.single_videos.len() > 1 {
                            let is_cont = self
                                .single_videos
                                .windows(2)
                                .all(|w| is_dji_split_continuation(&w[0], &w[1]));
                            let lbl = if is_cont {
                                format!("{} 段连续合并", self.single_videos.len())
                            } else {
                                format!("{} 段拼接", self.single_videos.len())
                            };
                            mono_tag(ui, &lbl, true);
                        }
                    });
                });
            });

            ui.add_space(6.0);
            if self.single_videos.is_empty() {
                ui.label(
                    RichText::new("未选择原片 — 拖入 .MP4 或点右上角添加")
                        .color(TX_3)
                        .size(FS_S),
                );
            } else {
                let mut remove_idx = None;
                let total_dur: f64 = self.single_videos.iter().map(|v| v.duration_s).sum();
                for (i, v) in self.single_videos.iter().enumerate() {
                    Frame::new()
                        .fill(BG_1)
                        .corner_radius(CornerRadius::same(R_2))
                        .inner_margin(Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.set_min_height(22.0);
                            ui.horizontal(|ui| {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if icon_close_button(ui, "移除").clicked() {
                                        remove_idx = Some(i);
                                    }
                                    ui.label(mono_text(format_bytes(v.size), FS_S, TX_3));
                                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                        ui.label(mono_text(format!("{}", i + 1), FS_XS, TX_3));
                                        ui.add(
                                            egui::Label::new(mono_text(&v.name, FS_S, TX_1))
                                                .truncate(),
                                        )
                                        .on_hover_text(
                                            format!(
                                                "{}\n时长: {}",
                                                v.path,
                                                format_duration(v.duration_s)
                                            ),
                                        );
                                    });
                                });
                            });
                        });
                    if i + 1 < self.single_videos.len() {
                        ui.add_space(4.0);
                    }
                }
                if let Some(rm) = remove_idx {
                    self.single_videos.remove(rm);
                    self.invalidate_single_matches();
                    self.preview_stale = self.preview_output.is_some();
                }

                if let Some(v0) = self.single_videos.first() {
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(mono_text(format_timecode_tenths(total_dur), FS_S, TX_2));
                            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                                    ui.label(mono_text(
                                        format!(
                                            "{}×{} · {} {:.0}fps ·",
                                            v0.width,
                                            v0.height,
                                            v0.codec.to_uppercase(),
                                            v0.fps
                                        ),
                                        FS_S,
                                        TX_2,
                                    ));
                                    ui.label(mono_text("含 djmd 陀螺仪", FS_S, OK));
                                });
                            });
                        });
                    });
                }
            }
        });

        ui.add_space(10.0);

        // Route segmented switcher
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
            ui.label(RichText::new("配对路线").color(TX_3).size(FS_S));
            if let Some(next_route) = segmented_control(
                ui,
                BG_0,
                &[
                    (RouteMode::Bbl, "BBL 黑匣子"),
                    (RouteMode::Log, "LOG 遥控日志"),
                    (RouteMode::Both, "双轨"),
                ],
                self.config.route_mode,
                false,
            ) {
                self.config.route_mode = next_route;
                self.mark_audio_params_changed();
            }
        });

        ui.add_space(10.0);

        let busy_single = self.job_running
            || self.preview_in_flight
            || self.single_match_running
            || self.batch_gyro_running;
        let has_video = !self.single_videos.is_empty();

        // BBL slot
        if matches!(self.config.route_mode, RouteMode::Bbl | RouteMode::Both) {
            let bbl_info = self
                .single_bbl
                .as_ref()
                .map(|b| (b.name.clone(), b.path.clone(), b.duration_s, b.size));
            let default_dir = self.best_dir_for_bbl_dialog();
            let act = render_log_slot(
                ui,
                "黑匣子",
                "未选择黑匣子 .bbl 文件",
                "Betaflight Blackbox",
                &["bbl", "bfl"],
                "选择包含黑匣子日志 (.bbl) 的文件夹",
                default_dir.as_deref(),
                bbl_info.as_ref(),
                self.single_bbl_match_badge.as_deref(),
                PillTone::Ok,
                ACCENT,
                has_video,
                busy_single,
                "选择一个黑匣子文件夹，用 3D 陀螺仪指纹自动找出对应 .bbl",
                &self.single_bbl_candidates,
                &mut self.single_bbl_candidates_open,
                |m| (&m.name, m.duration_s, &m.path),
            );
            if act.clear {
                self.single_bbl = None;
                self.single_bbl_match_badge = None;
                self.preview_stale = self.preview_output.is_some();
            }
            if let Some(f) = act.pick_file {
                self.ingest_dropped_paths(&[f], ctx);
            }
            if let Some(dir) = act.pick_dir {
                self.config.last_bbl_dir = Some(dir.to_string_lossy().to_string());
                self.save_config_quietly();
                self.start_single_auto_match(Some(dir), None, ctx);
            }
            if let Some(ci) = act.select_cand
                && let Some(cand) = self.single_bbl_candidates.get(ci)
            {
                self.single_bbl = Some(cand.meta.clone());
                self.single_bbl_match_badge = Some(format!("r={:.3}", cand.score.correlation));
                if self.preview_output.is_some() {
                    self.preview_stale = true;
                }
            }
            ui.add_space(10.0);
        }

        // LOG slot
        if matches!(self.config.route_mode, RouteMode::Log | RouteMode::Both) {
            let log_info = self
                .single_log
                .as_ref()
                .map(|l| (l.name.clone(), l.path.clone(), l.duration_s, l.size));
            let default_dir = self.best_dir_for_log_dialog();
            let act = render_log_slot(
                ui,
                "遥控日志",
                "未选择遥控器 .log 文件",
                "EdgeTX Flylog",
                &["log"],
                "选择包含遥控日志 (.log) 的文件夹",
                default_dir.as_deref(),
                log_info.as_ref(),
                self.single_log_match_badge.as_deref(),
                PillTone::Info,
                INFO,
                has_video,
                busy_single,
                "选择一个遥控日志文件夹，用摇杆-陀螺仪 3D 指纹自动找出对应 .log",
                &self.single_log_candidates,
                &mut self.single_log_candidates_open,
                |m| (&m.name, m.duration_s, &m.path),
            );
            if act.clear {
                self.single_log = None;
                self.single_log_match_badge = None;
                self.preview_stale = self.preview_output.is_some();
            }
            if let Some(f) = act.pick_file {
                self.ingest_dropped_paths(&[f], ctx);
            }
            if let Some(dir) = act.pick_dir {
                self.config.last_log_dir = Some(dir.to_string_lossy().to_string());
                self.save_config_quietly();
                self.start_single_auto_match(None, Some(dir), ctx);
            }
            if let Some(ci) = act.select_cand
                && let Some(cand) = self.single_log_candidates.get(ci)
            {
                self.single_log = Some(cand.meta.clone());
                self.single_log_match_badge = Some(format!("r={:.3}", cand.score.correlation));
                if self.preview_output.is_some() {
                    self.preview_stale = true;
                }
            }
            ui.add_space(10.0);
        }

        // Auto-match progress
        if self.single_match_running {
            slot_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.add(
                        egui::Label::new(
                            RichText::new(&self.single_match_stage)
                                .color(ACCENT)
                                .size(FS_S),
                        )
                        .truncate(),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if btn_ghost(ui, "取消", true).clicked() {
                            self.single_match_cancel.store(true, Ordering::Relaxed);
                            self.single_match_stage = "正在安全取消查找...".into();
                        }
                    });
                });
                ui.add_space(6.0);
                progress_bar(ui, self.single_match_progress, 6.0, None, false);
            });
            ui.add_space(10.0);
        }

        // External WAV slot if attached
        if let Some(wav_p) = self.single_external_wav.clone() {
            slot_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    status_pill(ui, "外部 WAV 覆盖", PillTone::Ok);
                    let wname = wav_p
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_default();
                    ui.add(egui::Label::new(mono_text(wname, FS_S, TX_1)).truncate())
                        .on_hover_text(wav_p.display().to_string());
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if icon_close_button(ui, "移除外部 WAV").clicked() {
                            self.single_external_wav = None;
                        }
                    });
                });
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_log_slot<'a, T>(
    ui: &mut egui::Ui,
    title: &str,
    empty_hint: &str,
    filter_name: &str,
    filter_exts: &[&str],
    dir_dialog_title: &str,
    default_dir: Option<&std::path::Path>,
    selected_info: Option<&(String, String, Option<f64>, u64)>,
    match_badge: Option<&str>,
    matched_tone: PillTone,
    r_color: Color32,
    has_video: bool,
    busy: bool,
    auto_hover: &str,
    candidates: &'a [SingleGyroCandidate<T>],
    candidates_open: &mut bool,
    item_info: impl Fn(&'a T) -> (&'a str, Option<f64>, &'a str),
) -> LogSlotAction {
    let mut act = LogSlotAction {
        clear: false,
        pick_file: None,
        pick_dir: None,
        select_cand: None,
    };

    slot_frame().show(ui, |ui| {
        // Header row
        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if let Some(badge_txt) = match_badge {
                    ui.label(mono_text(badge_txt, FS_M, r_color));
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.label(RichText::new(title).color(TX_3).size(FS_S));
                    if selected_info.is_some() {
                        if match_badge.is_some() {
                            let st = if matched_tone == PillTone::Ok {
                                "陀螺仪锁定"
                            } else {
                                "已匹配"
                            };
                            status_pill(ui, st, matched_tone);
                        } else {
                            status_pill(ui, "已选择", matched_tone);
                        }
                    } else {
                        status_pill(ui, "待选择", PillTone::Warn);
                    }
                });
            });
        });

        ui.add_space(6.0);

        // File row
        Frame::new()
            .fill(BG_1)
            .corner_radius(CornerRadius::same(R_2))
            .inner_margin(Margin::symmetric(8, 5))
            .show(ui, |ui| {
                ui.set_min_height(22.0);
                if let Some((name, path, dur_s, size)) = selected_info {
                    let dur_label = dur_s
                        .map(format_timecode_tenths)
                        .unwrap_or_else(|| format_bytes(*size));
                    ui.horizontal(|ui| {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if !busy && icon_close_button(ui, "清除").clicked() {
                                act.clear = true;
                            }
                            ui.label(mono_text(dur_label, FS_S, TX_3));
                            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                ui.add(egui::Label::new(mono_text(name, FS_S, TX_1)).truncate())
                                    .on_hover_text(format!(
                                        "{path}\n大小: {}",
                                        format_bytes(*size)
                                    ));
                            });
                        });
                    });
                } else {
                    ui.label(RichText::new(empty_hint).color(TX_3).size(FS_S));
                }
            });

        ui.add_space(8.0);

        // Action buttons
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
            if ui
                .add_enabled_ui(!busy, |ui| btn_secondary(ui, "手动选择", true))
                .inner
                .clicked()
            {
                let mut dlg = rfd::FileDialog::new()
                    .set_title(format!("选择{title}"))
                    .add_filter(filter_name, filter_exts);
                if let Some(d) = default_dir {
                    dlg = dlg.set_directory(d);
                }
                act.pick_file = dlg.pick_file();
            }

            let can_auto = has_video && !busy;
            let disabled_tip = if !has_video {
                "请先放入至少 1 个 DJI 原片后再自动查找"
            } else {
                "当前有任务运行中，请稍候"
            };
            let auto_resp = ui
                .add_enabled_ui(can_auto, |ui| btn_secondary(ui, "从目录自动找", true))
                .inner
                .on_hover_text(auto_hover)
                .on_disabled_hover_text(disabled_tip);
            if auto_resp.clicked() {
                let mut dlg = rfd::FileDialog::new().set_title(dir_dialog_title);
                if let Some(d) = default_dir {
                    dlg = dlg.set_directory(d);
                }
                act.pick_dir = dlg.pick_folder();
            }

            if !candidates.is_empty() {
                let lbl = format!("候选 {}", candidates.len());
                if btn_ghost_chevron(ui, &lbl, *candidates_open, false).clicked() {
                    *candidates_open = !*candidates_open;
                }
            }
        });

        // Expandable candidate list with mini correlation bars
        if *candidates_open && !candidates.is_empty() {
            ui.add_space(6.0);
            let sel_path = selected_info.map(|(_, p, _, _)| p.as_str());
            for (idx, c) in candidates.iter().enumerate() {
                let (name, dur_s, path) = item_info(&c.meta);
                let is_sel = sel_path.is_some_and(|sp| {
                    paths_equal_ci(std::path::Path::new(sp), std::path::Path::new(path))
                });
                let corr = c.score.correlation.clamp(0.0, 1.0) as f32;
                let bg = if is_sel { BG_1 } else { Color32::TRANSPARENT };

                let row_resp = Frame::new()
                    .fill(bg)
                    .corner_radius(CornerRadius::same(R_2))
                    .inner_margin(Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let score_str = format!("{:.3}", c.score.correlation);
                                ui.label(mono_text(
                                    &score_str,
                                    FS_S,
                                    if is_sel { TX_1 } else { TX_2 },
                                ));

                                // 44x4 correlation bar
                                let (bar_rect, _) =
                                    ui.allocate_exact_size(Vec2::new(44.0, 4.0), Sense::hover());
                                ui.painter()
                                    .rect_filled(bar_rect, CornerRadius::same(2), BG_4);
                                if corr > 0.01 {
                                    let fill_r = egui::Rect::from_min_size(
                                        bar_rect.min,
                                        Vec2::new((bar_rect.width() * corr).max(2.0), 4.0),
                                    );
                                    ui.painter().rect_filled(
                                        fill_r,
                                        CornerRadius::same(2),
                                        if is_sel { OK } else { TX_3 },
                                    );
                                }

                                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                    let dur_t = dur_s
                                        .map(format_timecode_tenths)
                                        .unwrap_or_else(|| "?".into());
                                    let row_txt = format!("{name} ({dur_t})");
                                    ui.add(
                                        egui::Label::new(mono_text(
                                            row_txt,
                                            FS_S,
                                            if is_sel { TX_1 } else { TX_2 },
                                        ))
                                        .truncate(),
                                    );
                                });
                            });
                        });
                    })
                    .response
                    .interact(Sense::click())
                    .on_hover_cursor(egui::CursorIcon::PointingHand);

                let hover_detail = if c.score.passed_gate {
                    format!(
                        "{path}\nr={:.3} · 偏移 {:+.0}ms · 覆盖 {:.0}%",
                        c.score.correlation,
                        c.score.offset_s * 1000.0,
                        c.score.valid_coverage * 100.0
                    )
                } else {
                    format!(
                        "{path}\n{}",
                        c.score
                            .reject_reason
                            .as_deref()
                            .unwrap_or("未达到自动匹配门槛")
                    )
                };
                if row_resp.hovered() && !is_sel {
                    ui.painter().rect_filled(
                        row_resp.rect,
                        CornerRadius::same(R_2),
                        BG_3.linear_multiply(0.35),
                    );
                }
                if row_resp.on_hover_text(hover_detail).clicked() {
                    act.select_cand = Some(idx);
                }
            }
        }
    });

    act
}

fn centered_row(ui: &mut egui::Ui, approx_content_w: f32, add: impl FnOnce(&mut egui::Ui)) {
    let pad = ((ui.available_width() - approx_content_w) * 0.5).max(0.0);
    ui.horizontal(|ui| {
        if pad > 0.0 {
            ui.add_space(pad);
        }
        add(ui);
    });
}
