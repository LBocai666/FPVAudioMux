//! Left pane — Batch directory mode: dynamic route directory rows, gyro refine toolbar,
//! pairing list cards with left orange bar on active preview item, and collapsible filter summary.

use std::path::Path;
use std::sync::atomic::Ordering;

use eframe::egui::{self, Align, CornerRadius, Frame, Layout, Margin, RichText, Stroke, Vec2};
use fpv_core::pipeline::RouteMode;

use crate::app::FpvAudioMuxApp;
use crate::helpers::{ToastMessage, sync_pair_checked_for_route};
use crate::theme::{
    ACCENT, BG_0, BG_1, BG_2, FS_S, FS_XS, R_2, R_3, TX_1, TX_2, TX_3, format_bytes,
    format_duration, left_bar_frame, mono_font, mono_text, slot_frame,
};
use crate::widgets::{
    PillTone, accent_checkbox, btn_ghost, btn_primary_wide, btn_secondary, btn_secondary_enabled,
    disclosure_link, icon_close_button, mono_tag, progress_bar, section_header, segmented_control,
    status_pill,
};

impl FpvAudioMuxApp {
    pub(crate) fn render_left_batch(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let busy_batch = self.batch_scanning
            || self.batch_gyro_running
            || self.job_running
            || self.preview_in_flight
            || self.single_match_running;

        // Top header + route switcher (stack cleanly below 360px instead of nesting RTL in wrapped)
        let mut route_changed = false;
        let opts = [
            (RouteMode::Bbl, "BBL 黑匣子"),
            (RouteMode::Log, "LOG 遥控日志"),
            (RouteMode::Both, "双轨"),
        ];
        if ui.available_width() >= 360.0 {
            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.add_enabled_ui(!busy_batch, |ui| {
                        if let Some(next_route) =
                            segmented_control(ui, BG_0, &opts, self.config.route_mode, false)
                        {
                            self.config.route_mode = next_route;
                            route_changed = true;
                        }
                    });
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        section_header(ui, "批量目录", "");
                    });
                });
            });
        } else {
            section_header(ui, "批量目录", "");
            ui.add_space(6.0);
            ui.add_enabled_ui(!busy_batch, |ui| {
                if let Some(next_route) =
                    segmented_control(ui, BG_0, &opts, self.config.route_mode, false)
                {
                    self.config.route_mode = next_route;
                    route_changed = true;
                }
            });
        }
        if route_changed {
            self.mark_audio_params_changed();
            self.on_batch_route_mode_changed(ctx);
        }

        ui.add_space(6.0);

        // Directory card
        slot_frame().show(ui, |ui| {
            // Video directory (always visible)
            let vid_def = self.best_dir_for_video_dialog();
            let vid_act = render_dir_row(
                ui,
                "视频目录",
                &mut self.batch_folder,
                "拖入或选择包含 DJI O4 原片的目录（扫 2 层）",
                false,
                busy_batch,
                "选择包含 DJI O4 原片的视频目录",
                vid_def.as_deref(),
            );
            if vid_act.text_changed {
                self.invalidate_batch_scan();
                self.config.last_folder = Self::non_empty_trimmed(&self.batch_folder);
                self.save_config_quietly();
            }
            if let Some(dir) = vid_act.picked_dir {
                self.batch_folder = dir.to_string_lossy().to_string();
                self.config.last_folder = Some(self.batch_folder.clone());
                self.save_config_quietly();
                self.start_batch_scan(ctx);
            }

            // BBL directory (only Bbl | Both)
            if matches!(self.config.route_mode, RouteMode::Bbl | RouteMode::Both) {
                ui.add_space(6.0);
                let bbl_def = self.best_dir_for_bbl_dialog();
                let bbl_act = render_dir_row(
                    ui,
                    "BBL 目录",
                    &mut self.batch_bbl_folder,
                    "可选 · 未设置时在视频目录内查找",
                    true,
                    busy_batch,
                    "选择独立黑匣子 (.bbl) 文件夹",
                    bbl_def.as_deref(),
                );
                if bbl_act.text_changed {
                    self.invalidate_batch_scan();
                    self.config.last_bbl_dir = Self::non_empty_trimmed(&self.batch_bbl_folder);
                    self.save_config_quietly();
                }
                if bbl_act.cleared {
                    self.batch_bbl_folder.clear();
                    self.config.last_bbl_dir = None;
                    self.save_config_quietly();
                    if Path::new(self.batch_folder.trim()).is_dir() {
                        self.start_batch_scan(ctx);
                    } else {
                        self.invalidate_batch_scan();
                    }
                }
                if let Some(dir) = bbl_act.picked_dir {
                    self.batch_bbl_folder = dir.to_string_lossy().to_string();
                    self.config.last_bbl_dir = Some(self.batch_bbl_folder.clone());
                    self.save_config_quietly();
                    if Path::new(self.batch_folder.trim()).is_dir() {
                        self.start_batch_scan(ctx);
                    } else {
                        self.invalidate_batch_scan();
                    }
                }
            }

            // LOG directory (only Log | Both)
            if matches!(self.config.route_mode, RouteMode::Log | RouteMode::Both) {
                ui.add_space(6.0);
                let log_def = self.best_dir_for_log_dialog();
                let log_act = render_dir_row(
                    ui,
                    "LOG 目录",
                    &mut self.batch_log_folder,
                    "可选 · 未设置时在视频目录内查找",
                    true,
                    busy_batch,
                    "选择独立遥控日志 (.log) 文件夹",
                    log_def.as_deref(),
                );
                if log_act.text_changed {
                    self.invalidate_batch_scan();
                    self.config.last_log_dir = Self::non_empty_trimmed(&self.batch_log_folder);
                    self.save_config_quietly();
                }
                if log_act.cleared {
                    self.batch_log_folder.clear();
                    self.config.last_log_dir = None;
                    self.save_config_quietly();
                    if Path::new(self.batch_folder.trim()).is_dir() {
                        self.start_batch_scan(ctx);
                    } else {
                        self.invalidate_batch_scan();
                    }
                }
                if let Some(dir) = log_act.picked_dir {
                    self.batch_log_folder = dir.to_string_lossy().to_string();
                    self.config.last_log_dir = Some(self.batch_log_folder.clone());
                    self.save_config_quietly();
                    if Path::new(self.batch_folder.trim()).is_dir() {
                        self.start_batch_scan(ctx);
                    } else {
                        self.invalidate_batch_scan();
                    }
                }
            }

            ui.add_space(8.0);
            let scan_lbl = if self.batch_scanning {
                "正在扫描并配对..."
            } else {
                "扫描配对"
            };
            if ui
                .add_enabled_ui(!busy_batch, |ui| btn_primary_wide(ui, scan_lbl))
                .inner
                .clicked()
            {
                self.config.last_folder = Self::non_empty_trimmed(&self.batch_folder);
                self.save_config_quietly();
                self.start_batch_scan(ctx);
            }
        });

        if self.batch_scanning {
            ui.add_space(10.0);
            slot_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(
                        RichText::new("正在探测视频陀螺仪并计算最优配对...")
                            .color(ACCENT)
                            .size(FS_S),
                    );
                });
            });
            return;
        }

        let Some(ref scan_snapshot) = self.batch_scan else {
            ui.add_space(10.0);
            slot_frame().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(
                                "点击「浏览」或直接将素材目录拖入窗口，即可自动扫描与配对。",
                            )
                            .color(TX_2)
                            .size(FS_S),
                        )
                        .wrap(),
                    );
                    if !self.batch_folder.trim().is_empty()
                        && Path::new(self.batch_folder.trim()).is_dir()
                        && btn_secondary(ui, "扫描上次目录", true).clicked()
                    {
                        self.start_batch_scan(ctx);
                    }
                });
            });
            return;
        };

        let all_bbls = scan_snapshot.all_bbls.clone();
        let all_logs = scan_snapshot.all_logs.clone();
        let skipped_v = scan_snapshot.skipped.videos.len();
        let skipped_b = scan_snapshot.skipped.bbls.len();
        let skipped_l = scan_snapshot.skipped.logs.len();
        let uncertain_n = scan_snapshot
            .pairs
            .iter()
            .filter(|p| match self.config.route_mode {
                RouteMode::Bbl => !p.bbl_confident,
                RouteMode::Log => !p.log_confident,
                RouteMode::Both => !p.bbl_confident || !p.log_confident,
            })
            .count();
        let matched_n = scan_snapshot
            .pairs
            .iter()
            .filter(|p| match self.config.route_mode {
                RouteMode::Bbl => p.bbl.is_some(),
                RouteMode::Log => p.log.is_some(),
                RouteMode::Both => p.bbl.is_some() || p.log.is_some(),
            })
            .count();
        let selected_n = scan_snapshot.pairs.iter().filter(|p| p.checked).count();
        let pair_count = scan_snapshot.pairs.len();

        ui.add_space(12.0);

        // Toolbar (explicit two-row stack below 480px; never wraps nested add_enabled_ui)
        let mut select_all = false;
        let mut select_none = false;
        let mut refine_req: Option<bool> = None;
        let stack_toolbar = ui.available_width() < 480.0;

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
            if btn_secondary(ui, "全选已匹配", true).clicked() {
                select_all = true;
            }
            if btn_ghost(ui, "全不选", true).clicked() {
                select_none = true;
            }
            ui.label(mono_text(
                format!("已选 {selected_n} / {pair_count} · 匹配 {matched_n}"),
                FS_S,
                TX_2,
            ));

            if !stack_toolbar && !self.batch_gyro_running && pair_count > 0 {
                let can_gyro = !busy_batch;
                if uncertain_n > 0 {
                    let lbl = format!("陀螺仪精配未确定项 ({uncertain_n})");
                    if btn_secondary_enabled(ui, &lbl, true, can_gyro)
                        .on_hover_text(
                            "对未匹配或待核对视频读取 O4 陀螺仪并做 3D 指纹精配（1 对 1 全局最优）",
                        )
                        .clicked()
                    {
                        refine_req = Some(false);
                    }
                }
                if btn_secondary_enabled(ui, "全量核验", true, can_gyro)
                    .on_hover_text("用 3D 陀螺仪指纹重新核验列表内全部视频与日志配对")
                    .clicked()
                {
                    refine_req = Some(true);
                }
            }
        });
        if stack_toolbar && !self.batch_gyro_running && pair_count > 0 {
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                let can_gyro = !busy_batch;
                if uncertain_n > 0 {
                    let lbl = format!("陀螺仪精配未确定项 ({uncertain_n})");
                    if btn_secondary_enabled(ui, &lbl, true, can_gyro)
                        .on_hover_text(
                            "对未匹配或待核对视频读取 O4 陀螺仪并做 3D 指纹精配（1 对 1 全局最优）",
                        )
                        .clicked()
                    {
                        refine_req = Some(false);
                    }
                }
                if btn_secondary_enabled(ui, "全量核验", true, can_gyro)
                    .on_hover_text("用 3D 陀螺仪指纹重新核验列表内全部视频与日志配对")
                    .clicked()
                {
                    refine_req = Some(true);
                }
            });
        }

        if self.batch_gyro_running {
            ui.add_space(6.0);
            slot_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("核验中").color(TX_2).size(FS_S));
                    ui.label(mono_text(
                        format!("{:.0}%", self.batch_gyro_progress * 100.0),
                        FS_S,
                        ACCENT,
                    ));
                    ui.add(
                        egui::Label::new(
                            RichText::new(&self.batch_gyro_stage).color(TX_2).size(FS_S),
                        )
                        .truncate(),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if btn_ghost(ui, "取消", true).clicked() {
                            self.batch_gyro_cancel.store(true, Ordering::Relaxed);
                            self.batch_gyro_stage = "正在安全停止精配...".into();
                        }
                    });
                });
                ui.add_space(4.0);
                progress_bar(ui, self.batch_gyro_progress, 6.0, None, false);
            });
        }

        if let Some(full_verify) = refine_req {
            self.start_batch_gyro_refine(full_verify, ctx);
        }

        ui.add_space(8.0);

        let mut split_request: Option<usize> = None;
        let mut toast_sample_name: Option<String> = None;

        if let Some(ref mut scan) = self.batch_scan {
            if select_all {
                for p in &mut scan.pairs {
                    p.checked = match self.config.route_mode {
                        RouteMode::Bbl => p.bbl.is_some(),
                        RouteMode::Log => p.log.is_some(),
                        RouteMode::Both => p.bbl.is_some() || p.log.is_some(),
                    };
                }
            }
            if select_none {
                for p in &mut scan.pairs {
                    p.checked = false;
                }
            }

            if scan.pairs.is_empty() {
                slot_frame().show(ui, |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(
                                "该目录下未发现含 DJI djmd 陀螺仪轨的无声天空端原片（眼镜录屏与已合成文件已自动过滤）。",
                            )
                            .color(TX_2)
                            .size(FS_S),
                        )
                        .wrap(),
                    );
                });
            } else {
                let route_mode = self.config.route_mode;
                for (idx, pair) in scan.pairs.iter_mut().enumerate() {
                    let is_preview_sel = self.batch_preview_idx == idx;
                    let draw_row = |ui: &mut egui::Ui| {
                        // Row 1: checkbox + status pill + truncated filename + [merged tag] + size/dur
                        let row_w = ui.available_width().max(120.0);
                        ui.allocate_ui_with_layout(
                            Vec2::new(row_w, 22.0),
                            Layout::right_to_left(Align::Center),
                            |ui| {
                                ui.label(mono_text(
                                    format!(
                                        "{} · {}",
                                        format_duration(pair.video.duration_s),
                                        format_bytes(pair.video.size)
                                    ),
                                    FS_S,
                                    TX_3,
                                ));
                                if pair.video.is_merged {
                                    mono_tag(
                                        ui,
                                        &format!("{} 段", pair.video.segments.len()),
                                        true,
                                    );
                                }
                                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                    let has_any = match route_mode {
                                        RouteMode::Bbl => pair.bbl.is_some(),
                                        RouteMode::Log => pair.log.is_some(),
                                        RouteMode::Both => pair.bbl.is_some() || pair.log.is_some(),
                                    };
                                    ui.add_enabled_ui(has_any || pair.checked, |ui| {
                                        accent_checkbox(ui, &mut pair.checked, "");
                                    });

                                    let is_conf = match route_mode {
                                        RouteMode::Bbl => pair.bbl_confident,
                                        RouteMode::Log => pair.log_confident,
                                        RouteMode::Both => pair.bbl_confident || pair.log_confident,
                                    };
                                    let has_gyro_lock = match route_mode {
                                        RouteMode::Bbl => pair.bbl_gyro_corr.is_some(),
                                        RouteMode::Log => pair.log_gyro_corr.is_some(),
                                        RouteMode::Both => {
                                            pair.bbl_gyro_corr.is_some()
                                                || pair.log_gyro_corr.is_some()
                                        }
                                    };
                                    if has_gyro_lock {
                                        status_pill(ui, "陀螺仪锁定", PillTone::Ok);
                                    } else if is_conf {
                                        status_pill(ui, "已匹配", PillTone::Info);
                                    } else if has_any {
                                        status_pill(ui, "待核对", PillTone::Warn);
                                    } else {
                                        status_pill(ui, "未匹配", PillTone::Err);
                                    }

                                    ui.add(
                                        egui::Label::new(mono_text(&pair.video.name, FS_S, TX_1))
                                            .truncate(),
                                    )
                                    .on_hover_text(format!("{}\n{}", pair.video.name, pair.note));
                                });
                            },
                        );

                        ui.add_space(6.0);

                        // Row 2: indented 24px — route-filtered BBL/LOG selectors + split + preview sample
                        ui.horizontal(|ui| {
                            ui.add_space(24.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                                let combo_w = if ui.available_width() < 410.0 {
                                    135.0
                                } else {
                                    150.0
                                };
                                if matches!(route_mode, RouteMode::Bbl | RouteMode::Both) {
                                    ui.label(RichText::new("BBL").color(TX_3).size(FS_XS));
                                    let cur_bbl = pair
                                        .bbl
                                        .as_ref()
                                        .map(|b| {
                                            if let Some(r) = pair.bbl_gyro_corr {
                                                format!("{} · r {r:.3}", b.name)
                                            } else {
                                                b.name.clone()
                                            }
                                        })
                                        .unwrap_or_else(|| "— 未找到 —".into());
                                    egui::ComboBox::from_id_salt(("batch_bbl", idx))
                                        .selected_text(mono_text(cur_bbl, FS_S, TX_1))
                                        .width(combo_w)
                                        .truncate()
                                        .show_ui(ui, |ui| {
                                            if ui
                                                .selectable_label(pair.bbl.is_none(), "不使用")
                                                .clicked()
                                            {
                                                pair.bbl = None;
                                                pair.bbl_confident = false;
                                                pair.bbl_gyro_corr = None;
                                                sync_pair_checked_for_route(pair, route_mode);
                                                if is_preview_sel && self.preview_output.is_some() {
                                                    self.preview_stale = true;
                                                }
                                            }
                                            for b in &all_bbls {
                                                let sel = pair
                                                    .bbl
                                                    .as_ref()
                                                    .is_some_and(|x| x.path == b.path);
                                                let lbl = format!(
                                                    "{} ({})",
                                                    b.name,
                                                    b.duration_s
                                                        .map(format_duration)
                                                        .unwrap_or_else(|| "?".into())
                                                );
                                                if ui.selectable_label(sel, lbl).clicked() {
                                                    pair.bbl = Some(b.clone());
                                                    pair.bbl_confident = true;
                                                    pair.bbl_gyro_corr = None;
                                                    sync_pair_checked_for_route(pair, route_mode);
                                                    if is_preview_sel
                                                        && self.preview_output.is_some()
                                                    {
                                                        self.preview_stale = true;
                                                    }
                                                }
                                            }
                                        });
                                }

                                if matches!(route_mode, RouteMode::Log | RouteMode::Both) {
                                    ui.label(RichText::new("LOG").color(TX_3).size(FS_XS));
                                    let cur_log = pair
                                        .log
                                        .as_ref()
                                        .map(|l| {
                                            if let Some(r) = pair.log_gyro_corr {
                                                format!("{} · r {r:.3}", l.name)
                                            } else {
                                                l.name.clone()
                                            }
                                        })
                                        .unwrap_or_else(|| "— 未找到 —".into());
                                    egui::ComboBox::from_id_salt(("batch_log", idx))
                                        .selected_text(mono_text(cur_log, FS_S, TX_1))
                                        .width(combo_w)
                                        .truncate()
                                        .show_ui(ui, |ui| {
                                            if ui
                                                .selectable_label(pair.log.is_none(), "不使用")
                                                .clicked()
                                            {
                                                pair.log = None;
                                                pair.log_confident = false;
                                                pair.log_gyro_corr = None;
                                                sync_pair_checked_for_route(pair, route_mode);
                                                if is_preview_sel && self.preview_output.is_some() {
                                                    self.preview_stale = true;
                                                }
                                            }
                                            for l in &all_logs {
                                                let sel = pair
                                                    .log
                                                    .as_ref()
                                                    .is_some_and(|x| x.path == l.path);
                                                let lbl = format!(
                                                    "{} ({})",
                                                    l.name,
                                                    l.duration_s
                                                        .map(format_duration)
                                                        .unwrap_or_else(|| "?".into())
                                                );
                                                if ui.selectable_label(sel, lbl).clicked() {
                                                    pair.log = Some(l.clone());
                                                    pair.log_confident = true;
                                                    pair.log_gyro_corr = None;
                                                    sync_pair_checked_for_route(pair, route_mode);
                                                    if is_preview_sel
                                                        && self.preview_output.is_some()
                                                    {
                                                        self.preview_stale = true;
                                                    }
                                                }
                                            }
                                        });
                                }

                                if pair.video.is_merged
                                    && btn_ghost(ui, "拆分为独立段", true)
                                        .on_hover_text("将自动合并的分段拆开单独配对")
                                        .clicked()
                                {
                                    split_request = Some(idx);
                                }

                                let smp_lbl = if is_preview_sel {
                                    "● 试听样本"
                                } else {
                                    "设为试听样本"
                                };
                                let smp_col = if is_preview_sel { ACCENT } else { TX_3 };
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(smp_lbl).color(smp_col).size(FS_S),
                                        )
                                        .frame(false),
                                    )
                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                    .clicked()
                                    && !is_preview_sel
                                {
                                    self.batch_preview_idx = idx;
                                    self.preview_stale = self.preview_output.is_some();
                                    toast_sample_name = Some(pair.video.name.clone());
                                }
                            });
                        });
                    };

                    if is_preview_sel {
                        left_bar_frame(ui, ACCENT, BG_2, R_3, Margin::symmetric(10, 8), draw_row);
                    } else {
                        Frame::new()
                            .fill(BG_2)
                            .corner_radius(CornerRadius::same(R_3))
                            .inner_margin(Margin::symmetric(10, 8))
                            .show(ui, draw_row);
                    }
                    ui.add_space(6.0);
                }
            }
        }

        if let Some(name) = toast_sample_name {
            self.toast = Some(ToastMessage::info(format!("试听样本 → {name}")));
        }
        if let Some(s_idx) = split_request {
            self.split_batch_pair(s_idx);
        }

        // Collapsible skipped files summary
        let skipped_total = skipped_v + skipped_b + skipped_l;
        if skipped_total > 0
            && let Some(ref scan) = self.batch_scan
        {
            ui.add_space(2.0);
            if disclosure_link(
                ui,
                &format!("已自动过滤 {skipped_total} 个文件"),
                self.batch_skipped_open,
                TX_3,
            )
            .clicked()
            {
                self.batch_skipped_open = !self.batch_skipped_open;
            }
            if self.batch_skipped_open {
                for s in scan
                    .skipped
                    .videos
                    .iter()
                    .chain(&scan.skipped.bbls)
                    .chain(&scan.skipped.logs)
                {
                    ui.horizontal(|ui| {
                        ui.add_space(14.0);
                        ui.add(
                            egui::Label::new(mono_text(
                                format!("{} — {}", s.name, s.reason),
                                FS_XS,
                                TX_3,
                            ))
                            .wrap(),
                        );
                    });
                }
            }
        }
    }
}

struct DirRowAction {
    text_changed: bool,
    cleared: bool,
    picked_dir: Option<std::path::PathBuf>,
}

#[allow(clippy::too_many_arguments)]
fn render_dir_row(
    ui: &mut egui::Ui,
    label: &str,
    path: &mut String,
    hint: &str,
    allow_clear: bool,
    busy: bool,
    dialog_title: &str,
    default_dir: Option<&Path>,
) -> DirRowAction {
    let mut act = DirRowAction {
        text_changed: false,
        cleared: false,
        picked_dir: None,
    };

    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(58.0, 26.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.label(RichText::new(label).color(TX_3).size(FS_S));
            },
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui
                .add_enabled_ui(!busy, |ui| btn_secondary(ui, "浏览", true))
                .inner
                .clicked()
            {
                let mut dlg = rfd::FileDialog::new().set_title(dialog_title);
                if let Some(d) = default_dir {
                    dlg = dlg.set_directory(d);
                }
                act.picked_dir = dlg.pick_folder();
            }

            if allow_clear
                && !path.trim().is_empty()
                && !busy
                && icon_close_button(ui, "清空后恢复从视频目录查找").clicked()
            {
                act.cleared = true;
            }

            let avail_w = ui.available_width().max(90.0);
            let te_id = ui.make_persistent_id(("dir_edit", label));
            let has_focus = ui.memory(|m| m.has_focus(te_id));
            let stroke = if has_focus {
                Stroke::new(1.0, ACCENT)
            } else {
                Stroke::NONE
            };
            let is_empty = path.trim().is_empty();
            Frame::new()
                .fill(BG_1)
                .stroke(stroke)
                .corner_radius(CornerRadius::same(R_2))
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    let te = ui.add_enabled(
                        !busy,
                        egui::TextEdit::singleline(path)
                            .id(te_id)
                            .frame(Frame::NONE)
                            .font(mono_font(FS_S))
                            .text_color(if is_empty { TX_3 } else { TX_1 })
                            .hint_text(RichText::new(hint).color(TX_3).size(FS_S))
                            .desired_width((avail_w - 16.0).max(60.0)),
                    );
                    act.text_changed = te.changed();
                });
        });
    });

    act
}
