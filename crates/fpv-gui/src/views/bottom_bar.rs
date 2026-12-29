//! 64px fixed bottom export bar + collapsible 128px monospace log drawer directly above it.

use std::path::Path;
use std::sync::atomic::Ordering;

use eframe::egui::{self, Align, Frame, Layout, Margin, RichText};

use crate::app::{AppMode, FpvAudioMuxApp};
use crate::theme::{BG_0, BG_1, FS_S, TX_2, TX_3, mono_text};
use crate::widgets::{btn_danger, btn_export_big, btn_ghost, progress_bar};

impl FpvAudioMuxApp {
    pub(crate) fn render_log_drawer(&self, ui: &mut egui::Ui) {
        Frame::new()
            .fill(BG_0)
            .inner_margin(Margin::symmetric(16, 10))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        if self.job_logs.is_empty() {
                            ui.label(mono_text(
                                "暂无任务日志 · 点击「导出带声成片」后将实时显示对齐与封装细节",
                                FS_S,
                                TX_3,
                            ));
                        } else {
                            for line in &self.job_logs {
                                ui.label(mono_text(line, FS_S, TX_2));
                            }
                        }
                    });
            });
    }

    pub(crate) fn render_bottom_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        Frame::new()
            .fill(BG_1)
            .inner_margin(Margin::symmetric(16, 12))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;

                    let empty_single = self.mode == AppMode::Single && self.is_single_empty();
                    let can_start_job = !empty_single
                        && !self.job_running
                        && !self.preview_in_flight
                        && !self.single_match_running
                        && !self.batch_gyro_running;

                    let btn_text = if self.job_running {
                        "导出中…".to_string()
                    } else {
                        match self.mode {
                            AppMode::Single => {
                                if self.single_videos.len() > 1 {
                                    format!("合并 {} 段并导出", self.single_videos.len())
                                } else {
                                    "导出带声成片".to_string()
                                }
                            }
                            AppMode::Batch => {
                                let cnt = self
                                    .batch_scan
                                    .as_ref()
                                    .map(|s| s.pairs.iter().filter(|p| p.checked).count())
                                    .unwrap_or(0);
                                format!("导出已选 ({cnt}) 项")
                            }
                        }
                    };

                    let exp_resp = ui
                        .add_enabled_ui(can_start_job, |ui| btn_export_big(ui, &btn_text, 148.0))
                        .inner;
                    if exp_resp.clicked() {
                        self.start_pipeline_job(ctx);
                    }

                    if self.job_running && btn_danger(ui, "取消").clicked() {
                        self.job_cancel.store(true, Ordering::Relaxed);
                        self.job_stage = "正在安全停止当前任务...".into();
                    }

                    // Reserve right-side log toggle first so middle progress area flexes cleanly
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let log_lbl = if self.job_logs_open {
                            "日志 ▾".to_string()
                        } else if !self.job_logs.is_empty() {
                            format!("日志 ({}) ▴", self.job_logs.len())
                        } else {
                            "日志 ▴".to_string()
                        };
                        if btn_ghost(ui, &log_lbl, true).clicked() {
                            self.job_logs_open = !self.job_logs_open;
                        }

                        // Middle flexible stage + thin progress bar
                        ui.with_layout(Layout::top_down(Align::Min), |ui| {
                            let status_line = self.bottom_status_text();
                            let pct_str = if self.job_running || self.job_progress > 0.0 {
                                format!("{:.0}%", (self.job_progress * 100.0).clamp(0.0, 100.0))
                            } else {
                                String::new()
                            };
                            ui.horizontal(|ui| {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if !pct_str.is_empty() {
                                        ui.label(mono_text(&pct_str, FS_S, TX_2));
                                    }
                                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&status_line).color(TX_2).size(FS_S),
                                            )
                                            .truncate(),
                                        );
                                    });
                                });
                            });
                            ui.add_space(4.0);
                            let done = !self.job_running
                                && self.job_progress >= 0.999
                                && self.job_errors.is_empty()
                                && !self.job_results.is_empty();
                            progress_bar(ui, self.job_progress, 6.0, None, done);
                        });
                    });
                });
            });
    }

    fn bottom_status_text(&self) -> String {
        if self.job_running {
            return if self.job_stage.is_empty() {
                "正在处理...".into()
            } else {
                self.job_stage.clone()
            };
        }
        if !self.job_stage.is_empty() {
            return self.job_stage.clone();
        }
        let custom_out = self.custom_output_dir.trim();
        if !custom_out.is_empty() {
            return format!("就绪 · 写入 {custom_out}");
        }
        match self.mode {
            AppMode::Single => {
                if let Some(v0) = self.single_videos.first()
                    && let Some(parent) = Path::new(&v0.path).parent()
                {
                    return format!("就绪 · 写入 {}\\output_video\\", parent.display());
                }
                "就绪 · 等待载入素材".into()
            }
            AppMode::Batch => {
                let bf = self.batch_folder.trim();
                if !bf.is_empty() {
                    format!("就绪 · 写入 {bf}\\output_video\\")
                } else {
                    "就绪 · 请选择批量视频目录".into()
                }
            }
        }
    }
}
