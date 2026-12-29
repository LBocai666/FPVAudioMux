//! Export results & failures section rendered at the bottom of the left pane.

use std::path::Path;

use eframe::egui::{self, Align, Layout, Margin, RichText};

use crate::app::FpvAudioMuxApp;
use crate::helpers::{ToastMessage, launch_gyroflow, reveal_in_explorer};
use crate::theme::{
    BG_2, ERR, ERR_DIM, FS_S, FS_XS, OK, OK_DIM, R_3, TX_1, TX_2, TX_3, WARN_DIM, format_bytes,
    left_bar_frame, mono_font, mono_text,
};
use crate::widgets::{btn_ghost, btn_secondary, mono_tag, section_header};

impl FpvAudioMuxApp {
    pub(crate) fn render_results_panel(&mut self, ui: &mut egui::Ui) {
        if self.job_results.is_empty()
            && self.job_errors.is_empty()
            && self.job_summary_banner.is_none()
        {
            return;
        }

        ui.add_space(16.0);
        let total = self.job_results.len() + self.job_errors.len();
        let sub = if total > 0 {
            format!("{total} 条")
        } else {
            String::new()
        };
        section_header(ui, "结果", &sub);
        ui.add_space(4.0);

        if let Some((col, ref msg)) = self.job_summary_banner {
            let bg = if col == OK {
                OK_DIM
            } else if col == ERR {
                ERR_DIM
            } else {
                WARN_DIM
            };
            left_bar_frame(ui, col, bg, R_3, Margin::symmetric(10, 8), |ui| {
                ui.add(egui::Label::new(RichText::new(msg).color(col).size(FS_S)).wrap());
            });
            ui.add_space(8.0);
        }

        let mut gyroflow_open_req: Option<String> = None;
        for res in &self.job_results {
            left_bar_frame(ui, OK, BG_2, R_3, Margin::symmetric(12, 10), |ui| {
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(mono_text(format_bytes(res.mux.output_size), FS_S, TX_3));
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            let is_bbl = res.mode_tag.eq_ignore_ascii_case("bbl");
                            mono_tag(ui, &res.mode_tag.to_uppercase(), is_bbl);
                            let fname = Path::new(&res.mux.output_path)
                                .file_name()
                                .map(|s| s.to_string_lossy().to_string())
                                .unwrap_or_else(|| res.mux.output_path.clone());
                            ui.add(egui::Label::new(mono_text(fname, FS_S, TX_1)).truncate())
                                .on_hover_text(&res.mux.output_path);
                        });
                    });
                });

                if let Some(ref al) = res.align {
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(14.0, 4.0);
                        metric_kv(ui, "偏移", &format!("{:+.0} ms", al.offset_ms));
                        metric_kv(ui, "r", &format!("{:.3}", al.correlation));
                        metric_kv(ui, "覆盖", &format!("{:.1}%", al.valid_coverage * 100.0));
                        if res.o4_fused {
                            ui.label(mono_text("O4 融合", FS_XS, OK));
                        }
                    });
                }

                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
                    if let Some(ref gf_exe) = self.gyroflow_exe
                        && btn_secondary(ui, "用 Gyroflow 打开", true)
                            .on_hover_text(format!("启动 {} 并载入此无损母版", gf_exe.display()))
                            .clicked()
                    {
                        gyroflow_open_req = Some(res.mux.output_path.clone());
                    }
                    if btn_ghost(ui, "打开所在文件夹", true).clicked() {
                        reveal_in_explorer(&res.mux.output_path);
                    }
                });
            });
            ui.add_space(8.0);
        }

        if let Some(target_path) = gyroflow_open_req
            && let Some(ref gf_exe) = self.gyroflow_exe
        {
            match launch_gyroflow(gf_exe, &target_path) {
                Ok(()) => {
                    self.toast = Some(ToastMessage::info("已启动 Gyroflow 打开无损母版"));
                }
                Err(e) => {
                    self.toast = Some(ToastMessage::error(e));
                }
            }
        }

        for err in &self.job_errors {
            left_bar_frame(ui, ERR, BG_2, R_3, Margin::symmetric(12, 10), |ui| {
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(mono_text("未写入", FS_S, TX_3));
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            let is_bbl = err.mode_tag.eq_ignore_ascii_case("bbl");
                            mono_tag(ui, &err.mode_tag.to_uppercase(), is_bbl);
                            ui.add(
                                egui::Label::new(mono_text(&err.item_name, FS_S, TX_1)).truncate(),
                            );
                        });
                    });
                });
                ui.add_space(6.0);
                ui.add(egui::Label::new(RichText::new(&err.error).color(ERR).size(FS_S)).wrap());
                ui.add_space(8.0);
                if btn_ghost(ui, "查看日志", true).clicked() {
                    self.job_logs_open = true;
                }
            });
            ui.add_space(8.0);
        }

        if !self.job_results.is_empty() {
            let tip = if self.gyroflow_exe.is_some() {
                "提示：可点「用 Gyroflow 打开」直接增稳（Trim 裁切导出推荐 .mp4 + AAC 或 .mov + PCM）"
            } else {
                "提示：可将成片拖入 Gyroflow 增稳（Trim 裁切导出推荐 .mp4 + AAC 或 .mov + PCM）"
            };
            ui.add(egui::Label::new(RichText::new(tip).color(TX_3).size(FS_XS)).wrap());
        }
    }
}

fn metric_kv(ui: &mut egui::Ui, key: &str, val: &str) {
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
            color: TX_2,
            ..Default::default()
        },
    );
    ui.label(job);
}
