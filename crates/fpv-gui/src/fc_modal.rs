//! On-demand Betaflight Blackbox FC modal (`飞控黑匣子`).
//!
//! Safety red line:
//! - NEVER initializes or probes serial ports or USB drives until the user explicitly opens this modal.
//! - Uses only the compile-time whitelisted `fpv_fc` manager.
//! - Flash erase requires an explicit secondary checkbox confirmation + disarmed check.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Color32, CornerRadius, Frame, Layout, Margin, RichText, Sense, Stroke, Vec2,
};
use fpv_fc::manager::{FcBlackboxManager, FcStatus};
use fpv_fc::msc::ExportResult;

use crate::theme::{
    ACCENT, BG_1, BG_2, ERR, ERR_DIM, FS_L, FS_M, FS_S, FS_XS, INFO, INFO_DIM, OK, OK_DIM, R_2,
    R_3, R_4, SCRIM, TX_1, TX_2, TX_3, WARN, WARN_DIM, bold_text, format_bytes, format_duration,
    left_bar_frame, mono_font, mono_text,
};
use crate::widgets::{
    PillTone, accent_checkbox, btn_danger, btn_ghost, btn_primary, btn_secondary, disclosure_link,
    icon_close_button, progress_bar, status_pill,
};

enum FcBgResult {
    Status(Box<FcStatus>),
    EnterMsc(Result<String, String>),
    Export(Result<ExportResult, String>),
    Eject(Result<String, String>),
    StartErase(Result<String, String>),
}

pub struct FcModalAction {
    pub exported_dest_dir: Option<PathBuf>,
}

pub struct FcModalState {
    pub open: bool,
    manager: Option<Arc<FcBlackboxManager>>,
    status: FcStatus,
    poll_in_flight: bool,
    action_in_flight: bool,
    last_poll_done: Option<Instant>,
    rx: Option<Receiver<FcBgResult>>,
    tx: Option<mpsc::Sender<FcBgResult>>,

    selected_files: HashSet<String>,
    known_msc_drive: String,
    export_dest_dir: String,
    erase_drawer_open: bool,
    erase_confirm_checked: bool,
    skipped_open: bool,

    notice: Option<(Color32, String)>,
    last_export_detail: Option<ExportResult>,
}

impl Default for FcModalState {
    fn default() -> Self {
        Self {
            open: false,
            manager: None,
            status: FcStatus::Idle { last_export: None },
            poll_in_flight: false,
            action_in_flight: false,
            last_poll_done: None,
            rx: None,
            tx: None,
            selected_files: HashSet::new(),
            known_msc_drive: String::new(),
            export_dest_dir: String::new(),
            erase_drawer_open: false,
            erase_confirm_checked: false,
            skipped_open: false,
            notice: None,
            last_export_detail: None,
        }
    }
}

impl FcModalState {
    pub fn open_with_default_dir(&mut self, default_dir: Option<&str>, ctx: &egui::Context) {
        self.open = true;
        if self.export_dest_dir.is_empty()
            && let Some(d) = default_dir
            && !d.trim().is_empty()
        {
            self.export_dest_dir = d.to_string();
        }
        self.ensure_manager();
        self.trigger_poll(false, ctx);
    }

    pub fn close(&mut self) {
        self.open = false;
        self.erase_confirm_checked = false;
        self.erase_drawer_open = false;
    }

    /// Pure in-memory status dot color for the top-bar FC button (NEVER probes hardware).
    pub fn status_dot_color(&self) -> Color32 {
        match &self.status {
            FcStatus::Idle { .. } => TX_3,
            FcStatus::FcConnected { fc, .. } => {
                if fc.armed {
                    ERR
                } else {
                    OK
                }
            }
            FcStatus::MscMounted { .. } => INFO,
            FcStatus::Busy { .. } | FcStatus::Erasing { .. } => WARN,
            FcStatus::EraseDone { .. } => OK,
            FcStatus::EraseError { .. } => ERR,
        }
    }

    fn ensure_manager(&mut self) {
        if self.manager.is_none() {
            #[cfg(windows)]
            {
                self.manager = Some(Arc::new(FcBlackboxManager::new_windows()));
            }
            let (tx, rx) = mpsc::channel();
            self.tx = Some(tx);
            self.rx = Some(rx);
        }
    }

    fn trigger_poll(&mut self, ack_erase: bool, ctx: &egui::Context) {
        if self.poll_in_flight {
            return;
        }
        let (Some(mgr), Some(tx)) = (self.manager.clone(), self.tx.clone()) else {
            return;
        };
        self.poll_in_flight = true;
        let ctx_c = ctx.clone();
        thread::spawn(move || {
            let st = mgr.get_status(ack_erase);
            let _ = tx.send(FcBgResult::Status(Box::new(st)));
            ctx_c.request_repaint();
        });
    }

    fn drain_messages(&mut self) -> Option<PathBuf> {
        let mut exported_dir = None;
        let mut msgs = Vec::new();
        if let Some(ref rx) = self.rx {
            while let Ok(m) = rx.try_recv() {
                msgs.push(m);
            }
        }
        for msg in msgs {
            match msg {
                FcBgResult::Status(st_box) => {
                    let st = *st_box;
                    self.poll_in_flight = false;
                    self.last_poll_done = Some(Instant::now());
                    if let FcStatus::MscMounted { ref msc, .. } = st {
                        if self.known_msc_drive != msc.drive {
                            self.known_msc_drive = msc.drive.clone();
                            self.selected_files =
                                msc.files.iter().map(|f| f.name.clone()).collect();
                        } else {
                            let valid_set: HashSet<&str> =
                                msc.files.iter().map(|f| f.name.as_str()).collect();
                            self.selected_files
                                .retain(|n| valid_set.contains(n.as_str()));
                        }
                    } else {
                        self.known_msc_drive.clear();
                    }
                    self.status = st;
                }
                FcBgResult::EnterMsc(res) => {
                    self.action_in_flight = false;
                    match res {
                        Ok(msg) => {
                            self.notice = Some((INFO, msg));
                            self.last_poll_done = None;
                        }
                        Err(e) => self.notice = Some((ERR, e)),
                    }
                }
                FcBgResult::Export(res) => {
                    self.action_in_flight = false;
                    match res {
                        Ok(exp) => {
                            let msg = format!(
                                "导出完成：新增 {}，重命名防覆盖 {}，重复跳过 {}（全部通过双 SHA-256 校验）",
                                exp.copied_count, exp.renamed_count, exp.skipped_count
                            );
                            exported_dir = Some(PathBuf::from(&exp.dest_dir));
                            self.notice = Some((OK, msg));
                            self.last_export_detail = Some(exp);
                            self.last_poll_done = None;
                        }
                        Err(e) => self.notice = Some((ERR, e)),
                    }
                }
                FcBgResult::Eject(res) => {
                    self.action_in_flight = false;
                    match res {
                        Ok(msg) => {
                            self.notice = Some((OK, msg));
                            self.last_poll_done = None;
                        }
                        Err(e) => self.notice = Some((ERR, e)),
                    }
                }
                FcBgResult::StartErase(res) => {
                    self.action_in_flight = false;
                    self.erase_confirm_checked = false;
                    match res {
                        Ok(msg) => {
                            self.notice = Some((WARN, msg));
                            self.last_poll_done = None;
                        }
                        Err(e) => self.notice = Some((ERR, e)),
                    }
                }
            }
        }
        exported_dir
    }

    pub fn show(&mut self, ctx: &egui::Context, default_dir: Option<&str>) -> FcModalAction {
        let mut action = FcModalAction {
            exported_dest_dir: None,
        };
        if !self.open {
            return action;
        }
        action.exported_dest_dir = self.drain_messages();

        // Only poll when manager has been initialized (never probes in pure mock tests)
        if self.manager.is_some() {
            let poll_interval = match self.status {
                FcStatus::Erasing { .. } => Duration::from_millis(600),
                _ => Duration::from_millis(1600),
            };
            let due = self
                .last_poll_done
                .map(|t| t.elapsed() >= poll_interval)
                .unwrap_or(true);
            if due && !self.poll_in_flight && !self.action_in_flight {
                self.trigger_poll(false, ctx);
            }
            ctx.request_repaint_after(Duration::from_millis(400));
        }

        let screen = ctx.content_rect();
        let modal_w = (screen.width() - 40.0).clamp(360.0, 560.0);
        let max_modal_h = (screen.height() - 110.0).max(220.0);
        let mut close_req = false;

        let modal_id = egui::Id::unique("fc_blackbox_modal");
        let modal_resp = egui::Modal::new(modal_id)
            .area(
                egui::Modal::default_area(modal_id)
                    .default_size(Vec2::new(modal_w, (screen.height() - 32.0).max(260.0)))
                    .fade_in(false),
            )
            .backdrop_color(SCRIM)
            .frame(
                Frame::new()
                    .fill(BG_1)
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(Margin::same(20)),
            )
            .show(ctx, |ui| {
                ui.set_width((modal_w - 40.0).max(320.0));
                // Header row
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if icon_close_button(ui, "关闭").clicked() {
                            close_req = true;
                        }
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            ui.label(bold_text("飞控黑匣子", FS_L, TX_1));
                        });
                    });
                });
                ui.add_space(12.0);

                egui::ScrollArea::vertical()
                    .max_height(max_modal_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        // Safety whitelist statement (.safe)
                        Frame::new()
                            .fill(INFO_DIM)
                            .corner_radius(CornerRadius::same(R_3))
                            .inner_margin(Margin::symmetric(12, 10))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 10.0;
                                    let (sq_r, _) =
                                        ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                                    ui.painter()
                                        .rect_filled(sq_r, CornerRadius::same(2), INFO);
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = Vec2::new(8.0, 2.0);
                                        ui.label(bold_text("安全白名单", FS_S, INFO));
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(
                                                    "本工具只执行 3 类指令：只读查询 · 进入 U 盘 · 擦除闪存。绝不修改飞控参数、端口或模式，也不保存配置。",
                                                )
                                                .color(TX_1)
                                                .size(FS_S),
                                            )
                                            .wrap(),
                                        );
                                    });
                                });
                            });
                        ui.add_space(12.0);

                        if let Some((col, ref msg)) = self.notice {
                            let bg = if col == ERR {
                                ERR_DIM
                            } else if col == OK {
                                OK_DIM
                            } else if col == WARN {
                                WARN_DIM
                            } else {
                                INFO_DIM
                            };
                            left_bar_frame(ui, col, bg, R_3, Margin::symmetric(12, 8), |ui| {
                                ui.add(
                                    egui::Label::new(RichText::new(msg).color(col).size(FS_S))
                                        .wrap(),
                                );
                            });
                            ui.add_space(12.0);
                        }

                        let status_snapshot = self.status.clone();
                        match status_snapshot {
                            FcStatus::Idle { last_export } => {
                                self.render_idle(ui, ctx, last_export.as_ref());
                            }
                            FcStatus::Busy {
                                message,
                                last_export,
                                ..
                            } => {
                                self.render_busy(ui, ctx, &message, last_export.as_ref());
                            }
                            FcStatus::FcConnected { fc, last_export } => {
                                self.render_fc_connected(ui, ctx, &fc, last_export.as_ref());
                            }
                            FcStatus::MscMounted { msc, .. } => {
                                self.render_msc_mounted(ui, ctx, &msc, default_dir);
                            }
                            FcStatus::Erasing { erase, .. } => {
                                self.render_erasing(ui, &erase);
                            }
                            FcStatus::EraseDone { erase, .. } => {
                                self.render_erase_terminal(ui, ctx, &erase, true);
                            }
                            FcStatus::EraseError { erase, .. } => {
                                self.render_erase_terminal(ui, ctx, &erase, false);
                            }
                        }
                    });
            });

        if close_req
            || modal_resp.response.should_close()
            || ctx.input(|i| i.key_pressed(egui::Key::Escape))
        {
            self.close();
        }
        action
    }

    fn render_idle(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        last_export: Option<&fpv_fc::manager::LastExportSummary>,
    ) {
        Frame::new()
            .fill(BG_2)
            .corner_radius(CornerRadius::same(R_3))
            .inner_margin(Margin::symmetric(16, 18))
            .show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.label(bold_text("未检测到 Betaflight 飞控或飞控 U 盘", FS_M, TX_1));
                    ui.add_space(6.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(
                                "请用带数据传输功能的 USB 线连接飞控（无需插电池，并先关闭 Betaflight 地面站）。",
                            )
                            .color(TX_2)
                            .size(FS_S),
                        )
                        .wrap(),
                    );
                    ui.add_space(12.0);
                    if btn_secondary(ui, "立即重新检测", false).clicked() {
                        self.notice = None;
                        self.trigger_poll(false, ctx);
                    }
                });
            });
        if let Some(le) = last_export {
            self.render_last_export_summary(ui, le);
        }
    }

    fn render_busy(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        message: &str,
        last_export: Option<&fpv_fc::manager::LastExportSummary>,
    ) {
        left_bar_frame(ui, WARN, WARN_DIM, R_3, Margin::symmetric(14, 12), |ui| {
            ui.label(bold_text("检测到飞控串口被占用", FS_M, WARN));
            ui.add_space(4.0);
            ui.add(egui::Label::new(RichText::new(message).color(TX_1).size(FS_S)).wrap());
            ui.add_space(10.0);
            if btn_secondary(ui, "关闭地面站后点此重试", false).clicked() {
                self.trigger_poll(false, ctx);
            }
        });
        if let Some(le) = last_export {
            self.render_last_export_summary(ui, le);
        }
    }

    fn render_fc_connected(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        fc: &fpv_fc::serial::FcInfo,
        last_export: Option<&fpv_fc::manager::LastExportSummary>,
    ) {
        // Device card (.dev)
        Frame::new()
            .fill(BG_2)
            .corner_radius(CornerRadius::same(R_3))
            .inner_margin(Margin::same(12))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if fc.armed {
                            status_pill(ui, "已解锁 · 已拦截", PillTone::Err);
                        } else {
                            status_pill(ui, "已连接 · 未解锁", PillTone::Ok);
                        }
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            let title = if fc.craft_name.is_empty() {
                                fc.board_name.clone()
                            } else {
                                format!("{} ({})", fc.craft_name, fc.board_name)
                            };
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 2.0;
                                ui.label(bold_text(&title, FS_M, TX_1));
                                ui.label(mono_text(
                                    format!(
                                        "{} {} · API {} · {}",
                                        fc.fc_variant, fc.fc_version, fc.api_version, fc.port
                                    ),
                                    FS_S,
                                    TX_2,
                                ));
                            });
                        });
                    });
                });
            });

        // Flash occupancy (.flash)
        if fc.flash.supported {
            ui.add_space(12.0);
            let frac = if fc.flash.total_bytes > 0 {
                (fc.flash.used_bytes as f32 / fc.flash.total_bytes as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(mono_text(
                        format!(
                            "{} / {} · {:.0}%",
                            format_bytes(u64::from(fc.flash.used_bytes)),
                            format_bytes(u64::from(fc.flash.total_bytes)),
                            fc.flash.used_pct
                        ),
                        FS_S,
                        TX_2,
                    ));
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        ui.label(RichText::new("闪存占用").color(TX_2).size(FS_S));
                    });
                });
            });
            ui.add_space(6.0);
            progress_bar(ui, frac, 10.0, None, false);
        } else {
            ui.add_space(10.0);
            ui.label(
                RichText::new("当前飞控未启用板载黑匣子闪存（无法导出或擦除）。")
                    .color(WARN)
                    .size(FS_S),
            );
        }

        if fc.armed {
            ui.add_space(10.0);
            left_bar_frame(ui, ERR, ERR_DIM, R_3, Margin::symmetric(12, 8), |ui| {
                ui.label(
                    RichText::new("安全拦截：检测到飞控处于解锁状态，请先停桨锁定！")
                        .color(ERR)
                        .size(FS_S),
                );
            });
        }

        // Actions row
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if btn_ghost(ui, "重新检测", true).clicked() {
                self.trigger_poll(false, ctx);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let can_msc = !fc.armed && fc.flash.supported && !self.action_in_flight;
                if ui
                    .add_enabled_ui(can_msc, |ui| btn_primary(ui, "进入 U 盘导出模式", false))
                    .inner
                    .clicked()
                {
                    self.trigger_enter_msc(&fc.port, ctx);
                }
            });
        });

        // Two-step confirmed flash erase zone (.danger)
        if fc.flash.supported {
            ui.add_space(12.0);
            let hdr_txt = if self.erase_drawer_open {
                "收起闪存擦除区"
            } else {
                "清空板载黑匣子闪存（需二次确认）"
            };
            if disclosure_link(ui, hdr_txt, self.erase_drawer_open, TX_2).clicked() {
                self.erase_drawer_open = !self.erase_drawer_open;
                self.erase_confirm_checked = false;
            }

            if self.erase_drawer_open {
                ui.add_space(6.0);
                Frame::new()
                    .fill(ERR_DIM)
                    .corner_radius(CornerRadius::same(R_4))
                    .inner_margin(Margin::symmetric(14, 12))
                    .show(ui, |ui| {
                        ui.label(bold_text("清空黑匣子闪存", FS_M, ERR));
                        ui.add_space(4.0);
                        ui.add(
                            egui::Label::new(
                                RichText::new(
                                    "擦除后无法恢复，通常需要 10–30 秒，期间不要断电或拔线。",
                                )
                                .color(TX_2)
                                .size(FS_S),
                            )
                            .wrap(),
                        );
                        ui.add_space(8.0);
                        accent_checkbox(
                            ui,
                            &mut self.erase_confirm_checked,
                            "我已导出需要保留的 .bbl 文件，确认清空全部闪存",
                        );
                        ui.add_space(10.0);
                        let can_erase = self.erase_confirm_checked
                            && !fc.armed
                            && fc.flash.used_bytes > 0
                            && !self.action_in_flight;
                        let btn_lbl = if fc.flash.used_bytes == 0 {
                            "闪存已是空盘 (0 B)"
                        } else {
                            "清空闪存"
                        };
                        if ui
                            .add_enabled_ui(can_erase, |ui| btn_danger(ui, btn_lbl))
                            .inner
                            .clicked()
                        {
                            self.trigger_erase(&fc.port, ctx);
                        }
                    });
            }
        }

        if let Some(le) = last_export {
            self.render_last_export_summary(ui, le);
        }
    }

    fn render_msc_mounted(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        msc: &fpv_fc::msc::MscDriveInfo,
        default_dir: Option<&str>,
    ) {
        if self.export_dest_dir.is_empty()
            && let Some(d) = default_dir
            && !d.trim().is_empty()
        {
            self.export_dest_dir = d.to_string();
        }

        // Mounted drive header (.dev)
        Frame::new()
            .fill(BG_2)
            .corner_radius(CornerRadius::same(R_3))
            .inner_margin(Margin::same(12))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        status_pill(ui, "已挂载", PillTone::Info);
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            let vol_lbl = if msc.volume_label.is_empty() {
                                "BETAFLIGHT"
                            } else {
                                &msc.volume_label
                            };
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 2.0;
                                ui.label(bold_text(format!("{} {vol_lbl}", msc.drive), FS_M, TX_1));
                                ui.label(mono_text(
                                    format!(
                                        "飞控 U 盘模式 · 有效 {} 个 · 跳过 {} 个",
                                        msc.files.len(),
                                        msc.skipped.len()
                                    ),
                                    FS_S,
                                    TX_2,
                                ));
                            });
                        });
                    });
                });
            });

        ui.add_space(10.0);

        if msc.files.is_empty() {
            ui.label(
                RichText::new(
                    "U 盘中没有有效的 .bbl 日志文件（<20 KB 空壳与 btfl_all.bbl 已自动过滤）。",
                )
                .color(TX_2)
                .size(FS_S),
            );
        } else {
            ui.horizontal(|ui| {
                if btn_ghost(ui, "全选", true).clicked() {
                    self.selected_files = msc.files.iter().map(|f| f.name.clone()).collect();
                }
                if btn_ghost(ui, "清空勾选", true).clicked() {
                    self.selected_files.clear();
                }
            });
            ui.add_space(4.0);
            egui::ScrollArea::vertical()
                .max_height(180.0)
                .show(ui, |ui| {
                    for f in &msc.files {
                        let mut checked = self.selected_files.contains(&f.name);
                        Frame::new()
                            .fill(BG_2)
                            .corner_radius(CornerRadius::same(R_2))
                            .inner_margin(Margin::symmetric(10, 6))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        let mut meta_parts = vec![format_bytes(f.size)];
                                        if let Some(dur) = f.duration_s {
                                            meta_parts.push(format_duration(dur));
                                        }
                                        if !f.start_time_str.is_empty() {
                                            meta_parts.push(f.start_time_str.clone());
                                        }
                                        ui.label(mono_text(meta_parts.join(" · "), FS_S, TX_3));

                                        ui.with_layout(
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                if accent_checkbox(ui, &mut checked, "").changed() {
                                                    if checked {
                                                        self.selected_files.insert(f.name.clone());
                                                    } else {
                                                        self.selected_files.remove(&f.name);
                                                    }
                                                }
                                                ui.add(
                                                    egui::Label::new(mono_text(
                                                        &f.name, FS_S, TX_1,
                                                    ))
                                                    .truncate(),
                                                );
                                            },
                                        );
                                    });
                                });
                            });
                        ui.add_space(4.0);
                    }
                });
        }

        if !msc.skipped.is_empty() {
            ui.add_space(4.0);
            if disclosure_link(
                ui,
                &format!("已自动过滤 {} 个无效/空壳文件", msc.skipped.len()),
                self.skipped_open,
                TX_3,
            )
            .clicked()
            {
                self.skipped_open = !self.skipped_open;
            }
            if self.skipped_open {
                for s in &msc.skipped {
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        ui.add(
                            egui::Label::new(mono_text(
                                format!("{} ({}) — {}", s.name, format_bytes(s.size), s.reason),
                                FS_XS,
                                TX_3,
                            ))
                            .wrap(),
                        );
                    });
                }
            }
        }

        // Export target directory (.usb-dir)
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("导出到").color(TX_3).size(FS_S));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if btn_secondary(ui, "更改", true).clicked()
                    && let Some(dir) = rfd::FileDialog::new()
                        .set_title("选择黑匣子日志导出目录")
                        .pick_folder()
                {
                    self.export_dest_dir = dir.to_string_lossy().to_string();
                }
                let avail_w = ui.available_width().max(120.0);
                let te_id = ui.make_persistent_id("fc_export_dest_dir");
                let has_focus = ui.memory(|m| m.has_focus(te_id));
                Frame::new()
                    .fill(BG_2)
                    .stroke(if has_focus {
                        Stroke::new(1.0, ACCENT)
                    } else {
                        Stroke::NONE
                    })
                    .corner_radius(CornerRadius::same(R_2))
                    .inner_margin(Margin::symmetric(8, 4))
                    .show(ui, |ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.export_dest_dir)
                                .id(te_id)
                                .frame(Frame::NONE)
                                .font(mono_font(FS_S))
                                .text_color(TX_1)
                                .hint_text(
                                    RichText::new("请选择电脑本地素材文件夹...")
                                        .color(TX_3)
                                        .size(FS_S),
                                )
                                .desired_width((avail_w - 16.0).max(80.0)),
                        );
                    });
            });
        });

        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled_ui(!self.action_in_flight, |ui| {
                    btn_secondary(ui, "安全弹出", true)
                })
                .inner
                .clicked()
            {
                self.trigger_eject(&msc.drive, ctx);
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let can_export = !self.selected_files.is_empty()
                    && !self.export_dest_dir.trim().is_empty()
                    && !self.action_in_flight;
                let exp_lbl = format!("导出选中 ({})", self.selected_files.len());
                if ui
                    .add_enabled_ui(can_export, |ui| btn_primary(ui, &exp_lbl, false))
                    .inner
                    .clicked()
                {
                    let chosen: Vec<String> = msc
                        .files
                        .iter()
                        .filter(|f| self.selected_files.contains(&f.name))
                        .map(|f| f.name.clone())
                        .collect();
                    self.trigger_export(
                        &msc.drive,
                        chosen,
                        PathBuf::from(&self.export_dest_dir),
                        ctx,
                    );
                }
            });
        });

        if let Some(ref detail) = self.last_export_detail {
            ui.add_space(8.0);
            ui.label(
                RichText::new(format!(
                    "最近导出至 {}（共校验 {} 个文件）",
                    detail.dest_dir, detail.verified_count
                ))
                .color(TX_3)
                .size(FS_XS),
            );
        }
    }

    fn render_erasing(&mut self, ui: &mut egui::Ui, erase: &fpv_fc::manager::EraseState) {
        Frame::new()
            .fill(BG_2)
            .corner_radius(CornerRadius::same(R_3))
            .inner_margin(Margin::same(14))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(bold_text(
                        format!("正在擦除板载黑匣子闪存 ({:.1}s)...", erase.elapsed_s),
                        FS_M,
                        WARN,
                    ));
                });
                ui.add_space(8.0);
                ui.add(egui::Label::new(RichText::new(&erase.message).color(TX_1).size(FS_S)).wrap());
                ui.add_space(6.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(
                            "提示：16 MB SPI Flash（如 PY25Q128HA）全片擦除耗时常为 10–30 秒，期间串口短暂超时属正常现象，请耐心等待。",
                        )
                        .color(TX_3)
                        .size(FS_S),
                    )
                    .wrap(),
                );
            });
    }

    fn render_erase_terminal(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        erase: &fpv_fc::manager::EraseState,
        ok: bool,
    ) {
        let (fg, bg, title) = if ok {
            (OK, OK_DIM, "黑匣子闪存擦除完成")
        } else {
            (ERR, ERR_DIM, "闪存擦除未完成")
        };
        left_bar_frame(ui, fg, bg, R_3, Margin::same(14), |ui| {
            ui.label(bold_text(title, FS_M, fg));
            ui.add_space(6.0);
            let detail = erase.error.as_deref().unwrap_or(&erase.message);
            ui.add(egui::Label::new(RichText::new(detail).color(TX_1).size(FS_S)).wrap());
            ui.add_space(10.0);
            if btn_secondary(ui, "确认并返回飞控状态", false).clicked() {
                self.notice = None;
                self.erase_drawer_open = false;
                self.erase_confirm_checked = false;
                self.trigger_poll(true, ctx);
            }
        });
    }

    fn render_last_export_summary(
        &self,
        ui: &mut egui::Ui,
        le: &fpv_fc::manager::LastExportSummary,
    ) {
        ui.add_space(10.0);
        ui.add(
            egui::Label::new(
                RichText::new(format!(
                    "上次导出（{}）：{} 个文件已保存至 {}",
                    le.time_str, le.verified_count, le.dest_dir
                ))
                .color(TX_3)
                .size(FS_XS),
            )
            .wrap(),
        );
    }

    fn trigger_enter_msc(&mut self, port: &str, ctx: &egui::Context) {
        let (Some(mgr), Some(tx)) = (self.manager.clone(), self.tx.clone()) else {
            return;
        };
        self.action_in_flight = true;
        self.notice = Some((INFO, format!("正在通知飞控 ({port}) 重启进入 U 盘模式...")));
        let port_owned = port.to_string();
        let ctx_c = ctx.clone();
        thread::spawn(move || {
            let res = mgr
                .enter_msc(Some(&port_owned))
                .map(|r| r.message)
                .map_err(|e| e.to_string());
            let _ = tx.send(FcBgResult::EnterMsc(res));
            ctx_c.request_repaint();
        });
    }

    fn trigger_export(
        &mut self,
        drive: &str,
        files: Vec<String>,
        dest_dir: PathBuf,
        ctx: &egui::Context,
    ) {
        let (Some(mgr), Some(tx)) = (self.manager.clone(), self.tx.clone()) else {
            return;
        };
        self.action_in_flight = true;
        self.notice = Some((INFO, "正在拷贝并执行双 SHA-256 完整性校验...".into()));
        let drive_owned = drive.to_string();
        let ctx_c = ctx.clone();
        thread::spawn(move || {
            let res = mgr
                .export_selected(&drive_owned, &files, &dest_dir)
                .map_err(|e| e.to_string());
            let _ = tx.send(FcBgResult::Export(res));
            ctx_c.request_repaint();
        });
    }

    fn trigger_eject(&mut self, drive: &str, ctx: &egui::Context) {
        let (Some(mgr), Some(tx)) = (self.manager.clone(), self.tx.clone()) else {
            return;
        };
        self.action_in_flight = true;
        self.notice = Some((INFO, "正在锁定并安全弹出飞控 U 盘...".into()));
        let drive_owned = drive.to_string();
        let ctx_c = ctx.clone();
        thread::spawn(move || {
            let res = mgr
                .eject_msc(&drive_owned)
                .map(|r| r.hint)
                .map_err(|e| e.to_string());
            let _ = tx.send(FcBgResult::Eject(res));
            ctx_c.request_repaint();
        });
    }

    fn trigger_erase(&mut self, port: &str, ctx: &egui::Context) {
        let (Some(mgr), Some(tx)) = (self.manager.clone(), self.tx.clone()) else {
            return;
        };
        self.action_in_flight = true;
        self.notice = Some((WARN, "正在向飞控发送闪存擦除指令...".into()));
        let port_owned = port.to_string();
        let ctx_c = ctx.clone();
        thread::spawn(move || {
            let res = mgr
                .start_erase_flash(true, &port_owned)
                .map(|s| s.message)
                .map_err(|e| e.to_string());
            let _ = tx.send(FcBgResult::StartErase(res));
            ctx_c.request_repaint();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{Pos2, Rect};
    use fpv_fc::manager::{EraseState, EraseStatus, LastExportSummary};
    use fpv_fc::msc::{MscDriveInfo, MscFileEntry, MscSkippedEntry};
    use fpv_fc::msp::DataflashSummary;
    use fpv_fc::serial::{BusyPortInfo, FcInfo};

    fn collect_texts(shape: &egui::epaint::Shape, out: &mut Vec<(String, Rect)>) {
        match shape {
            egui::epaint::Shape::Text(t) => {
                out.push((t.galley.text().to_string(), t.visual_bounding_rect()));
            }
            egui::epaint::Shape::Vec(v) => {
                for s in v {
                    collect_texts(s, out);
                }
            }
            _ => {}
        }
    }

    fn make_last_export() -> LastExportSummary {
        LastExportSummary {
            time_str: "14:22".into(),
            dest_dir: r"H:\近期耍起\bbl".into(),
            copied_count: 2,
            renamed_count: 0,
            skipped_count: 1,
            verified_count: 2,
            files: vec!["btfl_001.bbl".into(), "btfl_002.bbl".into()],
        }
    }

    fn make_fc_info(armed: bool) -> FcInfo {
        FcInfo {
            port: "COM5".into(),
            fc_variant: "BTFL".into(),
            api_version: "1.46".into(),
            fc_version: "4.5.1".into(),
            board_id: "JHEF".into(),
            target_name: "JHEF405PRO".into(),
            board_name: "JHEF405PRO".into(),
            craft_name: "Pavo20".into(),
            armed,
            flash: DataflashSummary {
                ready: true,
                supported: true,
                sectors: 256,
                total_bytes: 16 * 1024 * 1024,
                used_bytes: 11 * 1024 * 1024,
                used_pct: 68.8,
            },
        }
    }

    #[test]
    fn headless_egui_fc_modal_all_7_states_render_cleanly() {
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(840.0, 620.0));
        let render_state = |modal: &mut FcModalState| -> Vec<(String, Rect)> {
            let ctx = egui::Context::default();
            crate::theme::configure_fonts_and_style(&ctx);
            let mut texts = Vec::new();
            for frame in 0..2 {
                let raw = egui::RawInput {
                    screen_rect: Some(viewport),
                    time: Some(frame as f64 * 0.016),
                    ..Default::default()
                };
                let mut out = ctx.run_ui(raw, |ui| {
                    egui::CentralPanel::default().show(ui, |_| {});
                    modal.show(ui.ctx(), Some(r"H:\近期耍起\bbl"));
                });
                if frame == 1 {
                    for c in &out.shapes {
                        collect_texts(&c.shape, &mut texts);
                    }
                }
                out.textures_delta.clear();
            }
            texts
        };

        let mut modal = FcModalState::default();
        assert_eq!(modal.status_dot_color(), TX_3);
        modal.open = true;

        // 1. Idle
        modal.status = FcStatus::Idle {
            last_export: Some(make_last_export()),
        };
        let t1 = render_state(&mut modal);
        assert!(
            t1.iter()
                .any(|(s, _)| s.contains("未检测到 Betaflight 飞控"))
        );
        assert!(t1.iter().any(|(s, _)| s.contains("安全白名单")));
        assert!(t1.iter().any(|(s, _)| s.contains("上次导出")));

        // 2. Busy
        modal.status = FcStatus::Busy {
            busy_ports: vec![BusyPortInfo {
                port: "COM5".into(),
                desc: "STM32 VCP".into(),
                reason: "Access denied".into(),
            }],
            message: "COM5 正在被 Betaflight 地面站占用".into(),
            last_export: None,
        };
        assert_eq!(modal.status_dot_color(), WARN);
        let t2 = render_state(&mut modal);
        assert!(t2.iter().any(|(s, _)| s.contains("串口被占用")));

        // 3a. FcConnected (disarmed + erase drawer open, unchecked vs checked)
        modal.status = FcStatus::FcConnected {
            fc: make_fc_info(false),
            last_export: None,
        };
        assert_eq!(modal.status_dot_color(), OK);
        modal.erase_drawer_open = true;
        modal.erase_confirm_checked = false;
        let t3a = render_state(&mut modal);
        assert!(t3a.iter().any(|(s, _)| s.contains("已连接 · 未解锁")));
        assert!(t3a.iter().any(|(s, _)| s.contains("清空闪存")));

        // 3b. FcConnected (armed safety intercept)
        modal.status = FcStatus::FcConnected {
            fc: make_fc_info(true),
            last_export: None,
        };
        assert_eq!(modal.status_dot_color(), ERR);
        let t3b = render_state(&mut modal);
        assert!(t3b.iter().any(|(s, _)| s.contains("安全拦截")));

        // 4. MscMounted
        modal.status = FcStatus::MscMounted {
            msc: MscDriveInfo {
                drive: r"G:\".into(),
                volume_label: "BTFL_ONBOARD".into(),
                total_bytes: 16 * 1024 * 1024,
                free_bytes: 14 * 1024 * 1024,
                files: vec![MscFileEntry {
                    name: "btfl_001.bbl".into(),
                    size: 1_153_024,
                    start_ts: None,
                    has_header_ts: false,
                    start_time_str: "16:22".into(),
                    duration_s: Some(180.5),
                }],
                skipped: vec![MscSkippedEntry {
                    name: "btfl_all.bbl".into(),
                    size: 4096,
                    reason: "汇总占位文件".into(),
                }],
            },
            last_export: None,
        };
        modal.known_msc_drive = r"G:\".into();
        modal.selected_files.insert("btfl_001.bbl".into());
        assert_eq!(modal.status_dot_color(), INFO);
        let t4 = render_state(&mut modal);
        assert!(t4.iter().any(|(s, _)| s.contains("已挂载")));
        assert!(t4.iter().any(|(s, _)| s.contains("btfl_001.bbl")));
        assert!(t4.iter().any(|(s, _)| s.contains("导出选中 (1)")));

        // 5. Erasing
        modal.status = FcStatus::Erasing {
            erase: EraseState {
                status: EraseStatus::Erasing,
                port: "COM5".into(),
                total_bytes: 16 * 1024 * 1024,
                initial_used_bytes: 11 * 1024 * 1024,
                current_used_bytes: 5 * 1024 * 1024,
                ready: false,
                elapsed_s: 12.4,
                poll_count: 5,
                message: "等待闪存擦除完毕...".into(),
                error: None,
            },
            last_export: None,
        };
        assert_eq!(modal.status_dot_color(), WARN);
        let t5 = render_state(&mut modal);
        assert!(t5.iter().any(|(s, _)| s.contains("正在擦除板载黑匣子闪存")));

        // 6. EraseDone
        modal.status = FcStatus::EraseDone {
            erase: EraseState {
                status: EraseStatus::Done,
                message: "闪存已全部清空".into(),
                ..Default::default()
            },
            last_export: None,
        };
        assert_eq!(modal.status_dot_color(), OK);
        let t6 = render_state(&mut modal);
        assert!(t6.iter().any(|(s, _)| s.contains("黑匣子闪存擦除完成")));

        // 7. EraseError
        modal.status = FcStatus::EraseError {
            erase: EraseState {
                status: EraseStatus::Error,
                message: "擦除超时".into(),
                error: Some("串口断开".into()),
                ..Default::default()
            },
            last_export: None,
        };
        assert_eq!(modal.status_dot_color(), ERR);
        let t7 = render_state(&mut modal);
        assert!(t7.iter().any(|(s, _)| s.contains("闪存擦除未完成")));

        // Ensure no text escaped the 840x620 viewport
        for texts in [t1, t2, t3a, t3b, t4, t5, t6, t7] {
            for (s, r) in texts {
                assert!(
                    r.left() >= viewport.left() - 1.0 && r.right() <= viewport.right() + 1.0,
                    "fc_modal text '{s}' overflowed 840px viewport: {r:?}"
                );
            }
        }
    }

    #[test]
    fn fc_modal_erase_button_stays_disabled_until_confirmed() {
        let ctx = egui::Context::default();
        crate::theme::configure_fonts_and_style(&ctx);
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(840.0, 620.0));
        let mut modal = FcModalState {
            open: true,
            erase_drawer_open: true,
            erase_confirm_checked: false,
            status: FcStatus::FcConnected {
                fc: make_fc_info(false),
                last_export: None,
            },
            ..Default::default()
        };

        let find_erase_rect = |ctx: &egui::Context, modal: &mut FcModalState| -> Rect {
            let mut found = Rect::NOTHING;
            for frame in 0..2 {
                let mut out = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(viewport),
                        time: Some(frame as f64 * 0.016),
                        ..Default::default()
                    },
                    |ui| {
                        egui::CentralPanel::default().show(ui, |_| {});
                        modal.show(ui.ctx(), None);
                    },
                );
                if frame == 1 {
                    let mut texts = Vec::new();
                    for c in &out.shapes {
                        collect_texts(&c.shape, &mut texts);
                    }
                    if let Some((_, r)) = texts.into_iter().find(|(s, _)| s == "清空闪存") {
                        found = r;
                    }
                }
                out.textures_delta.clear();
            }
            found
        };

        let btn_rect = find_erase_rect(&ctx, &mut modal);
        assert!(btn_rect.width() > 20.0);

        // Click erase button while unchecked -> must NOT start action_in_flight
        let click = |t: f64, pressed: bool| egui::RawInput {
            screen_rect: Some(viewport),
            time: Some(t),
            events: vec![
                egui::Event::PointerMoved(btn_rect.center()),
                egui::Event::PointerButton {
                    pos: btn_rect.center(),
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let _ = ctx.run_ui(click(0.1, true), |ui| {
            egui::CentralPanel::default().show(ui, |_| {});
            modal.show(ui.ctx(), None);
        });
        let _ = ctx.run_ui(click(0.12, false), |ui| {
            egui::CentralPanel::default().show(ui, |_| {});
            modal.show(ui.ctx(), None);
        });
        assert!(!modal.action_in_flight);
        assert!(!modal.erase_confirm_checked);
    }
}
