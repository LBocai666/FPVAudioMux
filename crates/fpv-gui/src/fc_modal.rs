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

use eframe::egui::{self, Color32, CornerRadius, Frame, Margin, RichText, Stroke};
use fpv_fc::manager::{FcBlackboxManager, FcStatus};
use fpv_fc::msc::ExportResult;

use crate::theme::{
    ACCENT_AMBER, ACCENT_AMBER_BG, ACCENT_GREEN, ACCENT_GREEN_BG, ACCENT_RED, ACCENT_RED_BG,
    ACCENT_SKY, ACCENT_SKY_DIM, BG_CARD, BG_CARD_ALT, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, badge, format_bytes, format_duration, subcard_frame,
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
            FcStatus::Idle { .. } => crate::theme::TX_3,
            FcStatus::FcConnected { fc, .. } => {
                if fc.armed {
                    crate::theme::ERR
                } else {
                    crate::theme::OK
                }
            }
            FcStatus::MscMounted { .. } => crate::theme::INFO,
            FcStatus::Busy { .. } | FcStatus::Erasing { .. } => crate::theme::WARN,
            FcStatus::EraseDone { .. } => crate::theme::OK,
            FcStatus::EraseError { .. } => crate::theme::ERR,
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
                            self.notice = Some((ACCENT_SKY, msg));
                            self.last_poll_done = None;
                        }
                        Err(e) => self.notice = Some((ACCENT_RED, e)),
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
                            self.notice = Some((ACCENT_GREEN, msg));
                            self.last_export_detail = Some(exp);
                            self.last_poll_done = None;
                        }
                        Err(e) => self.notice = Some((ACCENT_RED, e)),
                    }
                }
                FcBgResult::Eject(res) => {
                    self.action_in_flight = false;
                    match res {
                        Ok(msg) => {
                            self.notice = Some((ACCENT_GREEN, msg));
                            self.last_poll_done = None;
                        }
                        Err(e) => self.notice = Some((ACCENT_RED, e)),
                    }
                }
                FcBgResult::StartErase(res) => {
                    self.action_in_flight = false;
                    self.erase_confirm_checked = false;
                    match res {
                        Ok(msg) => {
                            self.notice = Some((ACCENT_AMBER, msg));
                            self.last_poll_done = None;
                        }
                        Err(e) => self.notice = Some((ACCENT_RED, e)),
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

        // Serialized gentle polling while modal is open (NEVER poll while an active COM/MSC
        // operation is in flight, avoiding Win32 port-busy / volume-lock collisions).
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

        let max_modal_h = (ctx.content_rect().height() - 120.0).max(260.0);
        let mut is_open = self.open;
        egui::Window::new("飞控黑匣子导出与闪存工具")
            .open(&mut is_open)
            .collapsible(false)
            .resizable(true)
            .default_width(640.0)
            .min_width(520.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                Frame::new()
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(Margin::same(18)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .max_height(max_modal_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        // Safety statement banner
                        subcard_frame().show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                badge(ui, "安全白名单保护", ACCENT_GREEN, ACCENT_GREEN_BG);
                                ui.label(
                                    RichText::new(
                                        "仅支持只读查询、切换 U 盘模式与清空黑匣子闪存，绝不修改任何 PID/端口/模式配置。",
                                    )
                                    .color(TEXT_SECONDARY)
                                    .size(12.0),
                                );
                            });
                        });
                        ui.add_space(10.0);

                        if let Some((col, ref msg)) = self.notice {
                            let bg = if col == ACCENT_RED {
                                ACCENT_RED_BG
                            } else if col == ACCENT_GREEN {
                                ACCENT_GREEN_BG
                            } else if col == ACCENT_AMBER {
                                ACCENT_AMBER_BG
                            } else {
                                ACCENT_SKY_DIM
                            };
                            Frame::new()
                                .fill(bg)
                                .stroke(Stroke::new(1.0, col.linear_multiply(0.6)))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(12, 8))
                                .show(ui, |ui| {
                                    ui.label(RichText::new(msg).color(col).size(12.5));
                                });
                            ui.add_space(10.0);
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

        if !is_open {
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
        subcard_frame().show(ui, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(10.0);
                ui.label(
                    RichText::new("未检测到 Betaflight 飞控或飞控 U 盘")
                        .size(15.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.add_space(6.0);
                ui.label(
                    RichText::new(
                        "请用带数据传输功能的 USB 线将飞控连接至电脑（无需插锂电池，并请先关闭 Betaflight 地面站）。",
                    )
                    .size(12.5)
                    .color(TEXT_SECONDARY),
                );
                ui.add_space(10.0);
                if ui.button("立即重新检测").clicked() {
                    self.notice = None;
                    self.trigger_poll(false, ctx);
                }
                ui.add_space(6.0);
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
        Frame::new()
            .fill(ACCENT_AMBER_BG)
            .stroke(Stroke::new(1.0, ACCENT_AMBER))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(12))
            .show(ui, |ui| {
                ui.label(
                    RichText::new("检测到飞控串口被占用")
                        .strong()
                        .color(ACCENT_AMBER),
                );
                ui.add_space(4.0);
                ui.label(RichText::new(message).color(TEXT_PRIMARY).size(12.5));
                ui.add_space(8.0);
                if ui.button("关闭地面站后点此重试").clicked() {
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
        subcard_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                badge(ui, "飞控已连接", ACCENT_GREEN, ACCENT_GREEN_BG);
                let title = if fc.craft_name.is_empty() {
                    fc.board_name.clone()
                } else {
                    format!("{} ({})", fc.craft_name, fc.board_name)
                };
                ui.label(RichText::new(title).size(15.0).strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!(
                            "{} · BF {} · API {}",
                            fc.port, fc.fc_version, fc.api_version
                        ))
                        .color(TEXT_MUTED)
                        .size(12.0),
                    );
                });
            });

            ui.add_space(10.0);

            if fc.flash.supported {
                let frac = if fc.flash.total_bytes > 0 {
                    (fc.flash.used_bytes as f32 / fc.flash.total_bytes as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                ui.horizontal(|ui| {
                    ui.label(RichText::new("板载黑匣子闪存：").color(TEXT_SECONDARY));
                    ui.label(
                        RichText::new(format!(
                            "{} / {} ({:.1}%)",
                            format_bytes(u64::from(fc.flash.used_bytes)),
                            format_bytes(u64::from(fc.flash.total_bytes)),
                            fc.flash.used_pct
                        ))
                        .strong(),
                    );
                });
                ui.add_space(4.0);
                ui.add(
                    egui::ProgressBar::new(frac)
                        .desired_height(10.0)
                        .fill(if frac > 0.85 {
                            ACCENT_AMBER
                        } else {
                            ACCENT_SKY
                        }),
                );
            } else {
                ui.label(
                    RichText::new("当前飞控未启用板载黑匣子闪存（无法导出或擦除）。")
                        .color(ACCENT_AMBER),
                );
            }

            if fc.armed {
                ui.add_space(8.0);
                badge(
                    ui,
                    "安全拦截：检测到飞控处于解锁状态，请先停桨锁定！",
                    ACCENT_RED,
                    ACCENT_RED_BG,
                );
            }

            ui.add_space(12.0);
            ui.horizontal(|ui| {
                let can_msc = !fc.armed && fc.flash.supported && !self.action_in_flight;
                let btn = egui::Button::new(
                    RichText::new("进入 U 盘模式（导出 .bbl 日志）")
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(if can_msc { ACCENT_SKY_DIM } else { BG_CARD_ALT })
                .stroke(Stroke::new(
                    1.0,
                    if can_msc { ACCENT_SKY } else { BORDER_SUBTLE },
                ));

                if ui.add_enabled(can_msc, btn).clicked() {
                    self.trigger_enter_msc(&fc.port, ctx);
                }

                if ui.button("刷新状态").clicked() {
                    self.trigger_poll(false, ctx);
                }
            });
        });

        // Two-step confirmed flash erase zone
        if fc.flash.supported {
            ui.add_space(10.0);
            let hdr_text = if self.erase_drawer_open {
                "收起闪存擦除区"
            } else {
                "清空板载黑匣子闪存（需二次确认）"
            };
            if ui
                .button(RichText::new(hdr_text).color(ACCENT_AMBER).size(12.5))
                .clicked()
            {
                self.erase_drawer_open = !self.erase_drawer_open;
                self.erase_confirm_checked = false;
            }

            if self.erase_drawer_open {
                ui.add_space(6.0);
                Frame::new()
                    .fill(ACCENT_RED_BG.linear_multiply(0.55))
                    .stroke(Stroke::new(1.0, ACCENT_RED.linear_multiply(0.6)))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(
                                "警告：全片擦除将永久清空飞控芯片内所有黑匣子日志，通常需要 10–30 秒，期间请勿拔掉 USB。",
                            )
                            .color(TEXT_PRIMARY)
                            .size(12.5),
                        );
                        ui.add_space(6.0);
                        ui.checkbox(
                            &mut self.erase_confirm_checked,
                            "我已确认需要保留的 .bbl 日志均已导出到电脑，确认清空飞控闪存",
                        );
                        ui.add_space(8.0);
                        let can_erase = self.erase_confirm_checked
                            && !fc.armed
                            && fc.flash.used_bytes > 0
                            && !self.action_in_flight;
                        let eb = egui::Button::new(
                            RichText::new(if fc.flash.used_bytes == 0 {
                                "闪存已是空盘 (0 B)"
                            } else {
                                "开始擦除黑匣子闪存"
                            })
                            .strong()
                            .color(Color32::WHITE),
                        )
                        .fill(if can_erase {
                            Color32::from_rgb(165, 36, 42)
                        } else {
                            BG_CARD_ALT
                        });
                        if ui.add_enabled(can_erase, eb).clicked() {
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

        subcard_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                badge(ui, "飞控 U 盘已挂载", ACCENT_SKY, ACCENT_SKY_DIM);
                ui.label(
                    RichText::new(format!(
                        "{} [{}]",
                        msc.drive,
                        if msc.volume_label.is_empty() {
                            "BETAFLIGHT"
                        } else {
                            &msc.volume_label
                        }
                    ))
                    .strong(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!(
                            "有效日志 {} 个 · 跳过 {} 个",
                            msc.files.len(),
                            msc.skipped.len()
                        ))
                        .color(TEXT_MUTED)
                        .size(12.0),
                    );
                });
            });

            ui.add_space(8.0);
            if msc.files.is_empty() {
                ui.label(
                    RichText::new(
                        "U 盘中没有有效的 .bbl 日志文件（<20 KB 空壳与 btfl_all.bbl 已自动过滤）。",
                    )
                    .color(TEXT_SECONDARY),
                );
            } else {
                ui.horizontal(|ui| {
                    if ui.small_button("全选").clicked() {
                        self.selected_files = msc.files.iter().map(|f| f.name.clone()).collect();
                    }
                    if ui.small_button("清空勾选").clicked() {
                        self.selected_files.clear();
                    }
                });
                ui.add_space(4.0);
                egui::ScrollArea::vertical()
                    .max_height(180.0)
                    .show(ui, |ui| {
                        for f in &msc.files {
                            let mut checked = self.selected_files.contains(&f.name);
                            ui.horizontal(|ui| {
                                if ui.checkbox(&mut checked, "").changed() {
                                    if checked {
                                        self.selected_files.insert(f.name.clone());
                                    } else {
                                        self.selected_files.remove(&f.name);
                                    }
                                }
                                ui.label(RichText::new(&f.name).strong().monospace());
                                ui.label(
                                    RichText::new(format_bytes(f.size))
                                        .color(TEXT_SECONDARY)
                                        .size(12.0),
                                );
                                if let Some(dur) = f.duration_s {
                                    ui.label(
                                        RichText::new(format_duration(dur))
                                            .color(ACCENT_SKY)
                                            .size(12.0),
                                    );
                                }
                                if !f.start_time_str.is_empty() {
                                    ui.label(
                                        RichText::new(&f.start_time_str)
                                            .color(TEXT_MUTED)
                                            .size(12.0),
                                    );
                                }
                            });
                        }
                    });
            }

            if !msc.skipped.is_empty() {
                ui.add_space(6.0);
                egui::CollapsingHeader::new(
                    RichText::new(format!("已自动过滤 {} 个无效/空壳文件", msc.skipped.len()))
                        .color(TEXT_MUTED)
                        .size(12.0),
                )
                .show(ui, |ui| {
                    for s in &msc.skipped {
                        ui.label(
                            RichText::new(format!(
                                "• {} ({}) — {}",
                                s.name,
                                format_bytes(s.size),
                                s.reason
                            ))
                            .color(TEXT_MUTED)
                            .size(11.5),
                        );
                    }
                });
            }

            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("导出目录：").color(TEXT_SECONDARY));
                ui.add(
                    egui::TextEdit::singleline(&mut self.export_dest_dir)
                        .desired_width(340.0)
                        .hint_text("请选择电脑本地素材文件夹..."),
                );
                if ui.button("浏览...").clicked()
                    && let Some(dir) = rfd::FileDialog::new()
                        .set_title("选择黑匣子日志导出目录")
                        .pick_folder()
                {
                    self.export_dest_dir = dir.to_string_lossy().to_string();
                }
            });

            ui.add_space(10.0);
            ui.horizontal(|ui| {
                let can_export = !self.selected_files.is_empty()
                    && !self.export_dest_dir.trim().is_empty()
                    && !self.action_in_flight;
                let exp_btn = egui::Button::new(
                    RichText::new(format!(
                        "校验导出已勾选 ({}) 个日志",
                        self.selected_files.len()
                    ))
                    .strong()
                    .color(Color32::WHITE),
                )
                .fill(if can_export {
                    ACCENT_SKY_DIM
                } else {
                    BG_CARD_ALT
                })
                .stroke(Stroke::new(
                    1.0,
                    if can_export {
                        ACCENT_SKY
                    } else {
                        BORDER_SUBTLE
                    },
                ));
                if ui.add_enabled(can_export, exp_btn).clicked() {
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

                let eject_btn = egui::Button::new("安全弹出 U 盘");
                if ui.add_enabled(!self.action_in_flight, eject_btn).clicked() {
                    self.trigger_eject(&msc.drive, ctx);
                }
            });
        });

        if let Some(ref detail) = self.last_export_detail {
            ui.add_space(8.0);
            ui.label(
                RichText::new(format!(
                    "最近导出至 {}（共验证 {} 个文件）",
                    detail.dest_dir, detail.verified_count
                ))
                .color(TEXT_MUTED)
                .size(12.0),
            );
        }
    }

    fn render_erasing(&mut self, ui: &mut egui::Ui, erase: &fpv_fc::manager::EraseState) {
        subcard_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(
                    RichText::new(format!("正在擦除板载黑匣子闪存 ({:.1}s)...", erase.elapsed_s))
                        .size(14.5)
                        .strong()
                        .color(ACCENT_AMBER),
                );
            });
            ui.add_space(8.0);
            ui.label(RichText::new(&erase.message).color(TEXT_PRIMARY).size(12.5));
            ui.add_space(6.0);
            ui.label(
                RichText::new(
                    "提示：16 MB SPI Flash（如 PY25Q128HA）全片擦除耗时常为 10–30 秒，期间串口短暂超时无响应属正常现象，请耐心等待直至完成。",
                )
                .color(TEXT_MUTED)
                .size(12.0),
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
            (ACCENT_GREEN, ACCENT_GREEN_BG, "黑匣子闪存擦除完成")
        } else {
            (ACCENT_RED, ACCENT_RED_BG, "闪存擦除未完成")
        };
        Frame::new()
            .fill(bg)
            .stroke(Stroke::new(1.0, fg))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(14))
            .show(ui, |ui| {
                ui.label(RichText::new(title).color(fg).size(14.5).strong());
                ui.add_space(6.0);
                let detail = erase.error.as_deref().unwrap_or(&erase.message);
                ui.label(RichText::new(detail).color(TEXT_PRIMARY).size(12.5));
                ui.add_space(10.0);
                if ui.button("确认并返回飞控状态").clicked() {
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
        ui.add_space(8.0);
        ui.label(
            RichText::new(format!(
                "上次导出（{}）：{} 个文件已保存至 {}",
                le.time_str, le.verified_count, le.dest_dir
            ))
            .color(TEXT_MUTED)
            .size(11.5),
        );
    }

    fn trigger_enter_msc(&mut self, port: &str, ctx: &egui::Context) {
        let (Some(mgr), Some(tx)) = (self.manager.clone(), self.tx.clone()) else {
            return;
        };
        self.action_in_flight = true;
        self.notice = Some((
            ACCENT_SKY,
            format!("正在通知飞控 ({port}) 重启进入 U 盘模式..."),
        ));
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
        self.notice = Some((ACCENT_SKY, "正在拷贝并执行双 SHA-256 完整性校验...".into()));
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
        self.notice = Some((ACCENT_SKY, "正在锁定并安全弹出飞控 U 盘...".into()));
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
        self.notice = Some((ACCENT_AMBER, "正在向飞控发送闪存擦除指令...".into()));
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
