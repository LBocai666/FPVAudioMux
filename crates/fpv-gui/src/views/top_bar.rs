//! 56px three-column workspace header bar:
//! Left brand mark + version, centered Single/Batch mode switcher, right FC Blackbox tool button.

use eframe::egui::{
    self, Align, Color32, CornerRadius, Frame, Layout, Margin, Pos2, Rect, Sense, UiBuilder, Vec2,
};

use crate::app::{AppMode, FpvAudioMuxApp};
use crate::theme::{
    BG_0, BG_1, BG_3, BG_4, FS_L, FS_S, FS_XS, R_1, R_2, TOP_BAR_H, TX_1, TX_3, body_font,
    bold_text, mono_text,
};
use crate::widgets::{brand_logo_icon, segmented_control};

impl FpvAudioMuxApp {
    pub(crate) fn render_top_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        Frame::new()
            .fill(BG_1)
            .inner_margin(Margin::symmetric(16, 0))
            .show(ui, |ui| {
                ui.set_height(TOP_BAR_H);
                let bar_rect = ui.max_rect();

                // Left: Brand icon + title + version badge
                let left_rect = Rect::from_min_max(
                    bar_rect.min,
                    Pos2::new(
                        (bar_rect.left() + 260.0).min(bar_rect.right()),
                        bar_rect.bottom(),
                    ),
                );
                ui.scope_builder(
                    UiBuilder::new()
                        .max_rect(left_rect)
                        .layout(Layout::left_to_right(Align::Center)),
                    |ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        brand_logo_icon(ui);
                        ui.label(bold_text("FPV Audio Mux", FS_L, TX_1));
                        let ver_txt = concat!(
                            "v",
                            env!("CARGO_PKG_VERSION_MAJOR"),
                            ".",
                            env!("CARGO_PKG_VERSION_MINOR"),
                        );
                        Frame::new()
                            .fill(BG_3)
                            .corner_radius(CornerRadius::same(R_1))
                            .inner_margin(Margin::symmetric(6, 1))
                            .show(ui, |ui| {
                                ui.label(mono_text(ver_txt, FS_XS, TX_3));
                            });
                    },
                );

                // Right: FC Blackbox tool button with honest status dot
                let dot_col = self.fc_modal.status_dot_color();
                let right_rect = Rect::from_min_max(
                    Pos2::new(
                        (bar_rect.right() - 180.0).max(bar_rect.left()),
                        bar_rect.top(),
                    ),
                    bar_rect.right_top() + Vec2::new(0.0, bar_rect.height()),
                );
                ui.scope_builder(
                    UiBuilder::new()
                        .max_rect(right_rect)
                        .layout(Layout::right_to_left(Align::Center)),
                    |ui| {
                        let fc_resp = render_fc_tool_button(ui, dot_col).on_hover_text(
                            "连接 Betaflight 飞控 USB，安全导出 .bbl 日志或清空板载闪存",
                        );
                        if fc_resp.clicked() {
                            let def_dir = self.best_dir_for_bbl_dialog();
                            self.fc_modal.open_with_default_dir(
                                def_dir.as_deref().and_then(|p| p.to_str()),
                                ctx,
                            );
                        }
                    },
                );

                // Center: Strictly centered Single / Batch segmented switcher
                let seg_rect = Rect::from_center_size(bar_rect.center(), Vec2::new(204.0, 34.0));
                ui.scope_builder(
                    UiBuilder::new()
                        .max_rect(seg_rect)
                        .layout(Layout::left_to_right(Align::Center)),
                    |ui| {
                        if let Some(next_mode) = segmented_control(
                            ui,
                            BG_0,
                            &[(AppMode::Single, "单条配音"), (AppMode::Batch, "批量目录")],
                            self.mode,
                            true,
                        ) {
                            self.mode = next_mode;
                            if self.preview_output.is_some() {
                                self.preview_stale = true;
                            }
                        }
                    },
                );
            });
    }
}

fn render_fc_tool_button(ui: &mut egui::Ui, dot_col: Color32) -> egui::Response {
    let galley = ui
        .painter()
        .layout_no_wrap("飞控黑匣子".to_string(), body_font(FS_S), TX_1);
    let w = 12.0 + 6.0 + 8.0 + galley.size().x + 12.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 28.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let bg = if resp.hovered() { BG_4 } else { BG_3 };
        ui.painter().rect_filled(rect, CornerRadius::same(R_2), bg);
        ui.painter()
            .circle_filled(Pos2::new(rect.left() + 15.0, rect.center().y), 3.0, dot_col);
        ui.painter().galley(
            Pos2::new(rect.left() + 26.0, rect.center().y - galley.size().y * 0.5),
            galley,
            TX_1,
        );
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}
