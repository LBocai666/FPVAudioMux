//! Custom 2D vector widgets matching the high-fidelity reference prototype:
//! brand logo, section header, segmented control, status pills, vector prop tiles,
//! style chips, accent sliders (with double-click reset), toggle switch, compact waveform +
//! full-duration position bar, drawer headers, dashed drop zone, and floating toast overlay.

use std::ops::RangeInclusive;
use std::time::Duration;

use eframe::egui::{
    self, Align2, Color32, CornerRadius, Frame, Margin, Pos2, Rect, Response, RichText, Sense,
    Shape, Stroke, Vec2,
};
use fpv_core::audio_synth::DronePresetId;
use fpv_core::pipeline::PreviewOutput;

use crate::audio_player::PreviewAudioPlayer;
use crate::helpers::{ToastMessage, drone_preset_subtitle, format_timecode_tenths};
use crate::theme::{
    ACCENT, ACCENT_DIM, ACCENT_HI, BG_2, BG_3, BG_4, DROP_BG, ERR, ERR_DIM, FS_M, FS_S, FS_XS,
    INFO, INFO_DIM, OK, OK_DIM, ON_ACCENT, ON_ERR, R_1, R_2, R_3, R_5, R_PILL, TOAST_BG, TOAST_TX,
    TX_1, TX_2, TX_3, WARN, WARN_DIM, WAVE_IDLE, WAVE_REGION, WAVE_REGION_BG, body_font, bold_font,
    bold_text, mono_font, mono_text, paint_dashed_rounded_rect,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PillTone {
    Ok,
    Warn,
    Err,
    Info,
}

impl PillTone {
    pub fn colors(self) -> (Color32, Color32) {
        match self {
            Self::Ok => (OK, OK_DIM),
            Self::Warn => (WARN, WARN_DIM),
            Self::Err => (ERR, ERR_DIM),
            Self::Info => (INFO, INFO_DIM),
        }
    }
}

/// 34x34 signal-orange rounded square with 4 vertical audio-bar cutouts.
pub fn brand_logo_icon(ui: &mut egui::Ui) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(34.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::same(R_3), ACCENT);
        let heights = [8.0f32, 18.0, 12.0, 22.0];
        let bar_w = 3.0;
        let gap = 3.0;
        let total_w = heights.len() as f32 * bar_w + (heights.len() as f32 - 1.0) * gap;
        let start_x = rect.center().x - total_w * 0.5;
        let cy = rect.center().y;
        for (i, h) in heights.iter().enumerate() {
            let x = start_x + i as f32 * (bar_w + gap);
            let bar_rect = Rect::from_min_size(Pos2::new(x, cy - h * 0.5), Vec2::new(bar_w, *h));
            painter.rect_filled(bar_rect, CornerRadius::same(1), ON_ACCENT);
        }
    }
    resp
}

/// Section header with 6x6 signal-orange marker square, bold title, and muted subtitle.
pub fn section_header(ui: &mut egui::Ui, title: &str, subtitle: &str) {
    ui.horizontal(|ui| {
        ui.set_min_height(26.0);
        let (sq_rect, _) = ui.allocate_exact_size(Vec2::splat(6.0), Sense::hover());
        ui.painter()
            .rect_filled(sq_rect, CornerRadius::same(1), ACCENT);
        ui.label(bold_text(title, FS_M, TX_1));
        if !subtitle.is_empty() {
            ui.label(RichText::new(subtitle).color(TX_3).size(FS_S));
        }
    });
}

/// Exact pixel width of `segmented_control` so headers can center it with zero offset drift.
pub fn segmented_control_width<T>(ui: &egui::Ui, options: &[(T, &str)], is_top_bar: bool) -> f32 {
    let pad_x = if is_top_bar { 14.0 } else { 11.0 };
    let font_size = if is_top_bar { FS_M } else { FS_S };
    let mut sum = 4.0; // inner_margin(2) * 2
    for (idx, (_, label)) in options.iter().enumerate() {
        let galley = ui
            .painter()
            .layout_no_wrap((*label).to_string(), bold_font(font_size), TX_1);
        sum += galley.size().x + pad_x * 2.0;
        if idx + 1 < options.len() {
            sum += 2.0; // item_spacing.x
        }
    }
    sum
}

/// Segmented control (`bg` outer well; top-bar variant uses ACCENT_DIM + ACCENT text).
pub fn segmented_control<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    bg: Color32,
    options: &[(T, &str)],
    current: T,
    is_top_bar: bool,
) -> Option<T> {
    let mut picked = None;
    let item_h = if is_top_bar { 30.0 } else { 26.0 };
    let pad_x = if is_top_bar { 14.0 } else { 11.0 };
    let font_size = if is_top_bar { FS_M } else { FS_S };
    let total_w = segmented_control_width(ui, options, is_top_bar);

    ui.allocate_ui_with_layout(
        Vec2::new(total_w, item_h + 4.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            Frame::new()
                .fill(bg)
                .stroke(Stroke::NONE)
                .corner_radius(CornerRadius::same(7))
                .inner_margin(Margin::same(2))
                .show(ui, |ui| {
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        for &(val, label) in options {
                            let active = val == current;
                            let text_col = if active {
                                if is_top_bar { ACCENT } else { TX_1 }
                            } else {
                                TX_2
                            };
                            let fill = if active {
                                if is_top_bar { ACCENT_DIM } else { BG_3 }
                            } else {
                                Color32::TRANSPARENT
                            };
                            let font = if active {
                                bold_font(font_size)
                            } else {
                                body_font(font_size)
                            };
                            let galley =
                                ui.painter()
                                    .layout_no_wrap(label.to_string(), font, text_col);
                            let size = Vec2::new(galley.size().x + pad_x * 2.0, item_h);
                            let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
                            if ui.is_rect_visible(rect) {
                                let bg_col = if active {
                                    fill
                                } else if resp.hovered() {
                                    Color32::from_rgba_unmultiplied(255, 255, 255, 10)
                                } else {
                                    Color32::TRANSPARENT
                                };
                                if bg_col != Color32::TRANSPARENT {
                                    ui.painter()
                                        .rect_filled(rect, CornerRadius::same(5), bg_col);
                                }
                                let text_pos = rect.center() - galley.size() * 0.5;
                                ui.painter().galley(text_pos, galley, text_col);
                            }
                            if resp
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .clicked()
                                && !active
                            {
                                picked = Some(val);
                            }
                        }
                    });
                });
        },
    );
    picked
}

/// 20px full-pill status indicator with leading 6px semantic dot.
pub fn status_pill(ui: &mut egui::Ui, text: &str, tone: PillTone) -> Response {
    let (fg, bg) = tone.colors();
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_string(), body_font(FS_XS), fg);
    let desired_w = 8.0 + 6.0 + 6.0 + galley.size().x + 8.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(desired_w, 20.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::same(R_PILL), bg);
        p.circle_filled(Pos2::new(rect.left() + 11.0, rect.center().y), 3.0, fg);
        p.galley(
            Pos2::new(rect.left() + 20.0, rect.center().y - galley.size().y * 0.5),
            galley,
            fg,
        );
    }
    resp
}

/// 18px monospace tag (`r=4`).
pub fn mono_tag(ui: &mut egui::Ui, text: &str, accent: bool) -> Response {
    let (fg, bg) = if accent {
        (ACCENT, ACCENT_DIM)
    } else {
        (TX_2, BG_3)
    };
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_string(), mono_font(FS_XS), fg);
    let (rect, resp) =
        ui.allocate_exact_size(Vec2::new(galley.size().x + 12.0, 18.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().rect_filled(rect, CornerRadius::same(R_1), bg);
        ui.painter()
            .galley(rect.center() - galley.size() * 0.5, galley, fg);
    }
    resp
}

struct BtnSpec {
    height: f32,
    pad_x: f32,
    font_size: f32,
    bold: bool,
    min_w: f32,
    bg_idle: Color32,
    bg_hover: Color32,
    fg_idle: Color32,
    fg_hover: Color32,
}

fn custom_text_button_state(
    ui: &mut egui::Ui,
    text: &str,
    spec: BtnSpec,
    force_enabled: bool,
) -> Response {
    let enabled = ui.is_enabled() && force_enabled;
    let alpha = if force_enabled {
        1.0
    } else {
        ui.visuals().disabled_alpha
    };
    let font = if spec.bold {
        bold_font(spec.font_size)
    } else {
        body_font(spec.font_size)
    };
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_string(), font, spec.fg_idle);
    let w = (galley.size().x + spec.pad_x * 2.0).max(spec.min_w);
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, spec.height), sense);
    if ui.is_rect_visible(rect) {
        let hovered = enabled && resp.hovered();
        let bg = (if hovered { spec.bg_hover } else { spec.bg_idle }).linear_multiply(alpha);
        let fg = (if hovered { spec.fg_hover } else { spec.fg_idle }).linear_multiply(alpha);
        if bg != Color32::TRANSPARENT {
            ui.painter().rect_filled(rect, CornerRadius::same(R_2), bg);
        }
        ui.painter()
            .galley(rect.center() - galley.size() * 0.5, galley, fg);
    }
    if enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        resp
    }
}

fn custom_text_button(ui: &mut egui::Ui, text: &str, spec: BtnSpec) -> Response {
    custom_text_button_state(ui, text, spec, true)
}

#[derive(Clone, Copy)]
enum TriangleDir {
    Up,
    Down,
    Right,
}

fn paint_small_triangle(painter: &egui::Painter, center: Pos2, dir: TriangleDir, color: Color32) {
    let pts = match dir {
        TriangleDir::Up => vec![
            Pos2::new(center.x, center.y - 2.2),
            Pos2::new(center.x + 3.5, center.y + 2.2),
            Pos2::new(center.x - 3.5, center.y + 2.2),
        ],
        TriangleDir::Down => vec![
            Pos2::new(center.x - 3.5, center.y - 2.2),
            Pos2::new(center.x + 3.5, center.y - 2.2),
            Pos2::new(center.x, center.y + 2.2),
        ],
        TriangleDir::Right => vec![
            Pos2::new(center.x - 2.0, center.y - 3.5),
            Pos2::new(center.x + 2.5, center.y),
            Pos2::new(center.x - 2.0, center.y + 3.5),
        ],
    };
    painter.add(Shape::convex_polygon(pts, color, Stroke::NONE));
}

pub fn btn_secondary_enabled(
    ui: &mut egui::Ui,
    text: &str,
    small: bool,
    enabled: bool,
) -> Response {
    custom_text_button_state(
        ui,
        text,
        BtnSpec {
            height: if small { 26.0 } else { 28.0 },
            pad_x: if small { 10.0 } else { 12.0 },
            font_size: FS_S,
            bold: false,
            min_w: 0.0,
            bg_idle: BG_3,
            bg_hover: BG_4,
            fg_idle: TX_1,
            fg_hover: TX_1,
        },
        enabled,
    )
}

/// Ghost button with a crisp vector disclosure triangle on the right (avoids missing glyph boxes).
pub fn btn_ghost_chevron(
    ui: &mut egui::Ui,
    text: &str,
    open: bool,
    up_when_closed: bool,
) -> Response {
    let enabled = ui.is_enabled();
    let pad_x = 10.0;
    let gap = 6.0;
    let tri_w = 7.0;
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_string(), body_font(FS_S), TX_2);
    let w = galley.size().x + gap + tri_w + pad_x * 2.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 26.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = enabled && resp.hovered();
        let bg = if hovered { BG_3 } else { Color32::TRANSPARENT };
        let fg = if hovered { TX_1 } else { TX_2 };
        if bg != Color32::TRANSPARENT {
            ui.painter().rect_filled(rect, CornerRadius::same(R_2), bg);
        }
        let text_pos = Pos2::new(rect.left() + pad_x, rect.center().y - galley.size().y * 0.5);
        ui.painter().galley(text_pos, galley, fg);
        let dir = if up_when_closed {
            if open {
                TriangleDir::Down
            } else {
                TriangleDir::Up
            }
        } else if open {
            TriangleDir::Up
        } else {
            TriangleDir::Down
        };
        paint_small_triangle(
            ui.painter(),
            Pos2::new(rect.right() - pad_x - tri_w * 0.5, rect.center().y),
            dir,
            fg,
        );
    }
    if enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        resp
    }
}

/// Compact borderless disclosure row with left vector triangle (`>` closed, `v` open).
pub fn disclosure_link(ui: &mut egui::Ui, text: &str, open: bool, color: Color32) -> Response {
    let tri_w = 10.0;
    let gap = 4.0;
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_string(), body_font(FS_S), color);
    let w = tri_w + gap + galley.size().x + 4.0;
    let h = galley.size().y.max(20.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    if ui.is_rect_visible(rect) {
        let fg = if resp.hovered() && color == TX_3 {
            TX_1
        } else {
            color
        };
        let dir = if open {
            TriangleDir::Down
        } else {
            TriangleDir::Right
        };
        paint_small_triangle(
            ui.painter(),
            Pos2::new(rect.left() + 5.0, rect.center().y),
            dir,
            fg,
        );
        ui.painter().galley(
            Pos2::new(
                rect.left() + tri_w + gap,
                rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            fg,
        );
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

pub fn btn_primary(ui: &mut egui::Ui, text: &str, small: bool) -> Response {
    custom_text_button(
        ui,
        text,
        BtnSpec {
            height: if small { 26.0 } else { 28.0 },
            pad_x: if small { 10.0 } else { 12.0 },
            font_size: FS_S,
            bold: true,
            min_w: 0.0,
            bg_idle: ACCENT,
            bg_hover: ACCENT_HI,
            fg_idle: ON_ACCENT,
            fg_hover: ON_ACCENT,
        },
    )
}

pub fn btn_secondary(ui: &mut egui::Ui, text: &str, small: bool) -> Response {
    custom_text_button(
        ui,
        text,
        BtnSpec {
            height: if small { 26.0 } else { 28.0 },
            pad_x: if small { 10.0 } else { 12.0 },
            font_size: FS_S,
            bold: false,
            min_w: 0.0,
            bg_idle: BG_3,
            bg_hover: BG_4,
            fg_idle: TX_1,
            fg_hover: TX_1,
        },
    )
}

pub fn btn_ghost(ui: &mut egui::Ui, text: &str, small: bool) -> Response {
    custom_text_button(
        ui,
        text,
        BtnSpec {
            height: if small { 26.0 } else { 28.0 },
            pad_x: if small { 10.0 } else { 12.0 },
            font_size: FS_S,
            bold: false,
            min_w: 0.0,
            bg_idle: Color32::TRANSPARENT,
            bg_hover: BG_3,
            fg_idle: TX_2,
            fg_hover: TX_1,
        },
    )
}

pub fn btn_danger(ui: &mut egui::Ui, text: &str) -> Response {
    custom_text_button(
        ui,
        text,
        BtnSpec {
            height: 28.0,
            pad_x: 12.0,
            font_size: FS_S,
            bold: true,
            min_w: 0.0,
            bg_idle: ERR,
            bg_hover: Color32::from_rgb(245, 114, 100),
            fg_idle: ON_ERR,
            fg_hover: ON_ERR,
        },
    )
}

pub fn btn_export_big(ui: &mut egui::Ui, text: &str, min_w: f32) -> Response {
    custom_text_button(
        ui,
        text,
        BtnSpec {
            height: 40.0,
            pad_x: 20.0,
            font_size: 14.0,
            bold: true,
            min_w,
            bg_idle: ACCENT,
            bg_hover: ACCENT_HI,
            fg_idle: ON_ACCENT,
            fg_hover: ON_ACCENT,
        },
    )
}

/// Full-width primary orange action button (32px height, e.g. batch "扫描配对").
pub fn btn_primary_wide(ui: &mut egui::Ui, text: &str) -> Response {
    let avail = ui.available_width().max(120.0);
    custom_text_button(
        ui,
        text,
        BtnSpec {
            height: 32.0,
            pad_x: 12.0,
            font_size: FS_S,
            bold: true,
            min_w: avail,
            bg_idle: ACCENT,
            bg_hover: ACCENT_HI,
            fg_idle: ON_ACCENT,
            fg_hover: ON_ACCENT,
        },
    )
}

/// 22x22 borderless `×` close/remove button.
pub fn icon_close_button(ui: &mut egui::Ui, tooltip: &str) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(22.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = ui.is_enabled() && resp.hovered();
        if hovered {
            ui.painter()
                .rect_filled(rect, CornerRadius::same(R_1), BG_3);
        }
        let col = if hovered { TX_1 } else { TX_3 };
        let c = rect.center();
        let d = 4.0;
        let stroke = Stroke::new(1.5, col);
        ui.painter().line_segment(
            [Pos2::new(c.x - d, c.y - d), Pos2::new(c.x + d, c.y + d)],
            stroke,
        );
        ui.painter().line_segment(
            [Pos2::new(c.x + d, c.y - d), Pos2::new(c.x - d, c.y + d)],
            stroke,
        );
    }
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    if tooltip.is_empty() {
        resp
    } else {
        resp.on_hover_text(tooltip)
    }
}

/// 34x20 rounded pill toggle switch.
pub fn toggle_switch(ui: &mut egui::Ui, on: &mut bool) -> Response {
    let (rect, mut resp) = ui.allocate_exact_size(Vec2::new(34.0, 20.0), Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let bg = if *on {
            ACCENT
        } else if resp.hovered() {
            Color32::from_rgb(66, 66, 62)
        } else {
            BG_4
        };
        p.rect_filled(rect, CornerRadius::same(10), bg);
        let knob_x = if *on {
            rect.right() - 10.0
        } else {
            rect.left() + 10.0
        };
        let knob_col = if *on { ON_ACCENT } else { TX_2 };
        p.circle_filled(Pos2::new(knob_x, rect.center().y), 7.0, knob_col);
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Custom 16x16 signal-orange checkbox matching prototype.
pub fn accent_checkbox(ui: &mut egui::Ui, checked: &mut bool, label: &str) -> Response {
    let mut galley_opt = None;
    let mut total_w = 16.0;
    if !label.is_empty() {
        let g = ui
            .painter()
            .layout_no_wrap(label.to_string(), body_font(FS_S), TX_1);
        total_w += 8.0 + g.size().x;
        galley_opt = Some(g);
    }
    let h = galley_opt.as_ref().map_or(18.0, |g| g.size().y.max(18.0));
    let (rect, mut resp) = ui.allocate_exact_size(Vec2::new(total_w, h), Sense::click());
    if resp.clicked() {
        *checked = !*checked;
        resp.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let box_rect = Rect::from_min_size(
            Pos2::new(rect.left(), rect.center().y - 8.0),
            Vec2::splat(16.0),
        );
        let p = ui.painter();
        let box_bg = if *checked {
            ACCENT
        } else if resp.hovered() {
            Color32::from_rgb(68, 68, 64)
        } else {
            BG_4
        };
        p.rect_filled(box_rect, CornerRadius::same(4), box_bg);
        if *checked {
            let c = box_rect.center();
            let stroke = Stroke::new(1.8, ON_ACCENT);
            p.line_segment(
                [Pos2::new(c.x - 4.0, c.y), Pos2::new(c.x - 1.0, c.y + 3.0)],
                stroke,
            );
            p.line_segment(
                [
                    Pos2::new(c.x - 1.0, c.y + 3.0),
                    Pos2::new(c.x + 4.5, c.y - 3.0),
                ],
                stroke,
            );
        }
        if let Some(g) = galley_opt {
            p.galley(
                Pos2::new(rect.left() + 24.0, rect.center().y - g.size().y * 0.5),
                g,
                TX_1,
            );
        }
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

pub struct SliderOutcome {
    pub changed: bool,
    pub double_clicked: bool,
    pub response: Response,
}

/// Custom painted slider with orange filled track (`--accent`) and `12x12` (`r=3`) thumb.
/// Uses `Sense::click_and_drag()` and handles `double_clicked()` BEFORE value mutation so
/// double-clicking resets cleanly without being overwritten by the second click position.
pub fn accent_slider(
    ui: &mut egui::Ui,
    val: &mut f64,
    range: RangeInclusive<f64>,
    step: f64,
    width: f32,
) -> SliderOutcome {
    let min_v = *range.start();
    let max_v = *range.end();
    let span = (max_v - min_v).max(1e-9);
    let (rect, mut resp) =
        ui.allocate_exact_size(Vec2::new(width.max(60.0), 18.0), Sense::click_and_drag());

    let thumb_r = 6.0;
    let track_left = rect.left() + thumb_r;
    let track_right = (rect.right() - thumb_r).max(track_left + 1.0);
    let track_w = track_right - track_left;

    let dbl = resp.double_clicked();
    let mut changed = false;
    if !dbl
        && (resp.clicked() || resp.dragged())
        && let Some(p) = resp.interact_pointer_pos()
    {
        let t = ((p.x - track_left) / track_w).clamp(0.0, 1.0) as f64;
        let mut next = min_v + t * span;
        if step > 0.0 {
            next = ((next - min_v) / step).round() * step + min_v;
        }
        next = next.clamp(min_v, max_v);
        if (next - *val).abs() > 1e-9 {
            *val = next;
            changed = true;
            resp.mark_changed();
        }
    }

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let cy = rect.center().y;
        let frac = ((*val - min_v) / span).clamp(0.0, 1.0) as f32;
        let thumb_x = track_left + track_w * frac;

        let full_track = Rect::from_min_max(
            Pos2::new(track_left, cy - 2.0),
            Pos2::new(track_right, cy + 2.0),
        );
        p.rect_filled(full_track, CornerRadius::same(2), BG_4);

        let active_track = Rect::from_min_max(
            Pos2::new(track_left, cy - 2.0),
            Pos2::new(thumb_x.max(track_left), cy + 2.0),
        );
        p.rect_filled(active_track, CornerRadius::same(2), ACCENT);

        let thumb_rect = Rect::from_center_size(Pos2::new(thumb_x, cy), Vec2::splat(12.0));
        let thumb_col = if resp.hovered() || resp.dragged() {
            Color32::WHITE
        } else {
            TX_1
        };
        p.rect_filled(thumb_rect, CornerRadius::same(3), thumb_col);
    }

    SliderOutcome {
        changed,
        double_clicked: dbl,
        response: resp.on_hover_cursor(egui::CursorIcon::PointingHand),
    }
}

/// Thin progress bar (`BG_3` track, `ACCENT` fill or `OK` when `done`).
pub fn progress_bar(ui: &mut egui::Ui, frac: f32, height: f32, width: Option<f32>, done: bool) {
    let w = width.unwrap_or_else(|| ui.available_width().max(40.0));
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, height), Sense::hover());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let rad = (height * 0.5).round() as u8;
        p.rect_filled(rect, CornerRadius::same(rad), BG_3);
        let f = frac.clamp(0.0, 1.0);
        if f > 0.001 {
            let fill_w = (rect.width() * f).max(height.min(rect.width()));
            let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
            p.rect_filled(
                fill_rect,
                CornerRadius::same(rad),
                if done { OK } else { ACCENT },
            );
        }
    }
}

/// 40x40 circular play/pause accent button.
pub fn play_circle_button(ui: &mut egui::Ui, playing: bool) -> Response {
    let enabled = ui.is_enabled();
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(40.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let fill = if enabled && resp.hovered() {
            ACCENT_HI
        } else {
            ACCENT
        };
        p.circle_filled(rect.center(), 20.0, fill);
        let c = rect.center();
        if playing {
            p.rect_filled(
                Rect::from_min_size(Pos2::new(c.x - 6.0, c.y - 7.0), Vec2::new(4.0, 14.0)),
                CornerRadius::same(1),
                ON_ACCENT,
            );
            p.rect_filled(
                Rect::from_min_size(Pos2::new(c.x + 2.0, c.y - 7.0), Vec2::new(4.0, 14.0)),
                CornerRadius::same(1),
                ON_ACCENT,
            );
        } else {
            p.add(Shape::convex_polygon(
                vec![
                    Pos2::new(c.x - 4.0, c.y - 7.0),
                    Pos2::new(c.x - 4.0, c.y + 7.0),
                    Pos2::new(c.x + 8.0, c.y),
                ],
                ON_ACCENT,
                Stroke::NONE,
            ));
        }
    }
    if enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        resp
    }
}

/// Drone preset card with proportional vector prop-guard circle (cinewhoop 24px/4px,
/// tinywhoop 14px/2px, freestyle 30px/2px).
pub fn prop_drone_tile(
    ui: &mut egui::Ui,
    selected: bool,
    preset: DronePresetId,
    narrow: bool,
    width: f32,
) -> Response {
    let pad = if narrow { 10.0 } else { 12.0 };
    let cfg = preset.config();
    let subtitle = drone_preset_subtitle(preset);
    let height = if narrow { 82.0 } else { 88.0 };

    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width.max(70.0), height), Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter_at(rect);
        let bg = if resp.hovered() && !selected {
            BG_3
        } else {
            BG_2
        };
        p.rect_filled(rect, CornerRadius::same(R_3), bg);
        if selected {
            p.rect_stroke(
                rect,
                CornerRadius::same(R_3),
                Stroke::new(1.5, ACCENT),
                egui::StrokeKind::Inside,
            );
        }

        // Proportional prop circle in 30px upper box
        let (diam, stroke_w) = match preset {
            DronePresetId::Cinewhoop => (24.0f32, 4.0f32),
            DronePresetId::Tinywhoop => (14.0f32, 2.0f32),
            DronePresetId::Freestyle => (30.0f32, 2.0f32),
        };
        let circle_r = (diam - stroke_w) * 0.5;
        let circle_center = Pos2::new(rect.left() + pad + diam * 0.5, rect.top() + pad + 15.0);
        let prop_col = if selected { ACCENT } else { TX_3 };
        p.circle_stroke(circle_center, circle_r, Stroke::new(stroke_w, prop_col));

        let inner_w = (rect.width() - pad * 2.0).max(40.0);
        let title_pos = Pos2::new(rect.left() + pad, rect.top() + pad + 36.0);
        let title_font = if width < 118.0 {
            bold_font(FS_XS)
        } else {
            bold_font(FS_S)
        };
        let title_galley = p.layout_no_wrap(cfg.short.to_string(), title_font, TX_1);
        p.galley(title_pos, title_galley, TX_1);

        let sub_pos = Pos2::new(rect.left() + pad, title_pos.y + 18.0);
        let sub_font = if width < 118.0 {
            body_font(10.0)
        } else {
            body_font(FS_XS)
        };
        let sub_galley = p.layout(subtitle.to_string(), sub_font, TX_3, inner_w);
        p.galley(sub_pos, sub_galley, TX_3);
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(cfg.label)
}

/// 30px sound style pill (`默认` tag + optional `· 已微调` amber indicator).
pub fn style_chip(
    ui: &mut egui::Ui,
    selected: bool,
    label: &str,
    is_default: bool,
    tweaked: bool,
    hover_desc: &str,
) -> Response {
    let main_col = if selected { ACCENT } else { TX_2 };
    let main_font = if selected {
        bold_font(FS_S)
    } else {
        body_font(FS_S)
    };
    let g_main = ui
        .painter()
        .layout_no_wrap(label.to_string(), main_font, main_col);
    let g_def = if is_default {
        Some(
            ui.painter()
                .layout_no_wrap(" 默认".to_string(), body_font(FS_XS), TX_3),
        )
    } else {
        None
    };
    let g_tw = if tweaked {
        Some(
            ui.painter()
                .layout_no_wrap(" · 已微调".to_string(), body_font(FS_XS), WARN),
        )
    } else {
        None
    };
    let inner_w = g_main.size().x
        + g_def.as_ref().map_or(0.0, |g| g.size().x)
        + g_tw.as_ref().map_or(0.0, |g| g.size().x);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(inner_w + 28.0, 30.0), Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let bg = if selected {
            ACCENT_DIM
        } else if resp.hovered() {
            BG_3
        } else {
            BG_2
        };
        p.rect_filled(rect, CornerRadius::same(R_PILL), bg);
        let mut x = rect.left() + 14.0;
        let cy = rect.center().y;
        p.galley(
            Pos2::new(x, cy - g_main.size().y * 0.5),
            g_main.clone(),
            main_col,
        );
        x += g_main.size().x;
        if let Some(gd) = g_def {
            p.galley(Pos2::new(x, cy - gd.size().y * 0.5), gd.clone(), TX_3);
            x += gd.size().x;
        }
        if let Some(gt) = g_tw {
            p.galley(Pos2::new(x, cy - gt.size().y * 0.5), gt, WARN);
        }
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(hover_desc)
}

/// 24px outlined custom preset chip (`name` + `×` delete button).
pub fn custom_preset_chip(ui: &mut egui::Ui, name: &str, hover_tip: &str) -> (bool, bool) {
    let mut apply = false;
    let mut delete = false;
    Frame::new()
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::new(1.0, BG_4))
        .corner_radius(CornerRadius::same(R_PILL))
        .inner_margin(Margin::symmetric(10, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let g = ui
                    .painter()
                    .layout_no_wrap(name.to_string(), body_font(FS_S), TX_2);
                let (rect, resp) =
                    ui.allocate_exact_size(Vec2::new(g.size().x + 2.0, 18.0), Sense::click());
                let fg = if resp.hovered() { TX_1 } else { TX_2 };
                ui.painter().galley(
                    Pos2::new(rect.left(), rect.center().y - g.size().y * 0.5),
                    g,
                    fg,
                );
                if resp
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .on_hover_text(hover_tip)
                    .clicked()
                {
                    apply = true;
                }

                let (xrect, xresp) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::click());
                let xcol = if xresp.hovered() { ERR } else { TX_3 };
                let c = xrect.center();
                ui.painter().line_segment(
                    [
                        Pos2::new(c.x - 3.0, c.y - 3.0),
                        Pos2::new(c.x + 3.0, c.y + 3.0),
                    ],
                    Stroke::new(1.3, xcol),
                );
                ui.painter().line_segment(
                    [
                        Pos2::new(c.x + 3.0, c.y - 3.0),
                        Pos2::new(c.x - 3.0, c.y + 3.0),
                    ],
                    Stroke::new(1.3, xcol),
                );
                if xresp
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .on_hover_text("删除此自定义预设")
                    .clicked()
                {
                    delete = true;
                }
            });
        });
    (apply, delete)
}

/// 42px full-width clickable drawer header with rotating triangle chevron + right hint.
pub fn drawer_header(ui: &mut egui::Ui, open: &mut bool, title: &str, hint: &str) -> Response {
    let width = ui.available_width().max(120.0);
    let (rect, mut resp) = ui.allocate_exact_size(Vec2::new(width, 42.0), Sense::click());
    if resp.clicked() {
        *open = !*open;
        resp.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if resp.hovered() {
            p.rect_filled(
                rect,
                CornerRadius::same(R_3),
                Color32::from_rgba_unmultiplied(255, 255, 255, 6),
            );
        }
        let cx = rect.left() + 17.0;
        let cy = rect.center().y;
        let pts = if *open {
            vec![
                Pos2::new(cx - 4.0, cy - 3.0),
                Pos2::new(cx + 4.0, cy - 3.0),
                Pos2::new(cx, cy + 3.5),
            ]
        } else {
            vec![
                Pos2::new(cx - 3.0, cy - 4.5),
                Pos2::new(cx - 3.0, cy + 4.5),
                Pos2::new(cx + 3.5, cy),
            ]
        };
        p.add(Shape::convex_polygon(pts, TX_2, Stroke::NONE));

        let g_title = p.layout_no_wrap(title.to_string(), bold_font(FS_M), TX_1);
        p.galley(
            Pos2::new(rect.left() + 30.0, cy - g_title.size().y * 0.5),
            g_title.clone(),
            TX_1,
        );

        let max_hint_w = (rect.width() - 48.0 - g_title.size().x).max(0.0);
        if !hint.is_empty() && max_hint_w > 30.0 {
            let g_hint = p.layout(hint.to_string(), body_font(FS_S), TX_3, max_hint_w);
            let h_pos = Pos2::new(
                (rect.right() - 14.0 - g_hint.size().x).max(rect.left() + 36.0 + g_title.size().x),
                cy - g_hint.size().y * 0.5,
            );
            p.galley(h_pos, g_hint, TX_3);
        }
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// 80px compact vertical-bar waveform + optional 4px full-duration locator strip for 20s clip.
pub fn waveform_view(ui: &mut egui::Ui, player: &mut PreviewAudioPlayer, out: &PreviewOutput) {
    let desired_h = 80.0;
    let width = ui.available_width().max(180.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, desired_h), Sense::click_and_drag());
    let wave_inner = rect.shrink2(Vec2::new(6.0, 5.0));

    if (resp.clicked() || resp.dragged())
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let frac = ((pos.x - wave_inner.left()) / wave_inner.width().max(1.0)).clamp(0.0, 1.0);
        player.seek_fraction(frac);
    }

    let progress = player.progress_01();
    let playhead_x = wave_inner.left() + wave_inner.width() * progress;
    let painter = ui.painter_at(rect);

    if out.is_partial {
        painter.rect_filled(rect, CornerRadius::same(R_1), WAVE_REGION_BG);
    }

    let bars = &out.waveform_peaks;
    if !bars.is_empty() {
        let step = 3.5f32;
        let bar_w = 2.2f32;
        let n_cols = ((wave_inner.width() / step).floor() as usize).max(1);
        let max_h = wave_inner.height().max(8.0);
        let cy = wave_inner.center().y;
        let unplayed_col = if out.is_partial {
            WAVE_REGION
        } else {
            WAVE_IDLE
        };

        for j in 0..n_cols {
            let x = wave_inner.left() + j as f32 * step;
            let src_idx = (j * bars.len()) / n_cols;
            let amp = bars.get(src_idx).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            let bh = (amp * max_h).max(2.0);
            let col = if x < playhead_x { ACCENT } else { unplayed_col };
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(x, cy - bh * 0.5), Vec2::new(bar_w, bh)),
                CornerRadius::same(1),
                col,
            );
        }
    }

    // Playhead line + top triangle inset cleanly inside wave bounds
    painter.rect_filled(
        Rect::from_center_size(
            Pos2::new(playhead_x, rect.center().y),
            Vec2::new(1.5, rect.height()),
        ),
        CornerRadius::ZERO,
        TX_1,
    );
    painter.add(Shape::convex_polygon(
        vec![
            Pos2::new(playhead_x - 4.5, rect.top()),
            Pos2::new(playhead_x + 4.5, rect.top()),
            Pos2::new(playhead_x, rect.top() + 5.5),
        ],
        TX_1,
        Stroke::NONE,
    ));

    let clip_dur = if player.has_track() {
        player.duration_s()
    } else {
        out.duration_s
    };
    let base_start = if out.is_partial { out.start_s } else { 0.0 };

    if let Some(hpos) = resp.hover_pos() {
        let hf = ((hpos.x - wave_inner.left()) / wave_inner.width().max(1.0)).clamp(0.0, 1.0);
        let hx = wave_inner.left() + wave_inner.width() * hf;
        let hs = base_start + hf as f64 * clip_dur;
        painter.line_segment(
            [
                Pos2::new(hx, rect.top() + 2.0),
                Pos2::new(hx, rect.bottom() - 2.0),
            ],
            Stroke::new(1.0, WARN.linear_multiply(0.7)),
        );
        resp.clone()
            .on_hover_text(format!("点击或拖动跳转至 {}", format_timecode_tenths(hs)));
    }
    resp.on_hover_cursor(egui::CursorIcon::ResizeHorizontal);

    // 4px full-duration locator strip right underneath for 20s partial preview
    if out.is_partial && out.full_duration_s > 0.1 {
        ui.add_space(4.0);
        let (loc_rect, _) = ui.allocate_exact_size(Vec2::new(width, 4.0), Sense::hover());
        if ui.is_rect_visible(loc_rect) {
            let lp = ui.painter();
            lp.rect_filled(loc_rect, CornerRadius::same(2), BG_3);
            let full = out.full_duration_s.max(0.1);
            let f0 = (out.start_s / full).clamp(0.0, 1.0) as f32;
            let f1 = (out.end_s / full).clamp(f0 as f64, 1.0) as f32;
            let seg_left = loc_rect.left() + loc_rect.width() * f0;
            let seg_right = (loc_rect.left() + loc_rect.width() * f1).max(seg_left + 4.0);
            lp.rect_filled(
                Rect::from_min_max(
                    Pos2::new(seg_left, loc_rect.top()),
                    Pos2::new(seg_right.min(loc_rect.right()), loc_rect.bottom()),
                ),
                CornerRadius::same(2),
                ACCENT.linear_multiply(0.55),
            );
            let dot_x = seg_left + (seg_right - seg_left) * progress;
            lp.rect_filled(
                Rect::from_center_size(Pos2::new(dot_x, loc_rect.center().y), Vec2::new(3.0, 4.0)),
                CornerRadius::same(1),
                TX_1,
            );
        }
    }

    // Time readout line (left: current absolute position; right: remaining clip time)
    ui.add_space(6.0);
    let clip_pos = player.position_s().min(clip_dur);
    let abs_pos = base_start + clip_pos;
    let rem = (clip_dur - clip_pos).max(0.0);
    ui.horizontal(|ui| {
        ui.label(mono_text(format_timecode_tenths(abs_pos), FS_S, TX_1));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(mono_text(
                format!("−{}", format_timecode_tenths(rem)),
                FS_S,
                TX_3,
            ));
        });
    });

    if player.is_playing() {
        ui.ctx().request_repaint_after(Duration::from_millis(33));
    }
}

/// Dashed rounded drop zone with 52x52 orange down-arrow emblem.
pub fn dashed_drop_zone(
    ui: &mut egui::Ui,
    highlighted: bool,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    let bg = if highlighted { DROP_BG } else { BG_2 };
    let line_col = if highlighted { ACCENT } else { BG_4 };
    let resp = Frame::new()
        .fill(bg)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(R_5))
        .inner_margin(Margin {
            left: 20,
            right: 20,
            top: 32,
            bottom: 26,
        })
        .show(ui, |ui| {
            ui.vertical_centered(|ui| {
                // 52x52 vector drop icon box
                let (ico_rect, _) = ui.allocate_exact_size(Vec2::splat(52.0), Sense::hover());
                if ui.is_rect_visible(ico_rect) {
                    let p = ui.painter();
                    p.rect_filled(ico_rect, CornerRadius::same(R_5), BG_3);
                    let c = ico_rect.center();
                    p.add(Shape::convex_polygon(
                        vec![
                            Pos2::new(c.x - 9.0, c.y - 8.0),
                            Pos2::new(c.x + 9.0, c.y - 8.0),
                            Pos2::new(c.x, c.y + 3.0),
                        ],
                        ACCENT,
                        Stroke::NONE,
                    ));
                    p.rect_filled(
                        Rect::from_min_size(Pos2::new(c.x - 11.0, c.y + 7.0), Vec2::new(22.0, 2.0)),
                        CornerRadius::ZERO,
                        ACCENT,
                    );
                }
                ui.add_space(6.0);
                add_contents(ui);
            });
        });

    paint_dashed_rounded_rect(
        ui.painter(),
        resp.response.rect,
        R_5 as f32,
        7.0,
        5.0,
        Stroke::new(1.5, line_col),
    );
}

/// Floating bottom-centered cream pill toast with semantic dot and manual close `×`.
pub fn toast_overlay(ctx: &egui::Context, toast_opt: &mut Option<ToastMessage>) {
    let Some(ref mut t) = *toast_opt else {
        return;
    };
    if t.is_expired() {
        *toast_opt = None;
        return;
    }

    let max_w = (ctx.content_rect().width() - 48.0).max(200.0);
    let mut close_clicked = false;
    let dot_col = t.dot_color();
    let msg_txt = t.text.clone();

    let area_resp = egui::Area::new(egui::Id::unique("floating_toast"))
        .order(egui::Order::Tooltip)
        .fade_in(false)
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -78.0))
        .show(ctx, |ui| {
            ui.set_max_width(max_w);
            Frame::new()
                .fill(TOAST_BG)
                .stroke(Stroke::NONE)
                .corner_radius(CornerRadius::same(R_3))
                .shadow(egui::Shadow {
                    offset: [0, 4],
                    blur: 14,
                    spread: 0,
                    color: Color32::from_rgba_unmultiplied(0, 0, 0, 120),
                })
                .inner_margin(Margin::symmetric(14, 8))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let (drect, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                        ui.painter().circle_filled(drect.center(), 3.5, dot_col);
                        ui.add(
                            egui::Label::new(RichText::new(&msg_txt).color(TOAST_TX).size(FS_S))
                                .wrap(),
                        );
                        let (xrect, xresp) =
                            ui.allocate_exact_size(Vec2::splat(18.0), Sense::click());
                        let xc = xrect.center();
                        let xcol = if xresp.hovered() { TOAST_TX } else { TX_3 };
                        ui.painter().line_segment(
                            [
                                Pos2::new(xc.x - 3.5, xc.y - 3.5),
                                Pos2::new(xc.x + 3.5, xc.y + 3.5),
                            ],
                            Stroke::new(1.4, xcol),
                        );
                        ui.painter().line_segment(
                            [
                                Pos2::new(xc.x + 3.5, xc.y - 3.5),
                                Pos2::new(xc.x - 3.5, xc.y + 3.5),
                            ],
                            Stroke::new(1.4, xcol),
                        );
                        if xresp
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .clicked()
                        {
                            close_clicked = true;
                        }
                    });
                });
        });

    if close_clicked {
        *toast_opt = None;
        return;
    }

    let hovered = area_resp.response.hovered();
    t.hovered = hovered;
    if let Some(dur) = t.auto_dismiss_duration()
        && !hovered
    {
        let rem = dur.saturating_sub(t.created_at.elapsed());
        ctx.request_repaint_after(rem.max(Duration::from_millis(50)));
    }
}
