//! Visual theme, system Chinese font loading (`msyh.ttc`), and reusable rounded-card helpers.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Frame, Margin, Stroke,
    Visuals,
};

// Calm, tactile pro-audio dark slate palette (high contrast, zero harsh neon)
pub const BG_CANVAS: Color32 = Color32::from_rgb(15, 18, 24);
pub const BG_HEADER: Color32 = Color32::from_rgb(20, 24, 32);
pub const BG_CARD: Color32 = Color32::from_rgb(24, 29, 39);
pub const BG_CARD_ALT: Color32 = Color32::from_rgb(30, 36, 48);
pub const BG_INPUT: Color32 = Color32::from_rgb(17, 21, 29);
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(45, 54, 69);
pub const BORDER_ACTIVE: Color32 = Color32::from_rgb(56, 189, 248);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(238, 242, 248);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(156, 168, 188);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(112, 125, 146);

pub const ACCENT_SKY: Color32 = Color32::from_rgb(56, 189, 248);
pub const ACCENT_SKY_DIM: Color32 = Color32::from_rgb(24, 62, 86);
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
pub const ACCENT_AMBER_BG: Color32 = Color32::from_rgb(58, 42, 18);
pub const ACCENT_GREEN: Color32 = Color32::from_rgb(16, 185, 129);
pub const ACCENT_GREEN_BG: Color32 = Color32::from_rgb(18, 52, 42);
pub const ACCENT_RED: Color32 = Color32::from_rgb(239, 68, 68);
pub const ACCENT_RED_BG: Color32 = Color32::from_rgb(64, 24, 28);

/// Load Windows Microsoft YaHei (`msyh.ttc`) so all Simplified Chinese text renders cleanly.
pub fn configure_fonts_and_style(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    let candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ];
    for p in candidates {
        if Path::new(p).is_file()
            && let Ok(bytes) = fs::read(p)
        {
            fonts
                .font_data
                .insert("cjk_msyh".to_owned(), Arc::new(FontData::from_owned(bytes)));
            if let Some(prop) = fonts.families.get_mut(&FontFamily::Proportional) {
                prop.insert(0, "cjk_msyh".to_owned());
            }
            if let Some(mono) = fonts.families.get_mut(&FontFamily::Monospace) {
                mono.push("cjk_msyh".to_owned());
            }
            break;
        }
    }
    ctx.set_fonts(fonts);

    let mut visuals = Visuals::dark();
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.panel_fill = BG_CANVAS;
    visuals.window_fill = BG_CARD;
    visuals.window_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.window_corner_radius = CornerRadius::same(12);
    visuals.extreme_bg_color = BG_INPUT;
    visuals.faint_bg_color = BG_CARD_ALT;
    visuals.selection.bg_fill = ACCENT_SKY_DIM;
    visuals.selection.stroke = Stroke::new(1.0, ACCENT_SKY);

    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = BG_CARD_ALT;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(8);

    visuals.widgets.inactive.bg_fill = BG_CARD_ALT;
    visuals.widgets.inactive.weak_bg_fill = BG_CARD_ALT;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(8);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(38, 46, 62);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(38, 46, 62);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_SKY);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(8);

    visuals.widgets.active.bg_fill = ACCENT_SKY_DIM;
    visuals.widgets.active.weak_bg_fill = ACCENT_SKY_DIM;
    visuals.widgets.active.bg_stroke = Stroke::new(1.5, ACCENT_SKY);
    visuals.widgets.active.fg_stroke = Stroke::new(1.5, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(8);

    ctx.set_theme(egui::Theme::Dark);
    ctx.set_visuals_of(egui::Theme::Dark, visuals);

    ctx.style_mut_of(egui::Theme::Dark, |st| {
        st.spacing.item_spacing = egui::vec2(8.0, 8.0);
        st.spacing.button_padding = egui::vec2(12.0, 6.0);
        st.spacing.slider_width = 210.0;
        st.interaction.tooltip_delay = 0.20;
        st.text_styles.insert(
            egui::TextStyle::Heading,
            egui::FontId::new(18.0, FontFamily::Proportional),
        );
        st.text_styles.insert(
            egui::TextStyle::Body,
            egui::FontId::new(13.5, FontFamily::Proportional),
        );
        st.text_styles.insert(
            egui::TextStyle::Button,
            egui::FontId::new(13.5, FontFamily::Proportional),
        );
        st.text_styles.insert(
            egui::TextStyle::Small,
            egui::FontId::new(12.0, FontFamily::Proportional),
        );
        st.text_styles.insert(
            egui::TextStyle::Monospace,
            egui::FontId::new(12.5, FontFamily::Monospace),
        );
    });
}

pub fn card_frame() -> Frame {
    Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(16, 14))
}

pub fn subcard_frame() -> Frame {
    Frame::new()
        .fill(BG_CARD_ALT)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 10))
}

pub fn badge(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32) {
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, fg.linear_multiply(0.45)))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).color(fg).size(11.5).strong());
        });
}

pub fn step_header(ui: &mut egui::Ui, step_num: &str, title: &str, subtitle: &str) {
    ui.horizontal(|ui| {
        Frame::new()
            .fill(ACCENT_SKY_DIM)
            .stroke(Stroke::new(1.0, ACCENT_SKY))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::symmetric(8, 2))
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new(step_num)
                        .color(ACCENT_SKY)
                        .size(12.0)
                        .strong(),
                );
            });
        ui.label(
            egui::RichText::new(title)
                .color(TEXT_PRIMARY)
                .size(15.5)
                .strong(),
        );
        if !subtitle.is_empty() {
            ui.label(egui::RichText::new(subtitle).color(TEXT_MUTED).size(12.0));
        }
    });
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes >= 1_073_741_824 {
        format!("{:.2} GB", bytes as f64 / 1_073_741_824.0)
    } else if bytes >= 1_048_576 {
        format!("{:.1} MB", bytes as f64 / 1_048_576.0)
    } else if bytes >= 1024 {
        format!("{:.0} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

pub fn format_duration(secs: f64) -> String {
    let s = secs.max(0.0);
    let mins = (s / 60.0).floor() as u64;
    let rem = s - (mins as f64 * 60.0);
    if mins > 0 {
        format!("{mins}:{rem:04.1}")
    } else {
        format!("{rem:.1}s")
    }
}

/// Paint a crisp dashed rounded border around `rect` (ideal for drag-and-drop empty states).
pub fn paint_dashed_rect(
    painter: &egui::Painter,
    rect: egui::Rect,
    dash_len: f32,
    gap_len: f32,
    stroke: Stroke,
) {
    let r = rect.shrink(1.0);
    let draw_edge = |p0: egui::Pos2, p1: egui::Pos2| {
        let delta = p1 - p0;
        let total = delta.length();
        if total < 1.0 {
            return;
        }
        let dir = delta / total;
        let mut t = 0.0;
        while t < total {
            let end = (t + dash_len).min(total);
            painter.line_segment([p0 + dir * t, p0 + dir * end], stroke);
            t += dash_len + gap_len;
        }
    };
    draw_edge(r.left_top(), r.right_top());
    draw_edge(r.right_top(), r.right_bottom());
    draw_edge(r.right_bottom(), r.left_bottom());
    draw_edge(r.left_bottom(), r.left_top());
}
