//! Warm-charcoal + signal-orange design tokens, dual-weight CJK/monospace font loading,
//! borderless surface hierarchy, and shared geometry/text formatting helpers.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame, Margin,
    Pos2, Rect, RichText, Shadow, Stroke, Visuals,
};

// ---------------------------------------------------------------------------
// Warm Charcoal Surface Ramp (deep -> light)
// ---------------------------------------------------------------------------

pub const BG_0: Color32 = Color32::from_rgb(18, 18, 17); // #121211 (right column, log panel, base)
pub const BG_1: Color32 = Color32::from_rgb(25, 25, 24); // #191918 (top bar, bottom bar, left pane, file row)
pub const BG_2: Color32 = Color32::from_rgb(33, 33, 32); // #212120 (slots, cards, player, drawers, tiles)
pub const BG_3: Color32 = Color32::from_rgb(43, 43, 41); // #2B2B29 (buttons, inputs, active segment, track bg)
pub const BG_4: Color32 = Color32::from_rgb(55, 55, 52); // #373734 (button hover, slider track idle, preset border)

// ---------------------------------------------------------------------------
// Warm Cream Text Hierarchy
// ---------------------------------------------------------------------------

pub const TX_1: Color32 = Color32::from_rgb(237, 234, 227); // #EDEAE3
pub const TX_2: Color32 = Color32::from_rgb(168, 164, 155); // #A8A49B
pub const TX_3: Color32 = Color32::from_rgb(110, 107, 100); // #6E6B64
pub const TX_4: Color32 = Color32::from_rgb(74, 72, 67); // #4A4843

// ---------------------------------------------------------------------------
// Signal Orange Accent & Semantic Colors
// ---------------------------------------------------------------------------

pub const ACCENT: Color32 = Color32::from_rgb(255, 106, 26); // #FF6A1A
pub const ACCENT_HI: Color32 = Color32::from_rgb(255, 135, 70); // #FF8746
pub const ACCENT_DIM: Color32 = Color32::from_rgba_unmultiplied_const(255, 106, 26, 36);
pub const ON_ACCENT: Color32 = Color32::from_rgb(26, 12, 4); // #1A0C04

pub const OK: Color32 = Color32::from_rgb(140, 203, 94); // #8CCB5E
pub const OK_DIM: Color32 = Color32::from_rgba_unmultiplied_const(140, 203, 94, 33);

pub const WARN: Color32 = Color32::from_rgb(232, 178, 61); // #E8B23D
pub const WARN_DIM: Color32 = Color32::from_rgba_unmultiplied_const(232, 178, 61, 33);

pub const ERR: Color32 = Color32::from_rgb(238, 91, 75); // #EE5B4B
pub const ERR_DIM: Color32 = Color32::from_rgba_unmultiplied_const(238, 91, 75, 33);
pub const ON_ERR: Color32 = Color32::from_rgb(26, 6, 4); // #1A0604

pub const INFO: Color32 = Color32::from_rgb(98, 168, 216); // #62A8D8
pub const INFO_DIM: Color32 = Color32::from_rgba_unmultiplied_const(98, 168, 216, 33);

// ---------------------------------------------------------------------------
// Toast / Drop Highlight / Scrim / Waveform
// ---------------------------------------------------------------------------

pub const TOAST_BG: Color32 = Color32::from_rgb(237, 234, 227); // #EDEAE3
pub const TOAST_TX: Color32 = Color32::from_rgb(25, 25, 24); // #191918
pub const DROP_BG: Color32 = Color32::from_rgba_unmultiplied_const(255, 106, 26, 20);
pub const SCRIM: Color32 = Color32::from_rgba_unmultiplied_const(6, 6, 6, 189);

pub const WAVE_IDLE: Color32 = Color32::from_rgb(74, 72, 67); // #4A4843
pub const WAVE_REGION: Color32 = Color32::from_rgb(138, 106, 85); // #8A6A55
pub const WAVE_REGION_BG: Color32 = Color32::from_rgba_unmultiplied_const(255, 106, 26, 26);

// ---------------------------------------------------------------------------
// Radii, Spacing, Typography Scale
// ---------------------------------------------------------------------------

pub const R_1: u8 = 4;
pub const R_2: u8 = 6;
pub const R_3: u8 = 8;
pub const R_4: u8 = 10;
pub const R_5: u8 = 12;
pub const R_PILL: u8 = 255;

pub const FS_XS: f32 = 11.0;
pub const FS_S: f32 = 12.0;
pub const FS_M: f32 = 13.0;
pub const FS_L: f32 = 15.0;
pub const FS_XL: f32 = 18.0;

pub const TOP_BAR_H: f32 = 56.0;
pub const BOTTOM_BAR_H: f32 = 64.0;
pub const LOG_PANEL_H: f32 = 128.0;

// Temporary legacy aliases removed once Stage 2 & Stage 3 migrate app.rs & fc_modal.rs.
#[allow(dead_code)]
pub const BG_CANVAS: Color32 = BG_0;
#[allow(dead_code)]
pub const BG_HEADER: Color32 = BG_1;
#[allow(dead_code)]
pub const BG_CARD: Color32 = BG_2;
#[allow(dead_code)]
pub const BG_CARD_ALT: Color32 = BG_3;
#[allow(dead_code)]
pub const BG_INPUT: Color32 = BG_1;
#[allow(dead_code)]
pub const BORDER_SUBTLE: Color32 = BG_3;
#[allow(dead_code)]
pub const BORDER_ACTIVE: Color32 = ACCENT;
#[allow(dead_code)]
pub const TEXT_PRIMARY: Color32 = TX_1;
#[allow(dead_code)]
pub const TEXT_SECONDARY: Color32 = TX_2;
#[allow(dead_code)]
pub const TEXT_MUTED: Color32 = TX_3;
#[allow(dead_code)]
pub const ACCENT_SKY: Color32 = ACCENT;
#[allow(dead_code)]
pub const ACCENT_SKY_DIM: Color32 = ACCENT_DIM;
#[allow(dead_code)]
pub const ACCENT_AMBER: Color32 = WARN;
#[allow(dead_code)]
pub const ACCENT_AMBER_BG: Color32 = WARN_DIM;
#[allow(dead_code)]
pub const ACCENT_GREEN: Color32 = OK;
#[allow(dead_code)]
pub const ACCENT_GREEN_BG: Color32 = OK_DIM;
#[allow(dead_code)]
pub const ACCENT_RED: Color32 = ERR;
#[allow(dead_code)]
pub const ACCENT_RED_BG: Color32 = ERR_DIM;

pub fn bold_family() -> FontFamily {
    FontFamily::Name(Arc::from("bold"))
}

pub fn bold_font(size: f32) -> FontId {
    FontId::new(size, bold_family())
}

pub fn body_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

pub fn mono_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

pub fn bold_text(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text).font(bold_font(size)).color(color)
}

pub fn mono_text(text: impl Into<String>, size: f32, color: Color32) -> RichText {
    RichText::new(text).font(mono_font(size)).color(color)
}

/// Load Windows Microsoft YaHei (`msyh.ttc` + `msyhbd.ttc`) and `Cascadia Mono` / `Consolas`,
/// then apply the warm-charcoal borderless visual theme.
pub fn configure_fonts_and_style(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    let regular_candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ];
    let mut has_cjk_regular = false;
    for p in regular_candidates {
        if Path::new(p).is_file()
            && let Ok(bytes) = fs::read(p)
        {
            fonts
                .font_data
                .insert("cjk_msyh".to_owned(), Arc::new(FontData::from_owned(bytes)));
            if let Some(prop) = fonts.families.get_mut(&FontFamily::Proportional) {
                prop.insert(0, "cjk_msyh".to_owned());
            }
            has_cjk_regular = true;
            break;
        }
    }

    // Build custom 700-weight bold family (msyhbd.ttc -> fallback to regular Proportional chain)
    let mut bold_chain = Vec::new();
    let bold_candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyhbd.ttf",
    ];
    for p in bold_candidates {
        if Path::new(p).is_file()
            && let Ok(bytes) = fs::read(p)
        {
            fonts.font_data.insert(
                "cjk_msyh_bold".to_owned(),
                Arc::new(FontData::from_owned(bytes)),
            );
            bold_chain.push("cjk_msyh_bold".to_owned());
            break;
        }
    }
    if let Some(prop) = fonts.families.get(&FontFamily::Proportional) {
        bold_chain.extend(prop.iter().cloned());
    }
    fonts.families.insert(bold_family(), bold_chain);

    // Load Cascadia Mono / Consolas for aligned numbers, timecodes, r-values, and dBFS
    let mono_candidates = [
        r"C:\Windows\Fonts\CascadiaMono.ttf",
        r"C:\Windows\Fonts\consola.ttf",
    ];
    for p in mono_candidates {
        if Path::new(p).is_file()
            && let Ok(bytes) = fs::read(p)
        {
            fonts
                .font_data
                .insert("mono_ui".to_owned(), Arc::new(FontData::from_owned(bytes)));
            if let Some(mono) = fonts.families.get_mut(&FontFamily::Monospace) {
                mono.insert(0, "mono_ui".to_owned());
            }
            break;
        }
    }
    if has_cjk_regular && let Some(mono) = fonts.families.get_mut(&FontFamily::Monospace) {
        mono.push("cjk_msyh".to_owned());
    }

    ctx.set_fonts(fonts);

    let mut visuals = Visuals::dark();
    visuals.override_text_color = Some(TX_1);
    visuals.disabled_alpha = 0.40;
    visuals.panel_fill = BG_0;
    visuals.window_fill = BG_1;
    visuals.window_stroke = Stroke::new(1.0, BG_3);
    visuals.window_corner_radius = CornerRadius::same(14);
    visuals.window_shadow = Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: Color32::from_rgba_unmultiplied(0, 0, 0, 120),
    };
    visuals.popup_shadow = Shadow {
        offset: [0, 4],
        blur: 14,
        spread: 0,
        color: Color32::from_rgba_unmultiplied(0, 0, 0, 110),
    };
    visuals.extreme_bg_color = BG_1;
    visuals.faint_bg_color = BG_2;
    visuals.selection.bg_fill = ACCENT_DIM;
    visuals.selection.stroke = Stroke::new(1.0, ACCENT);
    visuals.text_cursor.stroke = Stroke::new(1.5, ACCENT);

    visuals.widgets.noninteractive.bg_fill = BG_2;
    visuals.widgets.noninteractive.weak_bg_fill = BG_2;
    visuals.widgets.noninteractive.bg_stroke = Stroke::NONE;
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TX_1);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(R_2);

    visuals.widgets.inactive.bg_fill = BG_3;
    visuals.widgets.inactive.weak_bg_fill = BG_3;
    visuals.widgets.inactive.bg_stroke = Stroke::NONE;
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TX_1);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(R_2);

    visuals.widgets.hovered.bg_fill = BG_4;
    visuals.widgets.hovered.weak_bg_fill = BG_4;
    visuals.widgets.hovered.bg_stroke = Stroke::NONE;
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, TX_1);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(R_2);

    visuals.widgets.active.bg_fill = ACCENT_DIM;
    visuals.widgets.active.weak_bg_fill = ACCENT_DIM;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, TX_1);
    visuals.widgets.active.corner_radius = CornerRadius::same(R_2);

    visuals.widgets.open.bg_fill = BG_3;
    visuals.widgets.open.weak_bg_fill = BG_3;
    visuals.widgets.open.bg_stroke = Stroke::NONE;
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, TX_1);
    visuals.widgets.open.corner_radius = CornerRadius::same(R_2);

    ctx.set_theme(egui::Theme::Dark);
    ctx.set_visuals_of(egui::Theme::Dark, visuals);

    ctx.style_mut_of(egui::Theme::Dark, |st| {
        st.spacing.item_spacing = egui::vec2(8.0, 8.0);
        st.spacing.button_padding = egui::vec2(12.0, 5.0);
        st.spacing.slider_width = 180.0;
        st.spacing.scroll = egui::style::ScrollStyle::thin();
        st.interaction.tooltip_delay = 0.20;
        st.text_styles
            .insert(egui::TextStyle::Heading, body_font(FS_XL));
        st.text_styles
            .insert(egui::TextStyle::Body, body_font(FS_M));
        st.text_styles
            .insert(egui::TextStyle::Button, body_font(FS_S));
        st.text_styles
            .insert(egui::TextStyle::Small, body_font(FS_XS));
        st.text_styles
            .insert(egui::TextStyle::Monospace, mono_font(FS_S));
    });
}

/// Borderless surface slot container (`--bg-2`, radius 10, padding 12).
pub fn slot_frame() -> Frame {
    Frame::new()
        .fill(BG_2)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(R_4))
        .inner_margin(Margin::same(12))
}

/// Borderless container with an inset `3px` left status bar (batch sample / result cards).
pub fn left_bar_frame<R>(
    ui: &mut egui::Ui,
    bar_color: Color32,
    fill: Color32,
    radius: u8,
    margin: Margin,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<R> {
    let mut inner_margin = margin;
    inner_margin.left = inner_margin.left.max(10) + 2;
    let resp = Frame::new()
        .fill(fill)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(radius))
        .inner_margin(inner_margin)
        .show(ui, add_contents);
    let r = resp.response.rect;
    let bar_rect = Rect::from_min_max(r.left_top(), Pos2::new(r.left() + 3.0, r.bottom()));
    let painter = ui.painter_at(r);
    painter.rect_filled(
        bar_rect,
        CornerRadius {
            nw: radius,
            sw: radius,
            ne: 0,
            se: 0,
        },
        bar_color,
    );
    resp
}

#[allow(dead_code)]
pub fn card_frame() -> Frame {
    slot_frame()
}

#[allow(dead_code)]
pub fn subcard_frame() -> Frame {
    Frame::new()
        .fill(BG_1)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(R_2))
        .inner_margin(Margin::symmetric(10, 8))
}

#[allow(dead_code)]
pub fn badge(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32) {
    Frame::new()
        .fill(bg)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(R_1))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).color(fg).size(FS_XS));
        });
}

#[allow(dead_code)]
pub fn step_header(ui: &mut egui::Ui, _step_num: &str, title: &str, subtitle: &str) {
    ui.horizontal(|ui| {
        ui.label(bold_text(title, FS_M, TX_1));
        if !subtitle.is_empty() {
            ui.label(RichText::new(subtitle).color(TX_3).size(FS_S));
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

/// Paint a crisp dashed rounded border around `rect` (used for drop-zone & drag overlay).
pub fn paint_dashed_rect(
    painter: &egui::Painter,
    rect: egui::Rect,
    dash_len: f32,
    gap_len: f32,
    stroke: Stroke,
) {
    paint_dashed_rounded_rect(painter, rect, 6.0, dash_len, gap_len, stroke);
}

/// Paint a dashed rounded rectangle with rounded corner arcs approximated cleanly.
pub fn paint_dashed_rounded_rect(
    painter: &egui::Painter,
    rect: Rect,
    radius: f32,
    dash_len: f32,
    gap_len: f32,
    stroke: Stroke,
) {
    let r = rect.shrink(1.0);
    let rad = radius.min(r.width() * 0.5).min(r.height() * 0.5);
    let draw_edge = |p0: Pos2, p1: Pos2| {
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
    draw_edge(
        Pos2::new(r.left() + rad, r.top()),
        Pos2::new(r.right() - rad, r.top()),
    );
    draw_edge(
        Pos2::new(r.right(), r.top() + rad),
        Pos2::new(r.right(), r.bottom() - rad),
    );
    draw_edge(
        Pos2::new(r.right() - rad, r.bottom()),
        Pos2::new(r.left() + rad, r.bottom()),
    );
    draw_edge(
        Pos2::new(r.left(), r.bottom() - rad),
        Pos2::new(r.left(), r.top() + rad),
    );

    // Paint subtle corner arcs matching the dash stroke
    let corners = [
        (
            Pos2::new(r.left() + rad, r.top() + rad),
            std::f32::consts::PI,
            1.5 * std::f32::consts::PI,
        ),
        (
            Pos2::new(r.right() - rad, r.top() + rad),
            1.5 * std::f32::consts::PI,
            2.0 * std::f32::consts::PI,
        ),
        (
            Pos2::new(r.right() - rad, r.bottom() - rad),
            0.0,
            0.5 * std::f32::consts::PI,
        ),
        (
            Pos2::new(r.left() + rad, r.bottom() - rad),
            0.5 * std::f32::consts::PI,
            std::f32::consts::PI,
        ),
    ];
    for (center, a0, a1) in corners {
        let mut pts = Vec::with_capacity(6);
        for i in 0..=5 {
            let t = i as f32 / 5.0;
            let ang = a0 + (a1 - a0) * t;
            pts.push(Pos2::new(
                center.x + rad * ang.cos(),
                center.y + rad * ang.sin(),
            ));
        }
        painter.add(egui::Shape::line(pts, stroke));
    }
}
