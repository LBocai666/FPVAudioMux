#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod audio_player;
mod fc_modal;
mod helpers;
mod theme;
mod views;
mod widgets;

use std::sync::Arc;

use eframe::egui::{IconData, ViewportBuilder};

pub(crate) const ICON_64_RGBA: &[u8] = include_bytes!("../assets/icon_64.rgba");

fn main() -> eframe::Result {
    let icon = IconData {
        rgba: ICON_64_RGBA.to_vec(),
        width: 64,
        height: 64,
    };

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Glow,
        viewport: ViewportBuilder::default()
            .with_title("FPV Audio Mux — DJI O4 无损物理配音")
            .with_inner_size([1060.0, 820.0])
            .with_min_inner_size([840.0, 620.0])
            .with_icon(Arc::new(icon)),
        ..Default::default()
    };

    eframe::run_native(
        "FPV Audio Mux",
        options,
        Box::new(|cc| Ok(Box::new(app::FpvAudioMuxApp::new(cc)))),
    )
}
