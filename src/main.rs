// Im Release-Build unter Windows kein Konsolenfenster öffnen.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ai;
mod app;
mod blend;
mod canvas;
mod curves;
mod document;
mod editors;
mod effects;
mod export;
mod formats;
mod generators;
mod geometry;
mod history;
mod layers;
mod mask;
mod noise;
mod params;
mod project;
mod psd_write;
mod raster;
mod render;
mod rng;
mod selection;
mod text;
mod tools;
mod vector;

use eframe::egui;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Pixelwerk")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([640.0, 400.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };

    // Optional: Datei als Kommandozeilenargument öffnen (`pixelwerk bild.png`).
    let initial_file = std::env::args_os().nth(1).map(std::path::PathBuf::from);

    eframe::run_native(
        "Pixelwerk",
        options,
        Box::new(move |cc| Ok(Box::new(app::EditorApp::new(cc, initial_file)))),
    )
}
