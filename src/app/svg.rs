//! SVG öffnen oder als Ebene einfügen: vorher die Pixelgröße wählen (Vektoren lassen sich in
//! jeder Größe scharf rendern).

use std::path::{Path, PathBuf};

use eframe::egui;

use super::EditorApp;
use crate::document::Document;
use crate::formats;
use crate::layers::{Layer, StackState};
use crate::project;
use crate::raster::BitDepth;

pub(super) struct SvgDialog {
    path: PathBuf,
    width: u32,
    height: u32,
    /// Breite / Höhe der Zeichnung.
    ratio: f64,
    keep_ratio: bool,
    /// Als Ebene ins offene Bild statt als neues Bild.
    as_layer: bool,
}

impl EditorApp {
    /// Fragt nach der Größe, bevor ein SVG geöffnet oder eingefügt wird.
    pub(super) fn request_svg(&mut self, path: &Path, as_layer: bool) {
        let (mut w, mut h) = match formats::svg_size(path) {
            Ok(s) => s,
            Err(err) => {
                self.status = format!("Error: {err:#}");
                return;
            }
        };
        let ratio = w as f64 / h.max(1) as f64;
        // Als Ebene: so groß, dass es in die Leinwand passt
        if let (true, Some(doc)) = (as_layer, &self.doc) {
            let (cw, ch) = doc.size();
            let k = (cw as f64 / w as f64).min(ch as f64 / h as f64);
            w = ((w as f64 * k).round() as u32).max(1);
            h = ((h as f64 * k).round() as u32).max(1);
        }
        self.svg_dialog = Some(SvgDialog {
            path: path.to_path_buf(),
            width: w,
            height: h,
            ratio,
            keep_ratio: true,
            as_layer,
        });
    }

    pub(super) fn svg_window(&mut self, ctx: &egui::Context) {
        let Some(d) = &mut self.svg_dialog else {
            return;
        };
        let (mut open, mut ok) = (true, false);
        let title = if d.as_layer { "Place SVG" } else { "Open SVG" };
        egui::Window::new(title)
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(
                    d.path
                        .file_name()
                        .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
                );
                egui::Grid::new("svg_size").num_columns(2).show(ui, |ui| {
                    ui.label("Width");
                    if ui
                        .add(
                            egui::DragValue::new(&mut d.width)
                                .range(1..=16384)
                                .suffix(" px"),
                        )
                        .changed()
                        && d.keep_ratio
                    {
                        d.height = ((d.width as f64 / d.ratio).round() as u32).max(1);
                    }
                    ui.end_row();
                    ui.label("Height");
                    if ui
                        .add(
                            egui::DragValue::new(&mut d.height)
                                .range(1..=16384)
                                .suffix(" px"),
                        )
                        .changed()
                        && d.keep_ratio
                    {
                        d.width = ((d.height as f64 * d.ratio).round() as u32).max(1);
                    }
                    ui.end_row();
                });
                ui.checkbox(&mut d.keep_ratio, "Keep proportions");
                ui.weak("Vectors render sharp at any size");
                ok = ui
                    .button(if d.as_layer { "Place" } else { "Open" })
                    .clicked();
            });
        if !ok {
            if !open {
                self.svg_dialog = None;
            }
            return;
        }
        let d = self.svg_dialog.take().expect("dialog is open");
        let raster = match formats::load_svg(&d.path, Some((d.width, d.height))) {
            Ok(r) => r,
            Err(err) => {
                self.status = format!("Error: {err:#}");
                return;
            }
        };
        let name = d
            .path
            .file_stem()
            .map_or_else(|| "SVG".to_owned(), |s| s.to_string_lossy().into_owned());
        match (&mut self.doc, d.as_layer) {
            (Some(doc), true) => {
                let (w, h) = doc.size();
                let depth = doc.state().depth_for_new_group(doc.selected());
                let layer = Layer::image(name, project::fit_to_canvas(raster, w, h, depth));
                let id = layer.id;
                let selected = doc.selected();
                doc.apply(|s| s.insert_group(selected, layer));
                doc.select(id);
                self.status = format!("SVG placed at {} × {}", d.width, d.height);
            }
            _ => {
                let state = StackState::new(
                    d.width,
                    d.height,
                    BitDepth::U8,
                    vec![Layer::image(name.clone(), raster)],
                );
                self.set_document(Document::new(state, name));
                self.status = format!("SVG opened at {} × {}", d.width, d.height);
                self.remember(&d.path);
            }
        }
    }
}
