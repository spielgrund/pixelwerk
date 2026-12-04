//! Menü „AI“: lokale Werkzeuge zum Freistellen, Hochskalieren und Vektorisieren starten
//! (siehe [`crate::ai`]), ihre Ergebnisse einfügen und die Werkzeuge einstellen.
//!
//! - Freistellen: das Ergebnis wird die Maske der Ebene (zerstörungsfrei) oder eine neue Ebene.
//! - Hochskalieren: das Ergebnis öffnet sich als neues Bild.
//! - Vektorisieren: je Farbe eine bearbeitbare Vektorebene in einem Container – oder das SVG
//!   als Bildebene.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use eframe::egui;

use super::{own_pixels, EditorApp};
use crate::ai::{self, Job, Kind, Tool};
use crate::document::Document;
use crate::layers::{Layer, LayerId, StackState};
use crate::mask::{self, Channel, Mask};
use crate::vector::VectorShape;

/// So viele Farben werden noch zu einzelnen Vektorebenen, mehr als Bildebene.
const MAX_VECTOR_LAYERS: usize = 256;

pub(super) struct AiUi {
    pub tools: Vec<Tool>,
    dialog: Option<RunDialog>,
    /// Bearbeitete Kopie der Werkzeuge (Fenster „AI tools“).
    editing: Option<Vec<Tool>>,
    running: Option<Running>,
    /// Hinweis im Einstellungsfenster (gespeichert, Lesefehler …).
    note: String,
}

impl AiUi {
    pub fn load() -> Self {
        let (tools, error) = ai::load();
        Self {
            tools,
            dialog: None,
            editing: None,
            running: None,
            note: error.unwrap_or_default(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Layer,
    Visible,
}

struct RunDialog {
    kind: Kind,
    /// Index in `tools`.
    tool: usize,
    source: Source,
    scale: u32,
    /// Freistellen: als Maske; Vektorisieren: als Vektorebenen.
    primary_result: bool,
}

struct Running {
    job: Job,
    kind: Kind,
    tool: String,
    /// Tab, in den das Ergebnis gehört.
    serial: u64,
    layer: Option<LayerId>,
    name: String,
    primary_result: bool,
    scale: u32,
    /// Fertig, aber der Tab ist gerade nicht offen.
    result: Option<Result<std::path::PathBuf, String>>,
}

impl EditorApp {
    /// Dialog für ein Werkzeug dieser Art öffnen; ohne passendes Werkzeug die Einstellungen.
    pub(super) fn open_ai(&mut self, kind: Kind) {
        if self.doc.is_none() {
            self.status = "Open an image first".to_owned();
            return;
        }
        if self.ai.running.is_some() {
            self.status = "An AI tool is still running".to_owned();
            return;
        }
        let Some(tool) = self.ai.tools.iter().position(|t| t.kind == kind) else {
            self.ai.note = format!(
                "No tool for “{}” yet – add one (presets below)",
                kind.label()
            );
            self.open_ai_tools();
            return;
        };
        let has_pixels = self
            .doc
            .as_ref()
            .and_then(|d| d.selected().and_then(|id| own_pixels(d, id)))
            .is_some();
        self.ai.dialog = Some(RunDialog {
            kind,
            tool,
            source: if has_pixels {
                Source::Layer
            } else {
                Source::Visible
            },
            scale: 4,
            primary_result: true,
        });
    }

    pub(super) fn open_ai_tools(&mut self) {
        self.ai.editing = Some(self.ai.tools.clone());
    }

    pub(super) fn ai_menu(&mut self, ui: &mut egui::Ui) {
        for kind in Kind::ALL {
            if ui.button(format!("{}…", kind.label())).clicked() {
                self.open_ai(kind);
                ui.close_menu();
            }
        }
        ui.separator();
        if ui
            .button("Tools…")
            .on_hover_text("Which local programs run – rembg, Real-ESRGAN, vtracer or your own")
            .clicked()
        {
            self.open_ai_tools();
            ui.close_menu();
        }
    }

    pub(super) fn ai_windows(&mut self, ctx: &egui::Context) {
        self.ai_run_window(ctx);
        self.ai_progress(ctx);
        self.ai_tools_window(ctx);
    }

    fn ai_run_window(&mut self, ctx: &egui::Context) {
        let Some(mut d) = self.ai.dialog.take() else {
            return;
        };
        let layer = self.doc.as_ref().and_then(|doc| {
            let id = doc.selected()?;
            own_pixels(doc, id)?;
            Some(doc.state().layer(id)?.name.clone())
        });
        let mut open = true;
        let mut close = false;
        let mut run = false;
        egui::Window::new(d.kind.label())
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .show(ctx, |ui| {
                egui::Grid::new("ai_run")
                    .num_columns(2)
                    .spacing([10.0, 8.0])
                    .show(ui, |ui| {
                        ui.label("Tool");
                        let current = self.ai.tools.get(d.tool).map_or("?", |t| t.name.as_str());
                        egui::ComboBox::from_id_salt("ai_tool")
                            .selected_text(current)
                            .show_ui(ui, |ui| {
                                for (i, t) in self.ai.tools.iter().enumerate() {
                                    if t.kind == d.kind {
                                        ui.selectable_value(&mut d.tool, i, &t.name);
                                    }
                                }
                            });
                        ui.end_row();
                        ui.label("Source");
                        ui.vertical(|ui| {
                            ui.add_enabled_ui(layer.is_some(), |ui| {
                                ui.radio_value(
                                    &mut d.source,
                                    Source::Layer,
                                    format!("Layer: {}", layer.as_deref().unwrap_or("(no pixels)")),
                                );
                            });
                            ui.radio_value(&mut d.source, Source::Visible, "Visible image");
                        });
                        ui.end_row();
                        match d.kind {
                            Kind::Upscale => {
                                ui.label("Factor");
                                ui.horizontal(|ui| {
                                    for f in [2, 3, 4] {
                                        ui.radio_value(&mut d.scale, f, format!("×{f}"));
                                    }
                                })
                                .response
                                .on_hover_text(
                                    "Fills in {scale} – tools with a fixed factor ignore it",
                                );
                                ui.end_row();
                            }
                            Kind::Cutout => {
                                ui.label("Result");
                                ui.vertical(|ui| {
                                    ui.add_enabled_ui(layer.is_some(), |ui| {
                                        ui.radio_value(
                                            &mut d.primary_result,
                                            true,
                                            "Mask on the layer",
                                        )
                                        .on_hover_text("Non-destructive: paint the mask to fix it");
                                    });
                                    ui.radio_value(&mut d.primary_result, false, "New layer");
                                });
                                ui.end_row();
                            }
                            Kind::Vectorize => {
                                ui.label("Result");
                                ui.vertical(|ui| {
                                    ui.radio_value(
                                        &mut d.primary_result,
                                        true,
                                        "Vector layers (one per color)",
                                    );
                                    ui.radio_value(&mut d.primary_result, false, "Image layer");
                                });
                                ui.end_row();
                            }
                        }
                    });
                if let Some(t) = self.ai.tools.get(d.tool) {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(&t.command).monospace().weak())
                        .on_hover_text("Change it under AI ▸ Tools…");
                }
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    run = ui.button("Run").clicked();
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                });
            });
        open &= !close;
        if layer.is_none() {
            d.source = Source::Visible;
            if d.kind == Kind::Cutout {
                d.primary_result = false;
            }
        }
        if run {
            self.ai_start(&d);
        } else if open {
            self.ai.dialog = Some(d);
        }
    }

    fn ai_start(&mut self, d: &RunDialog) {
        let Some(tool) = self.ai.tools.get(d.tool).cloned() else {
            return;
        };
        let Some(doc) = self.doc.as_ref() else { return };
        let layer = doc.selected().filter(|&id| own_pixels(doc, id).is_some());
        let (input, name) = match (d.source, layer) {
            (Source::Layer, Some(id)) => (
                own_pixels(doc, id).expect("geprüft"),
                doc.state()
                    .layer(id)
                    .map_or_else(String::new, |l| l.name.clone()),
            ),
            _ => match self.current_composite() {
                Some(img) => ((*img).clone(), doc.name().to_owned()),
                None => return,
            },
        };
        match Job::start(&tool, &input, d.scale) {
            Ok(job) => {
                self.status = format!("{}: running {}…", d.kind.label(), tool.name);
                self.ai.running = Some(Running {
                    job,
                    kind: d.kind,
                    tool: tool.name,
                    serial: self.serial,
                    layer,
                    name,
                    primary_result: d.primary_result,
                    scale: d.scale,
                    result: None,
                });
            }
            Err(err) => self.status = format!("{}: {err:#}", d.kind.label()),
        }
    }

    /// Fenster „läuft …“ mit Abbrechen; das Ergebnis einfügen, sobald es da ist.
    fn ai_progress(&mut self, ctx: &egui::Context) {
        let Some(r) = self.ai.running.as_mut() else {
            return;
        };
        if r.result.is_none() {
            r.result = r.job.poll();
        }
        if r.result.is_some() && r.serial == self.serial {
            let r = self.ai.running.take().expect("läuft");
            self.ai_finish(r);
            return;
        }
        ctx.request_repaint_after(Duration::from_millis(100));
        let mut cancel = false;
        egui::Window::new("AI tool")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::RIGHT_BOTTOM, [-12.0, -40.0])
            .show(ctx, |ui| {
                if r.result.is_some() {
                    ui.label(format!("{} is done – switch back to its tab", r.tool));
                } else {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(format!(
                            "{}: {} … {} s",
                            r.kind.label(),
                            r.tool,
                            r.job.started.elapsed().as_secs()
                        ));
                    });
                    ui.label(egui::RichText::new(&r.job.line).monospace().weak().small());
                }
                cancel = ui.button("Cancel").clicked();
            });
        if cancel {
            r.job.cancel();
            self.ai.running = None;
            self.status = "AI tool cancelled".to_owned();
        }
    }

    fn ai_finish(&mut self, r: Running) {
        let label = r.kind.label();
        let out = match r.result.clone().expect("fertig") {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("{label}: {} {e}", r.tool);
                return;
            }
        };
        let done = match r.kind {
            Kind::Cutout => self.ai_cutout(&r, &out),
            Kind::Upscale => self.ai_upscale(&r, &out),
            Kind::Vectorize => self.ai_vectorize(&r, &out),
        };
        self.status = match done {
            Ok(msg) => format!(
                "{label}: {msg} ({}, {} s)",
                r.tool,
                r.job.started.elapsed().as_secs()
            ),
            Err(err) => format!("{label}: {err:#}"),
        };
    }

    fn ai_cutout(&mut self, r: &Running, out: &Path) -> anyhow::Result<String> {
        let result = crate::export::load_image(out)?;
        let Some(doc) = &mut self.doc else {
            anyhow::bail!("no image open");
        };
        let (w, h) = doc.size();
        let target = r.layer.filter(|&id| doc.state().layer(id).is_some());
        if let (true, Some(id)) = (r.primary_result, target) {
            let (rw, rh) = result.dimensions();
            let alpha = mask::channel_values(&result, Channel::Alpha);
            let map = mask::fit_map(&mask::gray8(&alpha, rw, rh), w, h);
            doc.apply(|s| {
                if let Some(l) = s.layer_mut(id) {
                    l.mask = Some(Mask::from_map(Arc::new(map)));
                }
            });
            doc.select(id);
            self.mask_target = true;
            return Ok("mask added – paint it to fix the edge".to_owned());
        }
        let depth = doc.state().depth_for_new_group(target);
        let fitted = crate::project::fit_to_canvas(result, w, h, depth);
        let layer = Layer::image(format!("{} (cut out)", r.name), fitted);
        let id = layer.id;
        doc.apply(|s| s.insert_group(target, layer));
        doc.select(id);
        self.mask_target = false;
        Ok("new layer".to_owned())
    }

    fn ai_upscale(&mut self, r: &Running, out: &Path) -> anyhow::Result<String> {
        let result = crate::export::load_image(out)?;
        let depth = self.doc.as_ref().map_or(result.depth(), Document::depth);
        let (w, h) = result.dimensions();
        let image = result.to_depth(depth, false);
        let state = StackState::new(w, h, depth, vec![Layer::image("Upscaled", image)]);
        let doc = Document::new(state, format!("{} ×{}", r.name, r.scale));
        self.set_document(doc);
        Ok(format!("new image {w} × {h}"))
    }

    fn ai_vectorize(&mut self, r: &Running, out: &Path) -> anyhow::Result<String> {
        let Some(doc) = &mut self.doc else {
            anyhow::bail!("no image open");
        };
        let (w, h) = doc.size();
        let target = r.layer.filter(|&id| doc.state().layer(id).is_some());
        let shapes = if r.primary_result {
            ai::svg_shapes(&std::fs::read(out)?, w, h)?
        } else {
            Vec::new()
        };
        if shapes.is_empty() || shapes.len() > MAX_VECTOR_LAYERS {
            let raster = crate::formats::load_svg(out, Some((w, h)))?;
            let depth = doc.state().depth_for_new_group(target);
            let layer = Layer::image(
                format!("{} (vectorized)", r.name),
                crate::project::fit_to_canvas(raster, w, h, depth),
            );
            let id = layer.id;
            doc.apply(|s| s.insert_group(target, layer));
            doc.select(id);
            return Ok(if shapes.len() > MAX_VECTOR_LAYERS {
                format!(
                    "{} colors are too many for vector layers – added as image",
                    shapes.len()
                )
            } else {
                "image layer".to_owned()
            });
        }
        let count = shapes.len();
        let paths: usize = shapes.iter().map(|(_, p)| p.len()).sum();
        let children: Vec<Layer> = shapes
            .into_iter()
            .map(|(color, paths)| {
                let hex = format!(
                    "#{:02x}{:02x}{:02x}",
                    (color[0] * 255.0).round() as u8,
                    (color[1] * 255.0).round() as u8,
                    (color[2] * 255.0).round() as u8
                );
                let mut shape = VectorShape::new(color);
                shape.paths = paths;
                Layer::vector(hex, shape)
            })
            .collect();
        let group = Layer::container(format!("{} (vectorized)", r.name), None, children);
        let id = group.id;
        doc.apply(|s| s.insert_group(target, group));
        doc.select(id);
        self.mask_target = false;
        Ok(format!("{count} vector layers, {paths} paths"))
    }

    fn ai_tools_window(&mut self, ctx: &egui::Context) {
        let Some(mut tools) = self.ai.editing.take() else {
            return;
        };
        let mut open = true;
        let mut close = false;
        let mut save = false;
        let mut remove = None;
        egui::Window::new("AI tools")
            .open(&mut open)
            .collapsible(false)
            .default_width(720.0)
            .show(ctx, |ui| {
                ui.label(
                    "Local programs Pixelwerk runs on the picture. Placeholders: {input} (PNG), \
                     {output} (PNG, or SVG for Vectorize), {scale}, {dir}. Quotes keep spaces \
                     together; no shell is involved.",
                );
                ui.add_space(6.0);
                egui::ScrollArea::vertical()
                    .max_height(320.0)
                    .show(ui, |ui| {
                        egui::Grid::new("ai_tools")
                            .num_columns(4)
                            .spacing([8.0, 6.0])
                            .show(ui, |ui| {
                                ui.strong("Name");
                                ui.strong("Does");
                                ui.strong("Command");
                                ui.end_row();
                                for (i, t) in tools.iter_mut().enumerate() {
                                    ui.add(
                                        egui::TextEdit::singleline(&mut t.name)
                                            .desired_width(150.0),
                                    );
                                    egui::ComboBox::from_id_salt(("ai_kind", i))
                                        .selected_text(t.kind.label())
                                        .show_ui(ui, |ui| {
                                            for k in Kind::ALL {
                                                ui.selectable_value(&mut t.kind, k, k.label());
                                            }
                                        });
                                    ui.add(
                                        egui::TextEdit::singleline(&mut t.command)
                                            .font(egui::TextStyle::Monospace)
                                            .desired_width(380.0),
                                    );
                                    if ui.small_button("×").on_hover_text("Remove").clicked() {
                                        remove = Some(i);
                                    }
                                    ui.end_row();
                                }
                            });
                    });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("+ Tool").clicked() {
                        tools.push(Tool {
                            name: "My tool".to_owned(),
                            kind: Kind::Cutout,
                            command: "program {input} {output}".to_owned(),
                        });
                    }
                    if ui
                        .button("+ Missing presets")
                        .on_hover_text("rembg, Real-ESRGAN, vtracer")
                        .clicked()
                    {
                        for p in ai::presets() {
                            if !tools.iter().any(|t| t.name == p.name) {
                                tools.push(p);
                            }
                        }
                    }
                });
                ui.add_space(4.0);
                ui.collapsing("Installing the presets", |ui| {
                    ui.label(
                        "rembg: pip install \"rembg[cli]\" – the models download on first use.",
                    );
                    ui.label(
                        "Real-ESRGAN: unpack the realesrgan-ncnn-vulkan release (runs on any GPU \
                         via Vulkan) to %LOCALAPPDATA%\\Programs\\realesrgan.",
                    );
                    ui.label(
                        "vtracer: unpack the Windows release to %LOCALAPPDATA%\\Programs\\vtracer \
                         (the crate has no command line program any more).",
                    );
                    ui.label(
                        "Programs are found on the PATH, in %LOCALAPPDATA%\\Programs\\<name>, in \
                         Python's user Scripts folder (pip install --user) and in ~/.cargo/bin; \
                         elsewhere write the full path into the command.",
                    );
                });
                if !self.ai.note.is_empty() {
                    ui.label(egui::RichText::new(&self.ai.note).weak());
                }
                ui.separator();
                ui.horizontal(|ui| {
                    save = ui.button("Save").clicked();
                    if ui.button("Close").clicked() {
                        close = true;
                    }
                });
            });
        open &= !close;
        if let Some(i) = remove {
            tools.remove(i);
        }
        if save {
            self.ai.note = match ai::save(&tools) {
                Ok(path) => format!("Saved to {}", path.display()),
                Err(err) => format!("Could not save: {err:#}"),
            };
            self.ai.tools = tools.clone();
        }
        if open {
            self.ai.editing = Some(tools);
        } else {
            self.ai.note.clear();
        }
    }
}
