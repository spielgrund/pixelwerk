//! Rahmenwerkzeuge der App: Verschieben/Transformieren (V, Strg+T) und Freistellen (C),
//! dazu die Dialoge Leinwandgröße und Bildgröße. Die Geometrie steckt in `crate::geometry`.

use std::sync::Arc;

use eframe::egui;

use super::EditorApp;
use crate::canvas::{CanvasEvents, FrameOverlay};
use crate::generators::Gradient;
use crate::geometry::{self, CropBox, FreeTransform, Grab, Part};
use crate::layers::{LayerId, LayerKind, StackState};
use crate::raster::Raster;
use crate::tools::{Point, Special};

/// Laufende Transformation einer Ebene: gerechnet wird immer vom Original aus.
pub(super) struct TransformSession {
    layer: LayerId,
    part: Part,
    original: StackState,
    selection: Option<Arc<Raster>>,
    pub(super) frame: FreeTransform,
    /// Beim Drücken: (Griff, Rahmen, Startpunkt).
    grab: Option<(Grab, FreeTransform, Point)>,
    /// Nur verschoben (innen gezogen, ohne Griffe): beim Loslassen sofort übernehmen.
    quick: bool,
}

#[derive(Default)]
pub(super) struct CropSession {
    pub(super) rect: Option<CropBox>,
    grab: Option<(Grab, CropBox, Point)>,
}

/// Umgebendes Rechteck der gewählten Ebene, zwischengespeichert pro Revision.
pub(super) type BoundsCache = Option<((u64, LayerId, Part, usize), Option<[f32; 4]>)>;

pub(super) struct CanvasSizeDialog {
    width: u32,
    height: u32,
    /// Wo das bisherige Bild bleibt: je 0 (links/oben), 1 (Mitte), 2 (rechts/unten).
    anchor: [u8; 2],
}

pub(super) struct ImageSizeDialog {
    width: u32,
    height: u32,
    keep_ratio: bool,
}

impl EditorApp {
    fn special_tool(&self) -> Option<Special> {
        self.tools[self.active_tool].special()
    }

    fn transform_part(&self) -> Part {
        if self.mask_target {
            Part::Mask
        } else {
            Part::Pixels
        }
    }

    /// Rahmen der gewählten Ebene, wenn sie sich transformieren lässt.
    fn transform_bounds(&mut self) -> Option<[f32; 4]> {
        let doc = self.doc.as_ref()?;
        let id = doc.selected()?;
        let part = self.transform_part();
        let sel_key = doc.selection().map_or(0, |s| Arc::as_ptr(s) as usize);
        let key = (doc.revision(), id, part, sel_key);
        if let Some((k, b)) = &self.bounds_cache {
            if *k == key {
                return *b;
            }
        }
        let layer = doc.state().layer(id)?;
        let bounds = geometry::can_transform(layer, part)
            .then(|| geometry::content_bounds(layer, part, doc.selection().map(|s| &**s)))
            .flatten();
        self.bounds_cache = Some((key, bounds));
        bounds
    }

    /// Strg+T: Transformation mit Griffen beginnen.
    pub(super) fn start_free_transform(&mut self) {
        if let Some(i) = self
            .tools
            .iter()
            .position(|t| t.special() == Some(Special::Transform))
        {
            self.active_tool = i;
        }
        if self.transform.is_none() {
            if let Some(mut s) = self.new_transform_session() {
                s.quick = false;
                self.transform = Some(s);
            }
        }
    }

    fn new_transform_session(&mut self) -> Option<TransformSession> {
        let bounds = self.transform_bounds();
        let part = self.transform_part();
        let doc = self.doc.as_ref()?;
        let Some(id) = doc.selected() else {
            self.status = "Select a layer to move or transform".to_owned();
            return None;
        };
        let Some(bounds) = bounds else {
            self.status = match part {
                Part::Mask => "This layer has no mask to transform".to_owned(),
                Part::Pixels => "Only image and vector layers can be moved – \
                                 or there is nothing visible to move"
                    .to_owned(),
            };
            return None;
        };
        Some(TransformSession {
            layer: id,
            part,
            original: doc.state().clone(),
            selection: doc.selection().cloned(),
            frame: FreeTransform::new(bounds),
            grab: None,
            quick: true,
        })
    }

    /// Vorschau: Original mit dem aktuellen Rahmen abbilden (kein Undo-Schritt).
    fn preview_transform(&mut self) {
        let (Some(doc), Some(t)) = (&mut self.doc, &self.transform) else {
            return;
        };
        let affine = t.frame.affine();
        doc.preview(|s, sel| {
            *s = t.original.clone();
            *sel = t.selection.clone();
            if let Some(layer) = s.layer_mut(t.layer) {
                geometry::transform_layer(layer, t.part, &affine, sel);
            }
        });
    }

    /// Transformation übernehmen – ein Undo-Schritt.
    pub(super) fn commit_transform(&mut self) {
        let Some(t) = self.transform.take() else {
            return;
        };
        let Some(doc) = &mut self.doc else { return };
        doc.preview(|s, sel| {
            *s = t.original.clone();
            *sel = t.selection.clone();
        });
        if t.frame.is_identity() {
            return;
        }
        let affine = t.frame.affine();
        doc.apply_with_selection(|s, sel| {
            if let Some(layer) = s.layer_mut(t.layer) {
                geometry::transform_layer(layer, t.part, &affine, sel);
            }
        });
        self.status = if t.quick {
            "Moved".to_owned()
        } else {
            "Transformed".to_owned()
        };
    }

    /// Transformation verwerfen.
    pub(super) fn cancel_transform(&mut self) {
        let Some(t) = self.transform.take() else {
            return;
        };
        if let Some(doc) = &mut self.doc {
            doc.preview(|s, sel| {
                *s = t.original;
                *sel = t.selection;
            });
        }
        self.status = "Transform cancelled".to_owned();
    }

    /// Eine Transformation läuft, aber Werkzeug, Ebene oder Ziel haben gewechselt → übernehmen.
    pub(super) fn settle_frames(&mut self) {
        let tool = self.special_tool();
        if let Some(t) = &self.transform {
            let selected = self.doc.as_ref().and_then(|d| d.selected());
            if tool != Some(Special::Transform)
                || selected != Some(t.layer)
                || self.transform_part() != t.part
            {
                self.commit_transform();
            }
        }
        if tool != Some(Special::Crop) {
            self.crop = CropSession::default();
        }
    }

    /// Mausereignisse für Rahmenwerkzeuge. `true`, wenn sie behandelt wurden.
    pub(super) fn frame_events(&mut self, ev: &CanvasEvents) -> bool {
        match self.special_tool() {
            Some(Special::Transform) => self.transform_events(ev),
            Some(Special::Crop) => self.crop_events(ev),
            Some(Special::Text) => self.text_events(ev),
            None => return false,
        }
        true
    }

    fn handle_radius(&self) -> f32 {
        7.0 / self.canvas.zoom()
    }

    /// Gewählte Verlaufsebene (Generator „Gradient“) mit Start- und Endpunkt in Pixeln.
    fn gradient_layer(&self) -> Option<(LayerId, [Point; 2])> {
        if self.mask_target {
            return None;
        }
        let doc = self.doc.as_ref()?;
        let id = doc.selected()?;
        let LayerKind::Generator {
            generator, values, ..
        } = &doc.state().layer(id)?.kind
        else {
            return None;
        };
        let (w, h) = doc.size();
        (generator.id() == "gradient").then(|| (id, Gradient::points(values, w, h)))
    }

    /// Start- und Endpunkt eines Verlaufs ziehen (Shift: in 45°-Schritten zum anderen Punkt).
    fn gradient_events(&mut self, ev: &CanvasEvents, id: LayerId, points: [Point; 2]) {
        let radius = self.handle_radius() * 1.5;
        if let Some(p) = ev.press {
            let d = |q: Point| ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt();
            let (d0, d1) = (d(points[0]), d(points[1]));
            self.gradient_grab = (d0.min(d1) <= radius).then_some(d1 < d0);
            if self.gradient_grab.is_none() {
                self.status = "Drag the start or end point of the gradient".to_owned();
            }
        }
        if let (Some(mut p), Some(end)) = (ev.drag, self.gradient_grab) {
            if self.modifiers.shift {
                let o = points[usize::from(!end)];
                let (dx, dy) = (p[0] - o[0], p[1] - o[1]);
                let len = (dx * dx + dy * dy).sqrt();
                let step = std::f32::consts::FRAC_PI_4;
                let a = (dy.atan2(dx) / step).round() * step;
                p = [o[0] + a.cos() * len, o[1] + a.sin() * len];
            }
            let Some(doc) = &mut self.doc else { return };
            let (w, h) = doc.size();
            let before = doc.state().clone();
            if let Some(LayerKind::Generator { values, .. }) =
                doc.state_mut().layer_mut(id).map(|l| &mut l.kind)
            {
                Gradient::set_point(values, end, p, w, h);
            }
            doc.interact(before);
        }
        if ev.release {
            self.gradient_grab = None;
        }
    }

    fn transform_events(&mut self, ev: &CanvasEvents) {
        if let Some((id, points)) = self.gradient_layer() {
            self.gradient_events(ev, id, points);
            return;
        }
        let radius = self.handle_radius();
        let constrain = self.modifiers.shift;
        if let Some(p) = ev.press {
            if self.transform.is_none() {
                self.transform = self.new_transform_session();
                if let Some(t) = &mut self.transform {
                    t.quick = t.frame.hit(p, radius) == Grab::Move;
                }
            }
            if let Some(t) = &mut self.transform {
                let grab = t.frame.hit(p, radius);
                t.grab = Some((grab, t.frame, p));
            }
        }
        if let Some(p) = ev.drag {
            let mut changed = false;
            if let Some(t) = &mut self.transform {
                if let Some((grab, start, from)) = t.grab {
                    let mut frame = start.dragged(grab, from, p, constrain);
                    if t.quick {
                        // Nur verschieben: ganze Pixel, dann geht nichts verloren
                        frame.offset = frame.offset.map(f32::round);
                    }
                    changed = frame != t.frame;
                    t.frame = frame;
                }
            }
            if changed {
                self.preview_transform();
            }
        }
        if ev.release {
            let quick = match &mut self.transform {
                Some(t) => {
                    t.grab = None;
                    t.quick
                }
                None => false,
            };
            if quick {
                self.commit_transform();
            }
        }
    }

    fn crop_events(&mut self, ev: &CanvasEvents) {
        let radius = self.handle_radius();
        let c = &mut self.crop;
        if let Some(p) = ev.press {
            let hit = c.rect.and_then(|r| r.hit(p, radius));
            c.grab = Some(match hit {
                Some(g) => (
                    g,
                    c.rect.unwrap_or(CropBox {
                        rect: [p[0], p[1], p[0], p[1]],
                    }),
                    p,
                ),
                None => (
                    Grab::Handle(1, 1),
                    CropBox {
                        rect: [p[0], p[1], p[0], p[1]],
                    },
                    p,
                ),
            });
        }
        if let (Some(p), Some((grab, start, from))) = (ev.drag, c.grab) {
            c.rect = Some(start.dragged(grab, from, p));
        }
        if ev.release {
            c.grab = None;
            if let Some(r) = c.rect {
                if geometry::crop_rect([r.rect[0], r.rect[1]], [r.rect[2], r.rect[3]]).is_none() {
                    c.rect = None;
                }
            }
        }
    }

    /// Freistellen auf das Rechteck des Freistellwerkzeugs.
    pub(super) fn apply_crop(&mut self) {
        let Some(r) = self.crop.rect.take() else {
            return;
        };
        self.crop_to(r.rect);
    }

    pub(super) fn crop_to_selection(&mut self) {
        let Some(sel) = self.doc.as_ref().and_then(|d| d.selection().cloned()) else {
            self.status = "Crop to selection needs a selection".to_owned();
            return;
        };
        if let Some([x, y, w, h]) = geometry::selection_bounds(&sel) {
            self.crop_to([x as f32, y as f32, (x + w) as f32, (y + h) as f32]);
        }
    }

    fn crop_to(&mut self, rect: [f32; 4]) {
        self.commit_transform();
        let Some(doc) = &mut self.doc else { return };
        let Some([x, y, cw, ch]) = geometry::crop_rect([rect[0], rect[1]], [rect[2], rect[3]])
        else {
            return;
        };
        doc.apply_with_selection(|s, sel| {
            geometry::resize_canvas(s, sel, cw as u32, ch as u32, [-x, -y]);
        });
        self.status = format!("Cropped to {cw} × {ch}");
    }

    /// Enter / Esc für Rahmenwerkzeuge. `true`, wenn verbraucht.
    pub(super) fn frame_key(&mut self, enter: bool) -> bool {
        if self.transform.is_some() {
            if enter {
                self.commit_transform();
            } else {
                self.cancel_transform();
            }
            return true;
        }
        if self.crop.rect.is_some() {
            if enter {
                self.apply_crop();
            } else {
                self.crop = CropSession::default();
            }
            return true;
        }
        false
    }

    /// Rahmen für die Anzeige.
    pub(super) fn frame_overlay(&mut self) -> Option<FrameOverlay> {
        match self.special_tool()? {
            Special::Transform => {
                if let Some((_, [a, b])) = self.gradient_layer() {
                    return Some(FrameOverlay {
                        handles: vec![a, b],
                        line: Some([a, b]),
                        ..Default::default()
                    });
                }
                let frame = match &self.transform {
                    Some(t) => t.frame,
                    None => FreeTransform::new(self.transform_bounds()?),
                };
                Some(FrameOverlay {
                    corners: frame.corners().to_vec(),
                    handles: frame.handles(),
                    knob: Some(frame.knob(FreeTransform::knob_dist(self.handle_radius()))),
                    ..Default::default()
                })
            }
            Special::Crop => {
                let r = self.crop.rect?;
                Some(FrameOverlay {
                    corners: r.corners().to_vec(),
                    handles: r.handles(),
                    shade: true,
                    ..Default::default()
                })
            }
            Special::Text => {
                let (_, [x0, y0, x1, y1]) = self.selected_text()?;
                Some(FrameOverlay {
                    corners: vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                    ..Default::default()
                })
            }
        }
    }

    /// Mauszeiger über dem Rahmen.
    pub(super) fn frame_cursor(&mut self, hover: Point) -> Option<egui::CursorIcon> {
        use egui::CursorIcon as C;
        let radius = self.handle_radius();
        let grab = match self.special_tool()? {
            Special::Transform => {
                if let Some((_, points)) = self.gradient_layer() {
                    let near = points.iter().any(|q| {
                        ((q[0] - hover[0]).powi(2) + (q[1] - hover[1]).powi(2)).sqrt()
                            <= radius * 1.5
                    });
                    return Some(if near { C::Grab } else { C::Default });
                }
                let frame = match &self.transform {
                    Some(t) => t.frame,
                    None => FreeTransform::new(self.transform_bounds()?),
                };
                Some(frame.hit(hover, radius))
            }
            Special::Crop => self.crop.rect.and_then(|r| r.hit(hover, radius)),
            Special::Text => {
                let inside = self
                    .selected_text()
                    .is_some_and(|(_, b)| contains(b, hover, radius));
                return Some(if inside { C::Move } else { C::Text });
            }
        };
        Some(match grab {
            Some(Grab::Move) => C::Move,
            Some(Grab::Rotate) => C::Grab,
            Some(Grab::Handle(x, y)) => match (x, y) {
                (0, _) => C::ResizeVertical,
                (_, 0) => C::ResizeHorizontal,
                (x, y) if x == y => C::ResizeNwSe,
                _ => C::ResizeNeSw,
            },
            None => C::Crosshair,
        })
    }

    /// Einstellungen im Werkzeugpanel.
    pub(super) fn frame_panel(&mut self, ui: &mut egui::Ui) {
        match self.special_tool() {
            Some(Special::Transform) => {
                if self.gradient_layer().is_some() {
                    ui.label("Gradient layer: drag the start and end point on the canvas (Shift: 45° steps).");
                    return;
                }
                let Some(t) = &mut self.transform else {
                    let keys = self.keymap.text("edit.free_transform");
                    let label = if keys.is_empty() {
                        "Free transform".to_owned()
                    } else {
                        format!("Free transform ({keys})")
                    };
                    if ui.button(label).clicked() {
                        self.start_free_transform();
                    }
                    return;
                };
                let mut f = t.frame;
                // Feste Breite: das Panel springt nicht, wenn Zahlen länger werden
                let field = egui::vec2(48.0, 18.0);
                egui::Grid::new("transform_values")
                    .num_columns(3)
                    .spacing([4.0, 4.0])
                    .show(ui, |ui| {
                        ui.label("X / Y px");
                        for v in &mut f.offset {
                            ui.add_sized(
                                field,
                                egui::DragValue::new(v).speed(1.0).fixed_decimals(1),
                            );
                        }
                        ui.end_row();
                        ui.label("W / H %");
                        for scale in &mut f.scale {
                            let mut pct = *scale * 100.0;
                            if ui
                                .add_sized(
                                    field,
                                    egui::DragValue::new(&mut pct).speed(0.5).fixed_decimals(1),
                                )
                                .changed()
                            {
                                *scale = pct / 100.0;
                            }
                        }
                        ui.end_row();
                        ui.label("Angle °");
                        let mut deg = f.angle.to_degrees();
                        if ui
                            .add_sized(
                                field,
                                egui::DragValue::new(&mut deg).speed(0.5).fixed_decimals(1),
                            )
                            .changed()
                        {
                            f.angle = deg.to_radians();
                        }
                        ui.end_row();
                    });
                ui.horizontal(|ui| {
                    if ui.button("Flip H").clicked() {
                        f.scale[0] = -f.scale[0];
                    }
                    if ui.button("Flip V").clicked() {
                        f.scale[1] = -f.scale[1];
                    }
                });
                let changed = f != t.frame;
                if changed {
                    t.frame = f;
                    t.quick = false;
                }
                let (mut apply, mut cancel) = (false, false);
                ui.horizontal(|ui| {
                    apply = ui.button("✔ Apply").on_hover_text("Enter").clicked();
                    cancel = ui.button("✖ Cancel").on_hover_text("Esc").clicked();
                });
                if changed {
                    self.preview_transform();
                }
                if apply {
                    self.commit_transform();
                } else if cancel {
                    self.cancel_transform();
                }
            }
            Some(Special::Crop) => {
                let size = self.crop.rect.and_then(|r| {
                    let r = r.rect;
                    geometry::crop_rect([r[0], r[1]], [r[2], r[3]])
                });
                if let Some([_, _, w, h]) = size {
                    ui.label(format!("{w} × {h} px"));
                }
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(size.is_some(), egui::Button::new("✔ Crop"))
                        .on_hover_text("Enter")
                        .clicked()
                    {
                        self.apply_crop();
                    }
                    if ui
                        .add_enabled(self.crop.rect.is_some(), egui::Button::new("✖ Cancel"))
                        .on_hover_text("Esc")
                        .clicked()
                    {
                        self.crop = CropSession::default();
                    }
                });
                let has_sel = self.doc.as_ref().is_some_and(|d| d.selection().is_some());
                if ui
                    .add_enabled(has_sel, egui::Button::new("Crop to selection"))
                    .clicked()
                {
                    self.crop_to_selection();
                }
            }
            Some(Special::Text) | None => {}
        }
    }

    /// Gewählte Textebene und ihr umgebendes Rechteck.
    fn selected_text(&mut self) -> Option<(LayerId, [f32; 4])> {
        if self.mask_target {
            return None;
        }
        let doc = self.doc.as_ref()?;
        let id = doc.selected()?;
        if !matches!(doc.state().layer(id)?.kind, LayerKind::Text(_)) {
            return None;
        }
        Some((id, self.transform_bounds()?))
    }

    /// Text-Werkzeug: in einen Text klicken und ziehen verschiebt ihn, anderswo klicken legt
    /// einen neuen an (und lässt ihn gleich ziehen).
    fn text_events(&mut self, ev: &CanvasEvents) {
        if let Some(p) = ev.press {
            let radius = self.handle_radius();
            let hit = self
                .selected_text()
                .filter(|(_, b)| contains(*b, p, radius));
            let id = match hit {
                Some((id, _)) => id,
                None => {
                    let Some(doc) = &mut self.doc else { return };
                    let id = super::add_text_layer(doc, p, self.tool_state.color);
                    doc.select(id);
                    self.mask_target = false;
                    self.status = "New text layer – type in the Properties panel".to_owned();
                    id
                }
            };
            self.text_drag = Some((id, p));
        }
        if let (Some(p), Some((id, last))) = (ev.drag, &mut self.text_drag) {
            let (dx, dy) = (p[0] - last[0], p[1] - last[1]);
            *last = p;
            let id = *id;
            let Some(doc) = &mut self.doc else { return };
            let before = doc.state().clone();
            if let Some(LayerKind::Text(t)) = doc.state_mut().layer_mut(id).map(|l| &mut l.kind) {
                t.translate(dx, dy);
                doc.interact(before);
            }
        }
        if ev.release {
            self.text_drag = None;
            if let Some(doc) = &mut self.doc {
                doc.finish_interaction();
            }
        }
    }

    // --- Leinwandgröße und Bildgröße ------------------------------------------------------

    pub(super) fn open_canvas_size(&mut self) {
        if let Some(doc) = &self.doc {
            let (width, height) = doc.size();
            self.canvas_size_dialog = Some(CanvasSizeDialog {
                width,
                height,
                anchor: [1, 1],
            });
        }
    }

    pub(super) fn open_image_size(&mut self) {
        if let Some(doc) = &self.doc {
            let (width, height) = doc.size();
            self.image_size_dialog = Some(ImageSizeDialog {
                width,
                height,
                keep_ratio: true,
            });
        }
    }

    pub(super) fn canvas_size_window(&mut self, ctx: &egui::Context) {
        let (Some(d), Some(doc)) = (&mut self.canvas_size_dialog, &self.doc) else {
            return;
        };
        let (old_w, old_h) = doc.size();
        let (mut open, mut ok) = (true, false);
        egui::Window::new("Canvas size")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.weak(format!("Current: {old_w} × {old_h} px"));
                egui::Grid::new("canvas_size")
                    .num_columns(2)
                    .show(ui, |ui| {
                        ui.label("Width");
                        ui.add(
                            egui::DragValue::new(&mut d.width)
                                .range(1..=16384)
                                .suffix(" px"),
                        );
                        ui.end_row();
                        ui.label("Height");
                        ui.add(
                            egui::DragValue::new(&mut d.height)
                                .range(1..=16384)
                                .suffix(" px"),
                        );
                        ui.end_row();
                        ui.label("Anchor");
                        egui::Grid::new("anchor")
                            .spacing([2.0, 2.0])
                            .show(ui, |ui| {
                                for y in 0..3u8 {
                                    for x in 0..3u8 {
                                        let on = d.anchor == [x, y];
                                        let b = egui::Button::new(if on { "■" } else { " " })
                                            .selected(on)
                                            .min_size(egui::vec2(22.0, 22.0));
                                        if ui.add(b).clicked() {
                                            d.anchor = [x, y];
                                        }
                                    }
                                    ui.end_row();
                                }
                            });
                        ui.end_row();
                    });
                ui.weak("New area is transparent (masks: white)");
                ok = ui.button("OK").clicked();
            });
        if ok {
            let (w, h, [ax, ay]) = (d.width, d.height, d.anchor);
            self.canvas_size_dialog = None;
            self.commit_transform();
            let offset = |new: u32, old: u32, a: u8| (new as i64 - old as i64) * a as i64 / 2;
            if let Some(doc) = &mut self.doc {
                doc.apply_with_selection(|s, sel| {
                    let o = [offset(w, old_w, ax), offset(h, old_h, ay)];
                    geometry::resize_canvas(s, sel, w, h, o);
                });
            }
            self.status = format!("Canvas size {w} × {h}");
        } else if !open {
            self.canvas_size_dialog = None;
        }
    }

    pub(super) fn image_size_window(&mut self, ctx: &egui::Context) {
        let (Some(d), Some(doc)) = (&mut self.image_size_dialog, &self.doc) else {
            return;
        };
        let (old_w, old_h) = doc.size();
        let ratio = old_w as f64 / old_h as f64;
        let (mut open, mut ok) = (true, false);
        egui::Window::new("Image size")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.weak(format!("Current: {old_w} × {old_h} px"));
                egui::Grid::new("image_size").num_columns(2).show(ui, |ui| {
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
                        d.height = ((d.width as f64 / ratio).round() as u32).max(1);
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
                        d.width = ((d.height as f64 * ratio).round() as u32).max(1);
                    }
                    ui.end_row();
                    ui.label("Percent");
                    let mut pct = d.width as f64 / old_w as f64 * 100.0;
                    if ui
                        .add(
                            egui::DragValue::new(&mut pct)
                                .range(1.0..=1000.0)
                                .fixed_decimals(1)
                                .suffix(" %"),
                        )
                        .changed()
                    {
                        d.width = ((old_w as f64 * pct / 100.0).round() as u32).max(1);
                        d.height = ((old_h as f64 * pct / 100.0).round() as u32).max(1);
                    }
                    ui.end_row();
                });
                ui.checkbox(&mut d.keep_ratio, "Keep proportions");
                ui.weak("Scales pixel layers, masks, the selection and vector paths");
                ok = ui.button("OK").clicked();
            });
        if ok {
            let (w, h) = (d.width, d.height);
            self.image_size_dialog = None;
            self.commit_transform();
            if let Some(doc) = &mut self.doc {
                doc.apply_with_selection(|s, sel| geometry::resize_image(s, sel, w, h));
            }
            self.status = format!("Image size {w} × {h}");
        } else if !open {
            self.image_size_dialog = None;
        }
    }
}

/// Liegt `p` im Rechteck (x0, y0, x1, y1), mit `margin` Spielraum?
fn contains(b: [f32; 4], p: Point, margin: f32) -> bool {
    p[0] >= b[0] - margin && p[0] <= b[2] + margin && p[1] >= b[1] - margin && p[1] <= b[3] + margin
}
