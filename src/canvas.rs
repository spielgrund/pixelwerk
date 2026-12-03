//! Zeichenfläche: zeigt das Bild als GPU-Textur, kümmert sich um Zoom/Pan
//! und übersetzt Mausereignisse in Bildkoordinaten.
//!
//! Bedienung:
//! - Mausrad: Zoom um den Cursor
//! - Mittlere Maustaste oder Leertaste + linke Maustaste: Verschieben
//! - Linke Maustaste: aktives Werkzeug

use eframe::egui::{
    self, Color32, PointerButton, Pos2, Rect, Sense, Stroke, TextureHandle, TextureOptions, Vec2,
};
use image::RgbaImage;

use crate::raster::Region;
use crate::tools::Point;

/// Reinzoomen: scharfe Pixel (NEAREST). Rauszoomen: linear mit Mipmaps – mit NEAREST fielen
/// bei z. B. 97 % einzelne Zeilen und Spalten weg, weiche Kanten bekämen Stufen.
const TEXTURE_OPTIONS: TextureOptions = TextureOptions {
    magnification: egui::TextureFilter::Nearest,
    minification: egui::TextureFilter::Linear,
    wrap_mode: egui::TextureWrapMode::ClampToEdge,
    mipmap_mode: Some(egui::TextureFilter::Linear),
};

const MIN_ZOOM: f32 = 0.02;
/// Feste Zoomstufen (Strg+Plus/Minus, Statusleiste).
pub const ZOOM_STEPS: [f32; 15] = [
    0.0625,
    0.125,
    0.25,
    1.0 / 3.0,
    0.5,
    2.0 / 3.0,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    8.0,
    16.0,
    32.0,
];
const MAX_ZOOM: f32 = 64.0;

/// Ein Bild als GPU-Textur; lädt nur geänderte Bereiche hoch, wenn möglich.
struct GpuImage {
    name: &'static str,
    texture: Option<TextureHandle>,
    key: Option<u64>,
    size: Option<[usize; 2]>,
}

impl GpuImage {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            texture: None,
            key: None,
            size: None,
        }
    }

    /// Gibt zurück, ob sich die Größe geändert hat.
    fn sync(
        &mut self,
        ctx: &egui::Context,
        image: &RgbaImage,
        key: u64,
        partial: Option<(u64, Region)>,
    ) -> bool {
        if self.key == Some(key) && self.texture.is_some() {
            return false;
        }
        let size = [image.width() as usize, image.height() as usize];
        // Nur ein Teil hat sich seit der hochgeladenen Version geändert → nur den hochladen
        if let (Some(tex), Some((from, r))) = (&mut self.texture, partial) {
            if self.key == Some(from) && self.size == Some(size) {
                let part = image::imageops::crop_imm(image, r.x, r.y, r.w, r.h).to_image();
                let part = egui::ColorImage::from_rgba_unmultiplied(
                    [r.w as usize, r.h as usize],
                    part.as_raw(),
                );
                tex.set_partial([r.x as usize, r.y as usize], part, TEXTURE_OPTIONS);
                self.key = Some(key);
                return false;
            }
        }
        let color_image = egui::ColorImage::from_rgba_unmultiplied(size, image.as_raw());
        match &mut self.texture {
            Some(tex) => tex.set(color_image, TEXTURE_OPTIONS),
            None => self.texture = Some(ctx.load_texture(self.name, color_image, TEXTURE_OPTIONS)),
        }
        self.key = Some(key);
        let resized = self.size != Some(size);
        self.size = Some(size);
        resized
    }
}

/// Ein zweites Bild über dem ersten (z. B. die rote Masken-Anzeige).
pub struct Overlay<'a> {
    pub image: &'a RgbaImage,
    pub key: u64,
    pub partial: Option<(u64, Region)>,
}

/// Pfade der gewählten Vektorebene, in Bildkoordinaten.
#[derive(Default)]
pub struct VectorOverlay {
    /// Linienzüge (geschlossen?).
    pub paths: Vec<(Vec<Point>, bool)>,
    /// Ankerpunkte (nur mit einem Vektorwerkzeug).
    pub anchors: Vec<Point>,
    /// Griffe: (Anker, Griff).
    pub handles: Vec<[Point; 2]>,
    /// Hervorgehobener Anker.
    pub focus: Option<Point>,
}

/// Rahmen mit Griffen (Transformieren, Freistellen), in Bildkoordinaten.
#[derive(Default)]
pub struct FrameOverlay {
    /// Ecken im Uhrzeigersinn ab oben links (leer: kein Rahmen).
    pub corners: Vec<Point>,
    pub handles: Vec<Point>,
    /// Außerhalb abdunkeln (Freistellen).
    pub shade: bool,
    /// Dreh-Griff: (Kantenmitte, Griff).
    pub knob: Option<[Point; 2]>,
    /// Linie, z. B. vom Start- zum Endpunkt eines Verlaufs.
    pub line: Option<[Point; 2]>,
}

/// Was die Zeichenfläche zeigen soll.
pub struct CanvasView<'a> {
    pub image: &'a RgbaImage,
    /// Muss sich ändern, sobald sich der Bildinhalt ändert.
    pub key: u64,
    /// (vorheriger Key, Bereich): seit dem vorherigen Key hat sich nur dieser Bereich geändert.
    pub partial: Option<(u64, Region)>,
    pub overlay: Option<Overlay<'a>>,
    /// Kontur eines Werkzeugs beim Ziehen in Bildkoordinaten (Punkte, geschlossen?).
    pub outline: Option<(Vec<Point>, bool)>,
    /// Rand der Auswahl als Segmente in Bildkoordinaten („Ameisenlinie“).
    pub ants: Option<&'a [[Point; 2]]>,
    /// Pfade der gewählten Vektorebene.
    pub vector: Option<VectorOverlay>,
    /// Rahmen zum Transformieren oder Freistellen.
    pub frame: Option<FrameOverlay>,
    /// Kreis-Cursor in Bildpixeln.
    pub brush: Option<f32>,
}

pub struct Canvas {
    image: GpuImage,
    overlay: GpuImage,
    zoom: f32,
    pan: Vec2,
    fit_pending: bool,
    stroke_active: bool,
}

/// Was in diesem Frame mit der linken Maustaste passiert ist.
#[derive(Default)]
pub struct CanvasEvents {
    pub hover: Option<Point>,
    pub press: Option<Point>,
    pub drag: Option<Point>,
    pub release: bool,
}

impl Default for Canvas {
    fn default() -> Self {
        Self {
            image: GpuImage::new("canvas"),
            overlay: GpuImage::new("canvas_overlay"),
            zoom: 1.0,
            pan: Vec2::ZERO,
            fit_pending: true,
            stroke_active: false,
        }
    }
}

impl Canvas {
    pub fn zoom(&self) -> f32 {
        self.zoom
    }

    /// Beim nächsten Frame Bild in die Ansicht einpassen.
    pub fn request_fit(&mut self) {
        self.fit_pending = true;
    }

    /// Zoom und Verschiebung (zum Merken pro Dokument).
    pub fn view(&self) -> (f32, Vec2) {
        (self.zoom, self.pan)
    }

    pub fn set_view(&mut self, (zoom, pan): (f32, Vec2)) {
        self.zoom = zoom;
        self.pan = pan;
        self.fit_pending = false;
    }

    pub fn set_zoom(&mut self, zoom: f32) {
        self.zoom = zoom.clamp(MIN_ZOOM, MAX_ZOOM);
    }

    /// Zur nächsten festen Stufe (z. B. 67 % → 100 % → 150 %).
    pub fn step_zoom(&mut self, up: bool) {
        let next = if up {
            ZOOM_STEPS.iter().find(|&&z| z > self.zoom * 1.001)
        } else {
            ZOOM_STEPS.iter().rev().find(|&&z| z < self.zoom / 1.001)
        };
        if let Some(&z) = next {
            self.set_zoom(z);
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, view: CanvasView) -> CanvasEvents {
        let image = view.image;
        // Größe geändert (Drehen, Undo, neues Bild) → neu einpassen.
        if self.image.sync(ui.ctx(), image, view.key, view.partial) {
            self.fit_pending = true;
        }
        if let Some(o) = &view.overlay {
            self.overlay.sync(ui.ctx(), o.image, o.key, o.partial);
        }

        let (response, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let area = response.rect;
        let img_size = Vec2::new(image.width() as f32, image.height() as f32);

        if self.fit_pending && area.width() > 0.0 {
            let fit = (area.width() / img_size.x).min(area.height() / img_size.y) * 0.95;
            self.set_zoom(fit.min(1.0));
            self.pan = Vec2::ZERO;
            self.fit_pending = false;
        }

        // --- Zoom um den Mauszeiger -------------------------------------------
        if let Some(hover) = response.hover_pos() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                let old = self.zoom;
                self.set_zoom(old * (scroll * 0.0025).exp());
                let old_min = area.center() + self.pan - img_size * old / 2.0;
                let img_point = (hover - old_min) / old;
                let new_min = hover - img_point * self.zoom;
                self.pan = new_min + img_size * self.zoom / 2.0 - area.center();
            }
        }

        // --- Pan ----------------------------------------------------------------
        let space = ui.input(|i| i.key_down(egui::Key::Space));
        let panning = response.dragged_by(PointerButton::Middle)
            || (space && response.dragged_by(PointerButton::Primary));
        if panning {
            self.pan += response.drag_delta();
        }

        // --- Zeichnen -----------------------------------------------------------
        let rect = Rect::from_center_size(area.center() + self.pan, img_size * self.zoom);
        painter.rect_filled(area, 0.0, ui.visuals().extreme_bg_color);
        draw_checkerboard(&painter, rect.intersect(area));
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        if let Some(tex) = &self.image.texture {
            painter.image(tex.id(), rect, uv, Color32::WHITE);
        }
        if let (Some(_), Some(tex)) = (&view.overlay, &self.overlay.texture) {
            painter.image(tex.id(), rect, uv, Color32::WHITE);
        }
        painter.rect_stroke(
            rect,
            0.0,
            Stroke::new(1.0_f32, ui.visuals().widgets.noninteractive.bg_stroke.color),
        );

        // --- Mausereignisse in Bildkoordinaten ---------------------------------
        let zoom = self.zoom;
        let to_image = move |p: Pos2| -> Point {
            let v = (p - rect.min) / zoom;
            [v.x, v.y]
        };

        let mut events = CanvasEvents {
            hover: response.hover_pos().map(to_image),
            ..Default::default()
        };

        let (pressed, down, released, pointer) = ui.input(|i| {
            (
                i.pointer.primary_pressed(),
                i.pointer.primary_down(),
                i.pointer.primary_released(),
                i.pointer.interact_pos(),
            )
        });

        if !space {
            if pressed && response.hovered() {
                if let Some(p) = pointer {
                    events.press = Some(to_image(p));
                    self.stroke_active = true;
                }
            } else if self.stroke_active && down {
                if let Some(p) = pointer {
                    events.drag = Some(to_image(p));
                }
            }
        }
        if self.stroke_active && (released || !down) {
            events.release = true;
            self.stroke_active = false;
        }

        // --- Ameisenlinie der Auswahl -------------------------------------------
        if let Some(segments) = view.ants {
            draw_ants(ui, &painter, area, rect.min, zoom, segments);
        }

        // --- Pfade der Vektorebene ----------------------------------------------
        if let Some(v) = &view.vector {
            draw_vector(&painter, rect.min, zoom, v);
        }

        // --- Rahmen mit Griffen ------------------------------------------------
        if let Some(f) = &view.frame {
            draw_frame(&painter, rect, zoom, f);
        }

        // --- Kontur beim Ziehen -------------------------------------------------
        if let Some((points, closed)) = &view.outline {
            let screen: Vec<Pos2> = points
                .iter()
                .map(|p| rect.min + Vec2::new(p[0], p[1]) * zoom)
                .collect();
            for (width, color) in [(3.0_f32, Color32::BLACK), (1.0_f32, Color32::WHITE)] {
                let stroke = Stroke::new(width, color);
                if *closed {
                    painter.add(egui::Shape::closed_line(screen.clone(), stroke));
                } else {
                    painter.add(egui::Shape::line(screen.clone(), stroke));
                }
            }
        }

        // --- Pinsel-Cursor ------------------------------------------------------
        if let (Some(d), Some(hover)) = (view.brush, response.hover_pos()) {
            let r = (d * self.zoom / 2.0).max(1.0);
            painter.circle_stroke(hover, r + 1.0, Stroke::new(1.0_f32, Color32::BLACK));
            painter.circle_stroke(hover, r, Stroke::new(1.0_f32, Color32::WHITE));
        }

        events
    }
}

/// Rahmen mit Griffen; beim Freistellen wird außerhalb abgedunkelt.
fn draw_frame(painter: &egui::Painter, image: Rect, zoom: f32, f: &FrameOverlay) {
    let at = |p: &Point| image.min + Vec2::new(p[0], p[1]) * zoom;
    let screen: Vec<Pos2> = f.corners.iter().map(at).collect();
    if f.shade && !screen.is_empty() {
        let inner = Rect::from_points(&screen);
        let shade = Color32::from_black_alpha(140);
        let outer = image.union(inner);
        for r in [
            Rect::from_min_max(outer.min, Pos2::new(outer.max.x, inner.min.y)),
            Rect::from_min_max(Pos2::new(outer.min.x, inner.max.y), outer.max),
            Rect::from_min_max(
                Pos2::new(outer.min.x, inner.min.y),
                Pos2::new(inner.min.x, inner.max.y),
            ),
            Rect::from_min_max(
                Pos2::new(inner.max.x, inner.min.y),
                Pos2::new(outer.max.x, inner.max.y),
            ),
        ] {
            painter.rect_filled(r.intersect(image), 0.0, shade);
        }
    }
    for (width, color) in [
        (3.0_f32, Color32::from_black_alpha(160)),
        (1.0, Color32::WHITE),
    ] {
        let stroke = Stroke::new(width, color);
        if !screen.is_empty() {
            painter.add(egui::Shape::closed_line(screen.clone(), stroke));
        }
        for [a, b] in f.line.iter().chain(f.knob.iter()) {
            painter.line_segment([at(a), at(b)], stroke);
        }
    }
    if let Some([_, k]) = &f.knob {
        painter.circle(
            at(k),
            5.0,
            Color32::WHITE,
            Stroke::new(1.0_f32, Color32::BLACK),
        );
    }
    for h in &f.handles {
        let r = Rect::from_center_size(at(h), Vec2::splat(8.0));
        painter.rect(r, 0.0, Color32::WHITE, Stroke::new(1.0_f32, Color32::BLACK));
    }
}

/// Pfade, Griffe und Ankerpunkte zeichnen.
fn draw_vector(painter: &egui::Painter, origin: Pos2, zoom: f32, v: &VectorOverlay) {
    let at = |p: &Point| origin + Vec2::new(p[0], p[1]) * zoom;
    let path_color = Color32::from_rgb(60, 170, 255);
    for (points, closed) in &v.paths {
        let screen: Vec<Pos2> = points.iter().map(at).collect();
        for (width, color) in [(3.0_f32, Color32::from_black_alpha(160)), (1.0, path_color)] {
            let stroke = Stroke::new(width, color);
            painter.add(if *closed {
                egui::Shape::closed_line(screen.clone(), stroke)
            } else {
                egui::Shape::line(screen.clone(), stroke)
            });
        }
    }
    for [a, h] in &v.handles {
        let (a, h) = (at(a), at(h));
        painter.line_segment([a, h], Stroke::new(1.0_f32, path_color));
        painter.circle(h, 3.5, Color32::WHITE, Stroke::new(1.0_f32, path_color));
    }
    for p in &v.anchors {
        let r = Rect::from_center_size(at(p), Vec2::splat(7.0));
        painter.rect(r, 0.0, Color32::WHITE, Stroke::new(1.0_f32, path_color));
    }
    if let Some(f) = &v.focus {
        let r = Rect::from_center_size(at(f), Vec2::splat(8.0));
        painter.rect(r, 0.0, path_color, Stroke::new(1.0_f32, Color32::WHITE));
    }
}

/// Ab so vielen Segmenten wird die Linie nicht mehr gestrichelt (zu viele Formen).
const MAX_DASHED_SEGMENTS: usize = 20_000;

/// Schwarz-weiß gestrichelter Auswahlrand, der langsam wandert.
fn draw_ants(
    ui: &egui::Ui,
    painter: &egui::Painter,
    area: Rect,
    origin: Pos2,
    zoom: f32,
    segments: &[[Point; 2]],
) {
    let time = ui.input(|i| i.time);
    let offset = ((time * 12.0) % 8.0) as f32;
    let visible = area.expand(2.0);
    let screen: Vec<[Pos2; 2]> = segments
        .iter()
        .map(|s| s.map(|p| origin + Vec2::new(p[0], p[1]) * zoom))
        .filter(|[a, b]| visible.intersects(Rect::from_two_pos(*a, *b)))
        .collect();
    let black = Stroke::new(1.0_f32, Color32::BLACK);
    let white = Stroke::new(1.0_f32, Color32::WHITE);
    let mut shapes = Vec::with_capacity(screen.len() * 2);
    for [a, b] in &screen {
        shapes.push(egui::Shape::line_segment([*a, *b], black));
    }
    if screen.len() <= MAX_DASHED_SEGMENTS {
        for [a, b] in &screen {
            // Phase aus der Position, damit die Striche über Segmentgrenzen weiterlaufen
            let phase = (a.x + a.y + offset).rem_euclid(8.0);
            egui::Shape::dashed_line_many_with_offset(
                &[*a, *b],
                white,
                &[4.0],
                &[4.0],
                phase,
                &mut shapes,
            );
        }
    }
    painter.extend(shapes);
    ui.ctx()
        .request_repaint_after(std::time::Duration::from_millis(120));
}

/// Schachbrettmuster, damit Transparenz sichtbar ist.
fn draw_checkerboard(painter: &egui::Painter, rect: Rect) {
    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return;
    }
    painter.rect_filled(rect, 0.0, Color32::from_gray(200));
    let cell = 10.0;
    let cols = (rect.width() / cell).ceil() as i32;
    let rows = (rect.height() / cell).ceil() as i32;
    // Bei riesigen Flächen auf einfache Füllung zurückfallen.
    if cols * rows > 40_000 {
        return;
    }
    for y in 0..rows {
        for x in 0..cols {
            if (x + y) % 2 == 0 {
                continue;
            }
            let min = rect.min + Vec2::new(x as f32 * cell, y as f32 * cell);
            let cell_rect = Rect::from_min_size(min, Vec2::splat(cell)).intersect(rect);
            painter.rect_filled(cell_rect, 0.0, Color32::from_gray(160));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zoom_steps_from_odd_values() {
        let mut c = Canvas::default();
        c.set_zoom(0.97);
        c.step_zoom(true);
        assert_eq!(c.zoom(), 1.0);
        c.set_zoom(0.97);
        c.step_zoom(false);
        assert!((c.zoom() - 2.0 / 3.0).abs() < 1e-6);
        c.set_zoom(32.0);
        c.step_zoom(true);
        assert_eq!(c.zoom(), 32.0, "stays at the largest step");
    }
}
