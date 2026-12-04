//! Geometrie: Leinwandgröße, Bildgröße, Freistellen und das Verschieben, Skalieren und
//! Drehen von Ebenen (affine Abbildung, bilinear abgetastet).
//!
//! Alle Bildebenen und Masken sind so groß wie die Leinwand. Was beim Verschieben über den
//! Rand wandert, ist nach dem Übernehmen weg – innerhalb einer laufenden Transformation
//! wird aber immer vom Original aus gerechnet, es geht also nichts verloren.

use std::sync::Arc;

use rayon::prelude::*;

use crate::layers::{Layer, LayerKind, StackState};
use crate::mask::gray_raster;
use crate::raster::{rebuild, Raster, Sample};
use crate::tools::Point;

// --- Affine Abbildung ----------------------------------------------------------------

/// `x' = a·x + b·y + c`, `y' = d·x + e·y + f`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine(pub [f32; 6]);

impl Affine {
    pub fn translate(dx: f32, dy: f32) -> Self {
        Affine([1.0, 0.0, dx, 0.0, 1.0, dy])
    }

    pub fn scale(sx: f32, sy: f32) -> Self {
        Affine([sx, 0.0, 0.0, 0.0, sy, 0.0])
    }

    /// Im Uhrzeigersinn (y zeigt nach unten), Winkel im Bogenmaß.
    pub fn rotate(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Affine([c, -s, 0.0, s, c, 0.0])
    }

    /// Erst `self`, dann `next`.
    pub fn then(self, next: Affine) -> Affine {
        let [a, b, c, d, e, f] = self.0;
        let [na, nb, nc, nd, ne, nf] = next.0;
        Affine([
            na * a + nb * d,
            na * b + nb * e,
            na * c + nb * f + nc,
            nd * a + ne * d,
            nd * b + ne * e,
            nd * c + ne * f + nf,
        ])
    }

    pub fn apply(&self, [x, y]: Point) -> Point {
        let [a, b, c, d, e, f] = self.0;
        [a * x + b * y + c, d * x + e * y + f]
    }

    /// Flächenfaktor (negativ: gespiegelt).
    pub fn det(&self) -> f32 {
        self.0[0] * self.0[4] - self.0[1] * self.0[3]
    }

    pub fn inverse(&self) -> Option<Affine> {
        let det = self.det();
        if det.abs() < 1e-9 {
            return None;
        }
        let [a, b, c, d, e, f] = self.0;
        let (ia, ib, id, ie) = (e / det, -b / det, -d / det, a / det);
        Some(Affine([
            ia,
            ib,
            -(ia * c + ib * f),
            id,
            ie,
            -(id * c + ie * f),
        ]))
    }

    /// Reine Verschiebung um ganze Pixel? Dann geht beim Abtasten nichts verloren.
    pub fn whole_pixel_shift(&self) -> Option<[i64; 2]> {
        let [a, b, c, d, e, f] = self.0;
        let near = |v: f32, t: f32| (v - t).abs() < 1e-4;
        (near(a, 1.0) && near(b, 0.0) && near(d, 0.0) && near(e, 1.0))
            .then(|| [c.round(), f.round()])
            .filter(|[x, y]| near(c, *x) && near(f, *y))
            .map(|[x, y]| [x as i64, y as i64])
    }
}

// --- Abtasten --------------------------------------------------------------------------

/// Was außerhalb des Quellbildes liegt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Edge {
    /// Randpixel fortsetzen (Bildgröße ändern).
    Clamp,
    /// Diese Farbe (gespeicherte Werte, nicht vormultipliziert), z. B. transparent.
    Fill([f32; 4]),
}

/// Bild `src` mit `t` (Quelle → Ziel) in ein neues Bild der Größe `w`×`h` abbilden.
/// Bilinear und mit vormultiplizierter Deckkraft (keine dunklen Säume); beim Verkleinern
/// werden mehrere Punkte pro Pixel gemittelt.
pub fn transform_raster(src: &Raster, t: &Affine, w: u32, h: u32, edge: Edge) -> Raster {
    let inv = t.inverse().unwrap_or(Affine::scale(0.0, 0.0));
    let (sw, sh) = src.dimensions();
    let d = t.det();
    match src {
        Raster::U8(img) => {
            let out = transform_samples((img.as_raw(), sw, sh, &inv, d, w, h, edge));
            Raster::U8(rebuild(w, h, out))
        }
        Raster::U16(img) => {
            let out = transform_samples((img.as_raw(), sw, sh, &inv, d, w, h, edge));
            Raster::U16(rebuild(w, h, out))
        }
        Raster::F32(img) => {
            let out = transform_samples((img.as_raw(), sw, sh, &inv, d, w, h, edge));
            Raster::F32(rebuild(w, h, out))
        }
    }
}

type Job<'a, S> = (&'a [S], u32, u32, &'a Affine, f32, u32, u32, Edge);

fn transform_samples<S: Sample>((data, sw, sh, inv, det, w, h, edge): Job<S>) -> Vec<S> {
    // Verkleinern: n×n Punkte pro Zielpixel
    let n = if det.abs() > 0.0 && det.abs() < 0.5 {
        ((1.0 / det.abs().sqrt()).ceil() as usize).min(6)
    } else {
        1
    };
    let fill = match edge {
        Edge::Fill(c) => Some([c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]]),
        Edge::Clamp => None,
    };
    let texel = |x: i64, y: i64| -> [f32; 4] {
        let (x, y) = match fill {
            Some(c) if x < 0 || y < 0 || x >= sw as i64 || y >= sh as i64 => return c,
            _ => (
                x.clamp(0, sw as i64 - 1) as usize,
                y.clamp(0, sh as i64 - 1) as usize,
            ),
        };
        let i = (y * sw as usize + x) * 4;
        let a = data[i + 3].to_f32();
        [
            data[i].to_f32() * a,
            data[i + 1].to_f32() * a,
            data[i + 2].to_f32() * a,
            a,
        ]
    };
    let sample = |p: Point| -> [f32; 4] {
        let (x, y) = (p[0] - 0.5, p[1] - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (p00, p10) = (texel(x0, y0), texel(x0 + 1, y0));
        let (p01, p11) = (texel(x0, y0 + 1), texel(x0 + 1, y0 + 1));
        let mut out = [0.0; 4];
        for c in 0..4 {
            let top = p00[c] + (p10[c] - p00[c]) * fx;
            let bottom = p01[c] + (p11[c] - p01[c]) * fx;
            out[c] = top + (bottom - top) * fy;
        }
        out
    };
    let mut out = vec![S::from_f32(0.0); (w * h * 4) as usize];
    if sw == 0 || sh == 0 {
        return out;
    }
    out.par_chunks_mut((w * 4).max(1) as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w as usize {
                let mut acc = [0.0; 4];
                for sy in 0..n {
                    for sx in 0..n {
                        let px = x as f32 + (sx as f32 + 0.5) / n as f32;
                        let py = y as f32 + (sy as f32 + 0.5) / n as f32;
                        let v = sample(inv.apply([px, py]));
                        for c in 0..4 {
                            acc[c] += v[c];
                        }
                    }
                }
                let k = 1.0 / (n * n) as f32;
                let a = acc[3] * k;
                let un = if a > 1e-6 { k / a } else { 0.0 };
                let px = &mut row[x * 4..x * 4 + 4];
                for c in 0..3 {
                    px[c] = S::from_f32(acc[c] * un);
                }
                px[3] = S::from_f32(a);
            }
        });
    out
}

/// Bild um ganze Pixel verschieben (verlustfrei); frei werdende Fläche bekommt `fill`.
fn shift_raster(src: &Raster, [dx, dy]: [i64; 2], fill: [f32; 4]) -> Raster {
    let (w, h) = src.dimensions();
    let mut out = Raster::filled(w, h, src.depth(), fill);
    out.paste_at(src, dx, dy);
    out
}

/// Abbilden – verlustfrei, wenn es nur eine Verschiebung um ganze Pixel ist.
fn map_raster_by(src: &Raster, t: &Affine, fill: [f32; 4]) -> Raster {
    let (w, h) = src.dimensions();
    match t.whole_pixel_shift() {
        Some(d) => shift_raster(src, d, fill),
        None => transform_raster(src, t, w, h, Edge::Fill(fill)),
    }
}

// --- Leinwand ----------------------------------------------------------------------------

/// Leinwand auf `w`×`h` ändern; `offset`: wo die linke obere Ecke des bisherigen Bildes
/// landet (negativ: abgeschnitten – so funktioniert auch das Freistellen). Neue Fläche ist
/// in Bildebenen transparent, in Masken weiß, in der Auswahl nicht ausgewählt.
pub fn resize_canvas(
    s: &mut StackState,
    selection: &mut Option<Arc<Raster>>,
    w: u32,
    h: u32,
    offset: [i64; 2],
) {
    let (w, h) = (w.max(1), h.max(1));
    let [dx, dy] = offset;
    let place = |src: &Raster, fill: [f32; 4]| {
        let mut out = Raster::filled(w, h, src.depth(), fill);
        out.paste_at(src, dx, dy);
        out
    };
    s.for_each_mut(|layer| {
        if let LayerKind::Image(r) = &mut layer.kind {
            *r = Arc::new(place(r, [0.0; 4]));
        }
        if let LayerKind::Vector(shape) = &mut layer.kind {
            shape.map_points(|[x, y]| [x + dx as f32, y + dy as f32]);
        }
        if let LayerKind::Text(text) = &mut layer.kind {
            text.translate(dx as f32, dy as f32);
        }
        if let Some(m) = &mut layer.mask {
            let mut map = gray_raster(w, h, 1.0);
            map.paste_at(&m.map, dx, dy);
            m.map = Arc::new(map);
        }
    });
    if let Some(sel) = selection {
        let mut out = gray_raster(w, h, 0.0);
        out.paste_at(sel, dx, dy);
        *selection = (!crate::selection::is_empty(&out)).then(|| Arc::new(out));
    }
    s.width = w;
    s.height = h;
}

/// Ganzes Bild auf `w`×`h` skalieren: Bildebenen, Masken, Auswahl und Vektorpfade.
pub fn resize_image(s: &mut StackState, selection: &mut Option<Arc<Raster>>, w: u32, h: u32) {
    let (w, h) = (w.max(1), h.max(1));
    let (sx, sy) = (w as f32 / s.width as f32, h as f32 / s.height as f32);
    let t = Affine::scale(sx, sy);
    let scale = |r: &Raster| transform_raster(r, &t, w, h, Edge::Clamp);
    s.for_each_mut(|layer| {
        if let LayerKind::Image(r) = &mut layer.kind {
            *r = Arc::new(scale(r));
        }
        if let LayerKind::Vector(shape) = &mut layer.kind {
            shape.map_points(|p| t.apply(p));
        }
        if let LayerKind::Text(text) = &mut layer.kind {
            text.then(t.0);
        }
        if let Some(m) = &mut layer.mask {
            m.map = Arc::new(scale(&m.map));
        }
    });
    if let Some(sel) = selection {
        *sel = Arc::new(scale(sel));
    }
    s.width = w;
    s.height = h;
}

/// Größte Leinwand, die Freistellen erzeugen darf.
pub const MAX_CANVAS: i64 = 16384;

/// Ganzzahliges Rechteck (x, y, Breite, Höhe) aus zwei Ecken. Darf über die Leinwand
/// hinausgehen – dann wird sie beim Freistellen größer.
pub fn crop_rect(a: Point, b: Point) -> Option<[i64; 4]> {
    let r = |v: f32| v.round() as i64;
    let (x0, x1) = (r(a[0].min(b[0])), r(a[0].max(b[0])));
    let (y0, y1) = (r(a[1].min(b[1])), r(a[1].max(b[1])));
    let (w, h) = ((x1 - x0).min(MAX_CANVAS), (y1 - y0).min(MAX_CANVAS));
    (w > 0 && h > 0).then_some([x0, y0, w, h])
}

/// Umgebendes Rechteck der Auswahl (x, y, Breite, Höhe).
pub fn selection_bounds(sel: &Raster) -> Option<[u32; 4]> {
    let (w, _) = sel.dimensions();
    alpha_bounds(crate::selection::raw(sel), w, 0)
}

/// Umgebendes Rechteck aller Pixel, deren Kanal `channel` (RGBA-Rohdaten) nicht 0 ist.
fn alpha_bounds(raw: &[u8], w: u32, channel: usize) -> Option<[u32; 4]> {
    let w = w as usize;
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for (i, p) in raw.chunks_exact(4).enumerate() {
        if p[channel] != 0 {
            let (x, y) = (i % w, i / w);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    (x0 != usize::MAX).then(|| [x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32])
}

// --- Ebenen transformieren ---------------------------------------------------------------

/// Was die Transformation bewegt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Pixels,
    Mask,
}

/// Kann diese Ebene (bzw. ihre Maske) transformiert werden?
pub fn can_transform(layer: &Layer, part: Part) -> bool {
    match part {
        Part::Mask => layer.mask.is_some(),
        Part::Pixels => matches!(
            layer.kind,
            LayerKind::Image(_) | LayerKind::Vector(_) | LayerKind::Text(_)
        ),
    }
}

/// Umgebendes Rechteck dessen, was transformiert wird: sichtbare Pixel (in der Auswahl),
/// die Pfade einer Vektorebene oder – bei Masken – die Auswahl bzw. die ganze Leinwand.
/// (x0, y0, x1, y1) in Bildkoordinaten.
pub fn content_bounds(layer: &Layer, part: Part, sel: Option<&Raster>) -> Option<[f32; 4]> {
    let (w, h) = match (&layer.kind, &layer.mask) {
        (LayerKind::Image(r), _) => r.dimensions(),
        (_, Some(m)) => m.map.dimensions(),
        _ => (0, 0),
    };
    let rect = |r: [u32; 4]| {
        [
            r[0] as f32,
            r[1] as f32,
            (r[0] + r[2]) as f32,
            (r[1] + r[3]) as f32,
        ]
    };
    match (part, &layer.kind) {
        (Part::Mask, _) => match sel.and_then(selection_bounds) {
            Some(r) => Some(rect(r)),
            None => (w > 0).then_some([0.0, 0.0, w as f32, h as f32]),
        },
        (Part::Pixels, LayerKind::Vector(shape)) => {
            let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
            for path in &shape.paths {
                for p in path.flatten() {
                    b = [
                        b[0].min(p[0]),
                        b[1].min(p[1]),
                        b[2].max(p[0]),
                        b[3].max(p[1]),
                    ];
                }
            }
            (b[2] > b[0] && b[3] > b[1]).then_some(b)
        }
        (Part::Pixels, LayerKind::Text(text)) => Some(text.bounds(w, h)),
        (Part::Pixels, LayerKind::Image(r)) => {
            let floating = match sel {
                Some(s) => split(r, s).0,
                None => (**r).clone(),
            };
            let alpha = floating.to_depth(crate::raster::BitDepth::U8, false);
            let Raster::U8(img) = &alpha else {
                return None;
            };
            alpha_bounds(img.as_raw(), w, 3).map(rect)
        }
        _ => None,
    }
}

/// Bild in den ausgewählten Teil (Deckkraft × Auswahl) und den Rest zerlegen.
fn split(src: &Raster, sel: &Raster) -> (Raster, Raster) {
    let s = crate::selection::raw(sel);
    let (w, _) = sel.dimensions();
    let part = |inside: bool| {
        src.map_perceptual_xy(|x, y, [r, g, b, a]| {
            let k = s[((y * w + x) * 4) as usize] as f32 / 255.0;
            [r, g, b, a * if inside { k } else { 1.0 - k }]
        })
    };
    (part(true), part(false))
}

/// `top` über `bottom` legen (gleiche Größe und Bit-Tiefe, Normal-Modus).
fn over(top: &Raster, bottom: &Raster) -> Raster {
    bottom.map_perceptual_xy(|x, y, b| {
        let t = top.color_at(x, y);
        let a = t[3] + b[3] * (1.0 - t[3]);
        if a <= 0.0 {
            return [0.0; 4];
        }
        let mix = |c: usize| (t[c] * t[3] + b[c] * b[3] * (1.0 - t[3])) / a;
        [mix(0), mix(1), mix(2), a]
    })
}

/// Ebene (oder ihre Maske) mit `t` abbilden. Mit Auswahl wird bei Pixeln und Masken nur der
/// ausgewählte Teil bewegt (wie in Photoshop) und die Auswahl wandert mit; die frei
/// werdende Fläche ist transparent bzw. in Masken weiß.
pub fn transform_layer(layer: &mut Layer, part: Part, t: &Affine, sel: &mut Option<Arc<Raster>>) {
    let moved_sel = sel
        .as_deref()
        .map(|s| map_raster_by(s, t, [0.0, 0.0, 0.0, 1.0]));
    match part {
        Part::Pixels => match &mut layer.kind {
            LayerKind::Vector(shape) => {
                shape.map_points(|p| t.apply(p));
                return; // Auswahl bleibt
            }
            LayerKind::Text(text) => {
                text.then(t.0);
                return;
            }
            LayerKind::Image(r) => {
                *r = Arc::new(match sel.as_deref() {
                    Some(s) => {
                        let (floating, base) = split(r, s);
                        over(&map_raster_by(&floating, t, [0.0; 4]), &base)
                    }
                    None => map_raster_by(r, t, [0.0; 4]),
                });
            }
            _ => return,
        },
        Part::Mask => {
            let Some(m) = &mut layer.mask else { return };
            let white = [1.0; 4];
            m.map = Arc::new(match sel.as_deref() {
                Some(s) => {
                    let (floating, base) = split(&m.map, s);
                    let moved = over(&map_raster_by(&floating, t, [0.0; 4]), &base);
                    let (w, h) = moved.dimensions();
                    over(&moved, &gray_raster(w, h, 1.0))
                }
                None => map_raster_by(&m.map, t, white),
            });
        }
    }
    if let Some(s) = moved_sel {
        *sel = (!crate::selection::is_empty(&s)).then(|| Arc::new(s));
    }
}

// --- Freie Transformation: Rahmen mit Griffen ---------------------------------------------

/// Woran gezogen wird.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grab {
    /// Innen: verschieben.
    Move,
    /// Außen: drehen.
    Rotate,
    /// Griff: (x, y) je −1, 0 oder 1 – Ecke oder Kantenmitte.
    Handle(i8, i8),
}

/// Rahmen um den Inhalt mit Verschiebung, Skalierung und Drehung um seine Mitte.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreeTransform {
    /// Ursprüngliches Rechteck (x0, y0, x1, y1).
    pub bounds: [f32; 4],
    pub offset: [f32; 2],
    /// 1 = unverändert, negativ = gespiegelt.
    pub scale: [f32; 2],
    /// Bogenmaß, im Uhrzeigersinn.
    pub angle: f32,
}

const HANDLES: [(i8, i8); 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
];

impl FreeTransform {
    pub fn new(bounds: [f32; 4]) -> Self {
        Self {
            bounds,
            offset: [0.0; 2],
            scale: [1.0; 2],
            angle: 0.0,
        }
    }

    fn center(&self) -> Point {
        let b = self.bounds;
        [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0]
    }

    fn half(&self) -> [f32; 2] {
        let b = self.bounds;
        [(b[2] - b[0]) / 2.0, (b[3] - b[1]) / 2.0]
    }

    /// Neue Mitte des Rahmens.
    pub fn pivot(&self) -> Point {
        let c = self.center();
        [c[0] + self.offset[0], c[1] + self.offset[1]]
    }

    pub fn is_identity(&self) -> bool {
        self.offset == [0.0; 2] && self.scale == [1.0; 2] && self.angle == 0.0
    }

    /// Quelle → Ziel.
    pub fn affine(&self) -> Affine {
        let c = self.center();
        let p = self.pivot();
        Affine::translate(-c[0], -c[1])
            .then(Affine::scale(self.scale[0], self.scale[1]))
            .then(Affine::rotate(self.angle))
            .then(Affine::translate(p[0], p[1]))
    }

    /// Punkt des Rahmens bei (x, y) ∈ −1..1.
    fn at(&self, x: f32, y: f32) -> Point {
        let c = self.center();
        let h = self.half();
        self.affine().apply([c[0] + x * h[0], c[1] + y * h[1]])
    }

    /// Ecken im Uhrzeigersinn ab oben links.
    pub fn corners(&self) -> [Point; 4] {
        [
            self.at(-1.0, -1.0),
            self.at(1.0, -1.0),
            self.at(1.0, 1.0),
            self.at(-1.0, 1.0),
        ]
    }

    /// Positionen der acht Griffe.
    pub fn handles(&self) -> Vec<Point> {
        HANDLES
            .iter()
            .map(|&(x, y)| self.at(x as f32, y as f32))
            .collect()
    }

    /// Dreh-Griff: über der Mitte der oberen Kante, `dist` außerhalb. (Kantenmitte, Griff)
    pub fn knob(&self, dist: f32) -> [Point; 2] {
        let top = self.at(0.0, -1.0);
        let p = self.pivot();
        let (vx, vy) = (top[0] - p[0], top[1] - p[1]);
        let len = (vx * vx + vy * vy).sqrt();
        let (ux, uy) = if len > 1e-4 {
            (vx / len, vy / len)
        } else {
            let (s, c) = self.angle.sin_cos();
            (s, -c)
        };
        [top, [top[0] + ux * dist, top[1] + uy * dist]]
    }

    /// Abstand des Dreh-Griffs zur Kante für einen Griff-Radius.
    pub fn knob_dist(radius: f32) -> f32 {
        radius * 3.5
    }

    /// Was bei `p` gegriffen wird (`radius` in Bildpixeln).
    pub fn hit(&self, p: Point, radius: f32) -> Grab {
        if dist(self.knob(Self::knob_dist(radius))[1], p) <= radius {
            return Grab::Rotate;
        }
        for &(x, y) in &HANDLES {
            if dist(self.at(x as f32, y as f32), p) <= radius {
                return Grab::Handle(x, y);
            }
        }
        if self.contains(p) {
            Grab::Move
        } else {
            Grab::Rotate
        }
    }

    fn contains(&self, p: Point) -> bool {
        let Some(inv) = self.affine().inverse() else {
            return false;
        };
        let q = inv.apply(p);
        let b = self.bounds;
        q[0] >= b[0] && q[0] <= b[2] && q[1] >= b[1] && q[1] <= b[3]
    }

    /// Ziehen von `from` nach `to`; `self` ist der Stand beim Drücken.
    /// `constrain` (Shift): Seitenverhältnis halten bzw. Drehung in 15°-Schritten.
    pub fn dragged(&self, grab: Grab, from: Point, to: Point, constrain: bool) -> Self {
        let mut t = *self;
        match grab {
            Grab::Move => {
                t.offset = [
                    self.offset[0] + to[0] - from[0],
                    self.offset[1] + to[1] - from[1],
                ];
            }
            Grab::Rotate => {
                let p = self.pivot();
                let a0 = (from[1] - p[1]).atan2(from[0] - p[0]);
                let a1 = (to[1] - p[1]).atan2(to[0] - p[0]);
                t.angle = self.angle + a1 - a0;
                if constrain {
                    let step = 15f32.to_radians();
                    t.angle = (t.angle / step).round() * step;
                }
            }
            Grab::Handle(hx, hy) => {
                // In Rahmenkoordinaten (ungedreht, Mitte = 0) rechnen
                let p = self.pivot();
                let back = Affine::rotate(-self.angle);
                let q = back.apply([to[0] - p[0], to[1] - p[1]]);
                let half = self.half();
                let ext = [half[0] * self.scale[0], half[1] * self.scale[1]];
                let mut lo = [-ext[0], -ext[1]];
                let mut hi = ext;
                for (axis, h) in [(0, hx), (1, hy)] {
                    match h {
                        1 => hi[axis] = q[axis],
                        -1 => lo[axis] = q[axis],
                        _ => {}
                    }
                }
                let mut scale = self.scale;
                for (axis, h) in [(0, hx), (1, hy)] {
                    if h != 0 && half[axis] > 0.0 {
                        scale[axis] = (hi[axis] - lo[axis]) / (2.0 * half[axis]);
                    }
                }
                if constrain && hx != 0 && hy != 0 {
                    // Ecke: gleichmäßig, der größere Faktor gewinnt
                    let r = [scale[0] / self.scale[0], scale[1] / self.scale[1]];
                    let k = if r[0].abs() > r[1].abs() { r[0] } else { r[1] };
                    scale = [self.scale[0] * k, self.scale[1] * k];
                    for axis in 0..2 {
                        let h = if axis == 0 { hx } else { hy };
                        let size = 2.0 * half[axis] * scale[axis];
                        if h == 1 {
                            hi[axis] = lo[axis] + size;
                        } else {
                            lo[axis] = hi[axis] - size;
                        }
                    }
                }
                // Gegenüberliegende Seite bleibt stehen: Mitte verschiebt sich
                let mid = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
                let mid = [
                    if hx != 0 { mid[0] } else { 0.0 },
                    if hy != 0 { mid[1] } else { 0.0 },
                ];
                let shift = Affine::rotate(self.angle).apply(mid);
                t.scale = scale;
                t.offset = [self.offset[0] + shift[0], self.offset[1] + shift[1]];
            }
        }
        t
    }
}

fn dist(a: Point, b: Point) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// Rechteck zum Freistellen mit Griffen an Ecken und Kanten.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CropBox {
    /// (x0, y0, x1, y1)
    pub rect: [f32; 4],
}

impl CropBox {
    pub fn corners(&self) -> [Point; 4] {
        let r = self.rect;
        [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]]
    }

    pub fn handles(&self) -> Vec<Point> {
        HANDLES.iter().map(|&(x, y)| self.at(x, y)).collect()
    }

    fn at(&self, x: i8, y: i8) -> Point {
        let r = self.rect;
        let pick = |v: i8, lo: f32, hi: f32| match v {
            -1 => lo,
            1 => hi,
            _ => (lo + hi) / 2.0,
        };
        [pick(x, r[0], r[2]), pick(y, r[1], r[3])]
    }

    /// Griff, Innen (verschieben) oder `None` (neues Rechteck aufziehen).
    pub fn hit(&self, p: Point, radius: f32) -> Option<Grab> {
        for &(x, y) in &HANDLES {
            if dist(self.at(x, y), p) <= radius {
                return Some(Grab::Handle(x, y));
            }
        }
        let r = self.rect;
        (p[0] >= r[0] && p[0] <= r[2] && p[1] >= r[1] && p[1] <= r[3]).then_some(Grab::Move)
    }

    /// Ziehen von `from` nach `to`; `self` ist der Stand beim Drücken.
    pub fn dragged(&self, grab: Grab, from: Point, to: Point) -> Self {
        let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
        let mut r = self.rect;
        match grab {
            Grab::Move | Grab::Rotate => {
                r = [r[0] + dx, r[1] + dy, r[2] + dx, r[3] + dy];
            }
            Grab::Handle(hx, hy) => {
                match hx {
                    -1 => r[0] += dx,
                    1 => r[2] += dx,
                    _ => {}
                }
                match hy {
                    -1 => r[1] += dy,
                    1 => r[3] += dy,
                    _ => {}
                }
            }
        }
        // Über die gegenüberliegende Seite gezogen: umdrehen
        Self {
            rect: [
                r[0].min(r[2]),
                r[1].min(r[3]),
                r[0].max(r[2]),
                r[1].max(r[3]),
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Layer;
    use crate::mask::Mask;
    use crate::raster::BitDepth;

    fn close(a: Point, b: Point) -> bool {
        dist(a, b) < 1e-3
    }

    #[test]
    fn affine_inverse_and_composition() {
        let t = Affine::scale(2.0, 3.0)
            .then(Affine::rotate(0.7))
            .then(Affine::translate(5.0, -1.0));
        let p = [1.5, -2.0];
        assert!(close(t.inverse().unwrap().apply(t.apply(p)), p));
        assert!(close(
            Affine::rotate(std::f32::consts::FRAC_PI_2).apply([1.0, 0.0]),
            [0.0, 1.0]
        ));
        assert_eq!(
            Affine::translate(3.0, -2.0).whole_pixel_shift(),
            Some([3, -2])
        );
        assert_eq!(Affine::translate(0.5, 0.0).whole_pixel_shift(), None);
    }

    #[test]
    fn canvas_size_pads_and_crops() {
        let img = Raster::filled(4, 3, BitDepth::U8, [1.0, 0.0, 0.0, 1.0]);
        let mut layer = Layer::image("a", img);
        layer.mask = Some(Mask::new(4, 3, 0.0));
        let mut s = StackState::new(4, 3, BitDepth::U8, vec![layer]);
        let mut sel = Some(Arc::new(gray_raster(4, 3, 1.0)));
        resize_canvas(&mut s, &mut sel, 6, 5, [1, 1]);
        assert_eq!((s.width, s.height), (6, 5));
        let LayerKind::Image(r) = &s.layers[0].kind else {
            panic!()
        };
        assert_eq!(r.dimensions(), (6, 5));
        assert_eq!(r.color_at(0, 0)[3], 0.0, "new area is transparent");
        assert_eq!(r.color_at(1, 1), [1.0, 0.0, 0.0, 1.0]);
        let m = &s.layers[0].mask.as_ref().unwrap().map;
        assert_eq!(m.color_at(0, 0)[0], 1.0, "new mask area is white");
        assert_eq!(m.color_at(2, 2)[0], 0.0);
        assert_eq!(sel.as_ref().unwrap().color_at(0, 0)[0], 0.0);

        // Freistellen = verkleinern mit negativem Versatz
        resize_canvas(&mut s, &mut sel, 2, 2, [-4, -3]);
        let LayerKind::Image(r) = &s.layers[0].kind else {
            panic!()
        };
        assert_eq!(r.color_at(0, 0), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(r.color_at(1, 1)[3], 0.0);
    }

    #[test]
    fn image_size_scales_everything() {
        let img = Raster::from_fn(4, 4, BitDepth::U16, |x, _| {
            if x < 2 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                [1.0; 4]
            }
        });
        let mut s = StackState::new(4, 4, BitDepth::U16, vec![Layer::image("a", img)]);
        let mut sel = None;
        resize_image(&mut s, &mut sel, 8, 2);
        let LayerKind::Image(r) = &s.layers[0].kind else {
            panic!()
        };
        assert_eq!(r.dimensions(), (8, 2));
        assert!(r.color_at(0, 0)[0] < 0.01 && r.color_at(7, 1)[0] > 0.99);
        assert_eq!(r.color_at(0, 0)[3], 1.0, "edges are not faded");
        // Verkleinern mittelt
        resize_image(&mut s, &mut sel, 1, 1);
        let LayerKind::Image(r) = &s.layers[0].kind else {
            panic!()
        };
        assert!((r.color_at(0, 0)[0] - 0.5).abs() < 0.1);
    }

    #[test]
    fn moving_selected_pixels_leaves_a_hole() {
        let img = Raster::filled(6, 2, BitDepth::U8, [1.0, 0.0, 0.0, 1.0]);
        let mut layer = Layer::image("a", img);
        let sel = Raster::from_fn(6, 2, BitDepth::U8, |x, _| {
            let v = if x < 2 { 1.0 } else { 0.0 };
            [v, v, v, 1.0]
        });
        let mut sel = Some(Arc::new(sel));
        transform_layer(
            &mut layer,
            Part::Pixels,
            &Affine::translate(4.0, 0.0),
            &mut sel,
        );
        let LayerKind::Image(r) = &layer.kind else {
            panic!()
        };
        assert_eq!(r.color_at(0, 0)[3], 0.0, "moved away");
        assert_eq!(r.color_at(3, 0)[3], 1.0, "untouched");
        assert_eq!(r.color_at(5, 0), [1.0, 0.0, 0.0, 1.0], "moved here");
        assert_eq!(sel.unwrap().color_at(5, 0)[0], 1.0, "selection moves along");
    }

    #[test]
    fn transform_without_selection_and_bounds() {
        let img = Raster::from_fn(10, 10, BitDepth::U8, |x, y| {
            let a = if (2..4).contains(&x) && (3..5).contains(&y) {
                1.0
            } else {
                0.0
            };
            [1.0, 1.0, 1.0, a]
        });
        let mut layer = Layer::image("a", img);
        assert_eq!(
            content_bounds(&layer, Part::Pixels, None),
            Some([2.0, 3.0, 4.0, 5.0])
        );
        let mut ft = FreeTransform::new([2.0, 3.0, 4.0, 5.0]);
        ft.scale = [2.0, 2.0];
        let mut sel = None;
        transform_layer(&mut layer, Part::Pixels, &ft.affine(), &mut sel);
        let b = content_bounds(&layer, Part::Pixels, None).unwrap();
        assert!(b[0] <= 1.0 && b[2] >= 5.0, "{b:?}");
    }

    #[test]
    fn handles_scale_from_the_opposite_side() {
        let ft = FreeTransform::new([0.0, 0.0, 10.0, 20.0]);
        assert_eq!(ft.hit([10.0, 20.0], 1.0), Grab::Handle(1, 1));
        assert_eq!(ft.hit([5.0, 5.0], 1.0), Grab::Move);
        assert_eq!(ft.hit([30.0, 5.0], 1.0), Grab::Rotate);
        // Dreh-Griff über der oberen Kante (innen wäre sonst „verschieben“)
        let knob = ft.knob(FreeTransform::knob_dist(1.0))[1];
        assert!(close(knob, [5.0, -3.5]));
        assert_eq!(ft.hit(knob, 1.0), Grab::Rotate);
        // Rechte Kante nach rechts ziehen: links bleibt stehen
        let t = ft.dragged(Grab::Handle(1, 0), [10.0, 10.0], [20.0, 10.0], false);
        assert!(close(t.corners()[0], [0.0, 0.0]));
        assert!(close(t.corners()[2], [20.0, 20.0]));
        // Ecke mit Shift: gleichmäßig
        let t = ft.dragged(Grab::Handle(1, 1), [10.0, 20.0], [20.0, 25.0], true);
        assert!((t.scale[0] - t.scale[1]).abs() < 1e-4);
        assert!(close(t.corners()[0], [0.0, 0.0]));
        // Gedreht: die gegenüberliegende Ecke bleibt trotzdem stehen
        let mut r = ft;
        r.angle = 0.5;
        let fixed = r.corners()[0];
        let grab = r.corners()[2];
        let t = r.dragged(
            Grab::Handle(1, 1),
            grab,
            [grab[0] + 3.0, grab[1] + 4.0],
            false,
        );
        assert!(close(t.corners()[0], fixed));
        assert!(close(t.corners()[2], [grab[0] + 3.0, grab[1] + 4.0]));
        // Drehen mit Shift rastet ein
        let t = ft.dragged(Grab::Rotate, [20.0, 10.0], [5.0, 30.0], true);
        let step = 15f32.to_radians();
        assert!(((t.angle / step).round() * step - t.angle).abs() < 1e-5);
    }

    #[test]
    fn crop_box_editing() {
        let b = CropBox {
            rect: [2.0, 2.0, 8.0, 6.0],
        };
        assert_eq!(b.hit([8.0, 4.0], 1.0), Some(Grab::Handle(1, 0)));
        assert_eq!(b.hit([20.0, 20.0], 1.0), None);
        let d = b.dragged(Grab::Handle(-1, -1), [2.0, 2.0], [10.0, 0.0]);
        assert_eq!(d.rect, [8.0, 0.0, 10.0, 6.0]);
        assert_eq!(crop_rect([8.4, 6.0], [2.0, -3.0]), Some([2, -3, 6, 9]));
        assert_eq!(crop_rect([1.0, 1.0], [1.2, 5.0]), None);
        // Über den Rand hinaus: die Leinwand wächst, neue Fläche ist transparent
        let mut s = StackState::new(
            4,
            4,
            BitDepth::U8,
            vec![Layer::image(
                "a",
                Raster::filled(4, 4, BitDepth::U8, [1.0; 4]),
            )],
        );
        let [x, y, w, h] = crop_rect([-2.0, 0.0], [4.0, 4.0]).unwrap();
        resize_canvas(&mut s, &mut None, w as u32, h as u32, [-x, -y]);
        let LayerKind::Image(r) = &s.layers[0].kind else {
            panic!()
        };
        assert_eq!(r.dimensions(), (6, 4));
        assert_eq!(r.color_at(0, 0)[3], 0.0);
        assert_eq!(r.color_at(2, 0)[3], 1.0);
    }
}
