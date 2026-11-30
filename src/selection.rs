//! Auswahl wie in Photoshop: gehört zum Dokument, nicht zu einer Ebene, und wird mit einer
//! „Ameisenlinie“ angezeigt. Pinsel, Radierer, Füllen und Verlauf wirken nur darin;
//! Löschen und Füllen (Entf, Alt+Rücktaste) beziehen sich auf sie. Aus einer Auswahl wird
//! auf Wunsch eine Ebenenmaske – und umgekehrt.
//!
//! Gespeichert wird sie wie eine Masken-Map: 8-Bit-Grau in Leinwandgröße (0 = nicht
//! ausgewählt, 255 = voll, dazwischen weiche Kante). Keine Auswahl = `None`.

use std::collections::VecDeque;

use rayon::prelude::*;

use crate::mask::{blur_values, gray8, gray_values};
use crate::raster::{srgb_to_linear, BitDepth, Raster, Sample};
use crate::tools::Point;

/// Wie eine neue Auswahl mit der vorhandenen verrechnet wird.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combine {
    Replace,
    /// Shift
    Add,
    /// Alt
    Subtract,
    /// Shift + Alt
    Intersect,
}

impl Combine {
    pub const ALL: [Combine; 4] = [
        Combine::Replace,
        Combine::Add,
        Combine::Subtract,
        Combine::Intersect,
    ];

    /// Mit gedrückten Tasten; ohne Taste gilt `default` (Werkzeugeinstellung).
    pub fn from_modifiers(shift: bool, alt: bool, default: Combine) -> Self {
        match (shift, alt) {
            (false, false) => default,
            (true, false) => Combine::Add,
            (false, true) => Combine::Subtract,
            (true, true) => Combine::Intersect,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Combine::Replace => "New",
            Combine::Add => "Add",
            Combine::Subtract => "Subtract",
            Combine::Intersect => "Intersect",
        }
    }

    pub fn tip(self) -> &'static str {
        match self {
            Combine::Replace => "New selection",
            Combine::Add => "Add to selection (hold Shift)",
            Combine::Subtract => "Subtract from selection (hold Alt)",
            Combine::Intersect => "Intersect with selection (hold Shift+Alt)",
        }
    }
}

/// Neue Abdeckung (`coverage`, 0..1 pro Pixel) mit der Auswahl verrechnen.
/// Ergebnis `None`, wenn nichts mehr ausgewählt ist.
pub fn combine(
    old: Option<&Raster>,
    coverage: &[f32],
    op: Combine,
    width: u32,
    height: u32,
) -> Option<Raster> {
    let old = old.map(gray_values);
    let values: Vec<f32> = coverage
        .par_iter()
        .enumerate()
        .map(|(i, &s)| {
            let m = old.as_ref().map_or(0.0, |o| o[i]);
            match op {
                Combine::Replace => s,
                Combine::Add => m.max(s),
                Combine::Subtract => m.min(1.0 - s),
                Combine::Intersect => m.min(s),
            }
        })
        .collect();
    from_values(&values, width, height)
}

fn from_values(values: &[f32], width: u32, height: u32) -> Option<Raster> {
    let sel = gray8(values, width, height);
    (!is_empty(&sel)).then_some(sel)
}

/// Alles ausgewählt.
pub fn all(width: u32, height: u32) -> Raster {
    crate::mask::gray_raster(width, height, 1.0)
}

/// Auswahl umkehren; ohne Auswahl wird alles ausgewählt.
pub fn inverse(sel: Option<&Raster>, width: u32, height: u32) -> Option<Raster> {
    match sel {
        None => Some(all(width, height)),
        Some(s) => from_values(
            &gray_values(s)
                .into_iter()
                .map(|v| 1.0 - v)
                .collect::<Vec<_>>(),
            width,
            height,
        ),
    }
}

/// Ob kein Pixel ausgewählt ist (Werte unter 1/255 zählen nicht).
pub fn is_empty(sel: &Raster) -> bool {
    match sel {
        Raster::U8(img) => img.as_raw().par_chunks(4).all(|p| p[0] == 0),
        other => gray_values(other).iter().all(|&v| v < 1.0 / 255.0),
    }
}

/// Abdeckung 0..255 pro Pixel als Rohdaten (RGBA, Kanal R zählt).
pub fn raw(sel: &Raster) -> &[u8] {
    match sel {
        Raster::U8(img) => img.as_raw(),
        _ => panic!("Auswahlen sind 8 Bit"),
    }
}

/// Auswahl als Map für eine Maske (Grau, 8 Bit) – oder aus einer Maske zurück.
pub fn from_map(map: &Raster) -> Option<Raster> {
    let sel = map.to_depth(BitDepth::U8, false);
    (!is_empty(&sel)).then_some(sel)
}

// --- Formen -----------------------------------------------------------------------------

/// Rechteck zwischen zwei Ecken als Polygon.
pub fn rect_points(a: Point, b: Point) -> Vec<Point> {
    vec![a, [b[0], a[1]], b, [a[0], b[1]]]
}

/// Ellipse im Rechteck zwischen zwei Ecken als Polygon.
pub fn ellipse_points(a: Point, b: Point) -> Vec<Point> {
    let c = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
    let r = [(b[0] - a[0]).abs() / 2.0, (b[1] - a[1]).abs() / 2.0];
    let n = ((r[0] + r[1]) * 0.5).clamp(32.0, 512.0) as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / n as f32 * std::f32::consts::TAU;
            [c[0] + r[0] * t.cos(), c[1] + r[1] * t.sin()]
        })
        .collect()
}

/// Polygon (geschlossen) als Abdeckung 0..1 pro Pixel, kantengeglättet
/// (4 Unterzeilen pro Pixelzeile, exakte Abdeckung in x).
pub fn rasterize_polygon(points: &[Point], width: u32, height: u32) -> Vec<f32> {
    rasterize_contours(&[points.to_vec()], width, height)
}

/// Mehrere geschlossene Linienzüge als Abdeckung, nach der Gerade-Ungerade-Regel (ein
/// Linienzug in einem anderen ist ein Loch).
pub fn rasterize_contours(contours: &[Vec<Point>], width: u32, height: u32) -> Vec<f32> {
    let mut out = vec![0.0f32; (width * height) as usize];
    const SUB: usize = 4;
    let edges: Vec<(Point, Point)> = contours
        .iter()
        .filter(|c| c.len() >= 3)
        .flat_map(|c| (0..c.len()).map(move |i| (c[i], c[(i + 1) % c.len()])))
        .collect();
    if edges.is_empty() || width == 0 {
        return out;
    }
    out.par_chunks_mut(width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            let mut xs = Vec::new();
            for k in 0..SUB {
                let sy = y as f32 + (k as f32 + 0.5) / SUB as f32;
                xs.clear();
                for &(p, q) in &edges {
                    if (p[1] <= sy) != (q[1] <= sy) {
                        xs.push(p[0] + (sy - p[1]) / (q[1] - p[1]) * (q[0] - p[0]));
                    }
                }
                xs.sort_by(f32::total_cmp);
                for span in xs.chunks_exact(2) {
                    let (x0, x1) = (span[0].max(0.0), span[1].min(width as f32));
                    if x1 <= x0 {
                        continue;
                    }
                    let first = x0.floor() as usize;
                    let last = (x1.ceil() as usize).min(width as usize);
                    for (px, v) in row.iter_mut().enumerate().take(last).skip(first) {
                        let left = x0.max(px as f32);
                        let right = x1.min(px as f32 + 1.0);
                        if right > left {
                            *v += (right - left) / SUB as f32;
                        }
                    }
                }
            }
            row.iter_mut().for_each(|v| *v = v.min(1.0));
        });
    out
}

/// Weiche Kante: Abdeckung mit `radius` px weichzeichnen.
pub fn feather(coverage: Vec<f32>, width: u32, height: u32, radius: f32) -> Vec<f32> {
    if radius <= 0.0 {
        return coverage;
    }
    blur_values(&coverage, width, height, radius / 2.0)
}

/// Zauberstab: Pixel, deren Farbe in jedem Kanal höchstens `tolerance` (0..1) von der bei
/// (`x`, `y`) abweicht – nur zusammenhängende (`contiguous`) oder im ganzen Bild.
pub fn magic_wand(image: &Raster, x: u32, y: u32, tolerance: f32, contiguous: bool) -> Vec<f32> {
    let (w, h) = image.dimensions();
    let mut out = vec![0.0f32; (w * h) as usize];
    if x >= w || y >= h {
        return out;
    }
    // In 8 Bit wie auf dem Bildschirm vergleichen (bei 32 Bit sRGB-kodiert)
    let Raster::U8(img) = image.to_depth(BitDepth::U8, false) else {
        unreachable!()
    };
    let px = img.as_raw();
    let tol = (tolerance.clamp(0.0, 1.0) * 255.0).round() as i32;
    let seed_at = ((y * w + x) * 4) as usize;
    let seed: [i32; 4] = std::array::from_fn(|c| px[seed_at + c] as i32);
    let similar = |i: usize| (0..4).all(|c| (px[i * 4 + c] as i32 - seed[c]).abs() <= tol);

    if !contiguous {
        out.par_iter_mut().enumerate().for_each(|(i, v)| {
            if similar(i) {
                *v = 1.0;
            }
        });
        return out;
    }
    let (w, h) = (w as usize, h as usize);
    let mut queue = VecDeque::from([y as usize * w + x as usize]);
    out[y as usize * w + x as usize] = 1.0;
    while let Some(i) = queue.pop_front() {
        let (cx, cy) = (i % w, i / w);
        let mut visit = |n: usize| {
            if out[n] == 0.0 && similar(n) {
                out[n] = 1.0;
                queue.push_back(n);
            }
        };
        if cx > 0 {
            visit(i - 1);
        }
        if cx + 1 < w {
            visit(i + 1);
        }
        if cy > 0 {
            visit(i - w);
        }
        if cy + 1 < h {
            visit(i + w);
        }
    }
    out
}

// --- Auswahl verändern (Menü „Select ▸ Modify“) ---------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modify {
    Expand,
    Contract,
    /// Weichzeichnen und wieder hart machen: rundet Ecken und Treppen.
    Smooth,
    Feather,
}

impl Modify {
    pub const ALL: [Modify; 4] = [
        Modify::Expand,
        Modify::Contract,
        Modify::Smooth,
        Modify::Feather,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Modify::Expand => "Expand",
            Modify::Contract => "Contract",
            Modify::Smooth => "Smooth",
            Modify::Feather => "Feather",
        }
    }
}

/// Auswahl verändern; `amount` in Pixeln.
pub fn modify(sel: &Raster, op: Modify, amount: f32) -> Option<Raster> {
    let (w, h) = sel.dimensions();
    let values = gray_values(sel);
    let r = amount.max(0.0).round() as u32;
    let out = match op {
        Modify::Expand => morph(values, w, h, r, true),
        Modify::Contract => morph(values, w, h, r, false),
        Modify::Smooth => blur_values(&values, w, h, amount.max(0.5))
            .into_iter()
            .map(|v| if v >= 0.5 { 1.0 } else { 0.0 })
            .collect(),
        Modify::Feather => blur_values(&values, w, h, (amount / 2.0).max(0.3)),
    };
    from_values(&out, w, h)
}

/// Maximum (`grow`) bzw. Minimum über `r` Schritte; abwechselnd Kreuz und Quadrat ergibt ein
/// Achteck – fast rund, ohne die eckigen Spitzen eines reinen Quadrats.
fn morph(mut v: Vec<f32>, w: u32, h: u32, r: u32, grow: bool) -> Vec<f32> {
    let (w, h) = (w as usize, h as usize);
    for step in 0..r {
        let square = step % 2 == 1;
        let src = v.clone();
        v.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                let mut best = src[y * w + x];
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if !square && dx != 0 && dy != 0 {
                            continue;
                        }
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                            continue;
                        }
                        let n = src[ny as usize * w + nx as usize];
                        best = if grow { best.max(n) } else { best.min(n) };
                    }
                }
                *out = best;
            }
        });
    }
    v
}

// --- Ameisenlinie ---------------------------------------------------------------------

/// Kanten zwischen ausgewählten (ab 50 %) und nicht ausgewählten Pixeln als Liniensegmente in
/// Bildkoordinaten; aneinanderliegende Kanten sind zu langen Segmenten zusammengefasst.
pub fn outline(sel: &Raster) -> Vec<[Point; 2]> {
    let (w, h) = sel.dimensions();
    let (w, h) = (w as usize, h as usize);
    let data = raw(sel);
    let inside = |x: usize, y: usize| data[(y * w + x) * 4] >= 128;
    // Waagerechte Kanten: zwischen Zeile y-1 und y
    let horizontal = (0..=h).into_par_iter().flat_map_iter(|y| {
        let mut segs = Vec::new();
        let mut start = None;
        for x in 0..=w {
            let edge = x < w && {
                let above = y > 0 && inside(x, y - 1);
                let below = y < h && inside(x, y);
                above != below
            };
            match (edge, start) {
                (true, None) => start = Some(x),
                (false, Some(s)) => {
                    segs.push([[s as f32, y as f32], [x as f32, y as f32]]);
                    start = None;
                }
                _ => {}
            }
        }
        segs
    });
    // Senkrechte Kanten: zwischen Spalte x-1 und x
    let vertical = (0..=w).into_par_iter().flat_map_iter(|x| {
        let mut segs = Vec::new();
        let mut start = None;
        for y in 0..=h {
            let edge = y < h && {
                let left = x > 0 && inside(x - 1, y);
                let right = x < w && inside(x, y);
                left != right
            };
            match (edge, start) {
                (true, None) => start = Some(y),
                (false, Some(s)) => {
                    segs.push([[x as f32, s as f32], [x as f32, y as f32]]);
                    start = None;
                }
                _ => {}
            }
        }
        segs
    });
    horizontal.chain(vertical).collect()
}

// --- Pixel in der Auswahl bearbeiten (Entf, Füllen) -----------------------------------

/// Was mit den ausgewählten Pixeln passiert.
#[derive(Clone, Copy, Debug)]
pub enum Edit {
    /// Transparent machen.
    Clear,
    /// Mit Farbe (sRGB) füllen.
    Fill([f32; 4]),
    /// Masken-Map: auf diesen Grauwert setzen.
    Gray(f32),
}

/// Ausgewählte Pixel bearbeiten, gewichtet mit der Abdeckung. Rückgabe: etwas geändert?
pub fn edit(image: &mut Raster, sel: &Raster, op: Edit) -> bool {
    if image.dimensions() != sel.dimensions() {
        return false;
    }
    let s = raw(sel);
    match image {
        Raster::U8(i) => edit_pixels(i, s, op),
        Raster::U16(i) => edit_pixels(i, s, op),
        Raster::F32(i) => edit_pixels(i, s, op),
    }
}

fn edit_pixels<S: Sample>(img: &mut [S], sel: &[u8], op: Edit) -> bool {
    let encode = |c: [f32; 4]| -> [f32; 4] {
        if S::LINEAR {
            [
                srgb_to_linear(c[0]),
                srgb_to_linear(c[1]),
                srgb_to_linear(c[2]),
                c[3],
            ]
        } else {
            c
        }
    };
    let op = match op {
        Edit::Fill(c) => Edit::Fill(encode(c)),
        other => other,
    };
    img.par_chunks_mut(4)
        .zip(sel.par_chunks(4))
        .map(|(p, s)| {
            let k = s[0] as f32 / 255.0;
            if k <= 0.0 {
                return false;
            }
            let b: [f32; 4] = std::array::from_fn(|c| p[c].to_f32());
            let out = apply(b, k, op);
            for c in 0..4 {
                p[c] = S::from_f32(out[c]);
            }
            true
        })
        .reduce(|| false, |a, b| a | b)
}

/// Eine Änderung mit Stärke `k` (0..1) auf ein Pixel `b` anwenden (Farben in der Kodierung
/// des Bildes). Auch für Pinsel, Füllen und Verlauf.
pub fn apply(b: [f32; 4], k: f32, op: Edit) -> [f32; 4] {
    match op {
        Edit::Clear => [b[0], b[1], b[2], b[3] * (1.0 - k)],
        Edit::Fill(col) => {
            let a_s = col[3] * k;
            let a_o = a_s + b[3] * (1.0 - a_s);
            if a_o <= 0.0 {
                [0.0; 4]
            } else {
                let mix = |c: usize| (col[c] * a_s + b[c] * b[3] * (1.0 - a_s)) / a_o;
                [mix(0), mix(1), mix(2), a_o]
            }
        }
        Edit::Gray(g) => {
            let v = |c: usize| b[c] + (g - b[c]) * k;
            [v(0), v(1), v(2), b[3]]
        }
    }
}

/// Grauwert einer Farbe (sRGB) für Masken.
pub fn gray_of(c: [f32; 4]) -> f32 {
    (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).clamp(0.0, 1.0)
}

/// Abdeckung der Auswahl an Pixel `i` (0..1); ohne Auswahl 1.
#[inline]
pub fn factor(sel: Option<&[u8]>, i: usize) -> f32 {
    sel.map_or(1.0, |s| s[i * 4] as f32 / 255.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polygon_coverage_is_exact_for_a_rect() {
        let cov = rasterize_polygon(&rect_points([1.0, 1.0], [3.5, 3.0]), 5, 4);
        assert_eq!(cov[0], 0.0);
        assert!((cov[5 + 1] - 1.0).abs() < 1e-6, "inside");
        assert!((cov[5 + 3] - 0.5).abs() < 1e-6, "half pixel at x = 3..3.5");
        assert_eq!(cov[3 * 5 + 1], 0.0, "below");
    }

    #[test]
    fn ellipse_covers_its_area() {
        let (w, h) = (100, 100);
        let cov = rasterize_polygon(&ellipse_points([10.0, 20.0], [90.0, 80.0]), w, h);
        let area: f32 = cov.iter().sum();
        let expected = std::f32::consts::PI * 40.0 * 30.0;
        assert!(
            (area - expected).abs() / expected < 0.01,
            "{area} vs {expected}"
        );
    }

    #[test]
    fn combine_modes_and_empty() {
        let old = gray8(&[0.0, 1.0, 0.5, 1.0], 4, 1);
        let new = [1.0, 0.0, 1.0, 1.0];
        let vals = |op| combine(Some(&old), &new, op, 4, 1).map(|r| gray_values(&r));
        let approx = |a: Option<Vec<f32>>, b: [f32; 4]| {
            a.unwrap().iter().zip(b).all(|(x, y)| (x - y).abs() < 0.01)
        };
        assert!(approx(vals(Combine::Replace), [1.0, 0.0, 1.0, 1.0]));
        assert!(approx(vals(Combine::Add), [1.0, 1.0, 1.0, 1.0]));
        assert!(approx(vals(Combine::Subtract), [0.0, 1.0, 0.0, 0.0]));
        assert!(approx(vals(Combine::Intersect), [0.0, 0.0, 0.5, 1.0]));
        // Alles abgezogen → keine Auswahl mehr
        assert!(combine(Some(&old), &[1.0; 4], Combine::Subtract, 4, 1).is_none());
        // Abziehen ohne Auswahl ergibt nichts
        assert!(combine(None, &new, Combine::Subtract, 4, 1).is_none());
    }

    #[test]
    fn wand_contiguous_and_global() {
        let mut img = Raster::filled(5, 1, BitDepth::F32, [0.0, 0.0, 0.0, 1.0]);
        img.paste(&Raster::filled(1, 1, BitDepth::F32, [1.0; 4]), 0, 0);
        img.paste(&Raster::filled(1, 1, BitDepth::F32, [1.0; 4]), 4, 0);
        assert_eq!(
            magic_wand(&img, 0, 0, 0.1, true),
            vec![1.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            magic_wand(&img, 0, 0, 0.1, false),
            vec![1.0, 0.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn modify_expands_and_contracts() {
        let mut v = vec![0.0; 49];
        v[24] = 1.0; // Mitte eines 7×7
        let dot = gray8(&v, 7, 7);
        let grown = modify(&dot, Modify::Expand, 2.0).unwrap();
        let g = gray_values(&grown);
        assert_eq!(g[24 - 2], 1.0, "2 px left");
        assert_eq!(g[0], 0.0, "corner stays");
        let back = gray_values(&modify(&grown, Modify::Contract, 2.0).unwrap());
        assert_eq!(back, gray_values(&dot));
        assert!(modify(&dot, Modify::Contract, 1.0).is_none(), "gone");
    }

    #[test]
    fn inverse_and_outline() {
        let sel = from_values(
            &rasterize_polygon(&rect_points([1.0, 1.0], [3.0, 2.0]), 4, 3),
            4,
            3,
        )
        .unwrap();
        // Rechteck 2×1: 2 waagerechte + 2 senkrechte Segmente
        let segs = outline(&sel);
        assert_eq!(segs.len(), 4, "{segs:?}");
        assert!(segs.contains(&[[1.0, 1.0], [3.0, 1.0]]));
        let inv = inverse(Some(&sel), 4, 3).unwrap();
        assert_eq!(gray_values(&inv)[0], 1.0);
        assert!(inverse(Some(&all(4, 3)), 4, 3).is_none());
    }

    #[test]
    fn edit_clears_and_fills_selected_pixels_only() {
        let sel = gray8(&[1.0, 0.0, 0.5], 3, 1);
        let mut img = Raster::filled(3, 1, BitDepth::U16, [1.0; 4]);
        assert!(edit(&mut img, &sel, Edit::Clear));
        assert_eq!(img.color_at(0, 0)[3], 0.0);
        assert_eq!(img.color_at(1, 0)[3], 1.0);
        assert!((img.color_at(2, 0)[3] - 0.5).abs() < 0.01);

        let mut img = Raster::filled(3, 1, BitDepth::F32, [0.0, 0.0, 0.0, 1.0]);
        edit(&mut img, &sel, Edit::Fill([1.0, 0.5, 0.0, 1.0]));
        assert!((img.color_at(0, 0)[1] - 0.5).abs() < 0.01, "sRGB color");
        assert_eq!(img.color_at(1, 0)[1], 0.0);
    }
}
