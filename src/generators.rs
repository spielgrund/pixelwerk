//! Generatoren: erzeugen ein Bild in Leinwandgröße (Farbfläche, Verlauf, Rauschen, Muster,
//! Zellen …).
//! Eine Generator-Ebene verhält sich sonst wie eine Bildebene: Effekte darüber wirken auf sie.

use std::sync::LazyLock;

use crate::params::{Param, Values};
use crate::raster::{BitDepth, Raster};
use crate::rng;

pub trait Generator: Send + Sync {
    /// Stabiler Name für Projektdateien – nie ändern.
    fn id(&self) -> &'static str;
    fn name(&self) -> &'static str;
    fn params(&self) -> &'static [Param];

    fn generate(&self, width: u32, height: u32, depth: BitDepth, v: &Values) -> Raster;
}

pub static GENERATORS: &[&dyn Generator] = &[&SolidColor, &Gradient, &Noise, &Pattern, &Cells];

pub fn by_id(id: &str) -> Option<&'static dyn Generator> {
    GENERATORS.iter().copied().find(|g| g.id() == id)
}

pub struct SolidColor;

static SOLID_PARAMS: LazyLock<Vec<Param>> =
    LazyLock::new(|| vec![Param::color("color", "Color", [0.2, 0.45, 0.8, 1.0])]);

impl Generator for SolidColor {
    fn id(&self) -> &'static str {
        "solid"
    }
    fn name(&self) -> &'static str {
        "Solid color"
    }
    fn params(&self) -> &'static [Param] {
        &SOLID_PARAMS
    }
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values) -> Raster {
        Raster::filled(w, h, depth, v.color("color"))
    }
}

pub struct Gradient;

static GRADIENT_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("shape", "Shape", &["Linear", "Radial"], 0),
        Param::gradient(
            "gradient",
            "Colors",
            crate::curves::Gradient::two([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
        ),
        Param::choice("repeat", "Repeat", &["None", "Repeat", "Mirror"], 0)
            .tip("Beyond the end point: keep the last color, start again, or go back and forth"),
        Param::slider("x0", "Start X", -100.0, 200.0, 50.0)
            .unit(" %")
            .decimals(1)
            .tip("Drag the points on the canvas with the Move tool (V)"),
        Param::slider("y0", "Start Y", -100.0, 200.0, 0.0)
            .unit(" %")
            .decimals(1),
        Param::slider("x1", "End X", -100.0, 200.0, 50.0)
            .unit(" %")
            .decimals(1),
        Param::slider("y1", "End Y", -100.0, 200.0, 100.0)
            .unit(" %")
            .decimals(1),
    ]
});

impl Gradient {
    /// Start- und Endpunkt in Pixeln (gespeichert in Prozent der Leinwand).
    pub fn points(v: &Values, w: u32, h: u32) -> [[f32; 2]; 2] {
        let at = |x: &str, y: &str| [v.num(x) / 100.0 * w as f32, v.num(y) / 100.0 * h as f32];
        [at("x0", "y0"), at("x1", "y1")]
    }

    /// Punkt in Pixeln → Werte in Prozent.
    pub fn set_point(v: &mut Values, end: bool, p: [f32; 2], w: u32, h: u32) {
        let (kx, ky) = if end { ("x1", "y1") } else { ("x0", "y0") };
        let pct = |c: f32, size: u32| (c / size.max(1) as f32 * 100.0).clamp(-100.0, 200.0);
        v.set(kx, crate::params::Value::Num(pct(p[0], w)));
        v.set(ky, crate::params::Value::Num(pct(p[1], h)));
    }
}

/// Position im Verlauf je nach Wiederholung: aus (begrenzt), wiederholen, spiegeln.
fn repeat(t: f32, mode: usize) -> f32 {
    match mode {
        1 => t.rem_euclid(1.0),
        2 => {
            let m = t.rem_euclid(2.0);
            if m > 1.0 {
                2.0 - m
            } else {
                m
            }
        }
        _ => t.clamp(0.0, 1.0),
    }
}

impl Generator for Gradient {
    fn id(&self) -> &'static str {
        "gradient"
    }
    fn name(&self) -> &'static str {
        "Gradient"
    }
    fn params(&self) -> &'static [Param] {
        &GRADIENT_PARAMS
    }
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values) -> Raster {
        let gradient = v.gradient("gradient");
        let radial = v.choice("shape") == 1;
        let mode = v.choice("repeat");
        let [p0, p1] = Gradient::points(v, w, h);
        let d = [p1[0] - p0[0], p1[1] - p0[1]];
        let len2 = (d[0] * d[0] + d[1] * d[1]).max(1e-6);
        let len = len2.sqrt();

        Raster::from_fn(w, h, depth, |x, y| {
            let (dx, dy) = (x as f32 + 0.5 - p0[0], y as f32 + 0.5 - p0[1]);
            let t = if radial {
                (dx * dx + dy * dy).sqrt() / len
            } else {
                (dx * d[0] + dy * d[1]) / len2
            };
            gradient.sample(repeat(t, mode))
        })
    }
}

pub struct Noise;

static NOISE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("size", "Size", 1.0, 1000.0, 120.0)
            .unit(" px")
            .logarithmic(),
        Param::slider("octaves", "Octaves", 1.0, 8.0, 4.0),
        Param::slider("contrast", "Contrast", 0.0, 300.0, 100.0).unit(" %"),
        Param::toggle("color", "Color", false),
        Param::slider("variation", "Variation", 0.0, 100.0, 0.0)
            .tip("Another pattern with the same look"),
    ]
});

/// Wert-Rauschen mit weicher Interpolation auf einem Gitter der Weite 1.
fn value_noise(seed: u64, x: f32, y: f32) -> f32 {
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (smooth(fx), smooth(fy));
    let at = |i: f32, j: f32| rng::unit(seed, i as i32 as u32, j as i32 as u32);
    let top = at(x0, y0) + (at(x0 + 1.0, y0) - at(x0, y0)) * sx;
    let bottom = at(x0, y0 + 1.0) + (at(x0 + 1.0, y0 + 1.0) - at(x0, y0 + 1.0)) * sx;
    top + (bottom - top) * sy
}

fn fractal(seed: u64, x: f32, y: f32, octaves: u32) -> f32 {
    let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for o in 0..octaves {
        sum += value_noise(rng::stream(seed, o as u64), x * freq, y * freq) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}

impl Generator for Noise {
    fn id(&self) -> &'static str {
        "noise"
    }
    fn name(&self) -> &'static str {
        "Noise"
    }
    fn params(&self) -> &'static [Param] {
        &NOISE_PARAMS
    }
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values) -> Raster {
        let size = v.num("size").max(1.0);
        let octaves = v.num("octaves").round().clamp(1.0, 8.0) as u32;
        let contrast = v.num("contrast") / 100.0;
        let colored = v.bool("color");
        let seed = v.num("variation") as u64;
        Raster::from_fn(w, h, depth, |x, y| {
            let (fx, fy) = (x as f32 / size, y as f32 / size);
            let ch = |c: u64| {
                ((fractal(rng::stream(seed, 100 + c), fx, fy, octaves) - 0.5) * contrast + 0.5)
                    .clamp(0.0, 1.0)
            };
            if colored {
                [ch(0), ch(1), ch(2), 1.0]
            } else {
                let l = ch(0);
                [l, l, l, 1.0]
            }
        })
    }
}

/// Mittel aus `n`×`n` Proben pro Pixel (kantenglatte Muster).
fn supersample(n: u32, x: u32, y: u32, f: impl Fn(f32, f32) -> f32) -> f32 {
    let mut sum = 0.0;
    for j in 0..n {
        for i in 0..n {
            sum += f(
                x as f32 + (i as f32 + 0.5) / n as f32,
                y as f32 + (j as f32 + 0.5) / n as f32,
            );
        }
    }
    sum / (n * n) as f32
}

fn mix_colors(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
}

pub struct Pattern;

static PATTERN_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("shape", "Shape", &["Checker", "Stripes", "Dots", "Grid"], 0),
        Param::color("color1", "Color 1", [0.0, 0.0, 0.0, 1.0]),
        Param::color("color2", "Color 2", [1.0, 1.0, 1.0, 1.0]),
        Param::slider("size", "Size", 2.0, 1000.0, 50.0)
            .unit(" px")
            .logarithmic()
            .tip("Width of one tile"),
        Param::slider("width", "Width", 1.0, 99.0, 50.0)
            .unit(" %")
            .tip("Stripes: share of color 2 – Dots: diameter – Grid: line width"),
        Param::slider("angle", "Angle", -180.0, 180.0, 0.0).unit("°"),
    ]
});

impl Generator for Pattern {
    fn id(&self) -> &'static str {
        "pattern"
    }
    fn name(&self) -> &'static str {
        "Pattern"
    }
    fn params(&self) -> &'static [Param] {
        &PATTERN_PARAMS
    }
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values) -> Raster {
        let (c1, c2) = (v.color("color1"), v.color("color2"));
        let size = v.num("size").max(1.0);
        let width = v.num("width") / 100.0;
        let shape = v.choice("shape");
        let (sin, cos) = v.num("angle").to_radians().sin_cos();
        let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
        // Anteil von Farbe 2 an einem Punkt (in Kacheln, gedreht um die Bildmitte)
        let at = |px: f32, py: f32| -> f32 {
            let (dx, dy) = (px - cx, py - cy);
            let u = (dx * cos + dy * sin) / size;
            let v = (-dx * sin + dy * cos) / size;
            let (fu, fv) = (u - u.floor(), v - v.floor());
            let on = match shape {
                0 => (u.floor() + v.floor()).rem_euclid(2.0) >= 1.0,
                1 => fu < width,
                2 => (fu - 0.5).powi(2) + (fv - 0.5).powi(2) < (width / 2.0).powi(2),
                _ => fu < width || fv < width,
            };
            on as u8 as f32
        };
        Raster::from_fn(w, h, depth, |x, y| {
            mix_colors(c1, c2, supersample(4, x, y, at))
        })
    }
}

pub struct Cells;

static CELLS_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("look", "Look", &["Distance", "Edges", "Flat"], 0)
            .tip("Distance: bright away from the cell centers – Edges: lines between the cells – Flat: one gray per cell"),
        Param::slider("size", "Size", 4.0, 1000.0, 80.0)
            .unit(" px")
            .logarithmic(),
        Param::slider("jitter", "Irregularity", 0.0, 100.0, 100.0)
            .unit(" %")
            .tip("0 %: a regular grid"),
        Param::slider("edge", "Edge width", 1.0, 50.0, 4.0)
            .unit(" px")
            .tip("Only for Edges"),
        Param::slider("variation", "Variation", 0.0, 100.0, 0.0)
            .tip("Another pattern with the same look"),
    ]
});

impl Generator for Cells {
    fn id(&self) -> &'static str {
        "cells"
    }
    fn name(&self) -> &'static str {
        "Cells"
    }
    fn params(&self) -> &'static [Param] {
        &CELLS_PARAMS
    }
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values) -> Raster {
        let size = v.num("size").max(1.0);
        let jitter = v.num("jitter") / 100.0;
        let edge = v.num("edge") / size;
        let look = v.choice("look");
        let seed = v.num("variation") as u64;
        let point = |i: i32, j: i32| -> [f32; 2] {
            let (a, b) = (i as u32, j as u32);
            [
                i as f32 + 0.5 + (rng::unit(rng::stream(seed, 1), a, b) - 0.5) * jitter,
                j as f32 + 0.5 + (rng::unit(rng::stream(seed, 2), a, b) - 0.5) * jitter,
            ]
        };
        let at = |px: f32, py: f32| -> f32 {
            let (u, v) = (px / size, py / size);
            let (ci, cj) = (u.floor() as i32, v.floor() as i32);
            // Nächster und zweitnächster Zellpunkt
            let (mut f1, mut f2, mut cell) = (f32::MAX, f32::MAX, (0, 0));
            for j in cj - 1..=cj + 1 {
                for i in ci - 1..=ci + 1 {
                    let p = point(i, j);
                    let d = ((p[0] - u).powi(2) + (p[1] - v).powi(2)).sqrt();
                    if d < f1 {
                        (f2, f1, cell) = (f1, d, (i, j));
                    } else if d < f2 {
                        f2 = d;
                    }
                }
            }
            match look {
                0 => (f1 / 0.75).min(1.0),
                // Abstand zur Grenze zweier Zellen ≈ (f2 − f1) / 2
                1 => (((f2 - f1) / 2.0) >= edge / 2.0) as u8 as f32,
                _ => rng::unit(rng::stream(seed, 3), cell.0 as u32, cell.1 as u32),
            }
        };
        let samples = if look == 0 { 1 } else { 3 };
        Raster::from_fn(w, h, depth, |x, y| {
            let g = supersample(samples, x, y, at);
            [g, g, g, 1.0]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generators_fill_canvas_in_every_depth() {
        for &g in GENERATORS {
            for d in BitDepth::ALL {
                let v = Values::defaults(g.params());
                let r = g.generate(13, 5, d, &v);
                assert_eq!((r.dimensions(), r.depth()), ((13, 5), d), "{}", g.name());
                assert!(r.region_eq(&g.generate(13, 5, d, &v), 0, 0, 13, 5));
            }
        }
    }

    #[test]
    fn patterns_alternate_between_their_two_colors() {
        use crate::params::Value;
        let mut v = Values::defaults(Pattern.params());
        v.set("size", Value::Num(10.0));
        let r = Pattern.generate(40, 40, BitDepth::U16, &v);
        // Schachbrett um die Bildmitte: Nachbarkacheln verschieden, schwarz/weiß
        let (a, b) = (r.color_at(25, 25), r.color_at(35, 25));
        assert!(
            a[0] < 0.01 && b[0] > 0.99 || a[0] > 0.99 && b[0] < 0.01,
            "{a:?} {b:?}"
        );
        assert_eq!(r.color_at(25, 25), r.color_at(35, 35));
        // Punkte: Mitte einer Kachel Farbe 2, Ecke Farbe 1
        v.set("shape", Value::Choice(2));
        let r = Pattern.generate(40, 40, BitDepth::U16, &v);
        assert!(r.color_at(25, 25)[0] > 0.99 && r.color_at(20, 20)[0] < 0.5);
    }

    #[test]
    fn cells_have_edges_and_flat_areas() {
        use crate::params::Value;
        let mut v = Values::defaults(Cells.params());
        v.set("size", Value::Num(16.0));
        v.set("look", Value::Choice(1));
        let r = Cells.generate(64, 64, BitDepth::U8, &v);
        let dark = (0..64 * 64)
            .filter(|i| r.color_at(i % 64, i / 64)[0] < 0.5)
            .count();
        assert!(
            (64 * 64 / 20..64 * 64 / 2).contains(&dark),
            "edges cover {dark} px"
        );
        v.set("look", Value::Choice(2));
        let flat = Cells.generate(64, 64, BitDepth::U8, &v);
        let grays: std::collections::HashSet<u8> = (0..64 * 64)
            .map(|i| (flat.color_at(i % 64, i / 64)[0] * 255.0) as u8)
            .collect();
        assert!(grays.len() > 8, "{} grays", grays.len());
        v.set("variation", Value::Num(1.0));
        assert!(!flat.region_eq(&Cells.generate(64, 64, BitDepth::U8, &v), 0, 0, 64, 64));
    }

    #[test]
    fn linear_gradient_runs_from_start_to_end() {
        use crate::params::Value;
        let mut v = Values::defaults(Gradient.params());
        for (k, n) in [("x0", 0.0), ("y0", 50.0), ("x1", 100.0), ("y1", 50.0)] {
            v.set(k, Value::Num(n));
        }
        let r = Gradient.generate(100, 1, BitDepth::U16, &v);
        let (left, right) = (r.color_at(0, 0), r.color_at(99, 0));
        assert!(left[0] < 0.02 && right[0] > 0.98, "{left:?} {right:?}");
        // Endpunkt in der Mitte: wiederholen beginnt neu, spiegeln läuft zurück
        v.set("x1", Value::Num(50.0));
        v.set("repeat", Value::Choice(1));
        let r = Gradient.generate(100, 1, BitDepth::U16, &v);
        assert!(r.color_at(52, 0)[0] < 0.2, "repeat starts again");
        v.set("repeat", Value::Choice(2));
        let r = Gradient.generate(100, 1, BitDepth::U16, &v);
        assert!(r.color_at(52, 0)[0] > 0.8, "mirror goes back");
        assert!(r.color_at(99, 0)[0] < 0.2);
        // Punkte setzen und lesen
        Gradient::set_point(&mut v, true, [25.0, 1.0], 100, 1);
        assert_eq!(Gradient::points(&v, 100, 1)[1], [25.0, 1.0]);
    }
}
