//! Generatoren: erzeugen ein Bild in Leinwandgröße (Farbfläche, Verlauf, Rauschen …).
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

    fn random(&self) -> bool {
        false
    }

    fn generate(&self, width: u32, height: u32, depth: BitDepth, v: &Values, seed: u64) -> Raster;
}

pub static GENERATORS: &[&dyn Generator] = &[&SolidColor, &Gradient, &Noise];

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
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values, _: u64) -> Raster {
        Raster::filled(w, h, depth, v.color("color"))
    }
}

pub struct Gradient;

static GRADIENT_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("shape", "Shape", &["Linear", "Radial"], 0),
        Param::color("a", "Start", [0.05, 0.05, 0.1, 1.0]),
        Param::color("b", "End", [0.95, 0.6, 0.3, 1.0]),
        Param::slider("angle", "Angle", -180.0, 180.0, 90.0).unit("°"),
        Param::slider("scale", "Size", 10.0, 300.0, 100.0).unit(" %"),
    ]
});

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
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values, _: u64) -> Raster {
        let (a, b) = (v.color("a"), v.color("b"));
        let radial = v.choice("shape") == 1;
        let (sin, cos) = v.num("angle").to_radians().sin_cos();
        let scale = v.num("scale") / 100.0;
        let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
        // Halbe Ausdehnung des Bildes in Richtung des Winkels
        let half = (cx * cos.abs() + cy * sin.abs()).max(1.0) * scale;
        let radius = (cx * cx + cy * cy).sqrt().max(1.0) * scale;

        Raster::from_fn(w, h, depth, |x, y| {
            let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
            let t = if radial {
                (dx * dx + dy * dy).sqrt() / radius
            } else {
                ((dx * cos + dy * sin) / half + 1.0) / 2.0
            }
            .clamp(0.0, 1.0);
            std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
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
    fn random(&self) -> bool {
        true
    }
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values, seed: u64) -> Raster {
        let size = v.num("size").max(1.0);
        let octaves = v.num("octaves").round().clamp(1.0, 8.0) as u32;
        let contrast = v.num("contrast") / 100.0;
        let colored = v.bool("color");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generators_fill_canvas_in_every_depth() {
        for &g in GENERATORS {
            for d in BitDepth::ALL {
                let v = Values::defaults(g.params());
                let r = g.generate(13, 5, d, &v, 1);
                assert_eq!((r.dimensions(), r.depth()), ((13, 5), d), "{}", g.name());
                assert!(r.region_eq(&g.generate(13, 5, d, &v, 1), 0, 0, 13, 5));
            }
        }
    }

    #[test]
    fn linear_gradient_runs_from_start_to_end() {
        let mut v = Values::defaults(Gradient.params());
        v.set("angle", crate::params::Value::Num(0.0));
        let r = Gradient.generate(100, 1, BitDepth::U16, &v, 0);
        let (left, right) = (r.color_at(0, 0), r.color_at(99, 0));
        assert!(
            (left[0] - 0.05).abs() < 0.02 && (right[0] - 0.95).abs() < 0.02,
            "{left:?} {right:?}"
        );
    }
}
