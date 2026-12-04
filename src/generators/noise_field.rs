//! Gerichtetes Rauschen aus GlitchR: Perlin, fraktal, Grate, Zellen, Wert-, weißes Rauschen
//! oder Voronoi. Entlang einer Richtung wechseln Größe, Streckung, Detail und Kontrast
//! stufenlos von einem Start- zu einem Endwert – über eine Reihe unverzerrter Rauschstufen,
//! die ineinander überblendet werden (die Koordinaten selbst zu strecken fächerte es auf).

use std::sync::LazyLock;

use rayon::prelude::*;

use super::Generator;
use crate::effects::pixels::Px;
use crate::noise::Noise;
use crate::params::{Param, Values};
use crate::raster::{BitDepth, Raster};

pub struct NoiseField;

static PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let size = |key, label, default| {
        Param::slider(key, label, 2.0, 1000.0, default)
            .unit(" px")
            .decimals(1)
            .logarithmic()
    };
    let stretch = |key, label| {
        Param::slider(key, label, 100.0, 1500.0, 100.0)
            .unit(" %")
            .tip("Pulls the noise into streaks along the direction")
    };
    let detail = |key, label| {
        Param::slider(key, label, 1.0, 8.0, 3.0)
            .decimals(1)
            .tip("Finer layers (fractal, ridged)")
    };
    let contrast = |key, label| Param::slider(key, label, 0.0, 400.0, 220.0).unit(" %");
    vec![
        Param::choice(
            "type",
            "Noise",
            &[
                "Perlin",
                "Fractal (fBm)",
                "Ridged",
                "Cells (Worley)",
                "Value noise",
                "White noise",
                "Voronoi",
            ],
            1,
        ),
        Param::slider("direction", "Direction", 0.0, 360.0, 0.0)
            .unit("°")
            .decimals(1)
            .tip("Along this direction the start values change into the end values"),
        size("size_start", "Size start", 40.0),
        size("size_end", "Size end", 160.0),
        stretch("stretch_start", "Stretch start"),
        stretch("stretch_end", "Stretch end"),
        detail("detail_start", "Detail start"),
        detail("detail_end", "Detail end"),
        contrast("contrast_start", "Contrast start"),
        contrast("contrast_end", "Contrast end"),
        Param::slider("offset", "Offset", 0.0, 2000.0, 0.0)
            .unit(" px")
            .decimals(1)
            .tip("Shifts the noise along the direction"),
        Param::color("color1", "Color 1", [0.0, 0.0, 0.0, 1.0]).tip("The dark spots"),
        Param::color("color2", "Color 2", [1.0; 4]).tip("The bright spots"),
        Param::slider("variation", "Variation", 0.0, 100.0, 0.0)
            .tip("Another pattern with the same look"),
    ]
});

impl Generator for NoiseField {
    fn id(&self) -> &'static str {
        "noise"
    }
    fn name(&self) -> &'static str {
        "Noise"
    }
    fn params(&self) -> &'static [Param] {
        &PARAMS
    }
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values) -> Raster {
        let noise = Noise::new(v.num("variation") as u64);
        let kind = v.choice("type");
        let dir = (v.num("direction") as f64).to_radians();
        let (ux, uy) = (dir.cos(), dir.sin());
        let (wf, hf) = (w as f64, h as f64);
        // die halbe Ausdehnung entlang der Richtung: t läuft 0..1 von einer Seite zur anderen
        let reach = ((wf * ux).abs() + (hf * uy).abs()).max(2.0) / 2.0;
        let num = |k: &str| v.num(k) as f64;
        let (ls0, ls1) = (
            num("size_start").max(0.1).ln(),
            num("size_end").max(0.1).ln(),
        );
        let (lt0, lt1) = (
            (num("stretch_start") / 100.0).ln(),
            (num("stretch_end") / 100.0).ln(),
        );
        let offset = num("offset");
        let range = (ls1 - ls0).abs().max((lt1 - lt0).abs());
        let levels = ((range / 1.35f64.ln()).ceil() as usize + 1).clamp(2, 24);
        let lerp = |a: &str, b: &str, t: f64| num(a) + (num(b) - num(a)) * t;
        let (c1, c2) = (v.color("color1"), v.color("color2"));

        // rohes Rauschen −1..1 der Stufe `level`
        let level = |level: usize, along: f64, across: f64, detail: f64| {
            let f = level as f64 / (levels - 1) as f64;
            let scale = (ls0 + (ls1 - ls0) * f).exp();
            let stretch = (lt0 + (lt1 - lt0) * f).exp();
            let nx = (along + offset) / (scale * stretch);
            let ny = across / scale;
            match kind {
                1 => noise.fractal(nx, ny, detail, false),
                2 => noise.fractal(nx, ny, detail, true),
                3 => noise.worley(nx, ny),
                4 => noise.value(nx, ny),
                5 => noise.white(nx.floor() as i64, ny.floor() as i64),
                6 => noise.voronoi(nx, ny),
                _ => noise.perlin(nx, ny),
            }
        };
        let (wu, hu) = (w as usize, h as usize);
        let data = (0..wu * hu)
            .into_par_iter()
            .map(|i| {
                let dx = (i % wu) as f64 + 0.5 - wf / 2.0;
                let dy = (i / wu) as f64 + 0.5 - hf / 2.0;
                let along = dx * ux + dy * uy;
                let across = -dx * uy + dy * ux;
                let t = (along / reach / 2.0 + 0.5).clamp(0.0, 1.0);
                let detail = lerp("detail_start", "detail_end", t);
                let contrast = lerp("contrast_start", "contrast_end", t) / 100.0;
                let n = if range < 1e-9 {
                    level(0, along, across, detail)
                } else {
                    // die beiden benachbarten Stufen überblenden
                    let pos = t * (levels - 1) as f64;
                    let k = (pos.floor() as usize).min(levels - 2);
                    let f = pos - k as f64;
                    let f = f * f * (3.0 - 2.0 * f);
                    let a = level(k, along, across, detail);
                    if f <= 0.0 {
                        a
                    } else {
                        a * (1.0 - f) + level(k + 1, along, across, detail) * f
                    }
                };
                let n = (n * 0.5 * contrast + 0.5).clamp(0.0, 1.0) as f32;
                std::array::from_fn(|c| c1[c] + (c2[c] - c1[c]) * n)
            })
            .collect();
        Px { w: wu, h: hu, data }.into_raster(depth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Value;

    #[test]
    fn every_noise_type_varies_between_the_two_colors() {
        for kind in 0..7 {
            let mut v = Values::defaults(NoiseField.params());
            v.set("type", Value::Choice(kind));
            v.set("size_start", Value::Num(6.0));
            v.set("size_end", Value::Num(12.0));
            let r = NoiseField.generate(48, 48, BitDepth::U8, &v);
            let lum: Vec<f32> = (0..48 * 48)
                .map(|i| r.color_at(i % 48, i / 48)[0])
                .collect();
            let (lo, hi) = lum
                .iter()
                .fold((1.0f32, 0.0f32), |(a, b), &l| (a.min(l), b.max(l)));
            assert!(hi - lo > 0.3, "type {kind}: {lo}..{hi}");
            let c = r.color_at(5, 5);
            assert!((c[0] - c[2]).abs() < 1e-6, "gray");
        }
    }
}
