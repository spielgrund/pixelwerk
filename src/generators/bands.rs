//! Farbbänder aus GlitchR: eine Form (linear, gespiegelt, radial, Winkel, Raute, Quadrat,
//! Spirale) läuft mehrmals durch einen Verlauf – weich, in harten Stufen oder hart an den
//! Farbstopps –, gebogen von Wellen und Turbulenz.

use std::f64::consts::PI;
use std::sync::LazyLock;

use rayon::prelude::*;

use super::Generator;
use crate::effects::pixels::Px;
use crate::effects::reduce::gradient_of;
use crate::noise::Noise;
use crate::params::{Param, Values};
use crate::raster::{BitDepth, Raster};

pub struct ColorBands;

const NEON_RINGS: &[(f32, u32)] = &[
    (0.0, 0xE8123C),
    (1.0 / 6.0, 0xFF8A1C),
    (2.0 / 6.0, 0xFFE11E),
    (3.0 / 6.0, 0x9EE02C),
    (4.0 / 6.0, 0x1EC6E8),
    (5.0 / 6.0, 0x5B5CF0),
    (1.0, 0xE8123C),
];

static PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::gradient("gradient", "Gradient", gradient_of(NEON_RINGS)),
        Param::choice(
            "shape",
            "Shape",
            &["Linear", "Mirrored", "Radial", "Angle", "Diamond", "Square", "Spiral"],
            0,
        ),
        Param::choice("transition", "Transitions", &["Smooth", "Hard steps", "Hard at the stops"], 2)
            .tip("Smooth: as the gradient · Hard steps: even steps, each in the gradient's color there · Hard at the stops: every color stop's color holds until the next stop"),
        Param::slider("steps", "Steps", 2.0, 64.0, 6.0)
            .decimals(0)
            .tip("Hard steps: how many per run through the gradient"),
        Param::slider("softness", "Edge softness", 0.0, 200.0, 0.0)
            .unit(" px")
            .decimals(1)
            .tip("Of the hard edges: 0 = sharp (anti-aliased)"),
        Param::slider("repeats", "Repeats", 1.0, 64.0, 4.0)
            .decimals(0)
            .tip("The gradient runs through several times"),
        Param::toggle("mirror", "Mirror repeats", false)
            .tip("Every second repeat runs back; off: hard jumps"),
        Param::slider("shift", "Shift", -1000.0, 1000.0, 0.0)
            .unit(" %")
            .decimals(1)
            .tip("Shifts the bands along"),
        Param::slider("angle", "Angle", -180.0, 180.0, 0.0).unit("°"),
        Param::slider("x", "Center X", -100.0, 200.0, 50.0)
            .unit(" %")
            .decimals(1),
        Param::slider("y", "Center Y", -100.0, 200.0, 50.0)
            .unit(" %")
            .decimals(1),
        Param::slider("size", "Size", 1.0, 500.0, 100.0)
            .unit(" %")
            .decimals(1)
            .logarithmic()
            .tip("Length of the gradient, of the larger side of the canvas"),
        Param::slider("waves", "Waves", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("Bends the bands into waves"),
        Param::slider("wave_length", "Wave length", 1.0, 100.0, 25.0)
            .unit(" %")
            .tip("Of the size"),
        Param::slider("turbulence", "Turbulence", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("Bends the bands along noise – organic, flowing"),
        Param::slider("turbulence_size", "Turbulence size", 1.0, 100.0, 30.0)
            .unit(" %")
            .tip("Of the size"),
        Param::slider("variation", "Variation", 0.0, 100.0, 0.0)
            .tip("Another turbulence with the same look"),
    ]
});

impl Generator for ColorBands {
    fn id(&self) -> &'static str {
        "color_bands"
    }
    fn name(&self) -> &'static str {
        "Color Bands"
    }
    fn params(&self) -> &'static [Param] {
        &PARAMS
    }
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values) -> Raster {
        let gradient = v.gradient("gradient");
        let noise = Noise::new(v.num("variation") as u64);
        let shape = v.choice("shape");
        let transition = v.choice("transition");
        let steps = v.num("steps").round().max(2.0) as usize;
        let soft = v.num("softness") as f64;
        let repeats = v.num("repeats").round().max(1.0);
        let mirror = v.bool("mirror");
        let shift = v.num("shift") as f64 / 100.0;
        let a = (v.num("angle") as f64).to_radians();
        let (ca, sa) = (a.cos(), a.sin());
        let cx = v.num("x") as f64 / 100.0 * w as f64;
        let cy = v.num("y") as f64 / 100.0 * h as f64;
        let size = (v.num("size") as f64 / 100.0 * w.max(h) as f64).max(1.0);
        let waves = v.num("waves") as f64 / 100.0;
        let wave_len = (v.num("wave_length") as f64 / 100.0 * size).max(1.0);
        let turb = v.num("turbulence") as f64 / 100.0;
        let turb_size = (v.num("turbulence_size") as f64 / 100.0 * size).max(1.0);
        let repeats_f = repeats as f64;

        // Wo (x, y) im Verlauf liegt, vor dem Falten der Wiederholungen: 0..1 für einen Lauf
        let value = |x: f64, y: f64| {
            let (mut dx, mut dy) = (x - cx, y - cy);
            if turb > 0.0 {
                dx += turb * size * 0.15 * noise.fbm(x / turb_size, y / turb_size, 3);
                dy += turb * size * 0.15 * noise.fbm(x / turb_size + 31.4, y / turb_size - 17.2, 3);
            }
            let mut u = dx * ca + dy * sa;
            let vv = -dx * sa + dy * ca;
            if waves > 0.0 {
                u += waves * wave_len * 0.25 * (vv / wave_len * 2.0 * PI).sin();
            }
            let half = size / 2.0;
            match shape {
                1 => u.abs() / half,
                2 => u.hypot(vv) / half,
                3 => vv.atan2(u) / (2.0 * PI) + 0.5,
                4 => (u.abs() + vv.abs()) / half,
                5 => u.abs().max(vv.abs()) / half,
                6 => vv.atan2(u) / (2.0 * PI) + 0.5 + u.hypot(vv) / half,
                _ => u / size + 0.5,
            }
        };
        let fold = |t: f64| {
            if repeats == 1.0 && shift == 0.0 {
                t.clamp(0.0, 1.0)
            } else if mirror {
                let m = t - 2.0 * (t / 2.0).floor();
                if m > 1.0 {
                    2.0 - m
                } else {
                    m
                }
            } else {
                let f = t - t.floor();
                if f == 0.0 && t > 0.0 {
                    1.0
                } else {
                    f
                }
            }
        };
        // harte Kanten: die Grenzen und die Farbe nach jeder
        let (edges, colors): (Vec<f64>, Vec<[f32; 4]>) = match transition {
            1 => (
                (1..steps).map(|i| i as f64 / steps as f64).collect(),
                (0..steps)
                    .map(|i| gradient.sample(i as f32 / (steps - 1) as f32))
                    .collect(),
            ),
            2 => (
                gradient.0[1..].iter().map(|s| s.pos as f64).collect(),
                gradient.0.iter().map(|s| s.color).collect(),
            ),
            _ => (Vec::new(), Vec::new()),
        };
        let (wu, hu) = (w as usize, h as usize);
        let data = (0..wu * hu)
            .into_par_iter()
            .map(|i| {
                let (px, py) = ((i % wu) as f64 + 0.5, (i / wu) as f64 + 0.5);
                let raw = value(px, py) * repeats_f + shift;
                let t = fold(raw);
                if transition == 0 || colors.is_empty() {
                    return gradient.sample(t as f32);
                }
                // wie weit ein Pixel im Verlauf weiterrückt: die Breite, über die eine Kante weich wird
                let dx = (value(px + 1.0, py) * repeats_f + shift - raw).abs();
                let dy = (value(px, py + 1.0) * repeats_f + shift - raw).abs();
                let foot = (dx + dy).min(0.25);
                // Weichheit in Pixeln: so viele Pixel breit wie gewünscht
                let d = (foot * (1.0 + soft)).max(1e-6);
                let mut c = colors[0];
                for (j, &e) in edges.iter().enumerate() {
                    let s = ((t - e) / d + 0.5).clamp(0.0, 1.0) as f32;
                    if s <= 0.0 {
                        break;
                    }
                    let n = colors[j + 1];
                    for k in 0..4 {
                        c[k] += (n[k] - c[k]) * s;
                    }
                }
                c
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
    fn hard_bands_hold_the_stop_colors() {
        let mut v = Values::defaults(ColorBands.params());
        v.set("repeats", Value::Num(1.0));
        let r = ColorBands.generate(120, 10, BitDepth::U8, &v);
        // erstes Sechstel: Karminrot (0xE8123C)
        let c = r.color_at(8, 5);
        assert!((c[0] - 0.91).abs() < 0.02 && c[1] < 0.1, "{c:?}");
        // jede Farbe hält bis zum nächsten Stopp
        assert_eq!(r.color_at(3, 5), r.color_at(15, 5));
        v.set("transition", Value::Choice(0));
        let smooth = ColorBands.generate(120, 10, BitDepth::U8, &v);
        assert_ne!(smooth.color_at(3, 5), smooth.color_at(15, 5));
    }
}
