//! Optics: Linsenfehler um eine optische Mitte – Wölbung (Tonne oder Kissen), chromatische
//! Aberration (rot/cyan oder spektral), Unschärfe zum Rand hin und Vignette.
//!
//! Die Stärke hängt vom Abstand zur Mitte ab, gemessen an der halben Diagonale der Leinwand
//! (Ecke = 1). Weil die Wölbung Pixel von weit her holen kann, liest Optics immer das ganze
//! Bild.

use std::sync::LazyLock;

use super::filters::{Linear, WHOLE};
use super::{At, Effect};
use crate::params::{Param, Values};
use crate::raster::Raster;

pub struct Optics;

static OPTICS_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("bulge", "Bulge", -100.0, 100.0, 0.0)
            .unit(" %")
            .tip("Positive: barrel distortion bulging outwards · negative: pincushion pulled inwards"),
        Param::toggle("fit", "Fill picture", true)
            .tip("Scales so that no empty borders appear; off: whatever lies outside becomes transparent"),
        Param::slider("cx", "Center X", -50.0, 150.0, 50.0)
            .unit(" %")
            .decimals(1)
            .tip("Optical center"),
        Param::slider("cy", "Center Y", -50.0, 150.0, 50.0)
            .unit(" %")
            .decimals(1),
        Param::slider("aberration", "Chromatic aberration", 0.0, 150.0, 8.0)
            .unit(" px")
            .decimals(1)
            .tip("Color fringes that grow towards the edge (shift at the corners)"),
        Param::toggle("spectral", "Spectral", false)
            .tip("Rainbow fringe across the whole spectrum instead of red/cyan"),
        Param::slider("edge_blur", "Edge blur", 0.0, 150.0, 0.0)
            .unit(" px")
            .decimals(1)
            .tip("Blur that grows towards the edge"),
        Param::slider("vignette", "Vignette", 0.0, 100.0, 40.0).unit(" %"),
        Param::slider("vignette_size", "Vignette size", 0.0, 150.0, 55.0)
            .unit(" %")
            .tip("Where the darkening starts (100 % = the corners)"),
        Param::slider("vignette_soft", "Vignette softness", 1.0, 100.0, 60.0).unit(" %"),
    ]
});

/// Spektralfarbe für `t` in −1 (violett) … 1 (rot), linear.
fn spectrum(t: f32) -> [f32; 3] {
    // Farbton von Violett (0.75) bis Rot (0.0)
    let h = (1.0 - (t + 1.0) / 2.0) * 0.75 * 6.0;
    let x = 1.0 - ((h % 2.0) - 1.0).abs();
    let rgb = match h as u32 {
        0 => [1.0, x, 0.0],
        1 => [x, 1.0, 0.0],
        2 => [0.0, 1.0, x],
        3 => [0.0, x, 1.0],
        _ => [x, 0.0, 1.0],
    };
    rgb.map(|v: f32| v.powf(2.2))
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Linear {
    /// Bilinear, außerhalb des Bildes transparent.
    fn sample_clear(&self, x: f32, y: f32) -> [f32; 4] {
        let (w, h) = (self.w as f32, self.h as f32);
        if x < -0.5 || y < -0.5 || x > w - 0.5 || y > h - 0.5 {
            return [0.0; 4];
        }
        self.sample(x, y)
    }
}

impl Effect for Optics {
    fn id(&self) -> &'static str {
        "optics"
    }
    fn name(&self) -> &'static str {
        "Optics"
    }
    fn params(&self) -> &'static [Param] {
        &OPTICS_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, at: At) -> Raster {
        let img = Linear::of(src);
        let c = at.center(v.num("cx"), v.num("cy"));
        let hd = at.half_diagonal();
        // Tonne: außen holt sie Pixel von weiter draußen
        let k = v.num("bulge") / 100.0 * 0.5;
        let fit = if v.bool("fit") && k > 0.0 {
            1.0 / (1.0 + k)
        } else {
            1.0
        };
        let ab = v.num("aberration") / hd;
        let spectral = v.bool("spectral");
        // Spektral: neun Wellenlängen, Gewichte so normiert, dass Weiß weiß bleibt
        let waves: Vec<(f32, [f32; 3])> = if spectral {
            let raw: Vec<(f32, [f32; 3])> = (0..9)
                .map(|i| {
                    let t = i as f32 / 8.0 * 2.0 - 1.0;
                    (t, spectrum(t))
                })
                .collect();
            let sum: [f32; 3] =
                std::array::from_fn(|ch| raw.iter().map(|(_, w)| w[ch]).sum::<f32>().max(1e-6));
            raw.into_iter()
                .map(|(t, w)| (t, std::array::from_fn(|ch| w[ch] / sum[ch])))
                .collect()
        } else {
            vec![
                (1.0, [1.0, 0.0, 0.0]),
                (0.0, [0.0, 1.0, 0.0]),
                (-1.0, [0.0, 0.0, 1.0]),
            ]
        };
        let edge = v.num("edge_blur");
        let soft = (edge > 0.0).then(|| img.blur(edge / 2.0));
        let vig = v.num("vignette") / 100.0;
        let vig_start = v.num("vignette_size") / 100.0;
        let vig_end = vig_start + v.num("vignette_soft") / 100.0;

        let out = img.map(|x, y| {
            let (dx, dy) = (x as f32 - c[0], y as f32 - c[1]);
            let r = (dx * dx + dy * dy).sqrt() / hd;
            let scale = fit * (1.0 + k * r * r);
            let blur_mix = soft.as_ref().map(|_| r.min(1.0).powi(2));
            // `clear`: außerhalb transparent; sonst wird das Randpixel fortgesetzt
            let fetch = |s: f32, clear: bool| -> [f32; 4] {
                let (sx, sy) = (c[0] + dx * s, c[1] + dy * s);
                let get = |l: &Linear| {
                    if clear {
                        l.sample_clear(sx, sy)
                    } else {
                        l.sample(sx, sy)
                    }
                };
                let sharp = get(&img);
                match (&soft, blur_mix) {
                    (Some(b), Some(m)) => {
                        let bl = get(b);
                        std::array::from_fn(|i| sharp[i] + (bl[i] - sharp[i]) * m)
                    }
                    _ => sharp,
                }
            };
            let mut p = if ab > 0.0 {
                // Die Farbsäume greifen am Bildrand nicht ins Leere; transparent wird nur,
                // was die Wölbung aus dem Bild schiebt
                let edge = fetch(scale, false)[3];
                let coverage = if edge > 1e-6 {
                    (fetch(scale, true)[3] / edge).min(1.0)
                } else {
                    0.0
                };
                let mut acc = [0.0; 4];
                for (t, w) in &waves {
                    let q = fetch(scale * (1.0 + t * ab * r), false);
                    for ch in 0..3 {
                        acc[ch] += q[ch] * w[ch];
                    }
                    acc[3] += q[3] / waves.len() as f32;
                }
                acc.map(|v| v * coverage)
            } else {
                fetch(scale, true)
            };
            if vig > 0.0 {
                // Wahrnehmungsnah abdunkeln (in linearem Licht wirkte es zu schwach)
                let f = (1.0 - vig * smoothstep(vig_start, vig_end, r)).powf(2.2);
                for ch in p.iter_mut().take(3) {
                    *ch *= f;
                }
            }
            p
        });
        out.into_raster(src)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Value;
    use crate::raster::BitDepth;

    fn neutral() -> Values {
        let mut v = Values::defaults(Optics.params());
        v.set("aberration", Value::Num(0.0));
        v.set("vignette", Value::Num(0.0));
        v
    }

    #[test]
    fn neutral_optics_change_nothing() {
        let src = Raster::from_fn(16, 10, BitDepth::U8, |x, y| {
            [x as f32 / 16.0, y as f32 / 10.0, 0.5, 1.0]
        });
        let out = Optics.apply(&src, &neutral(), 0, At::whole(&src));
        assert!(out.region_eq(&src, 0, 0, 16, 10));
    }

    #[test]
    fn vignette_darkens_the_corners_only() {
        let src = Raster::filled(40, 40, BitDepth::U8, [1.0; 4]);
        let mut v = neutral();
        v.set("vignette", Value::Num(80.0));
        let out = Optics.apply(&src, &v, 0, At::whole(&src));
        assert!(out.color_at(20, 20)[0] > 0.99);
        assert!(out.color_at(0, 0)[0] < 0.6);
    }

    #[test]
    fn aberration_splits_colors_at_the_edge() {
        // Weißes Quadrat in der Mitte: am Rand entstehen farbige Säume
        let src = Raster::from_fn(60, 60, BitDepth::U8, |x, y| {
            let inside = (15..45).contains(&x) && (15..45).contains(&y);
            let v = if inside { 1.0 } else { 0.0 };
            [v, v, v, 1.0]
        });
        for spectral in [false, true] {
            let mut v = neutral();
            v.set("aberration", Value::Num(20.0));
            v.set("spectral", Value::Bool(spectral));
            let out = Optics.apply(&src, &v, 0, At::whole(&src));
            let fringe = (10..20).any(|x| {
                let p = out.color_at(x, 30);
                (p[0] - p[2]).abs() > 0.2
            });
            assert!(fringe, "spectral {spectral}");
            let mid = out.color_at(30, 30);
            assert!(
                mid[0] > 0.95 && mid[2] > 0.95,
                "white stays white in the middle"
            );
        }
    }

    #[test]
    fn barrel_without_fit_leaves_empty_corners() {
        let src = Raster::filled(40, 30, BitDepth::U8, [1.0; 4]);
        let mut v = neutral();
        v.set("bulge", Value::Num(80.0));
        v.set("fit", Value::Bool(false));
        let out = Optics.apply(&src, &v, 0, At::whole(&src));
        assert_eq!(out.color_at(0, 0)[3], 0.0);
        v.set("fit", Value::Bool(true));
        let out = Optics.apply(&src, &v, 0, At::whole(&src));
        assert!(out.color_at(0, 0)[3] > 0.9);
    }
}
