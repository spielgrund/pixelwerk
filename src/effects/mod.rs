//! Effekte: arbeiten als Effekt- oder Einstellungsebene auf einem Bild.
//!
//! Neuen Effekt hinzufügen:
//! 1. Struct anlegen und [`Effect`] implementieren; die Einstellungen als
//!    `static …: LazyLock<Vec<Param>>` beschreiben – die Oberfläche entsteht daraus.
//! 2. In [`EFFECTS`] eintragen.
//!
//! Für 8, 16 und 32 Bit gleichermaßen:
//! - Pro-Pixel: `src.map_perceptual(|[r, g, b, a]| …)` (Werte 0..1, wahrnehmungsnah;
//!   bei 32 Bit sind Werte über 1.0 möglich) bzw. `map_perceptual_xy` mit Position
//! - `imageops`: `map_raster!(src, img => imageops::…(img))` – bei 32 Bit in linearem Licht
//!
//! `apply` darf die Eingabe nie verändern, muss ein Bild derselben Größe und Bit-Tiefe
//! liefern und bei gleichen Werten und gleichem Seed immer dasselbe Ergebnis haben
//! (sonst funktioniert der Render-Cache nicht).

use std::sync::LazyLock;

use image::imageops;

use crate::params::{Param, Values};
use crate::raster::{map_raster, Raster};
use crate::rng;

pub trait Effect: Send + Sync {
    /// Stabiler Name für Projektdateien – nie ändern.
    fn id(&self) -> &'static str;
    fn name(&self) -> &'static str;
    fn params(&self) -> &'static [Param];

    /// Ob der Seed das Ergebnis beeinflusst („Neu würfeln“ ergibt Sinn).
    fn random(&self) -> bool {
        false
    }

    /// How many pixels around a pixel the effect reads (e.g. blur radius). The renderer
    /// uses it to recompute only the area around a change (e.g. a brush stroke).
    fn margin(&self, _v: &Values) -> u32 {
        0
    }

    /// `origin`: position of `src`'s top-left pixel in the whole image. `src` may be a
    /// cut-out; effects whose result depends on the position (noise) must add it.
    fn apply(&self, src: &Raster, v: &Values, seed: u64, origin: [u32; 2]) -> Raster;
}

/// Alle Effekte in Menü-Reihenfolge.
pub static EFFECTS: &[&dyn Effect] = &[
    &BrightnessContrast,
    &Curves,
    &GradientMap,
    &Tint,
    &Grayscale,
    &Invert,
    &Grain,
    &Blur,
];

pub fn by_id(id: &str) -> Option<&'static dyn Effect> {
    EFFECTS.iter().copied().find(|e| e.id() == id)
}

// --- Farbe --------------------------------------------------------------------

/// Gradationskurven: erst die Kurve des Kanals, dann die Gesamtkurve (wie in Photoshop).
pub struct Curves;

static CURVES_PARAMS: LazyLock<Vec<Param>> =
    LazyLock::new(|| vec![Param::curves("curves", "Curves")]);

impl Effect for Curves {
    fn id(&self) -> &'static str {
        "curves"
    }
    fn name(&self) -> &'static str {
        "Curves"
    }
    fn params(&self) -> &'static [Param] {
        &CURVES_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: [u32; 2]) -> Raster {
        let c = v.curves("curves");
        let master = c.master.sampler();
        let ch = [c.red.sampler(), c.green.sampler(), c.blue.sampler()];
        src.map_perceptual(|[r, g, b, a]| {
            let f = |i: usize, x: f32| master.eval(ch[i].eval(x));
            [f(0, r), f(1, g), f(2, b), a]
        })
    }
}

/// Verlaufsumsetzung: Helligkeit → Farbe des Verlaufs (dunkel = links, hell = rechts).
pub struct GradientMap;

static GRADIENT_MAP_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![Param::gradient(
        "gradient",
        "Gradient",
        crate::curves::Gradient::two([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
    )]
});

impl Effect for GradientMap {
    fn id(&self) -> &'static str {
        "gradient_map"
    }
    fn name(&self) -> &'static str {
        "Gradient Map"
    }
    fn params(&self) -> &'static [Param] {
        &GRADIENT_MAP_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: [u32; 2]) -> Raster {
        let g = v.gradient("gradient");
        src.map_perceptual(|[r, g2, b, a]| {
            let l = (0.299 * r + 0.587 * g2 + 0.114 * b).clamp(0.0, 1.0);
            let c = g.sample(l);
            [c[0], c[1], c[2], a * c[3]]
        })
    }
}

pub struct Grayscale;

static NO_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(Vec::new);

impl Effect for Grayscale {
    fn id(&self) -> &'static str {
        "grayscale"
    }
    fn name(&self) -> &'static str {
        "Grayscale"
    }
    fn params(&self) -> &'static [Param] {
        &NO_PARAMS
    }
    fn apply(&self, src: &Raster, _: &Values, _: u64, _: [u32; 2]) -> Raster {
        src.map_perceptual(|[r, g, b, a]| {
            let l = 0.299 * r + 0.587 * g + 0.114 * b;
            [l, l, l, a]
        })
    }
}

pub struct Invert;

impl Effect for Invert {
    fn id(&self) -> &'static str {
        "invert"
    }
    fn name(&self) -> &'static str {
        "Invert"
    }
    fn params(&self) -> &'static [Param] {
        &NO_PARAMS
    }
    fn apply(&self, src: &Raster, _: &Values, _: u64, _: [u32; 2]) -> Raster {
        src.map_perceptual(|[r, g, b, a]| [1.0 - r, 1.0 - g, 1.0 - b, a])
    }
}

pub struct BrightnessContrast;

static BC_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("brightness", "Brightness", -100.0, 100.0, 0.0).unit(" %"),
        Param::slider("contrast", "Contrast", -100.0, 100.0, 0.0).unit(" %"),
    ]
});

impl Effect for BrightnessContrast {
    fn id(&self) -> &'static str {
        "brightness_contrast"
    }
    fn name(&self) -> &'static str {
        "Brightness / Contrast"
    }
    fn params(&self) -> &'static [Param] {
        &BC_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: [u32; 2]) -> Raster {
        let offset = v.num("brightness") / 200.0;
        let factor = ((100.0 + v.num("contrast")) / 100.0).powi(2);
        let f = |x: f32| (x - 0.5) * factor + 0.5 + offset;
        src.map_perceptual(|[r, g, b, a]| [f(r), f(g), f(b), a])
    }
}

pub struct Tint;

static TINT_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::color("color", "Color", [0.85, 0.55, 0.25, 1.0]),
        Param::slider("amount", "Amount", 0.0, 100.0, 60.0).unit(" %"),
        Param::toggle("keep_light", "Preserve luminosity", true)
            .tip("Only tints the hue: light stays light, dark stays dark"),
    ]
});

impl Effect for Tint {
    fn id(&self) -> &'static str {
        "tint"
    }
    fn name(&self) -> &'static str {
        "Tint"
    }
    fn params(&self) -> &'static [Param] {
        &TINT_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: [u32; 2]) -> Raster {
        let [cr, cg, cb, _] = v.color("color");
        let t = v.num("amount") / 100.0;
        let keep = v.bool("keep_light");
        src.map_perceptual(|[r, g, b, a]| {
            let target = if keep {
                let l = 0.299 * r + 0.587 * g + 0.114 * b;
                // Farbe auf die Helligkeit des Pixels bringen (Multiplizieren bis Mitte, dann aufhellen)
                let tone = |c: f32| {
                    if l < 0.5 {
                        2.0 * l * c
                    } else {
                        1.0 - 2.0 * (1.0 - l) * (1.0 - c)
                    }
                };
                [tone(cr), tone(cg), tone(cb)]
            } else {
                [cr, cg, cb]
            };
            [
                r + (target[0] - r) * t,
                g + (target[1] - g) * t,
                b + (target[2] - b) * t,
                a,
            ]
        })
    }
}

// --- Struktur -----------------------------------------------------------------

pub struct Grain;

static GRAIN_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("amount", "Amount", 0.0, 100.0, 25.0).unit(" %"),
        Param::choice("kind", "Distribution", &["Uniform", "Gaussian"], 1),
        Param::toggle("mono", "Monochrome", true),
    ]
});

impl Effect for Grain {
    fn id(&self) -> &'static str {
        "grain"
    }
    fn name(&self) -> &'static str {
        "Grain"
    }
    fn params(&self) -> &'static [Param] {
        &GRAIN_PARAMS
    }
    fn random(&self) -> bool {
        true
    }
    fn apply(&self, src: &Raster, v: &Values, seed: u64, [ox, oy]: [u32; 2]) -> Raster {
        let amount = v.num("amount") / 100.0 * 0.5;
        let gauss = v.choice("kind") == 1;
        let mono = v.bool("mono");
        let noise = move |x: u32, y: u32, ch: u32| {
            let (x, y) = (x + ox, y + oy);
            let n = if gauss {
                // Summe von vier Gleichverteilungen ≈ Normalverteilung
                (0..4)
                    .map(|k| rng::unit(rng::stream(seed, ch as u64 * 4 + k), x, y))
                    .sum::<f32>()
                    / 2.0
                    - 1.0
            } else {
                rng::unit(rng::stream(seed, ch as u64), x, y) * 2.0 - 1.0
            };
            n * amount
        };
        src.map_perceptual_xy(|x, y, [r, g, b, a]| {
            if mono {
                let n = noise(x, y, 0);
                [r + n, g + n, b + n, a]
            } else {
                [
                    r + noise(x, y, 0),
                    g + noise(x, y, 1),
                    b + noise(x, y, 2),
                    a,
                ]
            }
        })
    }
}

pub struct Blur;

static BLUR_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![Param::slider("sigma", "Radius (σ)", 0.1, 50.0, 2.0)
        .decimals(1)
        .unit(" px")
        .logarithmic()]
});

impl Effect for Blur {
    fn id(&self) -> &'static str {
        "blur"
    }
    fn name(&self) -> &'static str {
        "Blur"
    }
    fn params(&self) -> &'static [Param] {
        &BLUR_PARAMS
    }
    fn margin(&self, v: &Values) -> u32 {
        // imageops::blur reads about 3 σ; a little extra keeps the cut-out exact
        (v.num("sigma") * 4.0).ceil() as u32 + 2
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: [u32; 2]) -> Raster {
        let sigma = v.num("sigma");
        map_raster!(src, img => imageops::blur(img, sigma))
    }
}

// --- Transformationen der ganzen Leinwand (Menü „Bild“) -------------------------

pub struct Transform {
    pub label: &'static str,
    /// Breite und Höhe tauschen.
    pub swaps_size: bool,
    pub apply: fn(&Raster) -> Raster,
    /// Wohin ein Punkt relativ zur Leinwand (0..1) wandert (Vektorpfade).
    pub point: fn([f32; 2]) -> [f32; 2],
}

pub static TRANSFORMS: &[Transform] = &[
    Transform {
        label: "Rotate 90° clockwise",
        swaps_size: true,
        apply: |r| map_raster!(r, img => imageops::rotate90(img)),
        point: |[u, v]| [1.0 - v, u],
    },
    Transform {
        label: "Rotate 90° counter-clockwise",
        swaps_size: true,
        apply: |r| map_raster!(r, img => imageops::rotate270(img)),
        point: |[u, v]| [v, 1.0 - u],
    },
    Transform {
        label: "Flip horizontal",
        swaps_size: false,
        apply: |r| map_raster!(r, img => imageops::flip_horizontal(img)),
        point: |[u, v]| [1.0 - u, v],
    },
    Transform {
        label: "Flip vertical",
        swaps_size: false,
        apply: |r| map_raster!(r, img => imageops::flip_vertical(img)),
        point: |[u, v]| [u, 1.0 - v],
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::BitDepth;

    fn defaults(e: &dyn Effect) -> Values {
        Values::defaults(e.params())
    }

    #[test]
    fn ids_are_unique() {
        let mut ids: Vec<_> = EFFECTS.iter().map(|e| e.id()).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), EFFECTS.len());
    }

    #[test]
    fn every_effect_keeps_size_and_depth_and_is_deterministic() {
        for &e in EFFECTS {
            for d in BitDepth::ALL {
                let src =
                    Raster::from_fn(9, 7, d, |x, y| [x as f32 / 9.0, y as f32 / 7.0, 0.5, 1.0]);
                let a = e.apply(&src, &defaults(e), 42, [0, 0]);
                let b = e.apply(&src, &defaults(e), 42, [0, 0]);
                assert_eq!(a.dimensions(), (9, 7), "{}", e.name());
                assert_eq!(a.depth(), d, "{}", e.name());
                assert!(
                    a.region_eq(&b, 0, 0, 9, 7),
                    "{} nicht reproduzierbar",
                    e.name()
                );
            }
        }
    }

    #[test]
    fn grain_depends_on_seed() {
        let src = Raster::filled(16, 16, BitDepth::U8, [0.5, 0.5, 0.5, 1.0]);
        let v = defaults(&Grain);
        assert!(!Grain.apply(&src, &v, 1, [0, 0]).region_eq(
            &Grain.apply(&src, &v, 2, [0, 0]),
            0,
            0,
            16,
            16
        ));
    }

    #[test]
    fn color_effects_match_across_depths() {
        for e in [
            &Grayscale as &dyn Effect,
            &Invert,
            &BrightnessContrast,
            &Tint,
        ] {
            let results: Vec<[f32; 4]> = BitDepth::ALL
                .iter()
                .map(|&d| {
                    e.apply(
                        &Raster::filled(2, 2, d, [0.7, 0.3, 0.1, 1.0]),
                        &defaults(e),
                        0,
                        [0, 0],
                    )
                    .color_at(0, 0)
                })
                .collect();
            for r in &results[1..] {
                for c in 0..4 {
                    assert!(
                        (r[c] - results[0][c]).abs() < 0.01,
                        "{}: {results:?}",
                        e.name()
                    );
                }
            }
        }
    }

    #[test]
    fn cut_out_matches_whole_image() {
        // Applying an effect to a cut-out (with margin) gives the same pixels as the whole image.
        let src = Raster::from_fn(40, 30, BitDepth::U8, |x, y| {
            [
                ((x * 7 + y * 3) % 17) as f32 / 16.0,
                y as f32 / 30.0,
                0.4,
                1.0,
            ]
        });
        for &e in EFFECTS {
            let v = defaults(e);
            let full = e.apply(&src, &v, 9, [0, 0]);
            let inner = crate::raster::Region {
                x: 18,
                y: 12,
                w: 5,
                h: 4,
            };
            let outer = inner.expand(e.margin(&v), 40, 30);
            let part = e.apply(&src.crop_region(outer), &v, 9, [outer.x, outer.y]);
            let part = part.crop(inner.x - outer.x, inner.y - outer.y, inner.w, inner.h);
            assert!(
                full.crop_region(inner)
                    .region_eq(&part, 0, 0, inner.w, inner.h),
                "{}",
                e.name()
            );
        }
    }

    #[test]
    fn rotate_swaps_dimensions() {
        let img = Raster::filled(4, 2, BitDepth::F32, [1.0; 4]);
        assert_eq!((TRANSFORMS[0].apply)(&img).dimensions(), (2, 4));
    }
}
