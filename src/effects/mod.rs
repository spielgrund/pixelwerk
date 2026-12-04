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
//! liefern und bei gleichen Werten immer dasselbe Ergebnis haben
//! (sonst funktioniert der Render-Cache nicht).

mod color;
mod depth;
mod filters;
mod glitch;
mod grading;
mod keys;
mod light;
mod minmax;
mod normals;
mod optics;
pub(crate) mod pixels;
pub(crate) mod reduce;
mod tile;
mod warp;

pub use filters::Blur;

use std::sync::LazyLock;

use image::imageops;

use crate::params::{Param, Values};
use crate::raster::{map_raster, Raster};
use crate::rng;

/// Wo das Bild liegt, das ein Effekt bekommt: linke obere Ecke auf der Leinwand und Größe der
/// ganzen Leinwand. Beim Malen bekommt ein Effekt nur einen Ausschnitt – wer von der Position
/// abhängt (Rauschen, Verpixeln) oder eine Mitte braucht (Radial, Optik), rechnet damit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct At {
    pub origin: [u32; 2],
    pub canvas: [u32; 2],
}

impl At {
    /// Das ganze Bild (Tests, Effekte direkt anwenden).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn whole(r: &Raster) -> Self {
        let (w, h) = r.dimensions();
        At {
            origin: [0, 0],
            canvas: [w, h],
        }
    }

    /// Mitte in Pixeln des Ausschnitts für eine Position in Prozent der Leinwand.
    pub fn center(&self, x_pct: f32, y_pct: f32) -> [f32; 2] {
        [
            x_pct / 100.0 * self.canvas[0] as f32 - self.origin[0] as f32 - 0.5,
            y_pct / 100.0 * self.canvas[1] as f32 - self.origin[1] as f32 - 0.5,
        ]
    }

    /// Halbe Diagonale der Leinwand (Abstand Mitte → Ecke).
    pub fn half_diagonal(&self) -> f32 {
        let [w, h] = self.canvas.map(|v| v as f32);
        ((w * w + h * h).sqrt() / 2.0).max(1.0)
    }
}

/// `margin` für Effekte, die das ganze Bild ansehen (Hauptfarben, Fehlerverteilung, Flächen):
/// dann rechnet der Renderer immer die ganze Leinwand neu.
pub(crate) const WHOLE: u32 = u32::MAX;

pub trait Effect: Send + Sync {
    /// Stabiler Name für Projektdateien – nie ändern.
    fn id(&self) -> &'static str;
    fn name(&self) -> &'static str;
    fn params(&self) -> &'static [Param];

    /// How many pixels around a pixel the effect reads (e.g. blur radius). The renderer
    /// uses it to recompute only the area around a change (e.g. a brush stroke).
    fn margin(&self, _v: &Values) -> u32 {
        0
    }

    /// `at`: where `src` lies on the canvas and how big the canvas is. `src` may be a
    /// cut-out; effects whose result depends on the position (noise) must use it.
    fn apply(&self, src: &Raster, v: &Values, at: At) -> Raster;

    /// Liest einen verlinkten Pass (Displace, Variable Blur) – die Ebene bekommt dann eine
    /// Auswahl „Source“ wie eine Maske.
    fn uses_pass(&self) -> bool {
        false
    }

    /// Mit Pass: `pass` sind die Werte 0..1 des gewählten Kanals, ein Wert pro Pixel von
    /// `src` (gleicher Ausschnitt). `None`: kein Pass verlinkt oder er fehlt.
    fn apply_with_pass(&self, src: &Raster, _pass: Option<&[f32]>, v: &Values, at: At) -> Raster {
        self.apply(src, v, at)
    }
}

/// Alle Effekte, alphabetisch nach Namen (so erscheinen sie in den Menüs).
pub static EFFECTS: &[&dyn Effect] = &[
    &glitch::Bitcrush,
    &glitch::Bleed,
    &glitch::BlockGlitch,
    &Blur,
    &BrightnessContrast,
    &grading::ChannelMixer,
    &keys::ColorKey,
    &Curves,
    &glitch::Datamosh,
    &warp::NoiseDisplace,
    &filters::Displace,
    &reduce::Dither,
    &light::DropShadow,
    &grading::DuoTone,
    &color::Exposure,
    &reduce::FillAreas,
    &keys::FindKey,
    &light::Glow,
    &Grain,
    &Grayscale,
    &tile::Grid,
    &color::HueSaturation,
    &Invert,
    &warp::Kaleidoscope,
    &grading::LabColors,
    &color::Levels,
    &light::LightLeaks,
    &light::LightRays,
    &light::LightStreaks,
    &color::Lighting,
    &keys::LumaKey,
    &grading::LutEffect,
    &minmax::MinMax,
    &normals::Normals,
    &grading::Ocio,
    &optics::Optics,
    &reduce::PaletteFromImage,
    &filters::Pixelate,
    &glitch::PixelBleed,
    &glitch::PixelSort,
    &glitch::PixelStretch,
    &warp::Polar,
    &color::Posterize,
    &color::Ramp,
    &reduce::ReduceColors,
    &glitch::RgbDistort,
    &filters::Sharpen,
    &tile::Shift,
    &glitch::SliceShift,
    &glitch::Slitscan,
    &warp::SphereTransform,
    &filters::Structure,
    &color::Threshold,
    &tile::Tiling,
    &Tint,
    &tile::Transform,
    &grading::TriTone,
    &warp::Turbulence,
    &warp::Twist,
    &filters::VariableBlur,
    &grading::Vibrance,
    &depth::ZMap,
];

pub fn by_id(id: &str) -> Option<&'static dyn Effect> {
    EFFECTS.iter().copied().find(|e| e.id() == id)
}

// --- Farbe --------------------------------------------------------------------

/// Gradationskurven: erst die Kurve des Kanals, dann die Gesamtkurve (wie in Photoshop).
pub struct Curves;

static CURVES_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::curves("curves", "Curves"),
        Param::choice("target", "RGB curve on", &["Colors", "Brightness only"], 0).tip(
            "Colors: each channel is bent (contrast curves also saturate) ·              Brightness only: hue and saturation stay",
        ),
        Param::slider("amount", "Strength", 0.0, 100.0, 100.0).unit(" %"),
    ]
});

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
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let c = v.curves("curves");
        let master = c.master.sampler();
        let ch = [c.red.sampler(), c.green.sampler(), c.blue.sampler()];
        let luma_only = v.choice("target") == 1;
        let amount = v.num("amount") / 100.0;
        src.map_perceptual(|[r, g, b, a]| {
            // Erst die Kanalkurven (tönen), dann die RGB-Kurve
            let tinted = [ch[0].eval(r), ch[1].eval(g), ch[2].eval(b)];
            let out = if luma_only {
                let l = 0.299 * tinted[0] + 0.587 * tinted[1] + 0.114 * tinted[2];
                let k = if l > 1e-6 { master.eval(l) / l } else { 1.0 };
                if l > 1e-6 {
                    tinted.map(|x| x * k)
                } else {
                    [master.eval(0.0); 3]
                }
            } else {
                tinted.map(|x| master.eval(x))
            };
            let o = [r, g, b];
            let mix: [f32; 3] = std::array::from_fn(|i| o[i] + (out[i] - o[i]) * amount);
            [mix[0], mix[1], mix[2], a]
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
    fn apply(&self, src: &Raster, _: &Values, _: At) -> Raster {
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
    fn apply(&self, src: &Raster, _: &Values, _: At) -> Raster {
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
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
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
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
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

/// Filmkorn wie in GlitchR: Korngröße, weich oder kantig, feinere Körner dazwischen,
/// grau oder farbig, am stärksten in einem Tonbereich.
pub struct Grain;

static GRAIN_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("amount", "Amount", 0.0, 200.0, 35.0).unit(" %"),
        Param::slider("size", "Grain size", 0.5, 20.0, 1.5)
            .unit(" px")
            .decimals(1)
            .logarithmic()
            .tip("How big one grain is"),
        Param::slider("softness", "Softness", 0.0, 100.0, 50.0)
            .unit(" %")
            .tip("Crisp, square grains (0 %) or soft, round ones"),
        Param::slider("roughness", "Roughness", 0.0, 100.0, 40.0)
            .unit(" %")
            .tip("Finer grains among the big ones"),
        Param::slider("color", "Color", 0.0, 100.0, 15.0)
            .unit(" %")
            .tip("Gray grain (0 %) or each color channel grained on its own, like color film"),
        Param::choice(
            "response",
            "Strongest in",
            &["Mid tones (film)", "Evenly", "Shadows", "Highlights"],
            0,
        )
        .tip("Mid tones: as on film, blacks and whites stay cleaner"),
        Param::slider("variation", "Variation", 0.0, 100.0, 0.0)
            .tip("Another pattern with the same look"),
    ]
});

/// Etwa glockenförmiger Zufallswert −1..1 für den Gitterpunkt (x, y) der Schicht `k`.
fn grain_cell(x: i64, y: i64, k: u64, seed: u64) -> f32 {
    let h = rng::mix(seed ^ rng::mix((x as u64) << 32 ^ (y as u64 & 0xFFFF_FFFF)) ^ k);
    let part = |shift: u32| ((h >> shift) & 0x3FF) as f32 / 1023.0;
    (part(0) + part(10) + part(20) - 1.5) / 1.5
}

/// Korn der Schicht `k` bei (x, y) mit Körnern von `size` px – kantig bis weich.
fn grain_at(x: f32, y: f32, size: f32, soft: f32, k: u64, seed: u64) -> f32 {
    let (gx, gy) = (x / size, y / size);
    let (x0, y0) = (gx.floor() as i64, gy.floor() as i64);
    let crisp_value = grain_cell(x0, y0, k, seed);
    if soft <= 0.0 {
        return crisp_value;
    }
    // Weich: zwischen den vier umliegenden Kornmitten
    let (fx, fy) = (gx - x0 as f32 - 0.5, gy - y0 as f32 - 0.5);
    let ix = if fx < 0.0 { x0 - 1 } else { x0 };
    let iy = if fy < 0.0 { y0 - 1 } else { y0 };
    let smooth = |t: f32| {
        let t = if t < 0.0 { t + 1.0 } else { t };
        t * t * (3.0 - 2.0 * t)
    };
    let (tx, ty) = (smooth(fx), smooth(fy));
    let top = grain_cell(ix, iy, k, seed) * (1.0 - tx) + grain_cell(ix + 1, iy, k, seed) * tx;
    let bottom =
        grain_cell(ix, iy + 1, k, seed) * (1.0 - tx) + grain_cell(ix + 1, iy + 1, k, seed) * tx;
    // Weiches Mischen verliert Kontrast – wieder anheben
    let soft_value = (top * (1.0 - ty) + bottom * ty) * 1.6;
    let crisp = (1.0 - soft) * (1.0 - soft);
    crisp_value * crisp + soft_value * (1.0 - crisp)
}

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
    fn apply(&self, src: &Raster, v: &Values, at: At) -> Raster {
        let [ox, oy] = at.origin;
        let amount = v.num("amount") / 100.0;
        let size = v.num("size").max(0.5);
        let soft = v.num("softness") / 100.0;
        let rough = v.num("roughness") / 100.0;
        let colored = v.num("color") / 100.0;
        let response = v.choice("response");
        let seed = v.num("variation") as u64;
        let layered = move |x: f32, y: f32, k: u64| {
            let big = grain_at(x, y, size, soft, k, seed);
            if rough <= 0.0 {
                return big;
            }
            let fine = grain_at(x, y, (size / 2.3).max(0.5), soft, k + 11, seed);
            (big + fine * rough) / (1.0 + rough * rough).sqrt()
        };
        src.map_perceptual_xy(|x, y, [r, g, b, a]| {
            if amount <= 0.0 {
                return [r, g, b, a];
            }
            let l = (0.3 * r + 0.59 * g + 0.11 * b).clamp(0.0, 1.0);
            let weight = match response {
                1 => 1.0,
                2 => 0.15 + 0.85 * (1.0 - l) * (1.0 - l),
                3 => 0.15 + 0.85 * l * l,
                _ => 0.25 + 3.0 * l * (1.0 - l),
            };
            // Position auf der Leinwand: Ausschnitte passen zum ganzen Bild
            let (px, py) = ((x + ox) as f32 + 0.5, (y + oy) as f32 + 0.5);
            let mono = layered(px, py, 0);
            let k = amount * weight * 0.22;
            let channel = |q: f32, ch: u64| {
                let n = if colored > 0.0 {
                    mono * (1.0 - colored) + layered(px, py, ch + 1) * colored
                } else {
                    mono
                };
                q + n * k
            };
            [channel(r, 0), channel(g, 1), channel(b, 2), a]
        })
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
    fn effects_are_sorted_by_name_with_unique_ids() {
        let names: Vec<String> = EFFECTS.iter().map(|e| e.name().to_lowercase()).collect();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted);
        let ids: std::collections::HashSet<_> = EFFECTS.iter().map(|e| e.id()).collect();
        assert_eq!(ids.len(), EFFECTS.len());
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
                let a = e.apply(&src, &defaults(e), At::whole(&src));
                let b = e.apply(&src, &defaults(e), At::whole(&src));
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
    fn curves_brightness_only_keeps_the_hue() {
        use crate::curves::Curve;
        use crate::params::Value;
        let mut v = defaults(&Curves);
        let c = crate::curves::Curves {
            master: Curve(vec![[0.0, 0.0], [0.5, 0.75], [1.0, 1.0]]),
            ..Default::default()
        };
        v.set("curves", Value::Curves(c));
        let src = Raster::filled(1, 1, BitDepth::U16, [0.4, 0.2, 0.1, 1.0]);
        let colors = Curves.apply(&src, &v, At::whole(&src)).color_at(0, 0);
        v.set("target", Value::Choice(1));
        let bright = Curves.apply(&src, &v, At::whole(&src)).color_at(0, 0);
        // Nur Helligkeit: Verhältnis der Kanäle bleibt
        assert!((bright[0] / bright[1] - 2.0).abs() < 0.02, "{bright:?}");
        assert!(
            (colors[0] - bright[0]).abs() > 0.01,
            "{colors:?} {bright:?}"
        );
        v.set("amount", Value::Num(0.0));
        let none = Curves.apply(&src, &v, At::whole(&src)).color_at(0, 0);
        assert!((none[0] - 0.4).abs() < 0.01);
    }

    #[test]
    fn grain_size_and_color() {
        use crate::params::Value;
        let src = Raster::filled(32, 32, BitDepth::U16, [0.5, 0.5, 0.5, 1.0]);
        let mut v = defaults(&Grain);
        v.set("size", Value::Num(8.0));
        v.set("softness", Value::Num(0.0));
        v.set("roughness", Value::Num(0.0));
        v.set("color", Value::Num(0.0));
        let out = Grain.apply(&src, &v, At::whole(&src));
        // Kantige Körner von 8 px: innerhalb eines Korns gleich, grau
        assert_eq!(out.color_at(0, 0), out.color_at(7, 7));
        let p = out.color_at(3, 3);
        assert!(p[0] == p[1] && p[1] == p[2]);
        assert!((0..4).any(|i| out.color_at(i * 8, 0) != out.color_at(0, 0)));
        // Farbkorn: Kanäle unterscheiden sich
        v.set("color", Value::Num(100.0));
        let out = Grain.apply(&src, &v, At::whole(&src));
        let p = out.color_at(3, 3);
        assert!(p[0] != p[1] || p[1] != p[2]);
    }

    #[test]
    fn grain_variation_changes_the_pattern() {
        let src = Raster::filled(16, 16, BitDepth::U8, [0.5, 0.5, 0.5, 1.0]);
        let v = defaults(&Grain);
        let mut other = v.clone();
        other.set("variation", crate::params::Value::Num(1.0));
        assert!(!Grain.apply(&src, &v, At::whole(&src)).region_eq(
            &Grain.apply(&src, &other, At::whole(&src)),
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
                    let src = Raster::filled(2, 2, d, [0.7, 0.3, 0.1, 1.0]);
                    e.apply(&src, &defaults(e), At::whole(&src)).color_at(0, 0)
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
            let full = e.apply(&src, &v, At::whole(&src));
            let inner = crate::raster::Region {
                x: 18,
                y: 12,
                w: 5,
                h: 4,
            };
            let outer = inner.expand(e.margin(&v), 40, 30);
            let at = At {
                origin: [outer.x, outer.y],
                canvas: [40, 30],
            };
            let part = e.apply(&src.crop_region(outer), &v, at);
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
