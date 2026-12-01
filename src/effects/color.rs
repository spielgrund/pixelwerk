//! Farbeffekte pro Pixel: Tonwerte, Farbton/Sättigung, Belichtung, Schwellenwert,
//! Tontrennung. Alle arbeiten auf wahrnehmungsnahen Werten (siehe `map_perceptual`);
//! 32-Bit-Werte über 1.0 bleiben erhalten, wo es sinnvoll ist.

use std::sync::LazyLock;

use super::{At, Effect};
use crate::params::{Param, Values};
use crate::raster::{linear_to_srgb, srgb_to_linear, Raster};

fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

// --- Tonwertkorrektur -------------------------------------------------------------------

pub struct Levels;

static LEVELS_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("in_black", "Input black", 0.0, 254.0, 0.0),
        Param::slider("gamma", "Midtones (gamma)", 0.1, 10.0, 1.0)
            .decimals(2)
            .logarithmic(),
        Param::slider("in_white", "Input white", 1.0, 255.0, 255.0),
        Param::slider("out_black", "Output black", 0.0, 255.0, 0.0),
        Param::slider("out_white", "Output white", 0.0, 255.0, 255.0),
    ]
});

impl Effect for Levels {
    fn id(&self) -> &'static str {
        "levels"
    }
    fn name(&self) -> &'static str {
        "Levels"
    }
    fn params(&self) -> &'static [Param] {
        &LEVELS_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: At) -> Raster {
        let ib = v.num("in_black") / 255.0;
        let iw = (v.num("in_white") / 255.0).max(ib + 1.0 / 255.0);
        let inv_gamma = 1.0 / v.num("gamma").max(0.01);
        let (ob, ow) = (v.num("out_black") / 255.0, v.num("out_white") / 255.0);
        let f = |x: f32| ob + (ow - ob) * ((x - ib) / (iw - ib)).max(0.0).powf(inv_gamma);
        src.map_perceptual(|[r, g, b, a]| [f(r), f(g), f(b), a])
    }
}

// --- Farbton / Sättigung ----------------------------------------------------------------

pub struct HueSaturation;

static HUE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("hue", "Hue", -180.0, 180.0, 0.0).unit("°"),
        Param::slider("saturation", "Saturation", -100.0, 100.0, 0.0).unit(" %"),
        Param::slider("lightness", "Lightness", -100.0, 100.0, 0.0).unit(" %"),
    ]
});

impl Effect for HueSaturation {
    fn id(&self) -> &'static str {
        "hue_saturation"
    }
    fn name(&self) -> &'static str {
        "Hue / Saturation"
    }
    fn params(&self) -> &'static [Param] {
        &HUE_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: At) -> Raster {
        // Drehung um die Grauachse (YIQ): funktioniert auch mit HDR-Werten über 1
        let (s, c) = v.num("hue").to_radians().sin_cos();
        let sat = 1.0 + v.num("saturation") / 100.0;
        let light = v.num("lightness") / 100.0;
        src.map_perceptual(|[r, g, b, a]| {
            let y = luma(r, g, b);
            let i = 0.596 * r - 0.274 * g - 0.322 * b;
            let q = 0.211 * r - 0.523 * g + 0.312 * b;
            let (i, q) = ((i * c - q * s) * sat, (i * s + q * c) * sat);
            let mut rgb = [
                y + 0.956 * i + 0.621 * q,
                y - 0.272 * i - 0.647 * q,
                y - 1.106 * i + 1.703 * q,
            ];
            for x in &mut rgb {
                *x = if light >= 0.0 {
                    *x + (1.0 - *x) * light
                } else {
                    *x * (1.0 + light)
                };
            }
            [rgb[0], rgb[1], rgb[2], a]
        })
    }
}

// --- Belichtung -------------------------------------------------------------------------

pub struct Exposure;

static EXPOSURE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("exposure", "Exposure", -10.0, 10.0, 0.0)
            .unit(" EV")
            .decimals(2),
        Param::slider("offset", "Offset", -0.5, 0.5, 0.0).decimals(3),
        Param::slider("gamma", "Gamma", 0.1, 5.0, 1.0)
            .decimals(2)
            .logarithmic(),
    ]
});

impl Effect for Exposure {
    fn id(&self) -> &'static str {
        "exposure"
    }
    fn name(&self) -> &'static str {
        "Exposure"
    }
    fn params(&self) -> &'static [Param] {
        &EXPOSURE_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: At) -> Raster {
        // In linearem Licht, wie eine Kamera-Belichtung
        let k = 2f32.powf(v.num("exposure"));
        let offset = v.num("offset");
        let inv_gamma = 1.0 / v.num("gamma").max(0.01);
        let f = |x: f32| {
            let lin = (srgb_to_linear(x) * k + offset).max(0.0);
            linear_to_srgb(lin.powf(inv_gamma))
        };
        src.map_perceptual(|[r, g, b, a]| [f(r), f(g), f(b), a])
    }
}

// --- Schwellenwert und Tontrennung --------------------------------------------------------

pub struct Threshold;

static THRESHOLD_PARAMS: LazyLock<Vec<Param>> =
    LazyLock::new(|| vec![Param::slider("level", "Level", 1.0, 255.0, 128.0)]);

impl Effect for Threshold {
    fn id(&self) -> &'static str {
        "threshold"
    }
    fn name(&self) -> &'static str {
        "Threshold"
    }
    fn params(&self) -> &'static [Param] {
        &THRESHOLD_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: At) -> Raster {
        let t = v.num("level") / 255.0;
        src.map_perceptual(|[r, g, b, a]| {
            let x = if luma(r, g, b) >= t { 1.0 } else { 0.0 };
            [x, x, x, a]
        })
    }
}

pub struct Posterize;

static POSTERIZE_PARAMS: LazyLock<Vec<Param>> =
    LazyLock::new(|| vec![Param::slider("levels", "Levels", 2.0, 32.0, 4.0)]);

impl Effect for Posterize {
    fn id(&self) -> &'static str {
        "posterize"
    }
    fn name(&self) -> &'static str {
        "Posterize"
    }
    fn params(&self) -> &'static [Param] {
        &POSTERIZE_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: At) -> Raster {
        let n = (v.num("levels").round() - 1.0).max(1.0);
        let f = |x: f32| (x.clamp(0.0, 1.0) * n).round() / n;
        src.map_perceptual(|[r, g, b, a]| [f(r), f(g), f(b), a])
    }
}

// --- Lighting (wie die Grundeinstellungen in Lightroom) -----------------------------------

pub struct Lighting;

static LIGHTING_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let range = |key, label| Param::slider(key, label, -100.0, 100.0, 0.0);
    vec![
        Param::slider("exposure", "Exposure", -5.0, 5.0, 0.0)
            .unit(" EV")
            .decimals(2)
            .tip("In stops, in linear light – +1 doubles the light"),
        range("contrast", "Contrast"),
        range("highlights", "Highlights").tip("Bright areas – negative brings back detail"),
        range("mids", "Midtones"),
        range("shadows", "Shadows").tip("Dark areas – positive opens them up"),
        range("whites", "Whites").tip("The brightest tones (white point)"),
        range("blacks", "Blacks").tip("The darkest tones (black point)"),
    ]
});

/// Gewicht eines Tonbereichs für die Helligkeit `l` (0..1, wahrnehmungsnah).
fn tone_weights(l: f32) -> [f32; 5] {
    let bell = |c: f32| (-((l - c) / 0.17).powi(2)).exp();
    [
        bell(0.75),                                // Lichter
        bell(0.5),                                 // Mitteltöne
        bell(0.25),                                // Tiefen
        ((l - 0.7) / 0.3).clamp(0.0, 1.0).powi(2), // Weiß
        (1.0 - l / 0.3).clamp(0.0, 1.0).powi(2),   // Schwarz
    ]
}

impl Effect for Lighting {
    fn id(&self) -> &'static str {
        "lighting"
    }
    fn name(&self) -> &'static str {
        "Lighting"
    }
    fn params(&self) -> &'static [Param] {
        &LIGHTING_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: At) -> Raster {
        let k = 2f32.powf(v.num("exposure"));
        let contrast = v.num("contrast") / 100.0;
        let ranges =
            ["highlights", "mids", "shadows", "whites", "blacks"].map(|key| v.num(key) / 100.0);
        src.map_perceptual(|[r, g, b, a]| {
            // Belichtung in linearem Licht
            let mut rgb = [r, g, b].map(|x| linear_to_srgb(srgb_to_linear(x) * k));
            // Kontrast um Mittelgrau
            if contrast != 0.0 {
                rgb = rgb.map(|x| 0.5 + (x - 0.5) * (1.0 + contrast));
            }
            // Tonbereiche verschieben die Helligkeit, die Farbe bleibt
            let l = luma(rgb[0], rgb[1], rgb[2]);
            let w = tone_weights(l.clamp(0.0, 1.0));
            let dl: f32 = (0..5).map(|i| ranges[i] * w[i] * 0.3).sum();
            if dl != 0.0 {
                rgb = rgb.map(|x| x + dl);
            }
            [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0), a]
        })
    }
}

// --- Ramp (Verlaufsumsetzung) ------------------------------------------------------------

/// Werte des Bildes laufen durch einen Farbverlauf (Gradient Map).
pub struct Ramp;

const RAMP_SOURCES: &[&str] = &[
    "Brightness",
    "Average",
    "Brightest channel",
    "Darkest channel",
    "Saturation",
    "Hue",
    "Red",
    "Green",
    "Blue",
];
const RAMP_MIX: &[&str] = &[
    "Replace",
    "Color only",
    "Soft light",
    "Overlay",
    "Multiply",
    "Screen",
    "Difference",
];

static RAMP_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::gradient(
            "gradient",
            "Gradient",
            crate::curves::Gradient::two([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
        ),
        Param::choice("source", "Ramp by", RAMP_SOURCES, 0),
        Param::choice("mix", "Mix", RAMP_MIX, 0)
            .tip("Color only: the gradient gives the color, the brightness stays the picture's"),
        Param::slider("repeats", "Repeats", 1.0, 32.0, 1.0)
            .tip("The gradient runs through several times – color bands"),
        Param::toggle("mirror", "Mirror repeats", true)
            .tip("Every second repeat runs back; off: hard jumps"),
        Param::slider("shift", "Shift", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("Shifts the gradient along the values (starts over at the end)"),
        Param::toggle("invert", "Invert", false),
        Param::slider("amount", "Strength", 0.0, 100.0, 100.0).unit(" %"),
    ]
});

/// Wert 0..1 aus einem Pixel je nach Quelle.
fn ramp_source(source: usize, [r, g, b]: [f32; 3]) -> f32 {
    let (max, min) = (r.max(g).max(b), r.min(g).min(b));
    match source {
        1 => (r + g + b) / 3.0,
        2 => max,
        3 => min,
        4 => {
            if max > 1e-6 {
                (max - min) / max
            } else {
                0.0
            }
        }
        5 => {
            let d = max - min;
            if d < 1e-6 {
                return 0.0;
            }
            let h = if max == r {
                ((g - b) / d).rem_euclid(6.0)
            } else if max == g {
                (b - r) / d + 2.0
            } else {
                (r - g) / d + 4.0
            };
            h / 6.0
        }
        6 => r,
        7 => g,
        8 => b,
        _ => luma(r, g, b),
    }
    .clamp(0.0, 1.0)
}

/// Position im Verlauf nach Wiederholungen und Verschiebung.
fn ramp_position(t: f32, repeats: f32, mirror: bool, shift: f32) -> f32 {
    let u = t * repeats + shift;
    if mirror {
        let m = u.rem_euclid(2.0);
        if m > 1.0 {
            2.0 - m
        } else {
            m
        }
    } else {
        let f = u.rem_euclid(1.0);
        // Das Ende des letzten Durchlaufs bleibt am Ende, statt auf den Anfang zu springen
        if f == 0.0 && u > 0.0 {
            1.0
        } else {
            f
        }
    }
}

impl Effect for Ramp {
    fn id(&self) -> &'static str {
        "ramp"
    }
    fn name(&self) -> &'static str {
        "Ramp"
    }
    fn params(&self) -> &'static [Param] {
        &RAMP_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: At) -> Raster {
        let gradient = v.gradient("gradient");
        let (source, mix) = (v.choice("source"), v.choice("mix"));
        let repeats = v.num("repeats").round().max(1.0);
        let (mirror, invert) = (v.bool("mirror"), v.bool("invert"));
        let shift = v.num("shift") / 100.0;
        let amount = v.num("amount") / 100.0;
        src.map_perceptual(|[r, g, b, a]| {
            let mut t = ramp_source(source, [r, g, b]);
            if invert {
                t = 1.0 - t;
            }
            let c = gradient.sample(ramp_position(t, repeats, mirror, shift));
            let o = [r, g, b];
            let blend = |x: f32, y: f32| match mix {
                2 => {
                    // Soft light (wie in Photoshop)
                    if y <= 0.5 {
                        x - (1.0 - 2.0 * y) * x * (1.0 - x)
                    } else {
                        let d = if x <= 0.25 {
                            ((16.0 * x - 12.0) * x + 4.0) * x
                        } else {
                            x.sqrt()
                        };
                        x + (2.0 * y - 1.0) * (d - x)
                    }
                }
                3 => {
                    if x <= 0.5 {
                        2.0 * x * y
                    } else {
                        1.0 - 2.0 * (1.0 - x) * (1.0 - y)
                    }
                }
                4 => x * y,
                5 => 1.0 - (1.0 - x) * (1.0 - y),
                6 => (x - y).abs(),
                _ => y,
            };
            let result = if mix == 1 {
                // Nur die Farbe: Helligkeit des Bildes behalten
                let (lo, lc) = (luma(r, g, b), luma(c[0], c[1], c[2]));
                if lc > 1e-6 {
                    [c[0] * lo / lc, c[1] * lo / lc, c[2] * lo / lc]
                } else {
                    [lo; 3]
                }
            } else {
                std::array::from_fn(|i| blend(o[i], c[i]))
            };
            let out: [f32; 3] = std::array::from_fn(|i| o[i] + (result[i] - o[i]) * amount);
            [out[0], out[1], out[2], a * (1.0 + (c[3] - 1.0) * amount)]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Value;
    use crate::raster::BitDepth;

    fn run(e: &dyn Effect, set: &[(&str, f32)], c: [f32; 4]) -> [f32; 4] {
        let mut v = Values::defaults(e.params());
        for (k, n) in set {
            v.set(k, Value::Num(*n));
        }
        let src = Raster::filled(1, 1, BitDepth::U16, c);
        e.apply(&src, &v, 0, At::whole(&src)).color_at(0, 0)
    }

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() < 0.01
    }

    #[test]
    fn defaults_change_nothing() {
        let c = [0.3, 0.6, 0.9, 1.0];
        for e in [&Levels as &dyn Effect, &HueSaturation, &Exposure] {
            let out = run(e, &[], c);
            for i in 0..4 {
                assert!(near(out[i], c[i]), "{}: {out:?}", e.name());
            }
        }
    }

    #[test]
    fn color_adjustments_do_what_they_say() {
        // Tonwerte: Eingangsweiß 128 → Mittelgrau wird weiß
        assert!(near(
            run(&Levels, &[("in_white", 128.0)], [0.5, 0.5, 0.5, 1.0])[0],
            1.0
        ));
        // Sättigung −100 → grau
        let g = run(
            &HueSaturation,
            &[("saturation", -100.0)],
            [1.0, 0.0, 0.0, 1.0],
        );
        assert!(near(g[0], g[1]) && near(g[1], g[2]));
        // Farbton 180° → Rot wird türkis
        let h = run(&HueSaturation, &[("hue", 180.0)], [0.8, 0.2, 0.2, 1.0]);
        assert!(h[0] < h[1] && h[0] < h[2]);
        // +1 EV verdoppelt das Licht
        let e = run(&Exposure, &[("exposure", 1.0)], [0.5, 0.5, 0.5, 1.0])[0];
        assert!(near(srgb_to_linear(e), 2.0 * srgb_to_linear(0.5)));
        assert_eq!(run(&Threshold, &[], [0.6, 0.6, 0.6, 1.0])[0], 1.0);
        assert_eq!(run(&Threshold, &[], [0.4, 0.4, 0.4, 1.0])[0], 0.0);
        let p = run(&Posterize, &[("levels", 2.0)], [0.3, 0.7, 0.5, 1.0]);
        assert_eq!([p[0], p[1]], [0.0, 1.0]);
    }

    #[test]
    fn lighting_moves_the_right_tones() {
        let gray = |x: f32| [x, x, x, 1.0];
        assert!(
            near(run(&Lighting, &[], [0.3, 0.6, 0.9, 1.0])[1], 0.6),
            "neutral"
        );
        // Tiefen heben: dunkel wird heller, hell bleibt fast gleich
        let dark = run(&Lighting, &[("shadows", 100.0)], gray(0.25))[0];
        let bright = run(&Lighting, &[("shadows", 100.0)], gray(0.85))[0];
        assert!(
            dark > 0.4 && (bright - 0.85).abs() < 0.03,
            "{dark} {bright}"
        );
        // Lichter senken
        assert!(run(&Lighting, &[("highlights", -100.0)], gray(0.75))[0] < 0.6);
        // Kontrast: dunkel dunkler, hell heller
        assert!(run(&Lighting, &[("contrast", 50.0)], gray(0.3))[0] < 0.25);
        assert!(run(&Lighting, &[("contrast", 50.0)], gray(0.7))[0] > 0.75);
        // Schwarz und Weiß wirken nur an den Enden
        assert!(run(&Lighting, &[("blacks", -100.0)], gray(0.1))[0] < 0.05);
        assert!(near(
            run(&Lighting, &[("blacks", -100.0)], gray(0.6))[0],
            0.6
        ));
        assert!(run(&Lighting, &[("whites", 100.0)], gray(0.9))[0] > 0.95);
    }

    #[test]
    fn ramp_maps_values_through_the_gradient() {
        // Standard Schwarz → Weiß: Rot wird zu seinem Grauwert
        let r = run(&Ramp, &[], [1.0, 0.0, 0.0, 1.0]);
        assert!(near(r[0], luma(1.0, 0.0, 0.0)) && near(r[0], r[1]));
        // Umkehren und Wiederholungen
        assert!(near(ramp_position(0.25, 2.0, true, 0.0), 0.5));
        assert!(
            near(ramp_position(0.75, 2.0, true, 0.0), 0.5),
            "mirrored back"
        );
        assert!(near(ramp_position(0.75, 2.0, false, 0.0), 0.5), "jumps");
        assert!(
            near(ramp_position(1.0, 1.0, false, 0.0), 1.0),
            "end stays the end"
        );
        assert!(
            near(ramp_source(5, [0.0, 1.0, 0.0]), 1.0 / 3.0),
            "green hue"
        );
        // Stärke 0: unverändert
        let c = [0.2, 0.5, 0.8, 1.0];
        let same = run(&Ramp, &[("amount", 0.0)], c);
        assert!(near(same[0], c[0]) && near(same[2], c[2]));
    }
}
