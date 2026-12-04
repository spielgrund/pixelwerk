//! Wenige Farben, aus GlitchR: Dither, Reduce Colors, Palette From Image und Fill Areas.
//!
//! Alle vier schauen sich das ganze Bild an (Hauptfarben, Fehlerverteilung, Flächen) und
//! rechnen daher immer auf der ganzen Leinwand (`margin` = [`WHOLE`]). Farbwerte wie im
//! Original in 0..255 (sRGB).

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use rayon::prelude::*;

use super::grading::{from_lab, to_lab};
use super::pixels::{dominant_colors, hex, luma, Px};
use super::{At, Effect, WHOLE};
use crate::curves::{Gradient, Stop};
use crate::params::{Param, Values};
use crate::raster::Raster;
use crate::rng::{self, Seq};

/// Verlauf aus (Position, 0xRRGGBB).
pub(crate) fn gradient_of(stops: &[(f32, u32)]) -> Gradient {
    Gradient(
        stops
            .iter()
            .map(|&(pos, c)| {
                let [r, g, b] = hex(c);
                Stop {
                    pos,
                    color: [r, g, b, 1.0],
                }
            })
            .collect(),
    )
}

pub(crate) const SUNSET: &[(f32, u32)] = &[(0.0, 0x1A0B3D), (0.5, 0xE0457B), (1.0, 0xFFE6A8)];
pub(crate) const RAINBOW: &[(f32, u32)] = &[
    (0.0, 0xFF0000),
    (0.17, 0xFFFF00),
    (0.33, 0x00FF00),
    (0.5, 0x00FFFF),
    (0.67, 0x0000FF),
    (0.83, 0xFF00FF),
    (1.0, 0xFF0000),
];

/// Die festen Retro-Paletten (Index wie in „Reduce Colors“).
fn fixed_palette(index: usize) -> &'static [u32] {
    match index {
        3 => &[0x000000, 0xFFFFFF],
        4 => &[0x0F380F, 0x306230, 0x8BAC0F, 0x9BBC0F],
        5 => &[0x000000, 0x55FFFF, 0xFF55FF, 0xFFFFFF],
        6 => &[
            0x000000, 0x0000AA, 0x00AA00, 0x00AAAA, 0xAA0000, 0xAA00AA, 0xAA5500, 0xAAAAAA,
            0x555555, 0x5555FF, 0x55FF55, 0x55FFFF, 0xFF5555, 0xFF55FF, 0xFFFF55, 0xFFFFFF,
        ],
        7 => &[
            0x000000, 0xFFFFFF, 0x68372B, 0x70A4B2, 0x6F3D86, 0x588D43, 0x352879, 0xB8C76F,
            0x6F4F25, 0x433900, 0x9A6759, 0x444444, 0x6C6C6C, 0x9AD284, 0x6C5EB5, 0x959595,
        ],
        _ => &[
            0x000000, 0x1D2B53, 0x7E2553, 0x008751, 0xAB5236, 0x5F574F, 0xC2C3C7, 0xFFF1E8,
            0xFF004D, 0xFFA300, 0xFFEC27, 0x00E436, 0x29ADFF, 0x83769C, 0xFF77A8, 0xFFCCAA,
        ],
    }
}

fn rgb255(c: u32) -> [f32; 3] {
    hex(c).map(|v| v * 255.0)
}

/// Palette ohne doppelte Farben (0..255).
fn distinct(colors: Vec<[f32; 3]>) -> Vec<[f32; 3]> {
    let mut out: Vec<[f32; 3]> = Vec::new();
    for c in colors {
        let c = c.map(|v| v.round().clamp(0.0, 255.0));
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

/// Nächste Palettenfarbe, pro 6-Bit-Zelle gemerkt (wie das Auge gewichtet: Grün am meisten).
struct Nearest {
    colors: Vec<[f32; 3]>,
    lut: Vec<std::sync::atomic::AtomicI32>,
}

impl Nearest {
    fn new(colors: Vec<[f32; 3]>) -> Self {
        Self {
            colors,
            lut: (0..64 * 64 * 64)
                .map(|_| std::sync::atomic::AtomicI32::new(-1))
                .collect(),
        }
    }

    fn index(&self, r: f32, g: f32, b: f32) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let q = |v: f32| (v.clamp(0.0, 255.0) as usize) >> 2;
        let cell = (q(r) << 12) | (q(g) << 6) | q(b);
        let known = self.lut[cell].load(Relaxed);
        if known >= 0 {
            return known as usize;
        }
        let (cr, cg, cb) = (
            ((cell >> 12) * 4 + 2) as f32,
            ((cell >> 6 & 63) * 4 + 2) as f32,
            ((cell & 63) * 4 + 2) as f32,
        );
        let mut best = 0;
        let mut best_d = f32::MAX;
        for (i, c) in self.colors.iter().enumerate() {
            let (dr, dg, db) = (cr - c[0], cg - c[1], cb - c[2]);
            let d = dr * dr * 3.0 + dg * dg * 4.0 + db * db * 2.0;
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        self.lut[cell].store(best as i32, Relaxed);
        best
    }

    fn color(&self, r: f32, g: f32, b: f32) -> [f32; 3] {
        self.colors[self.index(r, g, b)]
    }
}

/// Bayer-Matrix 2ⁿ×2ⁿ, Schwellen 0..1.
fn bayer(order: u32) -> Vec<f32> {
    let mut m = vec![0u32];
    let mut size = 1;
    for _ in 0..order {
        let s2 = size * 2;
        let mut next = vec![0u32; s2 * s2];
        for y in 0..size {
            for x in 0..size {
                let b = m[y * size + x] * 4;
                next[y * s2 + x] = b;
                next[y * s2 + x + size] = b + 2;
                next[(y + size) * s2 + x] = b + 3;
                next[(y + size) * s2 + x + size] = b + 1;
            }
        }
        m = next;
        size = s2;
    }
    let n = m.len() as f32;
    m.into_iter().map(|v| (v as f32 + 0.5) / n).collect()
}

static BAYERS: LazyLock<[Vec<f32>; 3]> = LazyLock::new(|| [bayer(1), bayer(2), bayer(3)]);

/// Blaues Rauschen 64×64 nach Ulichneys Void-and-Cluster: jede Zelle bekommt einen Rang,
/// sodass die ersten n Zellen immer so gleichmäßig wie möglich verteilt sind.
fn void_and_cluster(size: usize) -> Vec<f32> {
    let n = size * size;
    let sigma = 1.5f64;
    let kernel: Vec<f64> = (0..n)
        .map(|i| {
            let dx = (i % size).min(size - i % size) as f64;
            let dy = (i / size).min(size - i / size) as f64;
            (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let mut on = vec![false; n];
    let mut energy = vec![0.0f64; n];
    let toggle = |p: usize, set: bool, on: &mut Vec<bool>, energy: &mut Vec<f64>| {
        on[p] = set;
        let (px, py) = (p % size, p / size);
        let sign = if set { 1.0 } else { -1.0 };
        for y in 0..size {
            let ky = (y + size - py) % size * size;
            for x in 0..size {
                energy[y * size + x] += sign * kernel[ky + (x + size - px) % size];
            }
        }
    };
    let tightest = |on: &[bool], energy: &[f64]| {
        (0..n)
            .filter(|&i| on[i])
            .max_by(|&a, &b| energy[a].total_cmp(&energy[b]))
            .expect("gesetzte Zellen")
    };
    let loosest = |on: &[bool], energy: &[f64]| {
        (0..n)
            .filter(|&i| !on[i])
            .min_by(|&a, &b| energy[a].total_cmp(&energy[b]))
            .expect("freie Zellen")
    };
    let mut random = Seq::new(1);
    let ones = n / 10;
    while on.iter().filter(|&&o| o).count() < ones {
        let p = random.below(n);
        if !on[p] {
            toggle(p, true, &mut on, &mut energy);
        }
    }
    loop {
        let c = tightest(&on, &energy);
        toggle(c, false, &mut on, &mut energy);
        let v = loosest(&on, &energy);
        if v == c {
            toggle(c, true, &mut on, &mut energy);
            break;
        }
        toggle(v, true, &mut on, &mut energy);
    }
    let (start, start_energy) = (on.clone(), energy.clone());
    let mut rank = vec![0usize; n];
    for k in (0..ones).rev() {
        let c = tightest(&on, &energy);
        toggle(c, false, &mut on, &mut energy);
        rank[c] = k;
    }
    on = start;
    energy = start_energy;
    for k in ones..n {
        let v = loosest(&on, &energy);
        toggle(v, true, &mut on, &mut energy);
        rank[v] = k;
    }
    rank.into_iter()
        .map(|r| (r as f32 + 0.5) / n as f32)
        .collect()
}

static BLUE_NOISE: LazyLock<Vec<f32>> = LazyLock::new(|| void_and_cluster(64));

fn unit_hash(x: i64, y: i64, seed: u64) -> f32 {
    rng::unit(seed, x as u32, y as u32)
}

// --- Dither ---------------------------------------------------------------------

/// Dithering allein, in vielen Arten: geordnete Muster (Bayer, Raster, Linien, blaues und weißes
/// Rauschen) oder Fehlerverteilung (Floyd–Steinberg, Atkinson, Jarvis, Stucki, Burkes, Sierra).
pub struct Dither;

const HALFTONE: usize = 3;
const LINES: usize = 4;
const BLUE: usize = 5;
const FIRST_DIFFUSION: usize = 7;

static DITHER_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice(
            "mode",
            "Dithering",
            &[
                "Bayer 2×2",
                "Bayer 4×4",
                "Bayer 8×8",
                "Halftone dots",
                "Lines",
                "Blue noise",
                "White noise",
                "Floyd–Steinberg",
                "Atkinson",
                "Jarvis–Judice–Ninke",
                "Stucki",
                "Burkes",
                "Sierra",
                "Sierra Lite",
            ],
            FIRST_DIFFUSION,
        )
        .tip("Bayer: a fixed grid pattern · Halftone dots: round dots growing with the dark · Lines: lines getting thicker · Blue noise: even grain without a grid · White noise: rough grain · Floyd–Steinberg and the others: every pixel passes its rounding error on to its neighbours"),
        Param::slider("strength", "Strength", 0.0, 200.0, 100.0)
            .unit(" %")
            .tip("How much the pattern or the passed-on error mixes the colors: 0 % just rounds"),
        Param::toggle("serpentine", "Serpentine", true)
            .tip("Error diffusion: every other row runs backwards – fewer diagonal worms"),
        Param::slider("cell", "Cell size", 2.0, 64.0, 6.0)
            .unit(" px")
            .decimals(0)
            .tip("Halftone dots and lines: their spacing, in (big) pixels"),
        Param::slider("angle", "Angle", 0.0, 180.0, 45.0)
            .unit("°")
            .tip("Halftone dots and lines"),
        Param::choice(
            "palette",
            "Palette",
            &[
                "Shades of two colors",
                "RGB levels",
                "From the picture",
                "Game Boy",
                "CGA",
                "EGA (16)",
                "C64",
                "PICO-8",
            ],
            0,
        )
        .tip("Shades of two colors: levels from dark to light – 2 levels is 1 bit · RGB levels: every channel on its own · From the picture: its main colors · retro palettes with their own colors"),
        Param::slider("levels", "Levels", 2.0, 64.0, 2.0)
            .decimals(0)
            .tip("Shades, RGB levels and from the picture: how many"),
        Param::color("dark", "Dark", [0.0, 0.0, 0.0, 1.0]).tip("Shades of two colors"),
        Param::color("light", "Light", [1.0, 1.0, 1.0, 1.0]).tip("Shades of two colors"),
        Param::slider("pixel", "Pixel size", 1.0, 64.0, 1.0)
            .unit(" px")
            .decimals(0)
            .tip("Makes the picture coarser first – the pattern grows with the pixels"),
        Param::slider("brightness", "Brightness", -100.0, 100.0, 0.0).unit(" %"),
        Param::slider("contrast", "Contrast", -100.0, 100.0, 0.0).unit(" %"),
        Param::slider("variation", "Variation", 0.0, 100.0, 0.0)
            .tip("Another noise pattern, other picture colors"),
    ]
});

/// Fehlerverteilung: (dx, dy, Gewicht) und Teiler (Atkinson gibt nur 6/8 weiter).
fn kernel(mode: usize) -> (&'static [(i32, i32, f32)], f32) {
    match mode {
        0 => (&[(1, 0, 7.0), (-1, 1, 3.0), (0, 1, 5.0), (1, 1, 1.0)], 16.0),
        1 => (
            &[
                (1, 0, 1.0),
                (2, 0, 1.0),
                (-1, 1, 1.0),
                (0, 1, 1.0),
                (1, 1, 1.0),
                (0, 2, 1.0),
            ],
            8.0,
        ),
        2 => (
            &[
                (1, 0, 7.0),
                (2, 0, 5.0),
                (-2, 1, 3.0),
                (-1, 1, 5.0),
                (0, 1, 7.0),
                (1, 1, 5.0),
                (2, 1, 3.0),
                (-2, 2, 1.0),
                (-1, 2, 3.0),
                (0, 2, 5.0),
                (1, 2, 3.0),
                (2, 2, 1.0),
            ],
            48.0,
        ),
        3 => (
            &[
                (1, 0, 8.0),
                (2, 0, 4.0),
                (-2, 1, 2.0),
                (-1, 1, 4.0),
                (0, 1, 8.0),
                (1, 1, 4.0),
                (2, 1, 2.0),
                (-2, 2, 1.0),
                (-1, 2, 2.0),
                (0, 2, 4.0),
                (1, 2, 2.0),
                (2, 2, 1.0),
            ],
            42.0,
        ),
        4 => (
            &[
                (1, 0, 8.0),
                (2, 0, 4.0),
                (-2, 1, 2.0),
                (-1, 1, 4.0),
                (0, 1, 8.0),
                (1, 1, 4.0),
                (2, 1, 2.0),
            ],
            32.0,
        ),
        5 => (
            &[
                (1, 0, 5.0),
                (2, 0, 3.0),
                (-2, 1, 2.0),
                (-1, 1, 4.0),
                (0, 1, 5.0),
                (1, 1, 4.0),
                (2, 1, 2.0),
                (-1, 2, 2.0),
                (0, 2, 3.0),
                (1, 2, 2.0),
            ],
            32.0,
        ),
        _ => (&[(1, 0, 2.0), (-1, 1, 1.0), (0, 1, 1.0)], 4.0),
    }
}

/// Rundet eine Farbe auf die Palette: wofür sie pro Kanal steht (für den Fehler) und die
/// gezeigte Farbe (0..255).
struct Quantizer {
    palette: usize,
    levels: f32,
    dark: [f32; 3],
    light: [f32; 3],
    nearest: Option<Nearest>,
    step_size: f32,
    step: f32,
}

impl Quantizer {
    fn round(&self, r: f32, g: f32, b: f32) -> ([f32; 3], [f32; 3]) {
        match self.palette {
            0 => {
                let l = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 255.0);
                let k = (l / self.step_size).round();
                let q = k * self.step_size;
                let t = k / (self.levels - 1.0);
                let shown =
                    std::array::from_fn(|c| self.dark[c] + (self.light[c] - self.dark[c]) * t);
                ([q; 3], shown)
            }
            1 => {
                let ch = |c: f32| (c.clamp(0.0, 255.0) / self.step_size).round() * self.step_size;
                let rep = [ch(r), ch(g), ch(b)];
                (rep, rep)
            }
            _ => {
                let c = self.nearest.as_ref().expect("Palette").color(r, g, b);
                (c, c)
            }
        }
    }
}

impl Effect for Dither {
    fn id(&self) -> &'static str {
        "dither"
    }
    fn name(&self) -> &'static str {
        "Dither"
    }
    fn params(&self) -> &'static [Param] {
        &DITHER_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let px = Px::of(src);
        let (w, h) = (px.w, px.h);
        let p = v.num("pixel").round().max(1.0) as usize;
        let (sw, sh) = (w.div_ceil(p), h.div_ceil(p));
        let bright = v.num("brightness") / 100.0 * 255.0;
        let contrast = v.num("contrast") / 100.0;
        let gain = if contrast >= 0.0 {
            1.0 / (1.0 - contrast).max(0.01)
        } else {
            1.0 + contrast
        };
        let tone = |c: f32| (c - 127.5) * gain + 127.5 + bright;
        // das (gröbere) Bild, seine Kanäle nach Helligkeit und Kontrast
        let small: Vec<[f32; 4]> = (0..sw * sh)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % sw, i / sw);
                let mut s = [0.0f32; 4];
                let mut n = 0.0;
                for yy in y * p..(y * p + p).min(h) {
                    for xx in x * p..(x * p + p).min(w) {
                        let c = px.data[yy * w + xx];
                        for k in 0..4 {
                            s[k] += c[k];
                        }
                        n += 1.0;
                    }
                }
                [
                    tone(s[0] / n * 255.0),
                    tone(s[1] / n * 255.0),
                    tone(s[2] / n * 255.0),
                    s[3] / n,
                ]
            })
            .collect();
        let palette = v.choice("palette");
        let levels = v.num("levels").round().max(2.0) as usize;
        let seed = v.num("variation") as u64;
        let colors = match palette {
            0 | 1 => Vec::new(),
            2 => distinct(
                dominant_colors(&px, levels, seed)
                    .into_iter()
                    .map(|c| c.map(|v| v * 255.0))
                    .collect(),
            ),
            p => fixed_palette(p + 1).iter().map(|&c| rgb255(c)).collect(),
        };
        let step_size = 255.0 / (levels - 1) as f32;
        let (dark, light) = (v.color("dark"), v.color("light"));
        let q = Quantizer {
            palette,
            levels: levels as f32,
            dark: [dark[0], dark[1], dark[2]].map(|c| c * 255.0),
            light: [light[0], light[1], light[2]].map(|c| c * 255.0),
            step: match palette {
                0 | 1 => step_size,
                _ => 255.0 / (colors.len() as f32).cbrt().max(1.0),
            },
            nearest: (!colors.is_empty()).then(|| Nearest::new(colors)),
            step_size,
        };
        let strength = v.num("strength") / 100.0;
        let mode = v.choice("mode");
        let mut shown = vec![[0.0f32; 3]; sw * sh];
        if mode >= FIRST_DIFFUSION {
            let (kern, divisor) = kernel(mode - FIRST_DIFFUSION);
            let serpentine = v.bool("serpentine");
            let mut ch: Vec<[f32; 3]> = small.iter().map(|c| [c[0], c[1], c[2]]).collect();
            for y in 0..sh {
                let back = serpentine && y % 2 == 1;
                for step in 0..sw {
                    let x = if back { sw - 1 - step } else { step };
                    let i = y * sw + x;
                    let [r, g, b] = ch[i];
                    let (rep, show) = q.round(r, g, b);
                    shown[i] = show;
                    let e = [r, g, b].map(|c| c.clamp(0.0, 255.0));
                    let err: [f32; 3] =
                        std::array::from_fn(|k| (e[k] - rep[k]) * strength / divisor);
                    for &(dx, dy, f) in kern {
                        let xx = if back { x as i32 - dx } else { x as i32 + dx };
                        let yy = y as i32 + dy;
                        if xx < 0 || xx >= sw as i32 || yy >= sh as i32 {
                            continue;
                        }
                        let j = yy as usize * sw + xx as usize;
                        for k in 0..3 {
                            ch[j][k] += err[k] * f;
                        }
                    }
                }
            }
        } else {
            let cell = v.num("cell").max(2.0);
            let angle = (v.num("angle")).to_radians();
            let (ca, sa) = (angle.cos(), angle.sin());
            let blue_shift = (seed as usize * 13, seed as usize * 29);
            shown.par_iter_mut().enumerate().for_each(|(i, out)| {
                let (x, y) = (i % sw, i / sw);
                let (xf, yf) = (x as f32, y as f32);
                let t = match mode {
                    0..=2 => {
                        let s = 2usize << mode;
                        BAYERS[mode][(y % s) * s + x % s]
                    }
                    HALFTONE => {
                        let u = (xf * ca + yf * sa) / cell;
                        let vv = (-xf * sa + yf * ca) / cell;
                        let tau = std::f32::consts::TAU;
                        0.5 - ((tau * u).cos() + (tau * vv).cos()) / 4.0
                    }
                    LINES => {
                        let u = (-xf * sa + yf * ca) / cell;
                        (2.0 * (u - u.floor()) - 1.0).abs()
                    }
                    BLUE => BLUE_NOISE[((y + blue_shift.1) & 63) * 64 + ((x + blue_shift.0) & 63)],
                    _ => unit_hash(x as i64, y as i64, seed),
                };
                let o = (t - 0.5) * q.step * strength;
                let c = small[i];
                *out = q.round(c[0] + o, c[1] + o, c[2] + o).1;
            });
        }
        let data = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let j = (y / p) * sw + x / p;
                let c = shown[j];
                [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, small[j][3]]
            })
            .collect();
        Px { w, h, data }.into_raster(src.depth())
    }
}

// --- Reduce Colors --------------------------------------------------------------

/// Wenige Farben: aus dem Bild, Grautöne, Stufen eines Verlaufs oder eine Retro-Palette,
/// mit Dithering.
pub struct ReduceColors;

static REDUCE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice(
            "palette",
            "Palette",
            &[
                "From the picture",
                "Greys",
                "Gradient",
                "Black and white",
                "Game Boy",
                "CGA",
                "EGA (16)",
                "C64",
                "PICO-8",
            ],
            0,
        )
        .tip("Where the colors come from; the retro palettes have their own number of colors"),
        Param::slider("colors", "Colors", 2.0, 256.0, 8.0)
            .decimals(0)
            .logarithmic()
            .tip("From the picture, greys and gradient: how many colors"),
        Param::gradient("gradient", "Gradient", gradient_of(SUNSET))
            .tip("Palette “Gradient”: its colors in even steps"),
        Param::choice(
            "dither",
            "Dithering",
            &[
                "None",
                "Ordered (Bayer)",
                "Floyd–Steinberg",
                "Atkinson",
                "Noise",
            ],
            1,
        )
        .tip("Mixes the few colors into finer gradients"),
        Param::slider("dither_strength", "Dithering strength", 0.0, 200.0, 100.0).unit(" %"),
        Param::slider("dither_scale", "Pattern size", 1.0, 16.0, 1.0)
            .unit(" px")
            .decimals(0)
            .tip("Ordered and noise: size of a pattern dot"),
        Param::slider("variation", "Variation", 0.0, 100.0, 0.0)
            .tip("Other picture colors, another noise"),
    ]
});

impl Effect for ReduceColors {
    fn id(&self) -> &'static str {
        "reduce_colors"
    }
    fn name(&self) -> &'static str {
        "Reduce Colors"
    }
    fn params(&self) -> &'static [Param] {
        &REDUCE_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let px = Px::of(src);
        let (w, h) = (px.w, px.h);
        let n = v.num("colors").round().max(2.0) as usize;
        let seed = v.num("variation") as u64;
        let colors = distinct(match v.choice("palette") {
            0 => dominant_colors(&px, n, seed)
                .into_iter()
                .map(|c| c.map(|v| v * 255.0))
                .collect(),
            1 => (0..n).map(|i| [(i * 255 / (n - 1)) as f32; 3]).collect(),
            2 => {
                let g = v.gradient("gradient");
                (0..n)
                    .map(|i| {
                        let c = g.sample(i as f32 / (n - 1) as f32);
                        [c[0] * 255.0, c[1] * 255.0, c[2] * 255.0]
                    })
                    .collect()
            }
            p => fixed_palette(p).iter().map(|&c| rgb255(c)).collect(),
        });
        let dither = v.choice("dither");
        let strength = v.num("dither_strength") / 100.0;
        let scale = v.num("dither_scale").round().max(1.0) as usize;
        let step = 255.0 / (colors.len() as f32).cbrt().max(1.0) * strength;
        let nearest = Nearest::new(colors);
        let src255: Vec<[f32; 4]> = px
            .data
            .iter()
            .map(|c| [c[0] * 255.0, c[1] * 255.0, c[2] * 255.0, c[3]])
            .collect();
        let mut out = vec![[0.0f32; 4]; w * h];
        if dither == 2 || dither == 3 {
            let mut err = vec![[0.0f32; 3]; w * h];
            let atkinson = dither == 3;
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let c = src255[i];
                    let rgb = [c[0] + err[i][0], c[1] + err[i][1], c[2] + err[i][2]];
                    let p = nearest.color(rgb[0], rgb[1], rgb[2]);
                    out[i] = [p[0], p[1], p[2], c[3]];
                    let d: [f32; 3] =
                        std::array::from_fn(|k| (rgb[k].clamp(0.0, 255.0) - p[k]) * strength);
                    let mut spread = |dx: i32, dy: i32, f: f32| {
                        let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                        if xx < 0 || xx >= w as i32 || yy >= h as i32 {
                            return;
                        }
                        let j = yy as usize * w + xx as usize;
                        for k in 0..3 {
                            err[j][k] += d[k] * f;
                        }
                    };
                    if atkinson {
                        for (dx, dy) in [(1, 0), (2, 0), (-1, 1), (0, 1), (1, 1), (0, 2)] {
                            spread(dx, dy, 1.0 / 8.0);
                        }
                    } else {
                        spread(1, 0, 7.0 / 16.0);
                        spread(-1, 1, 3.0 / 16.0);
                        spread(0, 1, 5.0 / 16.0);
                        spread(1, 1, 1.0 / 16.0);
                    }
                }
            }
        } else {
            let bayer = &BAYERS[2];
            out.par_iter_mut().enumerate().for_each(|(i, o)| {
                let (x, y) = (i % w, i / w);
                let c = src255[i];
                let off = match dither {
                    1 => (bayer[((y / scale) & 7) * 8 + ((x / scale) & 7)] - 0.5) * step,
                    4 => (unit_hash((x / scale) as i64, (y / scale) as i64, seed) - 0.5) * step,
                    _ => 0.0,
                };
                let p = nearest.color(c[0] + off, c[1] + off, c[2] + off);
                *o = [p[0], p[1], p[2], c[3]];
            });
        }
        let data = out
            .into_iter()
            .map(|c| [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, c[3]])
            .collect();
        Px { w, h, data }.into_raster(src.depth())
    }
}

// --- Palette From Image -----------------------------------------------------------

/// Färbt das Bild mit der Palette eines Referenzbildes: dessen Farben nach Häufigkeit –
/// Haupt-, Neben- … und Akzentfarbe –, die eigenen Farben bekommen dieselben Rollen.
pub struct PaletteFromImage;

static PALETTE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::file(
            "reference",
            "Reference image",
            "Images",
            crate::export::IMAGE_EXTENSIONS,
        )
        .tip("The picture whose colors are used. Without one, a sample palette is used"),
        Param::slider("colors", "Colors", 2.0, 8.0, 5.0)
            .decimals(0)
            .tip("How many colors are found in the reference (and in the picture): primary, secondary … and accent"),
        Param::choice(
            "mapping",
            "Mapping",
            &["By role", "By brightness", "Flat colors", "Mood only"],
            0,
        )
        .tip("By role: the picture's main color becomes the reference's main color, its accent the accent – details stay · By brightness: the palette from dark to light over the brightness · Flat colors: every area in exactly its palette color · Mood only: the overall color and contrast of the reference"),
        Param::slider("amount", "Amount", 0.0, 100.0, 100.0).unit(" %"),
        Param::slider("softness", "Softness", 0.0, 100.0, 50.0)
            .unit(" %")
            .tip("How smoothly the colors blend into each other – low: crisp borders"),
        Param::slider("keep_light", "Keep lightness", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("How much of the picture's own lightness stays"),
        Param::slider("hue", "Hue", -180.0, 180.0, 0.0)
            .unit("°")
            .tip("Turns all the new colors around the color wheel"),
        Param::slider("saturation", "Saturation", 0.0, 200.0, 100.0)
            .unit(" %")
            .tip("Paler or more vivid colors; 0 % grey"),
    ]
});

/// Eine Palettenfarbe in Lab mit ihrem Anteil am Bild.
#[derive(Clone, Copy)]
struct Swatch {
    lab: [f32; 3],
    share: f32,
}

#[derive(Clone)]
struct Analysis {
    swatches: Vec<Swatch>,
    mean: [f32; 3],
    spread: [f32; 3],
}

/// Musterpalette ohne Referenz: tiefes Petrol, Meergrün, Sand, Aprikose, Koralle als Akzent.
const SAMPLE: [u32; 5] = [0x264653, 0x2A9D8F, 0xE9C46A, 0xF4A261, 0xE76F51];

/// Die `count` Hauptfarben (k-means in Lab über bis zu 30 000 Pixel), nach Häufigkeit; die
/// lebhafteste der kleinen, die am meisten von der Hauptfarbe absticht, wird Akzent (zuletzt).
fn analyse(colors: &[[f32; 4]], count: usize) -> Analysis {
    let opaque: Vec<&[f32; 4]> = colors.iter().filter(|c| c[3] >= 0.5).collect();
    let opaque: Vec<&[f32; 4]> = if opaque.is_empty() {
        colors.iter().collect()
    } else {
        opaque
    };
    let stride = (opaque.len() / 30_000).max(1);
    let lab: Vec<[f32; 3]> = opaque
        .iter()
        .step_by(stride)
        .map(|c| {
            to_lab([
                c[0].clamp(0.0, 1.0),
                c[1].clamp(0.0, 1.0),
                c[2].clamp(0.0, 1.0),
            ])
        })
        .collect();
    let n = lab.len().max(1);
    if lab.is_empty() {
        return Analysis {
            swatches: vec![Swatch {
                lab: [50.0, 0.0, 0.0],
                share: 1.0,
            }],
            mean: [50.0, 0.0, 0.0],
            spread: [1.0; 3],
        };
    }
    let k = count.clamp(1, n);
    let dist = |a: [f32; 3], b: [f32; 3]| {
        let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    };
    let mut random = Seq::new(7);
    let mut centers = vec![lab[random.below(n)]];
    let mut nearest: Vec<f32> = lab.iter().map(|&l| dist(l, centers[0])).collect();
    for j in 1..k {
        let total: f64 = nearest.iter().map(|&d| d as f64).sum();
        let mut pick = random.f64() * total;
        let mut chosen = n - 1;
        for (i, &d) in nearest.iter().enumerate() {
            pick -= d as f64;
            if pick <= 0.0 {
                chosen = i;
                break;
            }
        }
        centers.push(lab[chosen]);
        for (i, l) in lab.iter().enumerate() {
            nearest[i] = nearest[i].min(dist(*l, centers[j]));
        }
    }
    let mut sizes = vec![0usize; k];
    for _ in 0..20 {
        let owner: Vec<usize> = lab
            .par_iter()
            .map(|&l| {
                (0..k)
                    .min_by(|&a, &b| dist(l, centers[a]).total_cmp(&dist(l, centers[b])))
                    .unwrap_or(0)
            })
            .collect();
        let mut sums = vec![[0.0f64; 3]; k];
        sizes.iter_mut().for_each(|s| *s = 0);
        for (i, &j) in owner.iter().enumerate() {
            sizes[j] += 1;
            for c in 0..3 {
                sums[j][c] += lab[i][c] as f64;
            }
        }
        for j in 0..k {
            if sizes[j] > 0 {
                centers[j] = std::array::from_fn(|c| (sums[j][c] / sizes[j] as f64) as f32);
            }
        }
    }
    let mut swatches: Vec<Swatch> = (0..k)
        .filter(|&j| sizes[j] > 0)
        .map(|j| Swatch {
            lab: centers[j],
            share: sizes[j] as f32 / n as f32,
        })
        .collect();
    swatches.sort_by(|a, b| b.share.total_cmp(&a.share));
    if swatches.len() >= 3 {
        let primary = swatches[0].lab;
        let score = |s: &Swatch| {
            let chroma = (s.lab[1] * s.lab[1] + s.lab[2] * s.lab[2]).sqrt();
            let apart = dist(s.lab, primary).sqrt();
            chroma * (1.0 + apart / 40.0)
        };
        let accent = (2..swatches.len())
            .max_by(|&a, &b| score(&swatches[a]).total_cmp(&score(&swatches[b])))
            .expect("mindestens drei");
        let a = swatches.remove(accent);
        swatches.push(a);
    }
    let mean: [f32; 3] =
        std::array::from_fn(|c| (lab.iter().map(|l| l[c] as f64).sum::<f64>() / n as f64) as f32);
    let spread: [f32; 3] = std::array::from_fn(|c| {
        let var = lab
            .iter()
            .map(|l| ((l[c] - mean[c]) as f64).powi(2))
            .sum::<f64>()
            / n as f64;
        (var.sqrt() as f32).max(1.0)
    });
    Analysis {
        swatches,
        mean,
        spread,
    }
}

fn sample_analysis(count: usize) -> Analysis {
    let n = count.clamp(2, SAMPLE.len());
    let mut picked: Vec<u32> = SAMPLE[..n - 1].to_vec();
    picked.push(SAMPLE[SAMPLE.len() - 1]);
    let shares: Vec<f32> = (0..n)
        .map(|i| {
            if i == n - 1 && n >= 3 {
                0.08
            } else {
                1.0 / (i as f32 + 1.5)
            }
        })
        .collect();
    let total: f32 = shares.iter().sum();
    let swatches: Vec<Swatch> = picked
        .iter()
        .zip(&shares)
        .map(|(&c, &s)| Swatch {
            lab: to_lab(hex(c)),
            share: s / total,
        })
        .collect();
    let mean: [f32; 3] = std::array::from_fn(|c| swatches.iter().map(|s| s.lab[c] * s.share).sum());
    let spread: [f32; 3] = std::array::from_fn(|c| {
        swatches
            .iter()
            .map(|s| (s.lab[c] - mean[c]).powi(2) * s.share)
            .sum::<f32>()
            .sqrt()
            .max(1.0)
    });
    Analysis {
        swatches,
        mean,
        spread,
    }
}

type RefCache = HashMap<(String, usize), (Option<std::time::SystemTime>, Arc<Analysis>)>;
static REFERENCES: LazyLock<Mutex<RefCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Die Palette des Referenzbildes (gemerkt nach Pfad, Änderungszeit und Farbzahl).
fn reference(path: &str, count: usize) -> Arc<Analysis> {
    if path.is_empty() {
        return Arc::new(sample_analysis(count));
    }
    let modified = std::fs::metadata(path).and_then(|m| m.modified()).ok();
    let key = (path.to_owned(), count);
    if let Ok(cache) = REFERENCES.lock() {
        if let Some((m, a)) = cache.get(&key) {
            if *m == modified {
                return a.clone();
            }
        }
    }
    let p = std::path::Path::new(path);
    let raster = crate::formats::load(p)
        .unwrap_or_else(|| image::open(p).map(Raster::from_dynamic).map_err(Into::into))
        .ok();
    let analysis = Arc::new(match raster {
        Some(r) => {
            // Für die Farben reicht eine kleine Fassung
            let (w, h) = r.dimensions();
            let k = (256.0 / w.max(h) as f32).min(1.0);
            let small = if k < 1.0 {
                let d = r.into_dynamic().resize(
                    ((w as f32 * k) as u32).max(1),
                    ((h as f32 * k) as u32).max(1),
                    image::imageops::FilterType::Triangle,
                );
                Raster::from_dynamic(d)
            } else {
                r
            };
            analyse(&Px::of(&small).data, count)
        }
        None => sample_analysis(count),
    });
    if let Ok(mut cache) = REFERENCES.lock() {
        cache.insert(key, (modified, analysis.clone()));
    }
    analysis
}

impl Effect for PaletteFromImage {
    fn id(&self) -> &'static str {
        "palette_from_image"
    }
    fn name(&self) -> &'static str {
        "Palette From Image"
    }
    fn params(&self) -> &'static [Param] {
        &PALETTE_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let px = Px::of(src);
        let count = v.num("colors").round() as usize;
        let target = reference(v.path("reference"), count);
        let own = analyse(&px.data, count);
        let amount = v.num("amount") / 100.0;
        let keep = v.num("keep_light") / 100.0;
        let sigma = 1.5 + v.num("softness") / 100.0 * 18.5;
        let mapping = v.choice("mapping");
        let turn = v.num("hue").to_radians();
        let (ct, st) = (turn.cos(), turn.sin());
        let saturation = v.num("saturation") / 100.0;
        let pairs = own.swatches.len().min(target.swatches.len());
        let from: Vec<Swatch> = own.swatches[..pairs].to_vec();
        let to: Vec<Swatch> = if pairs == target.swatches.len() {
            target.swatches.clone()
        } else {
            let mut t = target.swatches[..pairs - 1].to_vec();
            t.push(*target.swatches.last().expect("nicht leer"));
            t
        };
        let mut ramp = target.swatches.clone();
        ramp.sort_by(|a, b| a.lab[0].total_cmp(&b.lab[0]));
        let mut lights: Vec<f32> = px
            .data
            .par_iter()
            .map(|c| to_lab([c[0], c[1], c[2]].map(|v| v.clamp(0.0, 1.0)))[0])
            .collect();
        lights.sort_by(f32::total_cmp);
        let lo = lights[(lights.len() as f32 * 0.02) as usize];
        let hi =
            (lights[((lights.len() as f32 * 0.98) as usize).min(lights.len() - 1)]).max(lo + 1.0);
        let data = px
            .data
            .par_iter()
            .map(|&c| {
                let lab = to_lab([c[0], c[1], c[2]].map(|v| v.clamp(0.0, 1.0)));
                let l0 = lab[0];
                let [mut l, mut a, mut b] = lab;
                match mapping {
                    1 => {
                        let t = ((l0 - lo) / (hi - lo)).clamp(0.0, 1.0) * (ramp.len() - 1) as f32;
                        let k0 = (t as usize).min(ramp.len().saturating_sub(2));
                        let f = if ramp.len() == 1 { 0.0 } else { t - k0 as f32 };
                        let (p, q) = (ramp[k0].lab, ramp[(k0 + 1).min(ramp.len() - 1)].lab);
                        l = p[0] + (q[0] - p[0]) * f;
                        a = p[1] + (q[1] - p[1]) * f;
                        b = p[2] + (q[2] - p[2]) * f;
                    }
                    3 => {
                        let m = |k: usize, x: f32| {
                            (x - own.mean[k]) / own.spread[k] * target.spread[k] + target.mean[k]
                        };
                        l = m(0, l0);
                        a = m(1, lab[1]);
                        b = m(2, lab[2]);
                    }
                    _ => {
                        let d: Vec<f32> = from
                            .iter()
                            .map(|s| (0..3).map(|k| (lab[k] - s.lab[k]).powi(2)).sum::<f32>())
                            .collect();
                        let best = d.iter().copied().fold(f32::MAX, f32::min);
                        let weights: Vec<f32> = d
                            .iter()
                            .map(|&x| (-(x - best) / (2.0 * sigma * sigma)).exp())
                            .collect();
                        let total: f32 = weights.iter().sum();
                        if mapping == 2 {
                            l = 0.0;
                            a = 0.0;
                            b = 0.0;
                            for j in 0..pairs {
                                let k = weights[j] / total;
                                l += to[j].lab[0] * k;
                                a += to[j].lab[1] * k;
                                b += to[j].lab[2] * k;
                            }
                        } else {
                            for j in 0..pairs {
                                let k = weights[j] / total;
                                l += (to[j].lab[0] - from[j].lab[0]) * k;
                                a += (to[j].lab[1] - from[j].lab[1]) * k;
                                b += (to[j].lab[2] - from[j].lab[2]) * k;
                            }
                        }
                    }
                }
                l += (l0 - l) * keep;
                let a2 = (a * ct - b * st) * saturation;
                let b2 = (a * st + b * ct) * saturation;
                let rgb = from_lab([l, a2, b2]).map(|v| v.clamp(0.0, 1.0));
                let mix = |k: usize| c[k] + (rgb[k] - c[k]) * amount;
                [mix(0), mix(1), mix(2), c[3]]
            })
            .collect();
        Px {
            w: px.w,
            h: px.h,
            data,
        }
        .into_raster(src.depth())
    }
}

// --- Fill Areas -----------------------------------------------------------------

/// Findet Flächen – Kacheln, Farbflächen, Helligkeitsstufen, Flecken – und füllt jede anders.
pub struct FillAreas;

/// Keine Fläche: bleibt, wie es ist.
const OUTSIDE: i32 = -1;
/// Zu klein, Kante oder Einzelpixel: schließt sich auf Wunsch einer Nachbarfläche an.
const LOOSE: i32 = -2;

const THRESHOLD_MODES: &[&str] = &[
    "Brightness (luma)",
    "Average RGB",
    "Brightest channel (HSV)",
    "Darkest channel",
    "Saturation",
    "Colorfulness (chroma)",
    "Hue",
    "Red",
    "Green",
    "Blue",
];

static FILL_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice(
            "finder",
            "Find areas",
            &["Same color", "Brightness levels", "Hue (HSL)", "Blobs (threshold)", "Edges"],
            0,
        )
        .tip("Same color: connected pixels of similar color – detects tiles and color areas · Brightness levels: equally bright, in levels · Hue: the same color band · Blobs: connected pieces in the threshold range · Edges: what lies between the outlines"),
        Param::slider("tolerance", "Tolerance", 0.0, 255.0, 16.0)
            .decimals(0)
            .tip("Same color: a channel may differ this much"),
        Param::choice("compare", "Compare with", &["Neighbor pixel", "Start color"], 0).tip(
            "Same color – neighbor pixel: gradients within a tile stay one area · Start color: every pixel has to resemble the area's first color",
        ),
        Param::slider("levels", "Levels", 2.0, 64.0, 6.0)
            .decimals(0)
            .tip("Brightness levels and hue: split into this many bands"),
        Param::toggle("hue_light", "Hue also by brightness", false)
            .tip("Hue: light and dark of the same hue are separated"),
        Param::choice("source", "Blobs: value", THRESHOLD_MODES, 0).tip(
            "Hue: 0 red, 43 yellow, 85 green, 128 cyan, 170 blue, 213 magenta; almost grey pixels have no hue",
        ),
        Param::slider("lower", "Blobs: lower threshold", 0.0, 255.0, 128.0).decimals(0),
        Param::slider("upper", "Blobs: upper threshold", 0.0, 255.0, 255.0).decimals(0),
        Param::toggle("invert", "Blobs: invert", false),
        Param::slider("edge", "Edge threshold", 1.0, 255.0, 40.0)
            .decimals(0)
            .tip("Edges: a jump in brightness this big is a border"),
        Param::toggle("diagonal", "Diagonally connected", false)
            .tip("Diagonally neighboring pixels belong to the same area too"),
        Param::slider("min_area", "Min. area", 1.0, 100_000.0, 20.0)
            .unit(" px")
            .decimals(0)
            .logarithmic()
            .tip("Smaller areas don't count as an area of their own"),
        Param::choice("small", "Small areas", &["Unchanged", "To the neighboring area"], 1)
            .tip("What happens to areas that are too small (and edge pixels)"),
        Param::choice(
            "fill",
            "Filling",
            &[
                "Random greys",
                "Random colors",
                "Random from gradient",
                "Gradient by size",
                "Gradient by brightness",
                "Area average",
            ],
            2,
        ),
        Param::gradient("gradient", "Gradient", gradient_of(RAINBOW))
            .tip("For the fillings from the gradient"),
        Param::slider("saturation", "Saturation", 0.0, 100.0, 70.0)
            .unit(" %")
            .tip("Random colors: how colorful"),
        Param::slider("light_from", "Brightness from", 0.0, 100.0, 20.0)
            .unit(" %")
            .tip("Random greys and colors: darkest filling"),
        Param::slider("light_to", "Brightness to", 0.0, 100.0, 85.0)
            .unit(" %")
            .tip("Random greys and colors: brightest filling"),
        Param::choice("blend", "Mix", &["Replace", "Multiply", "Color only"], 0)
            .tip("Color only: the area gets the color, the picture's brightness stays"),
        Param::toggle("outline", "Draw outlines", false).tip("Black lines between the areas"),
        Param::choice(
            "cutout",
            "Transparent",
            &[
                "None",
                "Largest area",
                "Areas at the picture edge",
                "By color",
                "Brightest area",
                "Darkest area",
                "Random",
            ],
            0,
        )
        .tip("Which areas become transparent – e.g. the background: usually the largest area or whatever touches the picture edge"),
        Param::color("cut_color", "Cut-out color", [1.0; 4])
            .tip("By color: areas whose average resembles this color"),
        Param::slider("cut_tolerance", "Color tolerance", 0.0, 255.0, 40.0)
            .decimals(0)
            .tip("By color: a channel may differ this much"),
        Param::slider("cut_share", "Share", 0.0, 100.0, 30.0)
            .unit(" %")
            .tip("Random: this many areas become transparent"),
        Param::toggle("cut_invert", "Invert cut-out", false)
            .tip("Only the chosen areas remain, everything else becomes transparent"),
        Param::choice("antialias", "Anti-aliasing", &["Off", "2 × 2", "4 × 4"], 2)
            .tip("Along the borders between the areas it is sampled several times and averaged"),
        Param::slider("amount", "Strength", 0.0, 100.0, 100.0).unit(" %"),
        Param::slider("variation", "Variation", 0.0, 100.0, 0.0)
            .tip("Other random fillings"),
    ]
});

/// Pixel als 0..255-Werte (gerundet), wie GlitchR sie vergleicht.
type C8 = [i32; 4];

fn c8(c: [f32; 4]) -> C8 {
    [
        (c[0] * 255.0).round().clamp(0.0, 255.0) as i32,
        (c[1] * 255.0).round().clamp(0.0, 255.0) as i32,
        (c[2] * 255.0).round().clamp(0.0, 255.0) as i32,
        (c[3] * 255.0).round().clamp(0.0, 255.0) as i32,
    ]
}

fn luma8(c: C8) -> f64 {
    0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64
}

/// Wert 0..255 für eine Schwellen-Art; −1, wo es keinen gibt (Farbton von Grau).
fn threshold_value(c: C8, mode: usize) -> i32 {
    let [r, g, b, _] = c;
    let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
    match mode {
        1 => (r + g + b) / 3,
        2 => mx,
        3 => mn,
        4 => {
            if mx == 0 {
                0
            } else {
                (mx - mn) * 255 / mx
            }
        }
        5 => mx - mn,
        6 => {
            let d = mx - mn;
            if d < 12 {
                return -1;
            }
            let h = if mx == r {
                ((g - b) * 256 / d).rem_euclid(1536)
            } else if mx == g {
                512 + (b - r) * 256 / d
            } else {
                1024 + (r - g) * 256 / d
            };
            h * 256 / 1536
        }
        7 => r,
        8 => g,
        9 => b,
        _ => luma8(c).round() as i32,
    }
}

fn threshold_selects(c: C8, mode: usize, lower: i32, upper: i32, invert: bool) -> bool {
    let v = threshold_value(c, mode);
    if v < 0 {
        return false;
    }
    let inside = if mode == 6 && lower > upper {
        v >= lower || v <= upper
    } else {
        v >= lower.min(upper) && v <= lower.max(upper)
    };
    inside != invert
}

/// Farbtonband; Grautöne bilden eigene Bänder nach Helligkeit.
fn hue_key(c: C8, levels: i32, light: bool) -> i32 {
    let [r, g, b] = [c[0], c[1], c[2]].map(|v| v as f64 / 255.0);
    let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
    let l = (mx + mn) / 2.0;
    let d = mx - mn;
    let s = if d < 1e-9 {
        0.0
    } else {
        d / (1.0 - (2.0 * l - 1.0).abs())
    };
    if s < 0.15 {
        return 100_000 + ((l * levels as f64) as i32).min(levels - 1);
    }
    let mut hue = if mx == r {
        ((g - b) / d) % 6.0
    } else if mx == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    } / 6.0;
    if hue < 0.0 {
        hue += 1.0;
    }
    let band = ((hue * levels as f64) as i32).min(levels - 1);
    if light {
        band * 10 + ((l * 3.0) as i32).min(2)
    } else {
        band
    }
}

fn neighbours(i: usize, w: usize, h: usize, diagonal: bool, mut f: impl FnMut(usize)) {
    let (x, y) = (i % w, i / w);
    if x > 0 {
        f(i - 1);
    }
    if x + 1 < w {
        f(i + 1);
    }
    if y > 0 {
        f(i - w);
    }
    if y + 1 < h {
        f(i + w);
    }
    if diagonal {
        if x > 0 && y > 0 {
            f(i - w - 1);
        }
        if x + 1 < w && y > 0 {
            f(i - w + 1);
        }
        if x > 0 && y + 1 < h {
            f(i + w - 1);
        }
        if x + 1 < w && y + 1 < h {
            f(i + w + 1);
        }
    }
}

/// Eine Marke pro Pixel: Flächennummer, [`OUTSIDE`] oder [`LOOSE`].
fn find_areas(c: &[C8], w: usize, h: usize, v: &Values) -> Vec<i32> {
    let n = w * h;
    let diagonal = v.bool("diagonal");
    let mut labels = vec![OUTSIDE; n];
    let mut queue = vec![0usize; n];
    let finder = v.choice("finder");
    if finder == 0 {
        let tol = v.num("tolerance").round() as i32;
        let chain = v.choice("compare") == 0;
        let close = |a: C8, b: C8| (0..4).all(|k| (a[k] - b[k]).abs() <= tol);
        let mut next = 0;
        for start in 0..n {
            if labels[start] != OUTSIDE {
                continue;
            }
            let seed = c[start];
            labels[start] = next;
            let (mut head, mut tail) = (0, 0);
            queue[tail] = start;
            tail += 1;
            while head < tail {
                let i = queue[head];
                head += 1;
                neighbours(i, w, h, diagonal, |j| {
                    if labels[j] == OUTSIDE && close(c[j], if chain { c[i] } else { seed }) {
                        labels[j] = next;
                        queue[tail] = j;
                        tail += 1;
                    }
                });
            }
            next += 1;
        }
        return labels;
    }
    // Schlüssel pro Pixel; Flächen sind zusammenhängende Pixel gleichen Schlüssels
    const NONE: i32 = i32::MIN;
    const WALL: i32 = i32::MIN + 1;
    let levels = v.num("levels").round().max(2.0) as i32;
    let keys: Vec<i32> = match finder {
        1 => c
            .iter()
            .map(|&p| ((luma8(p) * levels as f64 / 256.0) as i32).min(levels - 1))
            .collect(),
        2 => {
            let light = v.bool("hue_light");
            c.iter().map(|&p| hue_key(p, levels, light)).collect()
        }
        3 => {
            let mode = v.choice("source");
            let (lower, upper) = (v.num("lower") as i32, v.num("upper") as i32);
            let invert = v.bool("invert");
            c.iter()
                .map(|&p| {
                    if p[3] > 0 && threshold_selects(p, mode, lower, upper, invert) {
                        1
                    } else {
                        NONE
                    }
                })
                .collect()
        }
        _ => {
            let limit = v.num("edge") as f64;
            let l: Vec<f64> = c.iter().map(|&p| luma8(p)).collect();
            (0..n)
                .map(|i| {
                    let (x, y) = ((i % w) as i64, (i / w) as i64);
                    let at = |xx: i64, yy: i64| {
                        l[yy.clamp(0, h as i64 - 1) as usize * w
                            + xx.clamp(0, w as i64 - 1) as usize]
                    };
                    let gx = at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1)
                        - at(x - 1, y - 1)
                        - 2.0 * at(x - 1, y)
                        - at(x - 1, y + 1);
                    let gy = at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1)
                        - at(x - 1, y - 1)
                        - 2.0 * at(x, y - 1)
                        - at(x + 1, y - 1);
                    if gx.hypot(gy) / 4.0 > limit {
                        WALL
                    } else {
                        0
                    }
                })
                .collect()
        }
    };
    let mut next = 0;
    for start in 0..n {
        if labels[start] != OUTSIDE {
            continue;
        }
        let key = keys[start];
        if key == NONE {
            continue;
        }
        if key == WALL {
            labels[start] = LOOSE;
            continue;
        }
        labels[start] = next;
        let (mut head, mut tail) = (0, 0);
        queue[tail] = start;
        tail += 1;
        while head < tail {
            let i = queue[head];
            head += 1;
            neighbours(i, w, h, diagonal, |j| {
                if labels[j] == OUTSIDE && keys[j] == key {
                    labels[j] = next;
                    queue[tail] = j;
                    tail += 1;
                }
            });
        }
        next += 1;
    }
    labels
}

/// Lose Pixel bekommen die Marke der nächsten Fläche (von allen Flächen zugleich gewachsen).
fn absorb_loose(labels: &mut [i32], w: usize, h: usize) {
    let mut queue: Vec<usize> = (0..labels.len()).filter(|&i| labels[i] >= 0).collect();
    let mut head = 0;
    while head < queue.len() {
        let i = queue[head];
        head += 1;
        let l = labels[i];
        neighbours(i, w, h, false, |j| {
            if labels[j] == LOOSE {
                labels[j] = l;
                queue.push(j);
            }
        });
    }
}

fn hash01(i: usize, k: u64, seed: u64) -> f64 {
    let h = rng::mix(rng::mix(i as u64 ^ (k << 40)) ^ seed.wrapping_mul(0x9E37));
    (h >> 11) as f64 / (1u64 << 53) as f64
}

fn hsl(h: f64, s: f64, l: f64) -> [f32; 3] {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let hp = h * 6.0;
    let x = c * (1.0 - (hp % 2.0 - 1.0).abs());
    let (r, g, b) = match hp.floor() as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = l - c / 2.0;
    [r, g, b].map(|v| ((v + m) * 255.0).round().clamp(0.0, 255.0) as f32)
}

impl Effect for FillAreas {
    fn id(&self) -> &'static str {
        "fill_areas"
    }
    fn name(&self) -> &'static str {
        "Fill Areas"
    }
    fn params(&self) -> &'static [Param] {
        &FILL_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let px = Px::of(src);
        let (w, h) = (px.w, px.h);
        let c: Vec<C8> = px.data.iter().map(|&p| c8(p)).collect();
        let mut labels = find_areas(&c, w, h, v);
        let count = labels.iter().copied().max().unwrap_or(-1) + 1;
        let mut size = vec![0usize; count.max(0) as usize];
        for &l in &labels {
            if l >= 0 {
                size[l as usize] += 1;
            }
        }
        let min_area = v.num("min_area").round() as usize;
        for l in labels.iter_mut() {
            if *l >= 0 && size[*l as usize] < min_area {
                *l = LOOSE;
            }
        }
        if v.choice("small") == 1 {
            absorb_loose(&mut labels, w, h);
        }
        // neu nummerieren, Größe und Mittelfarbe sammeln
        let mut remap = vec![-1i32; count.max(0) as usize];
        let mut areas = 0;
        for l in labels.iter_mut() {
            if *l < 0 {
                continue;
            }
            let k = *l as usize;
            if remap[k] < 0 {
                remap[k] = areas;
                areas += 1;
            }
            *l = remap[k];
        }
        if areas == 0 {
            return src.clone();
        }
        let n_areas = areas as usize;
        let mut area = vec![0usize; n_areas];
        let mut sums = vec![[0.0f64; 3]; n_areas];
        for (i, &l) in labels.iter().enumerate() {
            if l < 0 {
                continue;
            }
            let l = l as usize;
            area[l] += 1;
            for k in 0..3 {
                sums[l][k] += c[i][k] as f64;
            }
        }
        let mean: Vec<[f32; 3]> = (0..n_areas)
            .map(|k| std::array::from_fn(|ch| (sums[k][ch] / area[k] as f64) as f32))
            .collect();
        let seed = v.num("variation") as u64;
        let light = |k: usize| luma8([mean[k][0] as i32, mean[k][1] as i32, mean[k][2] as i32, 0]);
        // Füllfarben (0..255)
        let gradient = v.gradient("gradient");
        let ramp = |t: f64| {
            let g = gradient.sample(t as f32);
            [g[0] * 255.0, g[1] * 255.0, g[2] * 255.0]
        };
        let sat = v.num("saturation") as f64 / 100.0;
        let lo = v.num("light_from") as f64 / 100.0;
        let hi = v.num("light_to") as f64 / 100.0;
        let fill = v.choice("fill");
        let mut rank = vec![0usize; n_areas];
        if fill == 3 {
            let mut order: Vec<usize> = (0..n_areas).collect();
            order.sort_by_key(|&k| area[k]);
            for (r, k) in order.into_iter().enumerate() {
                rank[k] = r;
            }
        }
        let fills: Vec<[f32; 3]> = (0..n_areas)
            .map(|k| {
                let (r1, r2) = (hash01(k, 1, seed), hash01(k, 2, seed));
                match fill {
                    0 => [(255.0 * (lo + r1 * (hi - lo))).round() as f32; 3],
                    1 => hsl(r1, sat, lo + r2 * (hi - lo)),
                    2 => ramp(r1),
                    3 => ramp(if n_areas > 1 {
                        rank[k] as f64 / (n_areas - 1) as f64
                    } else {
                        0.5
                    }),
                    4 => ramp(light(k) / 255.0),
                    _ => mean[k],
                }
            })
            .collect();
        // Ausgeschnittene Flächen
        let mut clear = vec![false; n_areas];
        let cutout = v.choice("cutout");
        match cutout {
            1 => clear[(0..n_areas).max_by_key(|&k| area[k]).unwrap_or(0)] = true,
            2 => {
                for x in 0..w {
                    for i in [x, (h - 1) * w + x] {
                        if labels[i] >= 0 {
                            clear[labels[i] as usize] = true;
                        }
                    }
                }
                for y in 0..h {
                    for i in [y * w, y * w + w - 1] {
                        if labels[i] >= 0 {
                            clear[labels[i] as usize] = true;
                        }
                    }
                }
            }
            3 => {
                let cc = v.color("cut_color");
                let tol = v.num("cut_tolerance");
                for k in 0..n_areas {
                    clear[k] = (0..3).all(|ch| (mean[k][ch] - cc[ch] * 255.0).abs() <= tol);
                }
            }
            4 => {
                clear[(0..n_areas)
                    .max_by(|&a, &b| light(a).total_cmp(&light(b)))
                    .unwrap_or(0)] = true
            }
            5 => {
                clear[(0..n_areas)
                    .min_by(|&a, &b| light(a).total_cmp(&light(b)))
                    .unwrap_or(0)] = true
            }
            6 => {
                let share = v.num("cut_share") as f64 / 100.0;
                for (k, cl) in clear.iter_mut().enumerate() {
                    *cl = hash01(k, 3, seed) < share;
                }
            }
            _ => {}
        }
        if cutout != 0 && v.bool("cut_invert") {
            clear.iter_mut().for_each(|c| *c = !*c);
        }
        let blend = v.choice("blend");
        let amount = v.num("amount") / 100.0;
        let outline = v.bool("outline");
        let sub = match v.choice("antialias") {
            1 => 2,
            2 => 4,
            _ => 1,
        };
        // Die Farbe der Fläche l über der Bildfarbe `base` (0..1)
        let shade = |l: usize, base: [f32; 4]| -> [f32; 4] {
            if clear[l] {
                return [0.0; 4];
            }
            let f = fills[l].map(|v| v / 255.0);
            let rgb = match blend {
                1 => [base[0] * f[0], base[1] * f[1], base[2] * f[2]],
                2 => {
                    let shift = luma(base) - (0.299 * f[0] + 0.587 * f[1] + 0.114 * f[2]);
                    f.map(|v| (v + shift).clamp(0.0, 1.0))
                }
                _ => f,
            };
            let m = |k: usize| base[k] + (rgb[k] - base[k]) * amount;
            [m(0), m(1), m(2), base[3]]
        };
        // leicht weichgezeichnet: die Grenze läuft dann als glatte Linie durch die Pixel
        let soft: Option<Px> = (sub > 1).then(|| {
            let data = (0..w * h)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let mut s = [0.0f32; 4];
                    let mut n = 0.0;
                    for yy in y.saturating_sub(1)..(y + 2).min(h) {
                        for xx in x.saturating_sub(1)..(x + 2).min(w) {
                            let c = px.data[yy * w + xx];
                            for k in 0..4 {
                                s[k] += c[k];
                            }
                            n += 1.0;
                        }
                    }
                    s.map(|v| v / n)
                })
                .collect();
            Px { w, h, data }
        });
        let means01: Vec<[f32; 4]> = mean
            .iter()
            .map(|m| [m[0] / 255.0, m[1] / 255.0, m[2] / 255.0, 1.0])
            .collect();
        let data = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let base = px.data[i];
                let l = labels[i];
                let mut cand = [0usize; 9];
                let mut count = 0;
                let mut border = false;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                        if xx < 0 || yy < 0 || xx >= w as i32 || yy >= h as i32 {
                            continue;
                        }
                        let j = yy as usize * w + xx as usize;
                        cand[count] = j;
                        count += 1;
                        border |= labels[j] != l;
                    }
                }
                let mut out = if sub == 1 || !border {
                    if l < 0 {
                        base
                    } else {
                        shade(l as usize, base)
                    }
                } else {
                    let soft = soft.as_ref().expect("weiches Bild");
                    let (mut sa, mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for sy in 0..sub {
                        for sx in 0..sub {
                            let fx = x as f32 + (sx as f32 + 0.5) / sub as f32;
                            let fy = y as f32 + (sy as f32 + 0.5) / sub as f32;
                            let c = px.bilinear(fx, fy);
                            let k0 = soft.bilinear(fx, fy);
                            let mut best = i;
                            let mut best_score = f32::MAX;
                            for &j in &cand[..count] {
                                let lj = labels[j];
                                let rep = if lj >= 0 {
                                    means01[lj as usize]
                                } else {
                                    px.data[j]
                                };
                                let cd: f32 =
                                    (0..4).map(|k| (k0[k] - rep[k]).abs()).sum::<f32>() * 255.0;
                                let spatial = (fx - ((j % w) as f32 + 0.5))
                                    .hypot(fy - ((j / w) as f32 + 0.5));
                                let score = cd + 2.0 * spatial;
                                if score < best_score {
                                    best_score = score;
                                    best = j;
                                }
                            }
                            let lb = labels[best];
                            let s = if lb >= 0 { shade(lb as usize, c) } else { c };
                            sa += s[3];
                            sr += s[0] * s[3];
                            sg += s[1] * s[3];
                            sb += s[2] * s[3];
                        }
                    }
                    let n = (sub * sub) as f32;
                    if sa <= 0.0 {
                        [0.0; 4]
                    } else {
                        [sr / sa, sg / sa, sb / sa, sa / n]
                    }
                };
                if outline
                    && l >= 0
                    && ((x + 1 < w && labels[i + 1] != l) || (y + 1 < h && labels[i + w] != l))
                {
                    out = [0.0, 0.0, 0.0, out[3].max(amount)];
                }
                out
            })
            .collect();
        Px { w, h, data }.into_raster(src.depth())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Value;
    use crate::raster::BitDepth;

    fn ramp() -> Raster {
        Raster::from_fn(32, 8, BitDepth::U8, |x, _| {
            let g = x as f32 / 31.0;
            [g, g * 0.5, 1.0 - g, 1.0]
        })
    }

    fn colors_of(r: &Raster) -> std::collections::HashSet<[u8; 3]> {
        let (w, h) = r.dimensions();
        let mut s = std::collections::HashSet::new();
        for y in 0..h {
            for x in 0..w {
                let c = r.color_at(x, y);
                s.insert([c[0], c[1], c[2]].map(|v| (v * 255.0).round() as u8));
            }
        }
        s
    }

    #[test]
    fn dither_uses_only_two_colors_by_default() {
        let src = ramp();
        let out = Dither.apply(&src, &Values::defaults(Dither.params()), At::whole(&src));
        let colors = colors_of(&out);
        assert!(colors.len() <= 2, "{colors:?}");
        // geordnet und mit Retro-Palette
        let mut v = Values::defaults(Dither.params());
        v.set("mode", Value::Choice(1));
        v.set("palette", Value::Choice(3));
        let out = Dither.apply(&src, &v, At::whole(&src));
        assert!(colors_of(&out).len() <= 4);
    }

    #[test]
    fn blue_noise_ranks_every_cell_once() {
        let b = &*BLUE_NOISE;
        let mut sorted = b.clone();
        sorted.sort_by(f32::total_cmp);
        sorted.dedup();
        assert_eq!(sorted.len(), 64 * 64);
    }

    #[test]
    fn reduce_colors_limits_the_palette() {
        let src = ramp();
        let mut v = Values::defaults(ReduceColors.params());
        v.set("colors", Value::Num(4.0));
        v.set("dither", Value::Choice(0));
        let out = ReduceColors.apply(&src, &v, At::whole(&src));
        assert!(colors_of(&out).len() <= 4);
        v.set("palette", Value::Choice(4));
        v.set("dither", Value::Choice(2));
        let out = ReduceColors.apply(&src, &v, At::whole(&src));
        let gb: std::collections::HashSet<[u8; 3]> = fixed_palette(4)
            .iter()
            .map(|&c| [(c >> 16) as u8, (c >> 8) as u8, c as u8])
            .collect();
        assert!(colors_of(&out).is_subset(&gb));
    }

    #[test]
    fn palette_from_image_recolors_with_the_sample_palette() {
        let src = ramp();
        let out = PaletteFromImage.apply(
            &src,
            &Values::defaults(PaletteFromImage.params()),
            At::whole(&src),
        );
        assert_ne!(out.color_at(16, 4), src.color_at(16, 4));
        let mut v = Values::defaults(PaletteFromImage.params());
        v.set("amount", Value::Num(0.0));
        let same = PaletteFromImage.apply(&src, &v, At::whole(&src));
        assert!(same.region_eq(&src, 0, 0, 32, 8));
    }

    #[test]
    fn fill_areas_gives_every_tile_one_color() {
        let src = Raster::from_fn(20, 20, BitDepth::U8, |x, y| {
            if (x / 10 + y / 10) % 2 == 0 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                [1.0; 4]
            }
        });
        let mut v = Values::defaults(FillAreas.params());
        v.set("antialias", Value::Choice(0));
        let out = FillAreas.apply(&src, &v, At::whole(&src));
        assert_eq!(out.color_at(1, 1), out.color_at(8, 8));
        assert_ne!(out.color_at(1, 1), src.color_at(1, 1));
        v.set("cutout", Value::Choice(1));
        let out = FillAreas.apply(&src, &v, At::whole(&src));
        let clear = (0..20)
            .flat_map(|y| (0..20).map(move |x| (x, y)))
            .filter(|&(x, y)| out.color_at(x, y)[3] < 0.01)
            .count();
        assert_eq!(clear, 100);
    }
}
