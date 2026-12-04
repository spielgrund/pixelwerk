//! Glitch-Effekte aus GlitchR: Pixelsort, Pixelstretch, Pixelbleed, Bleed (Blut, das an den
//! Unterkanten zusammenläuft und abtropft), Datamosh, Block-Glitch, Bitcrush, RGB-Distort,
//! Slice shift und Slitscan.
//!
//! Gerechnet wird auf sRGB-Werten mit gerader Deckkraft ([`Px`]), wie in GlitchR. Zufall über
//! den Regler „Variation“; alle sehen das ganze Bild an ([`WHOLE`]).

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::LazyLock;

use rayon::prelude::*;

use super::pixels::{gauss, luma, smoothstep, Px};
use super::warp::{edge_of, threshold_value, Edge, EDGES, HUE, THRESHOLD_MODES};
use super::{At, Effect, WHOLE};
use crate::noise::Noise;
use crate::params::{Param, Values};
use crate::raster::Raster;
use crate::rng::{self, Seq};

// --- Bausteine ----------------------------------------------------------------------------

fn variation() -> Param {
    Param::slider("variation", "Variation", 0.0, 100.0, 0.0).tip("Another random arrangement")
}

fn seed_of(v: &Values) -> u64 {
    v.num("variation") as u64
}

/// Ganze Zahl in lo..=hi.
fn between(r: &mut Seq, lo: i64, hi: i64) -> i64 {
    if hi <= lo {
        lo
    } else {
        lo + r.below((hi - lo + 1) as usize) as i64
    }
}

fn copy(px: &Px) -> Px {
    Px {
        w: px.w,
        h: px.h,
        data: px.data.clone(),
    }
}

fn lerp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

const CHANNELS: &[&str] = &["All channels", "Red", "Green", "Blue", "Random channel"];

/// Welcher Kanal geschrieben wird; `None`: das ganze Pixel.
fn channel_pick(choice: usize, r: &mut Seq) -> Option<usize> {
    match if choice == 4 { 1 + r.below(3) } else { choice } {
        1 => Some(0),
        2 => Some(1),
        3 => Some(2),
        _ => None,
    }
}

/// `moved` nach `target`: ganz, oder nur ein Kanal – dann mindestens so deckend wie `moved`,
/// damit verschobene Kanäle auch außerhalb des Bildes zu sehen sind.
fn merge(target: [f32; 4], moved: [f32; 4], ch: Option<usize>) -> [f32; 4] {
    match ch {
        None => moved,
        Some(k) => {
            let mut t = target;
            t[k] = moved[k];
            t[3] = t[3].max(moved[3]);
            t
        }
    }
}

/// Pixel bei (x, y); außerhalb entscheidet `edge` (transparent: leer).
fn at(px: &Px, x: i64, y: i64, edge: Edge) -> [f32; 4] {
    match (edge.resolve(x, px.w), edge.resolve(y, px.h)) {
        (Some(x), Some(y)) => px.data[y * px.w + x],
        _ => [0.0; 4],
    }
}

fn l255(c: [f32; 4]) -> f32 {
    luma(c).clamp(0.0, 1.0) * 255.0
}

/// Schwellen-Auswahl wie in GlitchR (Werte 0..255; Farbton darf über rot hinweg reichen).
fn selects(c: [f32; 4], mode: usize, lower: f32, upper: f32, invert: bool) -> bool {
    let Some(t) = threshold_value(c, mode) else {
        return false;
    };
    let inside = if mode == HUE && lower > upper {
        t >= lower || t <= upper
    } else {
        t >= lower.min(upper) && t <= lower.max(upper)
    };
    inside != invert
}

const BLOCKS: &[&str] = &["1 px", "2 px", "4 px", "8 px", "16 px", "32 px", "Random"];
const BLOCK_SIZES: [usize; 6] = [1, 2, 4, 8, 16, 32];

/// Was ein blockfähiger Effekt liefert: neue Pixel und welche er wirklich verändert hat.
type Changed = (Px, Option<Vec<bool>>);

/// `op` mit großen Pixeln: das Bild auf n×n-Blöcke verkleinert (Mittelwert), bearbeitet, und
/// jedes veränderte Pixel als ganzer Block zurückgeschrieben – der Rest bleibt scharf. „Random“:
/// Bänder zufälliger Dicke mit je eigener Blockgröße.
fn with_blocks(
    src: &Px,
    choice: usize,
    seed: u64,
    horizontal_bands: bool,
    op: &(dyn Fn(&Px, usize) -> Changed + Sync),
) -> Px {
    if choice < BLOCK_SIZES.len() {
        return blocky(src, BLOCK_SIZES[choice], op);
    }
    let mut r = Seq::new(seed ^ 0x5DEE_CE66);
    let mut results: HashMap<usize, Px> = HashMap::new();
    let (w, h) = (src.w, src.h);
    let across = if horizontal_bands { h } else { w };
    let mut out = Px {
        w,
        h,
        data: vec![[0.0; 4]; w * h],
    };
    let mut start = 0;
    while start < across {
        // Bänder in Vielfachen von 32 px, damit kein Block halbiert wird
        let end = (start + 32 * between(&mut r, 1, 8) as usize).min(across);
        let n = BLOCK_SIZES[r.below(BLOCK_SIZES.len())];
        let part = results.entry(n).or_insert_with(|| blocky(src, n, op));
        if horizontal_bands {
            out.data[start * w..end * w].copy_from_slice(&part.data[start * w..end * w]);
        } else {
            for y in 0..h {
                out.data[y * w + start..y * w + end]
                    .copy_from_slice(&part.data[y * w + start..y * w + end]);
            }
        }
        start = end;
    }
    out
}

fn blocky(src: &Px, n: usize, op: &(dyn Fn(&Px, usize) -> Changed + Sync)) -> Px {
    if n == 1 {
        return op(src, 1).0;
    }
    let (w, h) = (src.w, src.h);
    let (cw, ch) = (w.div_ceil(n), h.div_ceil(n));
    let coarse = Px {
        w: cw,
        h: ch,
        data: (0..cw * ch)
            .into_par_iter()
            .map(|i| {
                let (cx, cy) = (i % cw, i / cw);
                let mut s = [0.0f32; 4];
                let mut count = 0.0;
                for y in cy * n..(cy * n + n).min(h) {
                    for x in cx * n..(cx * n + n).min(w) {
                        let c = src.data[y * w + x];
                        for k in 0..4 {
                            s[k] += c[k];
                        }
                        count += 1.0;
                    }
                }
                s.map(|v| v / count)
            })
            .collect(),
    };
    let (result, changed) = op(&coarse, n);
    let data = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let cell = (y / n) * cw + x / n;
            if changed.as_ref().is_none_or(|c| c[cell]) {
                result.data[cell]
            } else {
                src.data[i]
            }
        })
        .collect();
    Px { w, h, data }
}

/// Pixel einer Linie, ihre neuen Farben und welche verändert sind.
type LineResult = (Vec<usize>, Vec<[f32; 4]>, Vec<bool>);

/// Zerlegt ein `w`×`h`-Bild in parallele gerade Linien im Winkel `angle` (Grad). Jede Linie
/// geht entlang der Hauptachse Pixel für Pixel und folgt der Steigung; jedes Pixel liegt auf
/// genau einer Linie. [`Lines::indices`] listet ihre Pixel in Laufrichtung.
struct Lines {
    w: usize,
    along_x: bool,
    forward: bool,
    main: usize,
    cross: usize,
    offset: Vec<i64>,
    first: i64,
    count: usize,
}

impl Lines {
    fn new(w: usize, h: usize, angle: f64) -> Self {
        let a = angle.to_radians();
        let along_x = a.cos().abs() >= a.sin().abs();
        let forward = if along_x {
            a.cos() > 0.0
        } else {
            a.sin() > 0.0
        };
        let (main, cross) = if along_x { (w, h) } else { (h, w) };
        let slope = if along_x { a.tan() } else { 1.0 / a.tan() };
        let offset: Vec<i64> = (0..main)
            .map(|i| (i as f64 * slope).round() as i64)
            .collect();
        let min = offset.iter().copied().min().unwrap_or(0);
        let max = offset.iter().copied().max().unwrap_or(0);
        Self {
            w,
            along_x,
            forward,
            main,
            cross,
            offset,
            first: -max,
            count: (cross as i64 + max - min).max(0) as usize,
        }
    }

    fn indices(&self, k: usize) -> Vec<usize> {
        let base = k as i64 + self.first;
        let mut line: Vec<usize> = (0..self.main)
            .filter_map(|i| {
                let c = base + self.offset[i];
                (0..self.cross as i64).contains(&c).then(|| {
                    let c = c as usize;
                    if self.along_x {
                        c * self.w + i
                    } else {
                        i * self.w + c
                    }
                })
            })
            .collect();
        if !self.forward {
            line.reverse();
        }
        line
    }

    /// `f` auf jede Linie (parallel); `f` bekommt die Pixel und die Liniennummer und liefert die
    /// neuen Pixel samt „verändert“.
    fn run(
        &self,
        img: &Px,
        f: impl Fn(&[[f32; 4]], usize) -> (Vec<[f32; 4]>, Vec<bool>) + Sync,
    ) -> Changed {
        let results: Vec<LineResult> = (0..self.count)
            .into_par_iter()
            .filter_map(|k| {
                let idx = self.indices(k);
                if idx.is_empty() {
                    return None;
                }
                let line: Vec<[f32; 4]> = idx.iter().map(|&i| img.data[i]).collect();
                let (out, changed) = f(&line, k);
                Some((idx, out, changed))
            })
            .collect();
        let mut data = vec![[0.0f32; 4]; img.w * img.h];
        let mut changed = vec![false; img.w * img.h];
        for (idx, out, ch) in results {
            for (j, &i) in idx.iter().enumerate() {
                data[i] = out[j];
                changed[i] = ch[j];
            }
        }
        (
            Px {
                w: img.w,
                h: img.h,
                data,
            },
            Some(changed),
        )
    }
}

macro_rules! effect {
    ($ty:ident, $id:literal, $name:literal, $params:ident) => {
        impl Effect for $ty {
            fn id(&self) -> &'static str {
                $id
            }
            fn name(&self) -> &'static str {
                $name
            }
            fn params(&self) -> &'static [Param] {
                &$params
            }
            fn margin(&self, _: &Values) -> u32 {
                WHOLE
            }
            fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
                let px = Px::of(src);
                if px.w == 0 || px.h == 0 {
                    return src.clone();
                }
                Self::run(px, v).into_raster(src.depth())
            }
        }
    };
}

// --- Bitcrush -----------------------------------------------------------------------------

/// Weniger Bits je Farbkanal, mit Dithering und großen Pixeln.
pub struct Bitcrush;

static BITCRUSH_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("bits", "Bits per channel", 1.0, 8.0, 3.0),
        Param::choice("dither", "Dithering", &["Off", "Bayer 4×4", "Noise"], 0),
        Param::slider("pixel", "Pixel size", 1.0, 128.0, 1.0).unit(" px"),
        variation(),
    ]
});

const BAYER: [f32; 16] = [
    0., 8., 2., 10., 12., 4., 14., 6., 3., 11., 1., 9., 15., 7., 13., 5.,
];

impl Bitcrush {
    fn run(src: Px, v: &Values) -> Px {
        let levels = ((1u32 << v.num("bits").round().clamp(1.0, 8.0) as u32) - 1) as f32;
        let dither = v.choice("dither");
        let size = v.num("pixel").round().max(1.0) as usize;
        let seed = seed_of(v);
        let w = src.w;
        let data = (0..src.w * src.h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let c = src.data[(y / size * size) * w + x / size * size];
                // Schwelle verschoben um −0,5..0,5 einer Stufe
                let t = match dither {
                    1 => (BAYER[((y / size) & 3) * 4 + ((x / size) & 3)] + 0.5) / 16.0 - 0.5,
                    2 => rng::unit(seed, x as u32, y as u32) - 0.5,
                    _ => 0.0,
                };
                let q = |v: f32| {
                    (v.clamp(0.0, 1.0) * levels + t + 0.5)
                        .floor()
                        .clamp(0.0, levels)
                        / levels
                };
                [q(c[0]), q(c[1]), q(c[2]), c[3]]
            })
            .collect();
        Px { w, h: src.h, data }
    }
}
effect!(Bitcrush, "bitcrush", "Bitcrush", BITCRUSH_PARAMS);

// --- RGB-Distort --------------------------------------------------------------------------

/// Verschiebt Rot, Grün und Blau gegeneinander, mit Welle je Zeile; Kanäle vertauschen.
pub struct RgbDistort;

const ORDERS: &[&str] = &["RGB", "RBG", "GRB", "GBR", "BRG", "BGR"];

static RGB_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let px = |key, label, default| Param::slider(key, label, -300.0, 300.0, default).unit(" px");
    vec![
        px("rx", "Red X", 12.0),
        px("ry", "Red Y", 0.0),
        px("gx", "Green X", 0.0),
        px("gy", "Green Y", 0.0),
        px("bx", "Blue X", -12.0),
        px("by", "Blue Y", 0.0),
        Param::slider("wave_amp", "Wave strength", 0.0, 300.0, 0.0)
            .unit(" px")
            .tip("Shifts every row sideways in a sine wave"),
        Param::slider("wave_length", "Wave length", 2.0, 2000.0, 120.0).unit(" px"),
        Param::toggle("wave_phase", "Wave offset per channel", true),
        Param::choice("order", "Channel order", ORDERS, 0),
        Param::choice("edge", "Edge", EDGES, 1),
    ]
});

impl RgbDistort {
    fn run(src: Px, v: &Values) -> Px {
        let (w, h) = (src.w, src.h);
        let dx = ["rx", "gx", "bx"].map(|k| v.num(k).round() as i64);
        let dy = ["ry", "gy", "by"].map(|k| v.num(k).round() as i64);
        let amp = v.num("wave_amp") as f64;
        let length = (v.num("wave_length") as f64).max(1.0);
        let phased = v.bool("wave_phase");
        let order: Vec<usize> = ORDERS[v.choice("order").min(5)]
            .chars()
            .map(|c| "RGB".find(c).unwrap_or(0))
            .collect();
        let edge = edge_of(v.choice("edge"));
        let data = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as i64, (i / w) as i64);
                let mut ch = [0.0f32; 3];
                let mut a = 0.0f32;
                for c in 0..3 {
                    let wave = if amp == 0.0 {
                        0
                    } else {
                        (amp * (2.0 * PI * y as f64 / length
                            + if phased {
                                c as f64 * 2.0 * PI / 3.0
                            } else {
                                0.0
                            })
                        .sin())
                        .round() as i64
                    };
                    let s = at(&src, x - dx[c] - wave, y - dy[c], edge);
                    ch[c] = s[c];
                    // das deckendste der drei, damit verschobene Kanäle auch außerhalb zu sehen sind
                    a = a.max(s[3]);
                }
                [ch[order[0]], ch[order[1]], ch[order[2]], a]
            })
            .collect();
        Px { w, h, data }
    }
}
effect!(RgbDistort, "rgb_distort", "RGB-Distort", RGB_PARAMS);

// --- Slice shift --------------------------------------------------------------------------

/// Verschiebt zufällige Streifen des Bildes seitlich.
pub struct SliceShift;

static SLICE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("direction", "Stripes", &["Horizontal", "Vertical"], 0),
        Param::slider("count", "Count", 1.0, 400.0, 24.0),
        Param::slider("min_size", "Min. thickness", 1.0, 500.0, 2.0).unit(" px"),
        Param::slider("max_size", "Max. thickness", 1.0, 500.0, 40.0).unit(" px"),
        Param::slider("shift", "Max. offset", 0.0, 3000.0, 120.0).unit(" px"),
        Param::choice("channels", "Channels", CHANNELS, 0),
        Param::choice("edge", "Edge", EDGES, 1),
        variation(),
    ]
});

impl SliceShift {
    fn run(src: Px, v: &Values) -> Px {
        let mut r = Seq::new(seed_of(v));
        let vertical = v.choice("direction") == 1;
        let (a, b) = (
            v.num("min_size").round() as i64,
            v.num("max_size").round() as i64,
        );
        let (lo, hi) = (a.min(b).max(1), a.max(b).max(1));
        let max_shift = v.num("shift").round() as i64;
        let edge = edge_of(v.choice("edge"));
        let (w, h) = (src.w, src.h);
        let (across, along) = if vertical { (w, h) } else { (h, w) };
        let mut out = copy(&src);
        for _ in 0..v.num("count").round() as usize {
            let size = between(&mut r, lo, hi) as usize;
            let start = r.below(across);
            let shift = if max_shift == 0 {
                0
            } else {
                between(&mut r, -max_shift, max_shift)
            };
            let ch = channel_pick(v.choice("channels"), &mut r);
            for a in start..(start + size).min(across) {
                for b in 0..along {
                    let from = edge.resolve(b as i64 - shift, along);
                    let dst = if vertical { b * w + a } else { a * w + b };
                    let c = match from {
                        Some(f) if vertical => src.data[f * w + a],
                        Some(f) => src.data[a * w + f],
                        None => [0.0; 4],
                    };
                    out.data[dst] = merge(out.data[dst], c, ch);
                }
            }
        }
        out
    }
}
effect!(SliceShift, "slice_shift", "Slice shift", SLICE_PARAMS);

// --- Slitscan -----------------------------------------------------------------------------

/// Schneidet das Bild in Zeilen und verschiebt sie zunehmend gegeneinander.
pub struct Slitscan;

static SLITSCAN_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let px = |key, label, default, tip| {
        Param::slider(key, label, -3000.0, 3000.0, default)
            .unit(" px")
            .decimals(2)
            .tip(tip)
    };
    vec![
        Param::slider("angle", "Angle", 0.0, 359.0, 0.0)
            .unit("°")
            .decimals(2)
            .tip("Direction of the rows; 0° = horizontal picture rows"),
        Param::slider("size", "Row size", 1.0, 500.0, 4.0)
            .unit(" px")
            .tip("Width of a row across its direction"),
        px("offset", "Offset", 300.0, "Shift of the last row; negative in the opposite direction"),
        px(
            "offset_y",
            "Offset Y",
            0.0,
            "Shift across the rows: the picture runs through the rows; negative in the opposite direction",
        ),
        Param::choice("curve", "Gradient", &["Linear", "Exponential", "Random"], 0)
            .tip("How the offset grows from the first to the last row"),
        Param::slider("exponent", "Curve", 110.0, 800.0, 300.0)
            .unit(" %")
            .tip("For “Exponential”: the higher, the longer the first rows stay calm"),
        Param::choice("edge", "Edge", EDGES, 1),
        px("shift_x", "Shift picture X", 0.0, "Shifts the picture before the slit scan; it repeats at the edge"),
        px("shift_y", "Shift picture Y", 0.0, "Shifts the picture before the slit scan; it repeats at the edge"),
        variation(),
    ]
});

impl Slitscan {
    fn run(src: Px, v: &Values) -> Px {
        let (w, h) = (src.w, src.h);
        let (sin, cos) = (v.num("angle") as f64).to_radians().sin_cos();
        let size = (v.num("size") as f64).max(1.0);
        let offset = v.num("offset") as f64;
        let offset_y = v.num("offset_y") as f64;
        let curve = v.choice("curve");
        let exponent = v.num("exponent") as f64 / 100.0;
        let edge = edge_of(v.choice("edge"));
        let shift_x = v.num("shift_x").round() as i64;
        let shift_y = v.num("shift_y").round() as i64;
        let seed = seed_of(v);
        // die Zeilen laufen entlang (cos, sin) und liegen quer übereinander
        let across = sin.abs() * w as f64 + cos.abs() * h as f64;
        let lines = ((across / size).ceil() as usize).max(1);
        let amounts: Vec<f64> = (0..lines)
            .map(|k| {
                let t = if lines == 1 {
                    1.0
                } else {
                    k as f64 / (lines - 1) as f64
                };
                match curve {
                    1 => t.powf(exponent),
                    2 => rng::unit(seed, k as u32, 3) as f64,
                    _ => t,
                }
            })
            .collect();
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        let data = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as f64, (i / w) as f64);
                let (px, py) = (x + 0.5 - cx, y + 0.5 - cy);
                let b = -px * sin + py * cos + across / 2.0;
                let k = ((b / size).floor().max(0.0) as usize).min(lines - 1);
                let (s, q) = (amounts[k] * offset, amounts[k] * offset_y);
                let sx = edge.resolve((x + 0.5 - s * cos + q * sin).floor() as i64, w);
                let sy = edge.resolve((y + 0.5 - s * sin - q * cos).floor() as i64, h);
                match (sx, sy) {
                    // im verschobenen Bild, das sich wiederholt
                    (Some(sx), Some(sy)) => {
                        let sx = (sx as i64 - shift_x).rem_euclid(w as i64) as usize;
                        let sy = (sy as i64 - shift_y).rem_euclid(h as i64) as usize;
                        src.data[sy * w + sx]
                    }
                    _ => [0.0; 4],
                }
            })
            .collect();
        Px { w, h, data }
    }
}
effect!(Slitscan, "slitscan", "Slitscan", SLITSCAN_PARAMS);

// --- Block-Glitch -------------------------------------------------------------------------

/// Zufällige Rechtecke werden verschoben, getauscht, verschmiert oder vergröbert.
pub struct BlockGlitch;

static BLOCK_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice(
            "mode",
            "Type",
            &["Shift", "Swap channels", "Invert", "Smear", "Big pixel", "Median", "Mixed"],
            0,
        )
        .tip("Big pixel: the whole block in its average color. Median: flat color areas as with a median filter"),
        Param::slider("count", "Count", 1.0, 600.0, 40.0),
        Param::slider("min_size", "Min. size", 2.0, 1000.0, 8.0).unit(" px"),
        Param::slider("max_size", "Max. size", 2.0, 2000.0, 160.0).unit(" px"),
        Param::slider("shift", "Max. offset", 0.0, 2000.0, 80.0)
            .unit(" px")
            .tip("Only for Shift"),
        Param::slider("radius", "Median radius", 1.0, 30.0, 6.0)
            .unit(" px")
            .tip("Only for Median: the larger, the flatter"),
        Param::choice("channels", "Channels", CHANNELS, 0),
        variation(),
    ]
});

impl BlockGlitch {
    fn run(src: Px, v: &Values) -> Px {
        let mut r = Seq::new(seed_of(v));
        let (a, b) = (
            v.num("min_size").round() as i64,
            v.num("max_size").round() as i64,
        );
        let (lo, hi) = (a.min(b).max(1), a.max(b).max(1));
        let max_shift = v.num("shift").round() as i64;
        let radius = v.num("radius").round().max(1.0) as usize;
        let (w, h) = (src.w, src.h);
        let mut out = copy(&src);
        for _ in 0..v.num("count").round() as usize {
            let bw = between(&mut r, lo, hi);
            let bh = between(&mut r, lo, hi);
            let x0 = between(&mut r, -bw / 2, w as i64 - 1);
            let y0 = between(&mut r, -bh / 2, h as i64 - 1);
            let mode = if v.choice("mode") == 6 {
                r.below(6)
            } else {
                v.choice("mode")
            };
            let sx = if max_shift == 0 {
                0
            } else {
                between(&mut r, -max_shift, max_shift)
            };
            let sy = if max_shift == 0 {
                0
            } else {
                between(&mut r, -max_shift, max_shift) / 4
            };
            let ch = channel_pick(v.choice("channels"), &mut r);
            let (x1, y1) = (x0.max(0) as usize, y0.max(0) as usize);
            let (x2, y2) = (((x0 + bw) as usize).min(w), ((y0 + bh) as usize).min(h));
            if x1 >= x2 || y1 >= y2 {
                continue;
            }
            let average = (mode == 4).then(|| {
                let mut s = [0.0f32; 4];
                for y in y1..y2 {
                    for x in x1..x2 {
                        let c = out.data[y * w + x];
                        for k in 0..4 {
                            s[k] += c[k];
                        }
                    }
                }
                let n = ((x2 - x1) * (y2 - y1)) as f32;
                s.map(|v| v / n)
            });
            let median = (mode == 5).then(|| median(&out, x1, y1, x2, y2, radius));
            for y in y1..y2 {
                for x in x1..x2 {
                    let i = y * w + x;
                    let c = out.data[i];
                    let n = match mode {
                        0 => at(&src, x as i64 - sx, y as i64 - sy, Edge::Wrap),
                        1 => [c[2], c[0], c[1], c[3]],
                        2 => [1.0 - c[0], 1.0 - c[1], 1.0 - c[2], c[3]],
                        3 => out.data[y1 * w + x],
                        4 => average.expect("Mittel"),
                        _ => median.as_ref().expect("Median")[(y - y1) * (x2 - x1) + x - x1],
                    };
                    out.data[i] = merge(c, n, ch);
                }
            }
        }
        out
    }
}
effect!(BlockGlitch, "block_glitch", "Block-Glitch", BLOCK_PARAMS);

/// Median je Kanal der (2r+1)²-Nachbarschaft jedes Pixels im Block, Zeile für Zeile mit
/// gleitendem Histogramm (256 Stufen).
fn median(img: &Px, x1: usize, y1: usize, x2: usize, y2: usize, radius: usize) -> Vec<[f32; 4]> {
    let (w, h) = (img.w, img.h);
    let bw = x2 - x1;
    let bin = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as usize;
    (y1..y2)
        .into_par_iter()
        .flat_map_iter(|y| {
            let top = y.saturating_sub(radius);
            let bottom = (y + radius).min(h - 1);
            let mut hist = vec![0i32; 3 * 256];
            let mut total = 0i32;
            let column = |x: i64, delta: i32, hist: &mut Vec<i32>, total: &mut i32| {
                if x < 0 || x >= w as i64 {
                    return;
                }
                for yy in top..=bottom {
                    let c = img.data[yy * w + x as usize];
                    for k in 0..3 {
                        hist[k * 256 + bin(c[k])] += delta;
                    }
                }
                *total += delta * (bottom - top + 1) as i32;
            };
            for x in x1 as i64 - radius as i64..=x1 as i64 + radius as i64 {
                column(x, 1, &mut hist, &mut total);
            }
            let mut row = Vec::with_capacity(bw);
            for x in x1..x2 {
                if x > x1 {
                    column(x as i64 - radius as i64 - 1, -1, &mut hist, &mut total);
                    column(x as i64 + radius as i64, 1, &mut hist, &mut total);
                }
                let half = total / 2;
                let med = |k: usize| {
                    let mut sum = 0;
                    for b in 0..256 {
                        sum += hist[k * 256 + b];
                        if sum > half {
                            return b as f32 / 255.0;
                        }
                    }
                    1.0
                };
                row.push([med(0), med(1), med(2), img.data[y * w + x][3]]);
            }
            row
        })
        .collect()
}

// --- Pixelsort ----------------------------------------------------------------------------

/// Sortiert Läufe von Pixeln, deren Helligkeit zwischen zwei Schwellen liegt.
pub struct PixelSort;

static PIXELSORT_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("angle", "Angle", 0.0, 359.0, 0.0)
            .unit("°")
            .decimals(2)
            .tip("Sorting direction: 0° to the right, 90° down, 180° to the left, 270° up"),
        Param::choice(
            "key",
            "Sort by",
            &["Brightness", "Hue", "Saturation", "Red", "Green", "Blue"],
            0,
        ),
        Param::slider("lower", "Lower threshold", 0.0, 255.0, 60.0)
            .tip("Pixels darker than this end a run"),
        Param::slider("upper", "Upper threshold", 0.0, 255.0, 220.0)
            .tip("Pixels brighter than this end a run"),
        Param::toggle("invert", "Invert range", false)
            .tip("Sorts the pixels outside the thresholds"),
        Param::slider("max_length", "Max. length", 0.0, 3000.0, 0.0)
            .unit(" px")
            .tip("0 = unlimited"),
        Param::slider("jitter", "Length variation", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("Shortens the runs randomly"),
        Param::choice("block", "Block size", BLOCKS, 0)
            .tip("Sorts big pixels: the sorted runs are built from n×n blocks"),
        Param::slider("overhang", "Overhang", 0.0, 3000.0, 200.0)
            .unit(" px")
            .tip(
                "How far a run that hits the edge of the picture is pulled out into the empty area",
            ),
        variation(),
    ]
});

fn sort_key(c: [f32; 4], key: usize) -> f32 {
    let (r, g, b) = (c[0], c[1], c[2]);
    let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
    match key {
        1 => {
            let d = mx - mn;
            if d <= 0.0 {
                0.0
            } else if mx == r {
                ((g - b) / d).rem_euclid(6.0)
            } else if mx == g {
                2.0 + (b - r) / d
            } else {
                4.0 + (r - g) / d
            }
        }
        2 => {
            if mx <= 0.0 {
                0.0
            } else {
                (mx - mn) / mx
            }
        }
        3 => r,
        4 => g,
        5 => b,
        _ => luma(c),
    }
}

impl PixelSort {
    fn run(src: Px, v: &Values) -> Px {
        let key = v.choice("key");
        let (a, b) = (v.num("lower"), v.num("upper"));
        let (lo, hi) = (a.min(b), a.max(b));
        let invert = v.bool("invert");
        let jitter = v.num("jitter") / 100.0;
        let angle = v.num("angle") as f64;
        let seed = seed_of(v);
        let rad = angle.to_radians();
        let max_len = v.num("max_length").round() as usize;
        let over = v.num("overhang").round() as usize;
        // ganz transparente Pixel (außerhalb des Bildes) beginnen und verlängern keinen Lauf
        let selected = |c: [f32; 4]| c[3] > 0.0 && (lo..=hi).contains(&l255(c)) != invert;
        let op = |img: &Px, n: usize| {
            let max_length = if max_len == 0 {
                0
            } else {
                (max_len / n).max(1)
            };
            let overhang = over / n;
            let lines = Lines::new(img.w, img.h, angle);
            lines.run(img, |line, k| {
                let mut line = line.to_vec();
                let mut sorted = vec![false; line.len()];
                let mut r = Seq::new(seed.wrapping_add(k as u64 * 7919));
                let mut i = 0;
                while i < line.len() {
                    if !selected(line[i]) {
                        i += 1;
                        continue;
                    }
                    let limit = if max_length == 0 {
                        usize::MAX
                    } else {
                        ((max_length as f32 * (1.0 - r.f64() as f32 * jitter)) as usize).max(1)
                    };
                    let mut end = i;
                    while end < line.len() && end - i < limit && selected(line[end]) {
                        end += 1;
                    }
                    line[i..end].sort_by(|a, b| sort_key(*a, key).total_cmp(&sort_key(*b, key)));
                    if end - i > 1 {
                        sorted[i..end].fill(true);
                    }
                    i = end + stretch_into_empty(&mut line, &mut sorted, i, end, overhang, &mut r);
                }
                (line, sorted)
            })
        };
        with_blocks(
            &src,
            v.choice("block"),
            seed,
            rad.cos().abs() >= rad.sin().abs(),
            &op,
        )
    }
}
effect!(PixelSort, "pixelsort", "Pixelsort", PIXELSORT_PARAMS);

/// Folgen auf den Lauf line[from..to] transparente Pixel (der Bildrand), wird er über bis zu
/// `overhang` davon gedehnt. Gibt zurück, wie viele gefüllt wurden.
fn stretch_into_empty(
    line: &mut [[f32; 4]],
    sorted: &mut [bool],
    from: usize,
    to: usize,
    overhang: usize,
    r: &mut Seq,
) -> usize {
    if overhang == 0 || to >= line.len() || line[to][3] > 0.0 {
        return 0;
    }
    let limit = ((overhang as f64 * (0.5 + 0.5 * r.f64())) as usize).max(1);
    let mut extra = 0;
    while extra < limit && to + extra < line.len() && line[to + extra][3] <= 0.0 {
        extra += 1;
    }
    let run = line[from..to].to_vec();
    let total = run.len() + extra;
    for j in 0..total {
        line[from + j] = run[j * run.len() / total];
    }
    sorted[from..to + extra].fill(true);
    extra
}

// --- Pixelstretch -------------------------------------------------------------------------

/// Dehnt Pixel eines Bereichs (Helligkeit, Farbe, Sättigung …) – über die folgenden oder sie
/// vor sich her schiebend.
pub struct PixelStretch;

static PIXELSTRETCH_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("variant", "Variant", &["Overlay", "Push"], 0).tip(
            "Overlay: the stretched pixels lie over the following ones. Push: the following pixels are pushed on by the length",
        ),
        Param::slider("angle", "Angle", 0.0, 359.0, 90.0)
            .unit("°")
            .decimals(2)
            .tip("Direction: 0° to the right, 90° down, 180° to the left, 270° up"),
        Param::choice("threshold_mode", "Threshold by", THRESHOLD_MODES, 0),
        Param::slider("lower", "Lower threshold", 0.0, 255.0, 160.0)
            .tip("Pixels with a smaller value are not stretched; for hue it may lie above the upper one"),
        Param::slider("upper", "Upper threshold", 0.0, 255.0, 255.0)
            .tip("Pixels with a larger value are not stretched"),
        Param::toggle("invert", "Invert range", false)
            .tip("Stretches the pixels outside the thresholds"),
        Param::slider("length", "Length", 1.0, 3000.0, 80.0)
            .unit(" px")
            .tip("Every run gets this many pixels longer"),
        Param::slider("jitter", "Length variation", 0.0, 100.0, 60.0)
            .unit(" %")
            .tip("Shortens the length of every run randomly; 0 % = all equally long"),
        Param::slider("max_run", "Max. run", 0.0, 3000.0, 1.0)
            .unit(" px")
            .tip("How many pixels in the range are stretched together at most; 1 = every pixel on its own, 0 = unlimited"),
        Param::choice("block", "Block size", BLOCKS, 0)
            .tip("Stretches big pixels: the stretched runs are built from n×n blocks"),
        variation(),
    ]
});

impl PixelStretch {
    fn run(src: Px, v: &Values) -> Px {
        let mode = v.choice("threshold_mode");
        let (lower, upper) = (v.num("lower"), v.num("upper"));
        let invert = v.bool("invert");
        let push = v.choice("variant") == 1;
        let jitter = v.num("jitter") / 100.0;
        let angle = v.num("angle") as f64;
        let rad = angle.to_radians();
        let seed = seed_of(v);
        let len = v.num("length").round().max(1.0) as usize;
        let run_max = v.num("max_run").round() as usize;
        let selected = |c: [f32; 4]| c[3] > 0.0 && selects(c, mode, lower, upper, invert);
        let op = |img: &Px, n: usize| {
            let length = (len / n).max(1);
            let max_run = if run_max == 0 {
                usize::MAX
            } else {
                (run_max / n).max(1)
            };
            let lines = Lines::new(img.w, img.h, angle);
            lines.run(img, |line, k| {
                let mut out = line.to_vec();
                let mut moved = vec![false; line.len()];
                let mut r = Seq::new(seed.wrapping_add(k as u64 * 7919));
                let mut extra =
                    || (length as f32 * (1.0 - r.f64() as f32 * jitter)).max(0.0) as usize;
                let run_end = |from: usize| {
                    let mut end = from;
                    while end < line.len() && end - from < max_run && selected(line[end]) {
                        end += 1;
                    }
                    end
                };
                // Pixel j des Laufs line[from..to], über `total` Pixel verteilt
                let stretched = |from: usize, to: usize, total: usize, j: usize| {
                    line[from + j * (to - from) / total]
                };
                if push {
                    let (mut i, mut pos) = (0, 0);
                    while i < line.len() && pos < out.len() {
                        if !selected(line[i]) {
                            out[pos] = line[i];
                            moved[pos] = pos != i;
                            i += 1;
                            pos += 1;
                            continue;
                        }
                        let end = run_end(i);
                        let total = end - i + extra();
                        for j in 0..total {
                            if pos >= out.len() {
                                break;
                            }
                            out[pos] = stretched(i, end, total, j);
                            moved[pos] = true;
                            pos += 1;
                        }
                        i = end;
                    }
                } else {
                    let mut i = 0;
                    while i < line.len() {
                        if !selected(line[i]) {
                            i += 1;
                            continue;
                        }
                        let end = run_end(i);
                        let total = end - i + extra();
                        let stop = (i + total).min(line.len());
                        for j in 0..stop - i {
                            out[i + j] = stretched(i, end, total, j);
                        }
                        moved[i..stop].fill(true);
                        i = stop.max(end);
                    }
                }
                (out, moved)
            })
        };
        with_blocks(
            &src,
            v.choice("block"),
            seed,
            rad.cos().abs() >= rad.sin().abs(),
            &op,
        )
    }
}
effect!(
    PixelStretch,
    "pixelstretch",
    "Pixelstretch",
    PIXELSTRETCH_PARAMS
);

// --- Pixelbleed ---------------------------------------------------------------------------

/// Helle Pixel laufen in zufällig langen Streifen aus und gehen dabei in eine Zielfarbe über.
pub struct PixelBleed;

static PIXELBLEED_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("direction", "Direction", &["Down", "Up", "Right", "Left"], 0),
        Param::choice("threshold_mode", "Threshold by", THRESHOLD_MODES, 1),
        Param::slider("threshold", "Threshold", 0.0, 255.0, 100.0)
            .tip("Value from which a pixel bleeds"),
        Param::toggle("darker", "Select pixels below the threshold", false)
            .tip("Off: pixels above the threshold bleed. On: pixels below it"),
        Param::slider("length", "Max. length", 1.0, 3000.0, 300.0)
            .unit(" px")
            .tip("Every streak is randomly 1 to this long"),
        Param::slider("jitter", "Length variation", 0.0, 100.0, 100.0)
            .unit(" %")
            .tip("100 %: every streak is randomly 1 to max. length long. 0 %: all exactly max. length"),
        Param::color("end_color", "Target color", [1.0, 0.0, 0.2, 1.0])
            .tip("Color every streak fades to"),
        Param::slider("color_mix", "Color strength", 0.0, 100.0, 100.0)
            .unit(" %")
            .tip("How much target color is mixed in at the end of the streak"),
        Param::slider("step", "Step", 1.0, 100.0, 5.0)
            .unit(" px")
            .tip("Every how many pixels the color changes; larger = steppier gradient"),
        Param::choice("block", "Block size", BLOCKS, 0)
            .tip("The bleeding pixels become n×n in size"),
        variation(),
    ]
});

impl PixelBleed {
    fn run(src: Px, v: &Values) -> Px {
        let dir = v.choice("direction");
        let vertical = dir <= 1;
        let reverse = dir == 1 || dir == 3;
        let mode = v.choice("threshold_mode");
        let t = v.num("threshold");
        let darker = v.bool("darker");
        let seed = seed_of(v);
        let selected = |c: [f32; 4]| match threshold_value(c, mode) {
            None => false,
            Some(value) if darker => value < t,
            Some(value) => value > t,
        };
        let mix = v.num("color_mix") / 100.0;
        let end = v.color("end_color");
        let jitter = v.num("jitter") / 100.0;
        let (len, st) = (
            v.num("length").round() as usize,
            v.num("step").round() as usize,
        );
        let op = |img: &Px, n: usize| {
            let max_length = (len / n).max(1);
            let step = (st / n).max(1);
            let (w, h) = (img.w, img.h);
            let (count, length) = if vertical { (w, h) } else { (h, w) };
            let rows: Vec<(Vec<[f32; 4]>, Vec<bool>)> = (0..count)
                .into_par_iter()
                .map(|l| {
                    let index = |i: usize| {
                        let p = if reverse { length - 1 - i } else { i };
                        if vertical {
                            p * w + l
                        } else {
                            l * w + p
                        }
                    };
                    let mut r = Seq::new(seed.wrapping_add(l as u64 * 104_729));
                    let mut out = vec![[0.0f32; 4]; length];
                    let mut changed = vec![false; length];
                    let mut j = 0;
                    while j < length {
                        let c = img.data[index(j)];
                        if selected(c) {
                            let shortest = ((max_length as f32 * (1.0 - jitter)) as usize).max(1);
                            let streak =
                                between(&mut r, shortest as i64, max_length as i64) as usize;
                            let mut k = 0;
                            let mut color = c;
                            while k < streak && j + k < length {
                                // die Farbe wechselt alle `step` Pixel und erreicht am Ende die Zielfarbe
                                if mix > 0.0 && (k % step == 0 || k == streak - 1) {
                                    let t = if streak <= 1 || k == streak - 1 {
                                        1.0
                                    } else {
                                        k as f32 / (streak - 1) as f32
                                    };
                                    color = lerp(c, [end[0], end[1], end[2], c[3]], t * mix);
                                }
                                out[j + k] = color;
                                changed[j + k] = k > 0 || mix > 0.0;
                                k += 1;
                            }
                            j += k;
                            // wie im Original-Skript bleibt das Pixel nach einem Streifen unberührt
                            if j < length {
                                out[j] = img.data[index(j)];
                            }
                        } else {
                            out[j] = c;
                        }
                        j += 1;
                    }
                    // in Bildreihenfolge zurück
                    if reverse {
                        out.reverse();
                        changed.reverse();
                    }
                    (out, changed)
                })
                .collect();
            let mut data = vec![[0.0f32; 4]; w * h];
            let mut changed = vec![false; w * h];
            for (l, (row, ch)) in rows.into_iter().enumerate() {
                for p in 0..length {
                    let i = if vertical { p * w + l } else { l * w + p };
                    data[i] = row[p];
                    changed[i] = ch[p];
                }
            }
            (Px { w, h, data }, Some(changed))
        };
        with_blocks(&src, v.choice("block"), seed, !vertical, &op)
    }
}
effect!(PixelBleed, "pixelbleed", "Pixelbleed", PIXELBLEED_PARAMS);

// --- Datamosh -----------------------------------------------------------------------------

/// Makroblöcke werden mitgezogen wie in einem Video ohne Schlüsselbilder.
pub struct Datamosh;

static DATAMOSH_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice(
            "motion",
            "Motion",
            &["Flow", "Random", "Along the brightness", "One direction"],
            0,
        )
        .tip("Where the blocks' motion vectors come from"),
        Param::slider("block", "Block size", 4.0, 64.0, 16.0).unit(" px"),
        Param::slider("frames", "Frames", 1.0, 60.0, 12.0)
            .tip("How often the motion is applied; more = longer trails"),
        Param::slider("speed", "Speed", 0.0, 40.0, 5.0)
            .unit(" px")
            .tip("Shift per frame"),
        Param::slider("angle", "Direction", 0.0, 359.0, 0.0)
            .unit("°")
            .decimals(2)
            .tip("Only for “One direction”: 0° to the right, 90° downwards"),
        Param::slider("moving", "Moving blocks", 0.0, 100.0, 70.0).unit(" %"),
        Param::slider("residual", "Residual", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("Mixes some of the original back in every frame, like correction data"),
        variation(),
    ]
});

impl Datamosh {
    fn run(src: Px, v: &Values) -> Px {
        let mut r = Seq::new(seed_of(v));
        let block = v.num("block").round().max(1.0) as usize;
        let speed = v.num("speed") as f64;
        let (w, h) = (src.w, src.h);
        let (bw, bh) = (w.div_ceil(block), h.div_ceil(block));
        let angle = (v.num("angle") as f64).to_radians();
        let mut field = vec![(0.0f64, 0.0f64); bw * bh];
        let set = |vx: f64, vy: f64| {
            let len = vx.hypot(vy);
            if len < 1e-9 {
                (0.0, 0.0)
            } else {
                (vx / len * speed, vy / len * speed)
            }
        };
        match v.choice("motion") {
            0 => {
                // ruhige Strömung: zufällige Richtungen auf einem groben Gitter, je Block gemischt
                let g = 5;
                let ga: Vec<f64> = (0..g * g).map(|_| r.f64() * 2.0 * PI).collect();
                for by in 0..bh {
                    for bx in 0..bw {
                        let fx = bx as f64 / (bw.max(2) - 1) as f64 * (g - 1) as f64;
                        let fy = by as f64 / (bh.max(2) - 1) as f64 * (g - 1) as f64;
                        let (x0, y0) = ((fx as usize).min(g - 2), (fy as usize).min(g - 2));
                        let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
                        let (mut vx, mut vy) = (0.0, 0.0);
                        for (cx, cy, wgt) in [
                            (x0, y0, (1.0 - tx) * (1.0 - ty)),
                            (x0 + 1, y0, tx * (1.0 - ty)),
                            (x0, y0 + 1, (1.0 - tx) * ty),
                            (x0 + 1, y0 + 1, tx * ty),
                        ] {
                            vx += ga[cy * g + cx].cos() * wgt;
                            vy += ga[cy * g + cx].sin() * wgt;
                        }
                        field[by * bw + bx] = set(vx, vy);
                    }
                }
            }
            1 => {
                for f in field.iter_mut() {
                    let a = r.f64() * 2.0 * PI;
                    let s = 0.3 + 0.7 * r.f64();
                    *f = (a.cos() * speed * s, a.sin() * speed * s);
                }
            }
            2 => {
                // entlang der Helligkeitslinien (quer zum Gefälle der Blockmittel)
                let mut mean = vec![0.0f64; bw * bh];
                for by in 0..bh {
                    for bx in 0..bw {
                        let (mut sum, mut n) = (0.0, 0);
                        for y in (by * block..((by + 1) * block).min(h)).step_by(2) {
                            for x in (bx * block..((bx + 1) * block).min(w)).step_by(2) {
                                sum += l255(src.data[y * w + x]) as f64;
                                n += 1;
                            }
                        }
                        mean[by * bw + bx] = if n == 0 { 0.0 } else { sum / n as f64 };
                    }
                }
                let m = |x: i64, y: i64| {
                    mean[y.clamp(0, bh as i64 - 1) as usize * bw
                        + x.clamp(0, bw as i64 - 1) as usize]
                };
                for by in 0..bh as i64 {
                    for bx in 0..bw as i64 {
                        let gx = m(bx + 1, by) - m(bx - 1, by);
                        let gy = m(bx, by + 1) - m(bx, by - 1);
                        field[by as usize * bw + bx as usize] = set(-gy, gx);
                    }
                }
            }
            _ => field.fill((angle.cos() * speed, angle.sin() * speed)),
        }
        let moving = v.num("moving") as f64 / 100.0;
        let vectors: Vec<(i64, i64)> = field
            .iter()
            .map(|&(vx, vy)| {
                if r.f64() >= moving {
                    (0, 0)
                } else {
                    (vx.round() as i64, vy.round() as i64)
                }
            })
            .collect();
        let residual = v.num("residual") / 100.0;
        let mut current = src.data.clone();
        for _ in 0..v.num("frames").round() as usize {
            let prev = current;
            current = (0..w * h)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let (dx, dy) = vectors[(y / block) * bw + x / block];
                    let mut c = prev[i];
                    if dx != 0 || dy != 0 {
                        let sx = (x as i64 - dx).clamp(0, w as i64 - 1) as usize;
                        let sy = (y as i64 - dy).clamp(0, h as i64 - 1) as usize;
                        c = prev[sy * w + sx];
                    }
                    if residual > 0.0 {
                        lerp(c, src.data[i], residual)
                    } else {
                        c
                    }
                })
                .collect();
        }
        Px {
            w,
            h,
            data: current,
        }
    }
}
effect!(Datamosh, "datamosh", "Datamosh", DATAMOSH_PARAMS);

// --- Bleed --------------------------------------------------------------------------------

/// Blut sammelt sich an den Unterkanten der Formen (aus Alpha oder dunklen Flächen) und läuft
/// in Tropfen ab – in jede Richtung; „Progress“ steuert, wie weit.
pub struct Bleed;

static BLEED_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let pct = |key, label, default| Param::slider(key, label, 0.0, 100.0, default).unit(" %");
    vec![
        Param::choice(
            "source",
            "Shapes from",
            &["Alpha (else dark areas)", "Dark areas", "White areas"],
            0,
        )
        .tip("What bleeds: the opaque parts (if the picture has no transparency: the dark ones), everything darker than the threshold, or everything brighter"),
        pct("threshold", "Threshold", 30.0)
            .tip("Dark areas: up to this brightness · White areas: from this far below white"),
        pct("progress", "Progress", 60.0)
            .decimals(2)
            .tip("0 %: no blood · it gathers on the lower edges, then drips run down"),
        Param::slider("angle", "Direction", -180.0, 180.0, 0.0)
            .unit("°")
            .decimals(2)
            .tip("Where the blood runs: 0° = down, 90° = right"),
        pct("coat", "Coat", 15.0)
            .tip("How far up the shapes a thin coat of blood reaches before it drains to the lower edges"),
        pct("pool", "Pooling", 50.0).tip("How thick the blood gathers along the lower edges"),
        pct("drips", "Drips", 50.0).tip("How many drips run off"),
        Param::slider("length", "Drip length", 1.0, 100.0, 35.0)
            .unit(" %")
            .decimals(2)
            .tip("The longest drips, of the canvas size"),
        Param::slider("width", "Drip width", 0.5, 50.0, 5.0)
            .unit(" px")
            .decimals(2),
        pct("wobble", "Wobble", 25.0).tip("How much the drips sway on their way"),
        Param::slider("drop_size", "Drop size", 20.0, 400.0, 100.0)
            .unit(" %")
            .tip("How big and thick the drops at the drips' ends are, of the drip width"),
        Param::color("color", "Blood", [0x7A as f32 / 255.0, 0.0, 7.0 / 255.0, 1.0]),
        pct("gloss", "Gloss", 70.0),
        Param::toggle("only_blood", "Only the blood", false)
            .tip("Only the blood, on a transparent background"),
        variation(),
    ]
});

impl Bleed {
    fn run(src: Px, v: &Values) -> Px {
        let (w, h) = (src.w, src.h);
        let progress = v.num("progress") as f64 / 100.0;
        let only_blood = v.bool("only_blood");
        if progress <= 0.0 {
            return if only_blood {
                Px {
                    w,
                    h,
                    data: vec![[0.0; 4]; w * h],
                }
            } else {
                src
            };
        }
        let seed = seed_of(v);
        let noise = Noise::new(seed);
        let mut random = Seq::new(seed);
        let size = w.min(h) as f64;
        let has_alpha = src.data.iter().any(|c| c[3] < 250.0 / 255.0);
        let threshold = v.num("threshold") / 100.0 * 255.0;
        let by_alpha = v.choice("source") == 0 && has_alpha;
        let white = v.choice("source") == 2;
        let in_shape: Vec<bool> = if by_alpha {
            src.data.iter().map(|c| c[3] >= 0.5).collect()
        } else {
            // dunkle oder helle Flächen geglättet, damit nicht jedes Pünktchen blutet
            let raw: Vec<f32> = src
                .data
                .iter()
                .map(|&c| {
                    let b = l255(c);
                    if c[3] >= 0.5
                        && if white {
                            b > 255.0 - threshold
                        } else {
                            b < threshold
                        }
                    {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            gauss(&raw, w, h, (size * 0.005).max(0.6))
                .into_iter()
                .map(|s| s >= 0.5)
                .collect()
        };

        // der gedrehte Rahmen: das Blut läuft seine Spalten (vv) hinab, quer dazu liegt u
        let a = (v.num("angle") as f64).to_radians();
        let (sa, ca) = a.sin_cos();
        let tw = (w as f64 * ca.abs() + h as f64 * sa.abs()).ceil() as usize + 2;
        let th = (w as f64 * sa.abs() + h as f64 * ca.abs()).ceil() as usize + 2;
        let to_x = |u: f64, vv: f64| {
            w as f64 / 2.0 + (u - tw as f64 / 2.0) * ca + (vv - th as f64 / 2.0) * sa
        };
        let to_y = |u: f64, vv: f64| {
            h as f64 / 2.0 - (u - tw as f64 / 2.0) * sa + (vv - th as f64 / 2.0) * ca
        };
        let mut mask = vec![false; tw * th];
        // wo der gedrehte Rahmen im Bild liegt: Blut hängt nicht über den Bildrand
        let mut within = vec![false; tw * th];
        for vv in 0..th {
            for u in 0..tw {
                let x = to_x(u as f64 + 0.5, vv as f64 + 0.5).floor();
                let y = to_y(u as f64 + 0.5, vv as f64 + 0.5).floor();
                if x >= 0.0 && y >= 0.0 && (x as usize) < w && (y as usize) < h {
                    within[vv * tw + u] = true;
                    mask[vv * tw + u] = in_shape[y as usize * w + x as usize];
                }
            }
        }

        let drip_w = (v.num("width") as f64).max(1.5);
        // der Überzug läuft ab, während sich das Blut unten sammelt
        let collect = smoothstep(0.0, 0.3, progress);
        let coat_len = v.num("coat") as f64 / 100.0
            * size
            * 0.4
            * smoothstep(0.0, 0.08, progress)
            * (1.0 - 0.6 * collect);
        let pool_len = v.num("pool") as f64 / 100.0 * size * 0.06 * collect;
        let mut height = vec![0.0f32; tw * th];
        let mut put = |u: i64, vv: i64, value: f64| {
            if u < 0 || vv < 0 || u >= tw as i64 || vv >= th as i64 {
                return;
            }
            let i = vv as usize * tw + u as usize;
            if value as f32 > height[i] {
                height[i] = value as f32;
            }
        };

        // jeder Formlauf eine Spalte hinab: sein Überzug und die Perle an seinem unteren Ende
        let mut edges: Vec<(usize, usize, usize)> = Vec::new();
        for u in 0..tw {
            let mut vv = 0;
            while vv < th {
                if !mask[vv * tw + u] {
                    vv += 1;
                    continue;
                }
                let top = vv;
                while vv < th && mask[vv * tw + u] {
                    vv += 1;
                }
                let bottom = vv - 1;
                // eine Form, die über den Bildrand läuft: ihr Blut läuft mit hinaus
                if vv >= th || !within[vv * tw + u] {
                    continue;
                }
                let coat = coat_len
                    * (0.75
                        + 0.5
                            * noise.fbm(
                                u as f64 / (drip_w * 6.0) - 4.1,
                                bottom as f64 / (drip_w * 6.0),
                                2,
                            ))
                    .max(0.2);
                if coat > 0.5 {
                    for y in top.max((bottom as f64 - coat).max(0.0) as usize)..=bottom {
                        put(
                            u as i64,
                            y as i64,
                            0.16 + 0.3 * (1.0 - (bottom - y) as f64 / coat),
                        );
                    }
                }
                edges.push((u, bottom, bottom - top + 1));
                if pool_len > 0.5 {
                    // eine wellige Perle: hier dicker, dort dünner, halb auf der Form, halb darunter
                    let t = pool_len
                        * (0.55
                            + 0.45
                                * noise.fbm(
                                    u as f64 / (drip_w * 4.0),
                                    bottom as f64 / (drip_w * 4.0) + 3.7,
                                    2,
                                )
                                * 1.6)
                            .clamp(0.25, 1.4);
                    let up = (t * 0.7).min((bottom - top + 1) as f64);
                    for s in -(up as i64)..=t.ceil() as i64 {
                        let k = if s < 0 {
                            s as f64 / up.max(1.0)
                        } else {
                            s as f64 / t
                        };
                        if k.abs() > 1.0 {
                            continue;
                        }
                        put(u as i64, bottom as i64 + s, 0.8 * (1.0 - k * k).sqrt());
                    }
                }
            }
        }

        // Tropfen: entlang der Unterkanten verteilt, jeder beginnt zu seiner Zeit
        let drips = v.num("drips") as f64 / 100.0;
        let max_length = v.num("length") as f64 / 100.0 * size;
        let wobble = v.num("wobble") as f64 / 100.0;
        let drop_size = v.num("drop_size") as f64 / 100.0;
        let mut chosen: Vec<(usize, usize)> = Vec::new();
        for &(eu, ev, run) in &edges {
            // dieselben Würfe bei jedem Fortschritt: jeder Tropfen behält Ort und Zeit
            let pick = random.f64();
            let (r1, r2, r3) = (random.f64(), random.f64(), random.f64());
            if pick > drips * 0.06 || run < 2 {
                continue;
            }
            let near = chosen.iter().rev().take(24).any(|&(cu, cv)| {
                (cu as f64 - eu as f64).abs() < drip_w * 2.2
                    && (cv as f64 - ev as f64).abs() < drip_w * 4.0
            });
            if near {
                continue;
            }
            chosen.push((eu, ev));
            let (u0, start) = (eu as f64, ev as f64);
            let width = drip_w * (0.6 + 0.8 * r3);
            let begin = 0.15 + 0.45 * r2;
            let grow = ((progress - begin) / (1.0 - begin)).clamp(0.0, 1.0);
            let len = max_length * (0.15 + 0.85 * r1.powf(1.6)) * (1.0 - (1.0 - grow).powf(2.2));
            // der Tropfen schwillt an der Kante an, bevor er läuft
            let swell = smoothstep(begin - 0.15, begin, progress);
            if swell <= 0.0 {
                continue;
            }
            let center = |y: f64| {
                u0 + wobble
                    * width
                    * 1.5
                    * noise.perlin((y - start) / (width * 6.0), u0 * 0.37 + 0.5)
            };
            let mut y = start;
            while y <= start + len {
                let r = width / 2.0 * (1.0 - 0.3 * (y - start) / len.max(1.0));
                let cu = center(y);
                for u in (cu - r - 1.0).floor() as i64..=(cu + r + 1.0).floor() as i64 {
                    let d = (u as f64 + 0.5 - cu).abs() / r;
                    if d < 1.0 {
                        put(u, y as i64, 0.75 * (1.0 - d * d).sqrt());
                    }
                }
                y += 1.0;
            }
            // der Tropfen an seinem Ende
            let rb = width / 2.0 * 1.35 * drop_size * swell;
            let ey = start + len + rb * 0.4;
            let ec = center(start + len);
            for yy in (ey - rb - 1.0).floor() as i64..=(ey + rb + 1.0).floor() as i64 {
                for u in (ec - rb - 1.0).floor() as i64..=(ec + rb + 1.0).floor() as i64 {
                    let d = (u as f64 + 0.5 - ec).hypot(yy as f64 + 0.5 - ey) / rb;
                    if d < 1.0 {
                        put(
                            u,
                            yy,
                            (1.0 - d * d).sqrt() * (0.7 + 0.3 * drop_size.min(2.0)),
                        );
                    }
                }
            }
        }

        // zurück ins Bild, für die Schattierung leicht geglättet
        let back: Vec<f32> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as f64, (i / w) as f64);
                let (px, py) = (x + 0.5 - w as f64 / 2.0, y + 0.5 - h as f64 / 2.0);
                let u = tw as f64 / 2.0 + px * ca - py * sa - 0.5;
                let vv = th as f64 / 2.0 + px * sa + py * ca - 0.5;
                let (u0, v0) = (u.floor(), vv.floor());
                let (fu, fv) = ((u - u0) as f32, (vv - v0) as f32);
                let (u0, v0) = (u0 as i64, v0 as i64);
                let hv = |uu: i64, yy: i64| {
                    if uu < 0 || yy < 0 || uu >= tw as i64 || yy >= th as i64 {
                        0.0
                    } else {
                        height[yy as usize * tw + uu as usize]
                    }
                };
                (hv(u0, v0) * (1.0 - fu) + hv(u0 + 1, v0) * fu) * (1.0 - fv)
                    + (hv(u0, v0 + 1) * (1.0 - fu) + hv(u0 + 1, v0 + 1) * fu) * fv
            })
            .collect();
        let smooth = gauss(&back, w, h, 0.8);

        let col = v.color("color").map(|c| c as f64);
        let gloss = v.num("gloss") as f64 / 100.0;
        let slope = drip_w * 0.6;
        // Licht von links oben und die Halbrichtung zum Auge für die Glanzlichter
        let (lx, ly, lz) = (-0.45, -0.6, 0.66);
        let hl = (lx * lx + ly * ly + (lz + 1.0f64).powi(2)).sqrt();
        let (hx, hy, hz) = (lx / hl, ly / hl, (lz + 1.0) / hl);
        let data = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as i64, (i / w) as i64);
                let p = if only_blood { [0.0; 4] } else { src.data[i] };
                let depth = back[i] as f64;
                let cover = smoothstep(0.0, 0.08, depth);
                if cover <= 0.0 {
                    return p;
                }
                let h_at = |xx: i64, yy: i64| {
                    smooth[yy.clamp(0, h as i64 - 1) as usize * w
                        + xx.clamp(0, w as i64 - 1) as usize] as f64
                };
                let mut nx = -(h_at(x + 1, y) - h_at(x - 1, y)) / 2.0 * slope;
                let mut ny = -(h_at(x, y + 1) - h_at(x, y - 1)) / 2.0 * slope;
                let mut nz = 1.0;
                let nl = (nx * nx + ny * ny + nz * nz).sqrt();
                nx /= nl;
                ny /= nl;
                nz /= nl;
                let diffuse = (nx * lx + ny * ly + nz * lz).max(0.0);
                let nh = (nx * hx + ny * hy + nz * hz).max(0.0);
                let spec = (nh.powi(60) * 1.4 + nh.powi(8) * 0.12) * gloss;
                // dünnes Blut heller und röter, dickes dunkler
                let body = (1.25 - 0.55 * depth) * (0.5 + 0.65 * diffuse);
                let pa = p[3] as f64;
                let oa = pa + cover - pa * cover;
                let ch = |k: usize| {
                    let blood = (col[k] * body + spec).min(1.0);
                    (((p[k] as f64 * pa * (1.0 - cover) + blood * cover) / oa).clamp(0.0, 1.0))
                        as f32
                };
                [ch(0), ch(1), ch(2), oa as f32]
            })
            .collect();
        Px { w, h, data }
    }
}
effect!(Bleed, "bleed", "Bleed", BLEED_PARAMS);

#[cfg(test)]
mod tests {
    use super::super::warp::tests::{changed, test_image, Case};
    use super::*;
    use crate::params::Value;
    use crate::raster::BitDepth;

    fn run(e: &dyn Effect, src: &Raster, set: &[(&str, Value)]) -> Raster {
        let mut v = Values::defaults(e.params());
        for (k, val) in set {
            v.set(k, val.clone());
        }
        let out = e.apply(src, &v, At::whole(src));
        assert_eq!(out.dimensions(), src.dimensions());
        out
    }

    /// Ein Verlauf mit Rauschen: hell genug für die Schwellen, bunt für die Kanäle.
    fn busy() -> Raster {
        Raster::from_fn(64, 48, BitDepth::U8, |x, y| {
            let n = rng::unit(9, x, y);
            [x as f32 / 63.0, n, y as f32 / 47.0, 1.0]
        })
    }

    #[test]
    fn every_glitch_changes_the_picture() {
        let src = busy();
        let cases: [Case; 10] = [
            (&Bitcrush, vec![]),
            (&RgbDistort, vec![]),
            (&SliceShift, vec![]),
            (&Slitscan, vec![("offset", Value::Num(40.0))]),
            (&BlockGlitch, vec![("max_size", Value::Num(30.0))]),
            (&PixelSort, vec![]),
            (&PixelStretch, vec![("lower", Value::Num(100.0))]),
            (&PixelBleed, vec![("length", Value::Num(20.0))]),
            (&Datamosh, vec![]),
            (
                &Bleed,
                vec![
                    ("source", Value::Choice(2)),
                    ("threshold", Value::Num(60.0)),
                ],
            ),
        ];
        for (e, set) in cases {
            let out = run(e, &src, &set);
            assert!(changed(&src, &out) > 30, "{} changes nothing", e.name());
        }
    }

    #[test]
    fn pixelsort_orders_a_row_by_brightness() {
        let src = Raster::from_fn(8, 1, BitDepth::U8, |x, _| {
            let l = [0.9, 0.5, 0.7, 0.4, 0.8, 0.6, 0.45, 0.55][x as usize];
            [l, l, l, 1.0]
        });
        let out = run(
            &PixelSort,
            &src,
            &[("lower", Value::Num(0.0)), ("upper", Value::Num(255.0))],
        );
        let row: Vec<f32> = (0..8).map(|x| out.color_at(x, 0)[0]).collect();
        assert!(row.windows(2).all(|p| p[0] <= p[1] + 1e-6), "{row:?}");
        // nach links (180°): absteigend
        let out = run(
            &PixelSort,
            &src,
            &[
                ("lower", Value::Num(0.0)),
                ("upper", Value::Num(255.0)),
                ("angle", Value::Num(180.0)),
            ],
        );
        let row: Vec<f32> = (0..8).map(|x| out.color_at(x, 0)[0]).collect();
        assert!(row.windows(2).all(|p| p[0] + 1e-6 >= p[1]), "{row:?}");
    }

    #[test]
    fn rgb_distort_shifts_red_only() {
        let src = test_image();
        let out = run(
            &RgbDistort,
            &src,
            &[
                ("rx", Value::Num(32.0)),
                ("bx", Value::Num(0.0)),
                ("edge", Value::Choice(1)),
            ],
        );
        // links liegt jetzt das Rot der rechten Hälfte (fast keins), Blau bleibt
        let c = out.color_at(5, 5);
        assert!(c[0] < 0.2 && c[2] < 0.2, "{c:?}");
        let c = out.color_at(40, 5);
        assert!(c[0] > 0.8 && c[2] > 0.8, "red moved right onto blue: {c:?}");
    }

    #[test]
    fn bitcrush_one_bit_gives_pure_channels() {
        let out = run(&Bitcrush, &busy(), &[("bits", Value::Num(1.0))]);
        for i in 0..64 * 48 {
            let c = out.color_at((i % 64) as u32, (i / 64) as u32);
            assert!(c[..3].iter().all(|&v| v == 0.0 || v == 1.0), "{c:?}");
        }
    }

    #[test]
    fn blocks_keep_untouched_areas_sharp() {
        let src = busy();
        let out = run(
            &PixelSort,
            &src,
            &[("block", Value::Choice(3)), ("lower", Value::Num(250.0))],
        );
        // fast nichts im Bereich: das meiste bleibt Pixel für Pixel gleich
        assert!(changed(&src, &out) < 64 * 48 / 4);
    }

    #[test]
    fn lines_cover_every_pixel_once() {
        for angle in [0.0, 30.0, 90.0, 135.0, 200.0, 300.0] {
            let lines = Lines::new(13, 7, angle);
            let mut seen = vec![0; 13 * 7];
            for k in 0..lines.count {
                for i in lines.indices(k) {
                    seen[i] += 1;
                }
            }
            assert!(seen.iter().all(|&n| n == 1), "angle {angle}");
        }
    }
}
