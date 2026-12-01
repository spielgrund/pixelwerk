//! Filter, die Nachbarpixel lesen: Unschärfe (alle Arten), Schärfen, Verpixeln – und die Effekte mit Pass-Eingabe: Verschieben (Displace) und Unschärfe
//! nach Map (Variable Blur).
//!
//! Gerechnet wird in linearem Licht mit vormultiplizierter Deckkraft (keine dunklen Säume).
//! Jeder Filter meldet über `margin`, wie weit er liest, damit Ausschnitte (Malen) dasselbe
//! Ergebnis liefern wie das ganze Bild.

use std::sync::LazyLock;

use image::imageops;
use rayon::prelude::*;

use super::{At, Effect};
use crate::params::{Param, Values};
use crate::raster::{rebuild, BitDepth, Raster};

/// Bild in linearem Licht, vormultipliziert (RGBA f32).
pub(super) struct Linear {
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) data: Vec<f32>,
}

impl Linear {
    pub(super) fn of(src: &Raster) -> Self {
        let f = src.to_depth(BitDepth::F32, false);
        let Raster::F32(img) = f else {
            unreachable!("F32 erwartet")
        };
        let (w, h) = (img.width() as usize, img.height() as usize);
        let mut data = img.into_raw();
        data.par_chunks_mut(4).for_each(|p| {
            let a = p[3];
            p[0] *= a;
            p[1] *= a;
            p[2] *= a;
        });
        Self { w, h, data }
    }

    /// Zurück in die Bit-Tiefe von `like`.
    pub(super) fn into_raster(mut self, like: &Raster) -> Raster {
        self.data.par_chunks_mut(4).for_each(|p| {
            let a = p[3];
            let k = if a > 1e-6 { 1.0 / a } else { 0.0 };
            p[0] *= k;
            p[1] *= k;
            p[2] *= k;
        });
        Raster::F32(rebuild(self.w as u32, self.h as u32, self.data)).to_depth(like.depth(), false)
    }

    pub(super) fn px(&self, x: i64, y: i64) -> [f32; 4] {
        let x = x.clamp(0, self.w as i64 - 1) as usize;
        let y = y.clamp(0, self.h as i64 - 1) as usize;
        let i = (y * self.w + x) * 4;
        [
            self.data[i],
            self.data[i + 1],
            self.data[i + 2],
            self.data[i + 3],
        ]
    }

    /// Bilinear an Pixelkoordinate (x, y) (Mitte des Pixels 0 = 0.0), am Rand fortgesetzt.
    pub(super) fn sample(&self, x: f32, y: f32) -> [f32; 4] {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (a, b) = (self.px(x0, y0), self.px(x0 + 1, y0));
        let (c, d) = (self.px(x0, y0 + 1), self.px(x0 + 1, y0 + 1));
        std::array::from_fn(|i| {
            let top = a[i] + (b[i] - a[i]) * fx;
            let bottom = c[i] + (d[i] - c[i]) * fx;
            top + (bottom - top) * fy
        })
    }

    /// Neues Bild gleicher Größe, `f(x, y)` liefert ein Pixel.
    pub(super) fn map(&self, f: impl Fn(usize, usize) -> [f32; 4] + Sync) -> Linear {
        let mut data = vec![0.0; self.data.len()];
        data.par_chunks_mut(self.w.max(1) * 4)
            .enumerate()
            .for_each(|(y, row)| {
                for x in 0..self.w {
                    row[x * 4..x * 4 + 4].copy_from_slice(&f(x, y));
                }
            });
        Linear {
            w: self.w,
            h: self.h,
            data,
        }
    }

    /// Gaußsche Unschärfe (σ in Pixeln).
    pub(super) fn blur(&self, sigma: f32) -> Linear {
        if sigma <= 0.05 {
            return Linear {
                w: self.w,
                h: self.h,
                data: self.data.clone(),
            };
        }
        let img: image::ImageBuffer<image::Rgba<f32>, Vec<f32>> =
            rebuild(self.w as u32, self.h as u32, self.data.clone());
        Linear {
            w: self.w,
            h: self.h,
            data: imageops::blur(&img, sigma).into_raw(),
        }
    }
}

pub(super) fn blur_margin(sigma: f32) -> u32 {
    (sigma * 4.0).ceil() as u32 + 2
}

// --- Unschärfe ----------------------------------------------------------------------------

/// Für Radial und Drehung: so weit liest ein Pixel (praktisch das ganze Bild).
pub(super) const WHOLE: u32 = 1 << 20;

fn luma(p: &[f32]) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

pub struct Blur;

const BLUR_TYPES: &[&str] = &[
    "Gauss",
    "Box",
    "Direction",
    "Radial (zoom)",
    "Spin",
    "Lens (bokeh)",
];
const BLUR_CHANNELS: &[&str] = &[
    "All channels",
    "Red",
    "Green",
    "Blue",
    "Alpha",
    "Brightness",
    "Color",
];

static BLUR_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("type", "Type", BLUR_TYPES, 0),
        Param::slider("radius", "Radius", 0.1, 500.0, 6.0)
            .unit(" px")
            .decimals(1)
            .logarithmic()
            .tip("Strength of the blur; for radial and spin its length at the picture edge"),
        Param::slider("angle", "Angle", -180.0, 180.0, 0.0)
            .unit("°")
            .tip("For “Direction”"),
        Param::slider("cx", "Center X", -50.0, 150.0, 50.0)
            .unit(" %")
            .decimals(1)
            .tip("For radial and spin"),
        Param::slider("cy", "Center Y", -50.0, 150.0, 50.0)
            .unit(" %")
            .decimals(1),
        Param::choice("channel", "Channel", BLUR_CHANNELS, 0)
            .tip("Which channels are blurred; the others stay sharp"),
    ]
});

impl Linear {
    /// Kastenunschärfe mit Radius `r` (getrennt waagerecht und senkrecht).
    fn box_blur(&self, r: usize) -> Linear {
        if r == 0 {
            return self.map(|x, y| self.px(x as i64, y as i64));
        }
        // Waagerecht mit laufender Summe (Rand fortgesetzt): gleich schnell für jeden Radius
        let pass = |src: &Linear| -> Linear {
            let (w, ri) = (src.w, r as i64);
            let n = (2 * r + 1) as f32;
            let mut data = vec![0.0; src.data.len()];
            data.par_chunks_mut(w.max(1) * 4)
                .enumerate()
                .for_each(|(y, row)| {
                    let y = y as i64;
                    let mut acc = [0.0f32; 4];
                    for k in -ri..=ri {
                        let p = src.px(k, y);
                        for i in 0..4 {
                            acc[i] += p[i];
                        }
                    }
                    for x in 0..w {
                        for i in 0..4 {
                            row[x * 4 + i] = acc[i] / n;
                        }
                        let (add, sub) = (src.px(x as i64 + ri + 1, y), src.px(x as i64 - ri, y));
                        for i in 0..4 {
                            acc[i] += add[i] - sub[i];
                        }
                    }
                });
            Linear { w, h: src.h, data }
        };
        pass(&pass(self).transposed()).transposed()
    }

    fn transposed(&self) -> Linear {
        let t = Linear {
            w: self.h,
            h: self.w,
            data: vec![0.0; self.data.len()],
        };
        t.map(|x, y| self.px(y as i64, x as i64))
    }

    /// Mittelwert von `n` Punkten, die `at(k)` liefert (k = 0..n).
    fn average(&self, n: usize, at: impl Fn(usize) -> [f32; 2]) -> [f32; 4] {
        let mut acc = [0.0; 4];
        for k in 0..n {
            let [x, y] = at(k);
            let p = self.sample(x, y);
            for i in 0..4 {
                acc[i] += p[i];
            }
        }
        acc.map(|v| v / n.max(1) as f32)
    }
}

/// Unscharfes Bild nach Typ.
fn blur_by_type(img: &Linear, v: &Values, at: At) -> Linear {
    let radius = v.num("radius");
    let c = at.center(v.num("cx"), v.num("cy"));
    let hd = at.half_diagonal();
    match v.choice("type") {
        1 => img.box_blur(radius.round() as usize),
        2 => {
            let (s, co) = v.num("angle").to_radians().sin_cos();
            let n = ((2.0 * radius).ceil() as usize + 1).min(512);
            img.map(|x, y| {
                img.average(n, |k| {
                    let t = (k as f32 / (n - 1).max(1) as f32 - 0.5) * 2.0 * radius;
                    [x as f32 + co * t, y as f32 + s * t]
                })
            })
        }
        3 => img.map(|x, y| {
            // Zum Rand hin länger: am Rand der Leinwand `radius` lang
            let (dx, dy) = (x as f32 - c[0], y as f32 - c[1]);
            let dist = (dx * dx + dy * dy).sqrt();
            let len = radius * dist / hd;
            let n = (len.ceil() as usize + 1).min(160);
            let (ux, uy) = if dist > 0.0 {
                (dx / dist, dy / dist)
            } else {
                (0.0, 0.0)
            };
            img.average(n, |k| {
                let t = (k as f32 / (n - 1).max(1) as f32 - 0.5) * len;
                [x as f32 + ux * t, y as f32 + uy * t]
            })
        }),
        4 => {
            // Bogen, dessen Länge am Rand `radius` ist
            let span = radius / hd;
            img.map(|x, y| {
                let (dx, dy) = (x as f32 - c[0], y as f32 - c[1]);
                let dist = (dx * dx + dy * dy).sqrt();
                let n = ((span * dist).ceil() as usize + 1).min(160);
                let base = dy.atan2(dx);
                img.average(n, |k| {
                    let a = base + (k as f32 / (n - 1).max(1) as f32 - 0.5) * span;
                    [c[0] + a.cos() * dist, c[1] + a.sin() * dist]
                })
            })
        }
        5 => {
            // Scheibe: Punkte auf einer Spirale (goldener Winkel), gleichmäßig verteilt
            let n = ((radius * radius * 0.8) as usize).clamp(8, 128);
            img.map(|x, y| {
                img.average(n, |k| {
                    let r = radius * ((k as f32 + 0.5) / n as f32).sqrt();
                    let a = k as f32 * 2.399_963;
                    [x as f32 + a.cos() * r, y as f32 + a.sin() * r]
                })
            })
        }
        _ => img.blur(radius / 2.0),
    }
}

/// Nur bestimmte Kanäle aus `soft` übernehmen (vormultipliziert, linear).
fn mix_channels(sharp: &Linear, soft: &Linear, channel: usize) -> Linear {
    if channel == 0 {
        return soft.map(|x, y| soft.px(x as i64, y as i64));
    }
    sharp.map(|x, y| {
        let i = (y * sharp.w + x) * 4;
        let (o, b) = (&sharp.data[i..i + 4], &soft.data[i..i + 4]);
        match channel {
            1..=3 => {
                let mut p = [o[0], o[1], o[2], o[3]];
                p[channel - 1] = b[channel - 1];
                p
            }
            4 => {
                // Deckkraft unscharf, Farbe scharf
                let k = if o[3] > 1e-6 { b[3] / o[3] } else { 0.0 };
                if o[3] > 1e-6 {
                    [o[0] * k, o[1] * k, o[2] * k, b[3]]
                } else {
                    [b[0], b[1], b[2], b[3]]
                }
            }
            5 => {
                let d = luma(b) - luma(o);
                [o[0] + d, o[1] + d, o[2] + d, o[3]]
            }
            _ => {
                let d = luma(o) - luma(b);
                [b[0] + d, b[1] + d, b[2] + d, b[3]]
            }
        }
        .map(|v| v.max(0.0))
    })
}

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
        let r = v.num("radius");
        match v.choice("type") {
            0 => blur_margin(r / 2.0),
            3 | 4 => WHOLE,
            _ => r.ceil() as u32 + 2,
        }
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, at: At) -> Raster {
        let img = Linear::of(src);
        let soft = blur_by_type(&img, v, at);
        mix_channels(&img, &soft, v.choice("channel")).into_raster(src)
    }
}

// --- Schärfen ---------------------------------------------------------------------------

pub struct Sharpen;

static SHARPEN_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("mode", "Mode", &["Sharpen", "Unsharp mask", "Clarity"], 1).tip(
            "Sharpen: the direct neighbours · Unsharp mask: with radius and threshold · \
             Clarity: local contrast in the midtones",
        ),
        Param::slider("amount", "Strength", -300.0, 500.0, 100.0)
            .unit(" %")
            .tip("Negative: the details are weakened instead of strengthened"),
        Param::slider("radius", "Radius", 0.3, 200.0, 2.0)
            .unit(" px")
            .decimals(1)
            .logarithmic()
            .tip("For unsharp mask; clarity works eightfold"),
        Param::slider("threshold", "Threshold", 0.0, 128.0, 0.0)
            .tip("Smaller brightness differences stay unsharpened, e.g. noise"),
        Param::choice("channels", "Channels", &["RGB", "Brightness only"], 0)
            .tip("Brightness only sharpens without color fringes; clarity always works on the brightness"),
    ]
});

impl Effect for Sharpen {
    fn id(&self) -> &'static str {
        "sharpen"
    }
    fn name(&self) -> &'static str {
        "Sharpen"
    }
    fn params(&self) -> &'static [Param] {
        &SHARPEN_PARAMS
    }
    fn margin(&self, v: &Values) -> u32 {
        match v.choice("mode") {
            0 => 2,
            2 => blur_margin(v.num("radius") * 8.0),
            _ => blur_margin(v.num("radius")),
        }
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: At) -> Raster {
        let mode = v.choice("mode");
        let k = v.num("amount") / 100.0;
        let threshold = v.num("threshold") / 255.0;
        let luma_only = mode == 2 || v.choice("channels") == 1;
        let img = Linear::of(src);
        let soft = match mode {
            // Die vier direkten Nachbarn
            0 => img.map(|x, y| {
                let (x, y) = (x as i64, y as i64);
                let n = [
                    img.px(x - 1, y),
                    img.px(x + 1, y),
                    img.px(x, y - 1),
                    img.px(x, y + 1),
                ];
                std::array::from_fn(|i| n.iter().map(|p| p[i]).sum::<f32>() / 4.0)
            }),
            2 => img.blur(v.num("radius") * 8.0),
            _ => img.blur(v.num("radius")),
        };
        let out = img.map(|x, y| {
            let i = (y * img.w + x) * 4;
            let (o, b) = (&img.data[i..i + 4], &soft.data[i..i + 4]);
            let d = [o[0] - b[0], o[1] - b[1], o[2] - b[2]];
            let dl = luma(&d);
            if crate::raster::linear_to_srgb(dl.abs()) < threshold {
                return [o[0], o[1], o[2], o[3]];
            }
            // Klarheit: am stärksten in den Mitteltönen
            let w = if mode == 2 {
                let l = crate::raster::linear_to_srgb(luma(o) / o[3].max(1e-6)).clamp(0.0, 1.0);
                1.0 - (2.0 * l - 1.0).powi(2)
            } else {
                1.0
            };
            let mut p = [o[0], o[1], o[2], o[3]];
            for c in 0..3 {
                let delta = if luma_only { dl } else { d[c] };
                p[c] = (p[c] + delta * k * w).max(0.0);
            }
            p
        });
        out.into_raster(src)
    }
}

// --- Structure: Struktur, Klarheit, Dunst entfernen ---------------------------------------

pub struct Structure;

/// σ der Unschärfe, gegen die Struktur (feine Details) und Klarheit (größere Formen) arbeiten.
const STRUCTURE_SIGMA: f32 = 2.0;
const CLARITY_SIGMA: f32 = 25.0;
/// So weit reicht die Schätzung des Dunsts.
const HAZE_SIGMA: f32 = 15.0;

static STRUCTURE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("structure", "Structure", -100.0, 100.0, 0.0)
            .tip("Fine details and texture – negative smooths them"),
        Param::slider("clarity", "Clarity", -100.0, 100.0, 0.0)
            .tip("Local contrast of larger shapes, strongest in the midtones"),
        Param::slider("dehaze", "Dehaze", -100.0, 100.0, 0.0)
            .tip("Removes haze and fog (positive) or adds it (negative)"),
    ]
});

impl Effect for Structure {
    fn id(&self) -> &'static str {
        "structure"
    }
    fn name(&self) -> &'static str {
        "Structure"
    }
    fn params(&self) -> &'static [Param] {
        &STRUCTURE_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        blur_margin(CLARITY_SIGMA.max(HAZE_SIGMA))
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, _: At) -> Raster {
        use crate::raster::{linear_to_srgb, srgb_to_linear};
        let structure = v.num("structure") / 100.0;
        let clarity = v.num("clarity") / 100.0;
        let dehaze = v.num("dehaze") / 100.0;
        let mut img = Linear::of(src);

        // Dunst entfernen (Dark Channel): wo selbst der dunkelste Kanal hell ist, liegt Dunst.
        if dehaze != 0.0 {
            let dark = img.map(|x, y| {
                let p = img.px(x as i64, y as i64);
                let a = p[3].max(1e-6);
                let m = (p[0] / a).min(p[1] / a).min(p[2] / a).clamp(0.0, 1.0);
                [m, m, m, 1.0]
            });
            let haze = dark.blur(HAZE_SIGMA);
            img = img.map(|x, y| {
                let i = (y * img.w + x) * 4;
                let p = &img.data[i..i + 4];
                let a = p[3];
                if a <= 1e-6 {
                    return [0.0; 4];
                }
                let h = haze.data[i];
                let c = [p[0] / a, p[1] / a, p[2] / a];
                let out = if dehaze > 0.0 {
                    let t = (1.0 - 0.95 * dehaze * h).max(0.1);
                    c.map(|x| ((x - 1.0) / t + 1.0).max(0.0))
                } else {
                    // Dunst dazu: zu hellem Grau hin, wo das Bild schon hell ist stärker
                    let k = -dehaze * (0.35 + 0.4 * h);
                    c.map(|x| x + (0.85 - x) * k)
                };
                [out[0] * a, out[1] * a, out[2] * a, a]
            });
        }

        if structure == 0.0 && clarity == 0.0 {
            return img.into_raster(src);
        }
        // Struktur und Klarheit auf der Helligkeit (wahrnehmungsnah), Farbe bleibt
        let lum = img.map(|x, y| {
            let p = img.px(x as i64, y as i64);
            let l = linear_to_srgb(luma(&p) / p[3].max(1e-6)).max(0.0);
            [l, l, l, 1.0]
        });
        let fine = (structure != 0.0).then(|| lum.blur(STRUCTURE_SIGMA));
        let coarse = (clarity != 0.0).then(|| lum.blur(CLARITY_SIGMA));
        let out = img.map(|x, y| {
            let i = (y * img.w + x) * 4;
            let p = &img.data[i..i + 4];
            let l = lum.data[i];
            let mut nl = l;
            if let Some(f) = &fine {
                nl += (l - f.data[i]) * structure * 2.0;
            }
            if let Some(c) = &coarse {
                let mid = 1.0 - (2.0 * l.clamp(0.0, 1.0) - 1.0).powi(2);
                nl += (l - c.data[i]) * clarity * 1.5 * mid;
            }
            let (old, new) = (srgb_to_linear(l), srgb_to_linear(nl.max(0.0)));
            let k = if old > 1e-5 { new / old } else { 1.0 };
            [p[0] * k, p[1] * k, p[2] * k, p[3]]
        });
        out.into_raster(src)
    }
}

// --- Verpixeln ----------------------------------------------------------------------------

pub struct Pixelate;

static PIXELATE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![Param::slider("size", "Cell size", 2.0, 200.0, 12.0)
        .unit(" px")
        .logarithmic()]
});

impl Effect for Pixelate {
    fn id(&self) -> &'static str {
        "pixelate"
    }
    fn name(&self) -> &'static str {
        "Pixelate"
    }
    fn params(&self) -> &'static [Param] {
        &PIXELATE_PARAMS
    }
    fn margin(&self, v: &Values) -> u32 {
        v.num("size").round() as u32
    }
    fn apply(&self, src: &Raster, v: &Values, _: u64, at: At) -> Raster {
        let size = (v.num("size").round() as usize).max(1);
        let img = Linear::of(src);
        let (ox, oy) = (at.origin[0] as usize, at.origin[1] as usize);
        // Zellen hängen an der ganzen Leinwand, nicht am Ausschnitt
        let cell = |x: usize, y: usize| {
            let (cx, cy) = ((x + ox) / size * size, (y + oy) / size * size);
            let x0 = cx.saturating_sub(ox).min(img.w);
            let y0 = cy.saturating_sub(oy).min(img.h);
            let x1 = (cx + size).saturating_sub(ox).min(img.w);
            let y1 = (cy + size).saturating_sub(oy).min(img.h);
            (x0, y0, x1, y1)
        };
        let out = img.map(|x, y| {
            let (x0, y0, x1, y1) = cell(x, y);
            let mut acc = [0.0; 4];
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let p = img.px(xx as i64, yy as i64);
                    for i in 0..4 {
                        acc[i] += p[i];
                    }
                }
            }
            let n = ((x1 - x0) * (y1 - y0)).max(1) as f32;
            acc.map(|v| v / n)
        });
        out.into_raster(src)
    }
}

// --- Mit Pass: Verschieben ----------------------------------------------------------------

pub struct Displace;

static DISPLACE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("amount", "Amount", -200.0, 200.0, 20.0)
            .unit(" px")
            .tip("How far the pass moves pixels: gray 50 % stays, white and black move the most"),
        Param::slider("angle", "Direction", -180.0, 180.0, 0.0).unit("°"),
    ]
});

impl Effect for Displace {
    fn id(&self) -> &'static str {
        "displace"
    }
    fn name(&self) -> &'static str {
        "Displace (pass)"
    }
    fn params(&self) -> &'static [Param] {
        &DISPLACE_PARAMS
    }
    fn uses_pass(&self) -> bool {
        true
    }
    fn margin(&self, v: &Values) -> u32 {
        v.num("amount").abs().ceil() as u32 + 2
    }
    fn apply(&self, src: &Raster, v: &Values, seed: u64, at: At) -> Raster {
        self.apply_with_pass(src, None, v, seed, at)
    }
    fn apply_with_pass(
        &self,
        src: &Raster,
        pass: Option<&[f32]>,
        v: &Values,
        _: u64,
        _: At,
    ) -> Raster {
        let Some(pass) = pass else {
            return src.clone();
        };
        let amount = v.num("amount");
        let (s, c) = v.num("angle").to_radians().sin_cos();
        let img = Linear::of(src);
        let out = img.map(|x, y| {
            let t = (pass[y * img.w + x] - 0.5) * 2.0 * amount;
            img.sample(x as f32 + c * t, y as f32 + s * t)
        });
        out.into_raster(src)
    }
}

// --- Mit Pass: Unschärfe nach Map ---------------------------------------------------------

pub struct VariableBlur;

static VARIABLE_BLUR_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("sigma", "Max radius (σ)", 0.1, 50.0, 8.0)
            .decimals(1)
            .logarithmic(),
        Param::toggle("invert", "Invert map", false)
            .tip("Off: white = blurry, black = sharp. On: the other way round"),
    ]
});

/// So viele Unschärfe-Stufen werden gerechnet und dazwischen gemischt.
const BLUR_LEVELS: usize = 5;

impl Effect for VariableBlur {
    fn id(&self) -> &'static str {
        "variable_blur"
    }
    fn name(&self) -> &'static str {
        "Variable Blur (pass)"
    }
    fn params(&self) -> &'static [Param] {
        &VARIABLE_BLUR_PARAMS
    }
    fn uses_pass(&self) -> bool {
        true
    }
    fn margin(&self, v: &Values) -> u32 {
        blur_margin(v.num("sigma"))
    }
    fn apply(&self, src: &Raster, v: &Values, seed: u64, at: At) -> Raster {
        self.apply_with_pass(src, None, v, seed, at)
    }
    fn apply_with_pass(
        &self,
        src: &Raster,
        pass: Option<&[f32]>,
        v: &Values,
        _: u64,
        _: At,
    ) -> Raster {
        let max = v.num("sigma");
        let invert = v.bool("invert");
        let img = Linear::of(src);
        let levels: Vec<Linear> = (0..BLUR_LEVELS)
            .into_par_iter()
            .map(|k| img.blur(max * k as f32 / (BLUR_LEVELS - 1) as f32))
            .collect();
        let out = img.map(|x, y| {
            let i = y * img.w + x;
            // Ohne Pass: überall die volle Unschärfe
            let mut m = pass.map_or(1.0, |p| p[i].clamp(0.0, 1.0));
            if invert {
                m = 1.0 - m;
            }
            let f = m * (BLUR_LEVELS - 1) as f32;
            let lo = (f.floor() as usize).min(BLUR_LEVELS - 2);
            let t = f - lo as f32;
            let (a, b) = (
                &levels[lo].data[i * 4..i * 4 + 4],
                &levels[lo + 1].data[i * 4..i * 4 + 4],
            );
            std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
        });
        out.into_raster(src)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Value;

    fn stripes() -> Raster {
        Raster::from_fn(20, 6, BitDepth::U8, |x, _| {
            let v = if x < 10 { 0.0 } else { 1.0 };
            [v, v, v, 1.0]
        })
    }

    #[test]
    fn displace_follows_the_pass() {
        let src = stripes();
        let mut v = Values::defaults(Displace.params());
        v.set("amount", Value::Num(4.0));
        // Ohne Pass: unverändert
        let same = Displace.apply_with_pass(&src, None, &v, 0, At::whole(&src));
        assert!(same.region_eq(&src, 0, 0, 20, 6));
        // Weißer Pass: alles liest 4 px weiter rechts → Kante wandert nach links
        let white = vec![1.0; 20 * 6];
        let out = Displace.apply_with_pass(&src, Some(&white), &v, 0, At::whole(&src));
        assert!(out.color_at(7, 0)[0] > 0.9, "edge moved left");
        // Grauer Pass (50 %): bleibt
        let gray = vec![0.5; 20 * 6];
        let out = Displace.apply_with_pass(&src, Some(&gray), &v, 0, At::whole(&src));
        assert!(out.region_eq(&src, 0, 0, 20, 6));
    }

    #[test]
    fn variable_blur_is_sharp_where_the_pass_is_black() {
        let src = stripes();
        let v = Values::defaults(VariableBlur.params());
        let black = vec![0.0; 20 * 6];
        let sharp = VariableBlur.apply_with_pass(&src, Some(&black), &v, 0, At::whole(&src));
        assert!(sharp.region_eq(&src, 0, 0, 20, 6));
        let white = vec![1.0; 20 * 6];
        let soft = VariableBlur.apply_with_pass(&src, Some(&white), &v, 0, At::whole(&src));
        let edge = soft.color_at(9, 3)[0];
        assert!(edge > 0.1 && edge < 0.9, "{edge}");
    }

    #[test]
    fn every_blur_type_softens_and_cut_outs_match() {
        let src = Raster::from_fn(40, 30, BitDepth::U8, |x, y| {
            let v = if (x / 5 + y / 5) % 2 == 0 { 0.0 } else { 1.0 };
            [v, v * 0.5, 1.0 - v, 1.0]
        });
        for ty in 0..BLUR_TYPES.len() {
            let mut v = Values::defaults(Blur.params());
            v.set("type", Value::Choice(ty));
            v.set("radius", Value::Num(4.0));
            let full = Blur.apply(&src, &v, 0, At::whole(&src));
            assert!(
                !full.region_eq(&src, 0, 0, 40, 30),
                "type {ty} changes the picture"
            );
            // Ausschnitt mit Rand ergibt dieselben Pixel
            let inner = crate::raster::Region {
                x: 18,
                y: 12,
                w: 5,
                h: 4,
            };
            let outer = inner.expand(Blur.margin(&v), 40, 30);
            let at = At {
                origin: [outer.x, outer.y],
                canvas: [40, 30],
            };
            let part = Blur.apply(&src.crop_region(outer), &v, 0, at);
            let part = part.crop(inner.x - outer.x, inner.y - outer.y, inner.w, inner.h);
            assert!(
                full.crop_region(inner)
                    .region_eq(&part, 0, 0, inner.w, inner.h),
                "type {ty}"
            );
        }
        // Nur ein Kanal: die anderen bleiben scharf
        let mut v = Values::defaults(Blur.params());
        v.set("channel", Value::Choice(1));
        let out = Blur.apply(&src, &v, 0, At::whole(&src));
        let changed = |c: usize| {
            (0..40).any(|x| (out.color_at(x, 2)[c] - src.color_at(x, 2)[c]).abs() > 0.05)
        };
        assert!(changed(0) && !changed(1) && !changed(2));
    }

    #[test]
    fn sharpen_modes_raise_edge_contrast() {
        let src = Raster::from_fn(20, 6, BitDepth::U8, |x, _| {
            let v = if x < 10 { 0.3 } else { 0.7 };
            [v, v, v, 1.0]
        });
        for mode in 0..3 {
            let mut v = Values::defaults(Sharpen.params());
            v.set("mode", Value::Choice(mode));
            let out = Sharpen.apply(&src, &v, 0, At::whole(&src));
            assert!(
                out.color_at(9, 3)[0] < 0.29,
                "mode {mode}: dark side darker"
            );
            assert!(
                out.color_at(10, 3)[0] > 0.71,
                "mode {mode}: bright side brighter"
            );
        }
    }

    #[test]
    fn structure_adds_local_contrast_and_dehaze_deepens_colors() {
        let src = Raster::from_fn(60, 20, BitDepth::U8, |x, _| {
            let v = if x < 30 { 0.4 } else { 0.6 };
            [v, v, v, 1.0]
        });
        let v0 = Values::defaults(Structure.params());
        assert!(Structure
            .apply(&src, &v0, 0, At::whole(&src))
            .region_eq(&src, 0, 0, 60, 20));
        for key in ["structure", "clarity"] {
            let mut v = v0.clone();
            v.set(key, Value::Num(100.0));
            let out = Structure.apply(&src, &v, 0, At::whole(&src));
            assert!(out.color_at(29, 10)[0] < 0.39, "{key}");
            assert!(out.color_at(30, 10)[0] > 0.61, "{key}");
        }
        // Dunstiges Bild (hell, wenig Kontrast): Dehaze macht es dunkler und satter
        let hazy = Raster::filled(20, 20, BitDepth::U8, [0.7, 0.75, 0.85, 1.0]);
        let mut v = v0.clone();
        v.set("dehaze", Value::Num(80.0));
        let out = Structure
            .apply(&hazy, &v, 0, At::whole(&hazy))
            .color_at(10, 10);
        assert!(out[0] < 0.7 && out[2] - out[0] > 0.15, "{out:?}");
        v.set("dehaze", Value::Num(-80.0));
        let foggy = Structure
            .apply(&hazy, &v, 0, At::whole(&hazy))
            .color_at(10, 10);
        assert!(foggy[2] - foggy[0] < 0.15, "{foggy:?}");
    }

    #[test]
    fn pixelate_makes_cells() {
        let src = Raster::from_fn(8, 8, BitDepth::U8, |x, y| {
            [x as f32 / 8.0, y as f32 / 8.0, 0.5, 1.0]
        });
        let mut v = Values::defaults(Pixelate.params());
        v.set("size", Value::Num(4.0));
        let out = Pixelate.apply(&src, &v, 0, At::whole(&src));
        assert_eq!(out.color_at(0, 0), out.color_at(3, 3));
        assert_ne!(out.color_at(3, 3), out.color_at(4, 4));
    }
}
