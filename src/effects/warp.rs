//! Verzerrungen aus GlitchR: Verschieben entlang Rauschen (Displace), Kaleidoskop,
//! Polarkoordinaten, Kugel-Transformation, Turbulenz (Marmorierung) und Wirbel (Twist).
//!
//! Alle lesen das Bild an beliebigen Stellen, rechnen daher immer die ganze Leinwand
//! ([`WHOLE`]). Abgetastet wird mit vormultiplizierter Deckkraft, damit transparente Ränder
//! nicht dunkel säumen; mehrere Abtastpunkte je Pixel glätten enge Windungen.

use std::f64::consts::PI;
use std::sync::LazyLock;

use rayon::prelude::*;

use super::pixels::{gauss, Px};
use super::reduce::gradient_of;
use super::{At, Effect, WHOLE};
use crate::noise::Noise;
use crate::params::{Param, Values};
use crate::raster::{BitDepth, Raster};

// --- Abtasten -----------------------------------------------------------------------------

/// Was jenseits des Bildrands liegt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Edge {
    Transparent,
    Wrap,
    Mirror,
    Clamp,
}

/// Auswahl für den Rand, Reihenfolge wie [`edge_of`].
pub(super) const EDGES: &[&str] = &["Transparent", "Repeat", "Mirror", "Stretch edge"];

pub(super) fn edge_of(choice: usize) -> Edge {
    match choice {
        1 => Edge::Wrap,
        2 => Edge::Mirror,
        3 => Edge::Clamp,
        _ => Edge::Transparent,
    }
}

impl Edge {
    pub(super) fn resolve(self, v: i64, n: usize) -> Option<usize> {
        let n = n as i64;
        match self {
            Edge::Transparent => (0..n).contains(&v).then_some(v as usize),
            Edge::Wrap => Some(v.rem_euclid(n) as usize),
            Edge::Clamp => Some(v.clamp(0, n - 1) as usize),
            Edge::Mirror => {
                let m = v.rem_euclid(2 * n);
                Some((if m >= n { 2 * n - 1 - m } else { m }) as usize)
            }
        }
    }
}

/// Bild mit vormultiplizierter Deckkraft (sRGB 0..1).
pub(super) struct Img {
    pub w: usize,
    pub h: usize,
    pub data: Vec<[f32; 4]>,
}

impl Img {
    pub fn of(src: &Raster) -> Self {
        let px = Px::of(src);
        let data = px
            .data
            .into_par_iter()
            .map(|[r, g, b, a]| [r * a, g * a, b * a, a])
            .collect();
        Self {
            w: px.w,
            h: px.h,
            data,
        }
    }

    /// Pixel (x, y); außerhalb entscheidet `edge`.
    pub fn at(&self, x: i64, y: i64, edge: Edge) -> [f32; 4] {
        match (edge.resolve(x, self.w), edge.resolve(y, self.h)) {
            (Some(x), Some(y)) => self.data[y * self.w + x],
            _ => [0.0; 4],
        }
    }

    /// Bilinear am Leinwandpunkt (x, y); Pixelmitten liegen bei +0,5.
    pub fn bilinear(&self, x: f64, y: f64, edge: Edge) -> [f32; 4] {
        if !(x.is_finite() && y.is_finite()) || self.w == 0 || self.h == 0 {
            return [0.0; 4];
        }
        let (fx, fy) = (x - 0.5, y - 0.5);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = ((fx - x0) as f32, (fy - y0) as f32);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (a, b, c, d) = (
            self.at(x0, y0, edge),
            self.at(x0 + 1, y0, edge),
            self.at(x0, y0 + 1, edge),
            self.at(x0 + 1, y0 + 1, edge),
        );
        std::array::from_fn(|k| {
            (a[k] * (1.0 - tx) + b[k] * tx) * (1.0 - ty) + (c[k] * (1.0 - tx) + d[k] * tx) * ty
        })
    }

    /// Nächstes Pixel am Leinwandpunkt (x, y).
    pub fn nearest(&self, x: f64, y: f64, edge: Edge) -> [f32; 4] {
        if !(x.is_finite() && y.is_finite()) {
            return [0.0; 4];
        }
        self.at(x.floor() as i64, y.floor() as i64, edge)
    }

    pub fn into_raster(self, depth: BitDepth) -> Raster {
        let data = self.data.into_par_iter().map(unpremul).collect();
        Px {
            w: self.w,
            h: self.h,
            data,
        }
        .into_raster(depth)
    }
}

pub(super) fn unpremul([r, g, b, a]: [f32; 4]) -> [f32; 4] {
    if a <= 1e-6 {
        [0.0; 4]
    } else {
        [r / a, g / a, b / a, a]
    }
}

pub(super) fn lerp4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

/// Ein `w`×`h`-Bild aus `f(x, y)` (vormultipliziert, Leinwandpunkt), je Pixel aus
/// `sub`×`sub` Abtastpunkten gemittelt.
pub(super) fn resample(
    w: usize,
    h: usize,
    sub: usize,
    f: impl Fn(f64, f64) -> [f32; 4] + Sync,
) -> Img {
    let sub = sub.max(1);
    let n = (sub * sub) as f32;
    let data = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as f64, (i / w) as f64);
            if sub == 1 {
                return f(x + 0.5, y + 0.5);
            }
            let mut sum = [0.0f32; 4];
            for j in 0..sub {
                for k in 0..sub {
                    let c = f(
                        x + (k as f64 + 0.5) / sub as f64,
                        y + (j as f64 + 0.5) / sub as f64,
                    );
                    for ch in 0..4 {
                        sum[ch] += c[ch];
                    }
                }
            }
            sum.map(|s| s / n)
        })
        .collect();
    Img { w, h, data }
}

pub(super) const ANTIALIAS: &[&str] = &["Off", "2 × 2", "4 × 4"];

pub(super) fn sub_of(choice: usize) -> usize {
    match choice {
        1 => 2,
        2 => 4,
        _ => 1,
    }
}

fn variation() -> Param {
    Param::slider("variation", "Variation", 0.0, 100.0, 0.0)
        .tip("Another pattern with the same look")
}

// --- Displace -----------------------------------------------------------------------------

/// Verschiebt die Pixel entlang eines Rauschmusters; die Maske der Ebene steuert die Stärke.
pub struct NoiseDisplace;

static DISPLACE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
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
            ],
            0,
        ),
        Param::slider("size", "Size", 2.0, 1000.0, 80.0)
            .unit(" px")
            .decimals(1)
            .logarithmic()
            .tip("Size of the noise structures"),
        Param::slider("detail", "Detail levels", 1.0, 8.0, 4.0)
            .tip("Fractal and Ridged only: how many finer layers are added"),
        Param::slider("strength", "Strength", 0.0, 300.0, 100.0)
            .unit(" %")
            .tip("How far it shifts, relative to the size. For soft transitions use the layer's mask, e.g. a gradient"),
        Param::choice("edge", "Edge", EDGES, 2).tip("What comes in from outside the picture"),
        variation(),
    ]
});

impl Effect for NoiseDisplace {
    fn id(&self) -> &'static str {
        "displace_noise"
    }
    fn name(&self) -> &'static str {
        "Displace"
    }
    fn params(&self) -> &'static [Param] {
        &DISPLACE_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, at: At) -> Raster {
        let img = Img::of(src);
        let noise = Noise::new(v.num("variation") as u64);
        let kind = v.choice("type");
        let octaves = v.num("detail").round().max(1.0) as u32;
        let size = v.num("size").max(0.1) as f64;
        let amount = size * v.num("strength") as f64 / 100.0;
        let edge = edge_of(v.choice("edge"));
        let [ox, oy] = at.origin.map(|o| o as f64);
        let n = |x: f64, y: f64| match kind {
            1 => noise.fbm(x, y, octaves),
            2 => noise.fractal(x, y, octaves as f64, true),
            3 => noise.worley(x, y),
            4 => noise.value(x, y),
            5 => noise.white(x.floor() as i64, y.floor() as i64),
            _ => noise.perlin(x, y),
        };
        resample(img.w, img.h, 1, |x, y| {
            let (u, t) = ((x - 0.5 + ox) / size, (y - 0.5 + oy) / size);
            let dx = n(u, t) * amount;
            let dy = n(u + 19.1, t + 47.7) * amount;
            img.bilinear(x + dx, y + dy, edge)
        })
        .into_raster(src.depth())
    }
}

// --- Kaleidoskop --------------------------------------------------------------------------

/// Faltet das Bild wie ein Kaleidoskop, auf Wunsch mehrfach ineinander.
pub struct Kaleidoscope;

static KALEIDO_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let angle = |key, label| {
        Param::slider(key, label, 0.0, 359.0, 0.0)
            .unit("°")
            .decimals(2)
    };
    let pct = |key, label, min, max, default| {
        Param::slider(key, label, min, max, default)
            .unit(" %")
            .decimals(2)
    };
    vec![
        Param::slider("segments", "Folds", 2.0, 32.0, 6.0)
            .decimals(2)
            .tip("How many segments the circle is divided into – in between whole numbers the last segment is cut off"),
        angle("rotation", "Rotation").tip("Rotates the whole kaleidoscope"),
        angle("source_angle", "Source angle").tip("Which part of the picture is folded into the segments"),
        pct("offset_x", "Offset X", -100.0, 100.0, 0.0).tip("Shifts the part that is mirrored"),
        pct("offset_y", "Offset Y", -100.0, 100.0, 0.0),
        pct("center_x", "Center X", 0.0, 100.0, 50.0),
        pct("center_y", "Center Y", 0.0, 100.0, 50.0),
        pct("zoom", "Zoom", 10.0, 400.0, 100.0),
        Param::slider("levels", "Levels", 1.0, 6.0, 1.0)
            .decimals(2)
            .tip("Fold within the fold: how often every segment is folded once more. 1 = simple kaleidoscope – in between, the next fold fades in"),
        Param::slider("inner_segments", "Inner folds", 2.0, 32.0, 6.0)
            .decimals(2)
            .tip("Segments of every inner fold (from level 2)"),
        pct("inner_distance", "Inner distance", 0.0, 100.0, 35.0)
            .tip("How far the center of the inner fold lies from the outer one (of half the shorter side)"),
        angle("inner_rotation", "Inner rotation").tip("Rotates every inner fold against the previous one"),
        pct("inner_scale", "Inner scale", 25.0, 400.0, 100.0)
            .tip("Enlarges (above 100 %) or shrinks every inner level"),
        Param::toggle("mirror", "Mirror segments", true)
            .tip("Off: all segments turned the same instead of alternately mirrored – with visible seams"),
        Param::choice("edge", "Edge", EDGES, 2),
    ]
});

impl Effect for Kaleidoscope {
    fn id(&self) -> &'static str {
        "kaleidoscope"
    }
    fn name(&self) -> &'static str {
        "Kaleidoscope"
    }
    fn params(&self) -> &'static [Param] {
        &KALEIDO_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let img = Img::of(src);
        let (w, h) = (img.w as f64, img.h as f64);
        let num = |k: &str| v.num(k) as f64;
        let rotation = num("rotation").to_radians();
        let (sin_s, cos_s) = num("source_angle").to_radians().sin_cos();
        let (cx, cy) = (w * num("center_x") / 100.0, h * num("center_y") / 100.0);
        let (sx0, sy0) = (
            cx + w * num("offset_x") / 100.0,
            cy + h * num("offset_y") / 100.0,
        );
        let scale = 100.0 / num("zoom").max(1.0);
        let mirror = v.bool("mirror");
        let edge = edge_of(v.choice("edge"));
        let levels_exact = num("levels").max(1.0);
        let levels_low = levels_exact.floor() as usize;
        let blend = (levels_exact - levels_low as f64) as f32;
        let outer = 2.0 * PI / num("segments").max(1.0);
        let inner = 2.0 * PI / num("inner_segments").max(1.0);
        let inner_distance = num("inner_distance") / 100.0 * w.min(h) / 2.0;
        let inner_rotation = num("inner_rotation").to_radians();
        let inner_scale = 100.0 / num("inner_scale").max(1.0);

        let fold = |x: f64, y: f64, levels: usize| {
            let (mut px, mut py) = (x - cx, y - cy);
            for level in 0..levels {
                let segment = if level == 0 { outer } else { inner };
                let r = px.hypot(py);
                let mut a = py.atan2(px) - if level == 0 { rotation } else { inner_rotation };
                a = a.rem_euclid(2.0 * PI);
                let k = (a / segment).floor() as i64;
                let mut f = a - k as f64 * segment;
                if mirror && k % 2 == 1 {
                    f = segment - f;
                }
                px = r * f.cos();
                py = r * f.sin();
                if level < levels - 1 {
                    // die nächste Faltung dreht sich um eine Mitte auf der Mittellinie des Segments
                    px = (px - inner_distance * (segment / 2.0).cos()) * inner_scale;
                    py = (py - inner_distance * (segment / 2.0).sin()) * inner_scale;
                }
            }
            let sx = (px * cos_s - py * sin_s) * scale;
            let sy = (px * sin_s + py * cos_s) * scale;
            img.bilinear(sx0 + sx, sy0 + sy, edge)
        };
        resample(img.w, img.h, 1, |x, y| {
            let a = fold(x, y, levels_low);
            if blend < 1e-6 {
                a
            } else {
                lerp4(a, fold(x, y, levels_low + 1), blend)
            }
        })
        .into_raster(src.depth())
    }
}

// --- Polarkoordinaten ---------------------------------------------------------------------

/// Biegt das Bild zu einem Kreis, kleinen Planeten oder Tunnel – oder rollt einen Kreis ab.
pub struct Polar;

static POLAR_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice(
            "mode",
            "Type",
            &[
                "Rectangular → polar",
                "Polar → rectangular",
                "Little planet",
                "Tunnel",
            ],
            0,
        )
        .tip("Rectangular → polar: the width runs around the center, the top lands in the middle · Polar → rectangular: unrolls a circle around the center into a strip · Little planet: the bottom becomes a small globe, the top reaches out to the corners · Tunnel: an endless tube, the picture repeats into the depth"),
        Param::slider("radius", "Radius", 5.0, 400.0, 100.0)
            .unit(" %")
            .tip("Size of the circle, planet or tunnel opening (100 % = half the shorter side)"),
        Param::toggle("invert", "Flip inside/out", false)
            .tip("Swaps which edge of the picture lies in the middle"),
        Param::slider("rotation", "Rotation", 0.0, 359.0, 0.0)
            .unit("°")
            .decimals(2),
        Param::slider("repeat", "Repeat", 1.0, 16.0, 1.0)
            .tip("How often the picture runs around the circle"),
        Param::slider("twist", "Twist", -1440.0, 1440.0, 0.0)
            .unit("°")
            .decimals(2)
            .tip("Turns the outside against the middle into a spiral (per radius)"),
        Param::slider("fade", "Depth fade", 0.0, 100.0, 50.0)
            .unit(" %")
            .tip("Tunnel: darkens towards the far end, where the rings get too fine to see"),
        Param::toggle("seamless", "Hide seam", false)
            .tip("Runs the picture forth and mirrored back, so its left and right ends meet without a seam"),
        Param::slider("center_x", "Center X", -2000.0, 2000.0, 0.0)
            .unit(" px")
            .decimals(1)
            .tip("Pixels from the middle of the canvas"),
        Param::slider("center_y", "Center Y", -2000.0, 2000.0, 0.0)
            .unit(" px")
            .decimals(1),
        Param::choice("edge", "Edge", EDGES, 1)
            .tip("What appears beyond the picture's top and bottom"),
        Param::choice("antialias", "Anti-aliasing", ANTIALIAS, 1)
            .tip("Samples per pixel – the middle of a circle and the far end of a tunnel squeeze whole rows into a few pixels"),
    ]
});

impl Effect for Polar {
    fn id(&self) -> &'static str {
        "polar"
    }
    fn name(&self) -> &'static str {
        "Polar coordinates"
    }
    fn params(&self) -> &'static [Param] {
        &POLAR_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let img = Img::of(src);
        let (w, h) = (img.w as f64, img.h as f64);
        let num = |k: &str| v.num(k) as f64;
        let mode = v.choice("mode");
        let (cx, cy) = (w / 2.0 + num("center_x"), h / 2.0 + num("center_y"));
        let radius = (w.min(h) / 2.0 * num("radius") / 100.0).max(1.0);
        let invert = v.bool("invert");
        let rotation = num("rotation").to_radians();
        let repeat = num("repeat").round().max(1.0);
        let twist = num("twist").to_radians();
        let seamless = v.bool("seamless");
        let edge = edge_of(v.choice("edge"));
        let fade = if mode == 3 {
            num("fade") / 100.0 * 3.0
        } else {
            0.0
        };

        // waagrechte Stelle im Bild für den Anteil `u` eines Umlaufs
        let across = |u: f64| {
            let mut s = u * repeat;
            s -= s.floor();
            if seamless {
                s = 1.0 - (2.0 * s - 1.0).abs();
            }
            s * w
        };
        let mut out = resample(img.w, img.h, sub_of(v.choice("antialias")), |px, py| {
            if mode == 1 {
                // die Breite des Streifens läuft um den Kreis, seine Höhe von der Mitte nach außen
                let t = py / h;
                let r = if invert { 1.0 - t } else { t } * radius;
                let a = px / w * 2.0 * PI - PI / 2.0 + rotation + twist * r / radius;
                img.bilinear(cx + r * a.cos(), cy + r * a.sin(), edge)
            } else {
                let (dx, dy) = (px - cx, py - cy);
                let r = dx.hypot(dy);
                // im Uhrzeigersinn ab zwölf Uhr: dort beginnt die linke Bildkante
                let mut u = (dy.atan2(dx) + PI / 2.0 - rotation - twist * r / radius) / (2.0 * PI);
                u -= u.floor();
                let t = match mode {
                    2 => 1.0 - 2.0 / PI * (r / radius).atan(),
                    3 => radius / r.max(1e-6),
                    _ => r / radius,
                };
                img.bilinear(across(u), if invert { 1.0 - t } else { t } * h, edge)
            }
        });
        if fade > 0.0 {
            out.data.par_iter_mut().enumerate().for_each(|(i, c)| {
                let (x, y) = ((i % img.w) as f64 + 0.5, (i / img.w) as f64 + 0.5);
                let f = ((x - cx).hypot(y - cy) / radius).min(1.0).powf(fade) as f32;
                for ch in &mut c[..3] {
                    *ch *= f;
                }
            });
        }
        out.into_raster(src.depth())
    }
}

// --- Kugel-Transformation -----------------------------------------------------------------

/// Blick in eine Kuppel: über dem geraden Horizont laufen die Linien im Zenit zusammen,
/// darunter im Nadir; der Pol kann das Bild zu langen Streifen ziehen.
pub struct SphereTransform;

static SPHERE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let pct = |key, label, min, max| {
        Param::slider(key, label, min, max, 0.0)
            .unit(" %")
            .decimals(2)
    };
    vec![
        pct("horizon", "Horizon", -100.0, 100.0)
            .tip("Where the horizon lies, from the middle: −100 % = the top edge – it stays straight"),
        pct("pole_x", "Pole X", -100.0, 100.0)
            .tip("Where the zenith and nadir lie across, from the middle"),
        Param::slider("top", "Top into the zenith", 0.0, 100.0, 40.0)
            .unit(" %")
            .tip("Above the horizon the picture's lines run together into the zenith: the more, the nearer it comes – 100 % = on the top edge"),
        Param::slider("bottom", "Bottom into the nadir", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("The same below the horizon, towards the nadir"),
        Param::slider("pull_top", "Pull into the zenith", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("The zenith draws the picture up to itself: what lies just above the horizon is stretched up into long streaks"),
        Param::slider("pull_bottom", "Pull into the nadir", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("The same downwards: the ground is pulled down into streaks towards the nadir"),
        Param::slider("bend", "Pull curve", 20.0, 500.0, 100.0)
            .unit(" %")
            .tip("How strongly the pull grows towards the pole: more = longer streaks from lower down"),
        Param::choice("edge", "Beyond the edges", EDGES, 2)
            .tip("What comes in from beyond the picture's sides where its lines are drawn together"),
        Param::choice("antialias", "Anti-aliasing", ANTIALIAS, 1),
    ]
});

impl Effect for SphereTransform {
    fn id(&self) -> &'static str {
        "sphere_transform"
    }
    fn name(&self) -> &'static str {
        "Sphere transform"
    }
    fn params(&self) -> &'static [Param] {
        &SPHERE_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let num = |k: &str| v.num(k) as f64 / 100.0;
        let (top, bottom) = (num("top"), num("bottom"));
        let (pull_top, pull_bottom) = (num("pull_top"), num("pull_bottom"));
        if top == 0.0 && bottom == 0.0 && pull_top == 0.0 && pull_bottom == 0.0 {
            return src.clone();
        }
        let img = Img::of(src);
        let (w, h) = (img.w as f64, img.h as f64);
        let cx = w / 2.0 * (1.0 + num("pole_x"));
        let hy = h / 2.0 * (1.0 + num("horizon"));
        let above = hy.max(1.0);
        let below = (h - hy).max(1.0);
        let bend = num("bend");
        let edge = edge_of(v.choice("edge"));
        // wie weit die Pole vom Horizont liegen: weit weg (Linien senkrecht) bis auf den Rand
        let zenith = if top > 0.0 {
            above / top
        } else {
            f64::INFINITY
        };
        let nadir = if bottom > 0.0 {
            below / bottom
        } else {
            f64::INFINITY
        };
        let gamma = |p: f64| 1.0 + (3.0 * p + 9.0 * p * p) * bend;
        let (gamma_top, gamma_bottom) = (gamma(pull_top), gamma(pull_bottom));
        // die mittlere Farbe jeder Zeile: nahe am Pol drängt sich eine Zeile in wenige Pixel,
        // dort geht sie in diese über statt zu flimmern
        let means: Vec<[f32; 4]> = img
            .data
            .par_chunks(img.w)
            .map(|row| {
                let mut s = [0.0f32; 4];
                for c in row {
                    for k in 0..4 {
                        s[k] += c[k];
                    }
                }
                s.map(|v| v / img.w as f32)
            })
            .collect();

        let look = |x: f64, y: f64| {
            let up = y < hy;
            let pole = if up { zenith } else { nadir };
            let half = if up { above } else { below };
            let dy = (y - hy).abs();
            // der Strahl vom Pol durch diesen Punkt trifft den Horizont bei sx: die Bildspalte
            let to_pole = pole - dy;
            if to_pole <= 1e-9 {
                return img.bilinear(cx, if up { 0.0 } else { h }, Edge::Clamp);
            }
            let sx = if pole.is_infinite() {
                x
            } else {
                cx + (x - cx) * pole / to_pole
            };
            let g = if up { gamma_top } else { gamma_bottom };
            let off = if dy < half {
                half * (dy / half).powf(g)
            } else {
                dy
            };
            let sy = if up { hy - off } else { hy + off };
            let c = if edge == Edge::Transparent {
                if sx < 0.0 || sx >= w || sy < 0.0 || sy >= h {
                    return [0.0; 4];
                }
                img.bilinear(sx, sy, Edge::Clamp)
            } else {
                img.bilinear(sx, sy.clamp(0.0, h), edge)
            };
            let squeeze = if pole.is_infinite() {
                1.0
            } else {
                pole / to_pole
            };
            if squeeze < 3.0 || edge == Edge::Transparent {
                return c;
            }
            let k = ((squeeze - 3.0) / 9.0).clamp(0.0, 1.0);
            let k = (k * k * (3.0 - 2.0 * k)) as f32;
            lerp4(c, means[(sy as usize).min(img.h - 1)], k)
        };
        let sub = v.choice("antialias").min(2) + 1;
        resample(img.w, img.h, sub, look).into_raster(src.depth())
    }
}

// --- Turbulenz ----------------------------------------------------------------------------

/// Die Farben fließen wie Farbe auf Wasser oder ein Seifenfilm und falten sich zu feinen Schlieren.
pub struct Turbulence;

const SOAP_FILM: &[(f32, u32)] = &[
    (0.0, 0xF2C85B),
    (0.18, 0xD8487A),
    (0.36, 0x6A3FD0),
    (0.52, 0x2F8FE0),
    (0.68, 0x3FD6A0),
    (0.84, 0xE6E26A),
    (1.0, 0xF2C85B),
];

pub(super) const THRESHOLD_MODES: &[&str] = &[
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
pub(super) const HUE: usize = 6;

/// Wert 0..255 der Farbe für die Schwellen-Art `mode`; `None`, wo es keinen gibt (Farbton von Grau).
pub(super) fn threshold_value([r, g, b, _]: [f32; 4], mode: usize) -> Option<f32> {
    let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
    let v = match mode {
        1 => (r + g + b) / 3.0,
        2 => mx,
        3 => mn,
        4 => {
            if mx > 0.0 {
                (mx - mn) / mx
            } else {
                0.0
            }
        }
        5 => mx - mn,
        HUE => {
            let c = mx - mn;
            if c * 255.0 < 12.0 {
                return None;
            }
            let h = if mx == r {
                ((g - b) / c).rem_euclid(6.0)
            } else if mx == g {
                (b - r) / c + 2.0
            } else {
                (r - g) / c + 4.0
            };
            h / 6.0
        }
        7 => r,
        8 => g,
        9 => b,
        _ => 0.299 * r + 0.587 * g + 0.114 * b,
    };
    Some(v.clamp(0.0, 1.0) * 255.0)
}

static TURBULENCE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("region", "Flows", &["Whole picture", "Threshold range"], 0)
            .tip("Threshold range: only where the value lies between the thresholds, fading out softly"),
        Param::choice("source", "Value", THRESHOLD_MODES, 0)
            .tip("Hue: 0 red, 43 yellow, 85 green, 128 cyan, 170 blue, 213 magenta, 255 red again; almost gray pixels have no hue and never count"),
        Param::slider("lower", "Lower threshold", 0.0, 255.0, 140.0)
            .tip("For hue it may lie above the upper one (a range across red)"),
        Param::slider("upper", "Upper threshold", 0.0, 255.0, 255.0),
        Param::toggle("invert", "Invert range", false),
        Param::slider("soft", "Feather", 0.0, 1000.0, 80.0)
            .unit(" px")
            .tip("How far the flow runs out beyond the range"),
        Param::toggle("show_mask", "Show range", false)
            .tip("Shows in black and white how strongly it flows where"),
        Param::slider("swirl", "Swirl strength", 0.0, 20.0, 3.0)
            .unit(" px")
            .decimals(1)
            .tip("How far the color flows per pass"),
        Param::slider("swirl_size", "Swirl size", 4.0, 1000.0, 120.0)
            .unit(" px")
            .decimals(1)
            .logarithmic()
            .tip("Size of the largest swirls"),
        Param::slider("swirl_detail", "Fineness", 1.0, 6.0, 4.0)
            .tip("How many ever smaller swirls are added"),
        Param::slider("passes", "Passes", 1.0, 300.0, 80.0)
            .tip("The more, the finer the streaks are drawn out and folded"),
        Param::slider("evolve", "Change", 0.0, 100.0, 30.0)
            .unit(" %")
            .tip("How fast the flow changes – 0 %: standing swirls, more: tangled folds"),
        Param::slider("direction", "Direction", 0.0, 359.0, 0.0)
            .unit("°")
            .decimals(2)
            .tip("The color also drifts in this direction – long, drawn-out paths"),
        Param::slider("direction_strength", "Direction strength", 0.0, 200.0, 0.0).unit(" %"),
        Param::slider("film", "Film colors", 0.0, 100.0, 25.0)
            .unit(" %")
            .tip("Rainbow streaks like a soap or oil film, along the brightness lines"),
        Param::gradient("film_gradient", "Film gradient", gradient_of(SOAP_FILM))
            .tip("The colors of the film, runs through several times"),
        Param::slider("film_bands", "Film bands", 1.0, 40.0, 8.0)
            .tip("How often the film gradient runs through over the brightness"),
        Param::choice("antialias", "Anti-aliasing", ANTIALIAS, 2)
            .tip("Where the flow pulls the picture into streaks finer than a pixel, it is read several times and averaged"),
        Param::slider("amount", "Strength", 0.0, 100.0, 100.0).unit(" %"),
        variation(),
    ]
});

/// Bilinear in einem `w`×`h`-Gitter bei (gx, gy) in Gittereinheiten, Ränder festgehalten.
fn grid(a: &[f32], w: usize, h: usize, gx: f64, gy: f64) -> f64 {
    let cx = gx.clamp(0.0, w as f64 - 1.0);
    let cy = gy.clamp(0.0, h as f64 - 1.0);
    let (x0, y0) = (cx as usize, cy as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (cx - x0 as f64, cy - y0 as f64);
    let top = a[y0 * w + x0] as f64 * (1.0 - fx) + a[y0 * w + x1] as f64 * fx;
    let bottom = a[y1 * w + x0] as f64 * (1.0 - fx) + a[y1 * w + x1] as f64 * fx;
    top * (1.0 - fy) + bottom * fy
}

impl Turbulence {
    /// Wie stark es je Pixel fließt (0..1), `None` für das ganze Bild.
    fn region(img: &Img, v: &Values) -> Option<Vec<f32>> {
        if v.choice("region") == 0 {
            return None;
        }
        let mode = v.choice("source");
        let (lower, upper) = (v.num("lower"), v.num("upper"));
        let invert = v.bool("invert");
        let mask: Vec<f32> = img
            .data
            .par_iter()
            .map(|&c| {
                if c[3] <= 0.0 {
                    return 0.0;
                }
                // ohne Wert (Farbton von Grau) zählt das Pixel nie, auch nicht umgekehrt
                let Some(t) = threshold_value(unpremul(c), mode) else {
                    return 0.0;
                };
                let inside = if mode == HUE && lower > upper {
                    t >= lower || t <= upper
                } else {
                    t >= lower.min(upper) && t <= lower.max(upper)
                };
                if inside != invert {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let r = v.num("soft") as f64 / 2.0;
        if r < 1.0 {
            return Some(mask);
        }
        let soft = gauss(&mask, img.w, img.h, r / 2.0);
        Some(
            mask.iter()
                .zip(soft)
                .map(|(&m, s)| m.max((s * 2.0).min(1.0)))
                .collect(),
        )
    }
}

impl Effect for Turbulence {
    fn id(&self) -> &'static str {
        "turbulence"
    }
    fn name(&self) -> &'static str {
        "Turbulence"
    }
    fn params(&self) -> &'static [Param] {
        &TURBULENCE_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let img = Img::of(src);
        let (w, h) = (img.w, img.h);
        if w == 0 || h == 0 {
            return src.clone();
        }
        let region = Self::region(&img, v);
        if v.bool("show_mask") {
            let data = (0..w * h)
                .map(|i| {
                    let g = region.as_ref().map_or(1.0, |r| r[i]);
                    [g, g, g, 1.0]
                })
                .collect();
            return Img { w, h, data }.into_raster(src.depth());
        }
        if region.as_ref().is_some_and(|r| r.iter().all(|&m| m <= 0.0)) {
            return src.clone();
        }
        let speed = v.num("swirl");
        let size = (v.num("swirl_size") as f64).max(2.0);
        let octaves = v.num("swirl_detail").round().max(1.0) as u32;
        let steps = v.num("passes").round().max(1.0) as usize;
        let evolve = v.num("evolve") as f64 / 100.0 * 0.03;
        let (sa, ca) = (v.num("direction") as f64).to_radians().sin_cos();
        let drift = v.num("direction_strength") as f64 / 100.0;
        let (drift_x, drift_y) = ((ca * drift) as f32, (sa * drift) as f32);
        let noise = Noise::new((v.num("variation") as u64).wrapping_mul(13) + 5);

        // das Strömungsfeld liegt auf einem gröberen Gitter (Abstand sp), bilinear gelesen
        let sp = (size / 8.0).round().clamp(2.0, 8.0) as usize;
        let (fw, fh) = (w / sp + 2, h / sp + 2);
        let weight: Vec<f32> = (0..fw * fh)
            .map(|k| match &region {
                None => 1.0,
                Some(r) => r[((k / fw) * sp).min(h - 1) * w + ((k % fw) * sp).min(w - 1)],
            })
            .collect();
        let mut psi = vec![0.0f32; fw * fh];
        let mut vx = vec![0.0f32; fw * fh];
        let mut vy = vec![0.0f32; fw * fh];
        let mut map_x: Vec<f32> = (0..w * h).map(|i| (i % w) as f32 + 0.5).collect();
        let mut map_y: Vec<f32> = (0..w * h).map(|i| (i / w) as f32 + 0.5).collect();
        let mut next_x = vec![0.0f32; w * h];
        let mut next_y = vec![0.0f32; w * h];
        let scale = (size / sp as f64 * 0.7) as f32;
        for step in 0..steps {
            let t = step as f64 * evolve;
            psi.par_chunks_mut(fw).enumerate().for_each(|(gy, row)| {
                for (gx, p) in row.iter_mut().enumerate() {
                    *p = noise.fbm(
                        (gx * sp) as f64 / size + t,
                        (gy * sp) as f64 / size - t * 0.6,
                        octaves,
                    ) as f32;
                }
            });
            // Geschwindigkeit = Rotation der Stromfunktion (quellenfrei), etwa `speed` px je Durchgang
            vx.par_chunks_mut(fw)
                .zip(vy.par_chunks_mut(fw))
                .enumerate()
                .for_each(|(gy, (rx, ry))| {
                    for gx in 0..fw {
                        let k = gy * fw + gx;
                        let wk = weight[k];
                        if wk <= 0.0 {
                            rx[gx] = 0.0;
                            ry[gx] = 0.0;
                            continue;
                        }
                        let dpx = (psi[gy * fw + (gx + 1).min(fw - 1)]
                            - psi[gy * fw + gx.saturating_sub(1)])
                            / 2.0;
                        let dpy = (psi[(gy + 1).min(fh - 1) * fw + gx]
                            - psi[gy.saturating_sub(1) * fw + gx])
                            / 2.0;
                        rx[gx] = (dpy * scale + drift_x) * speed * wk;
                        ry[gx] = (-dpx * scale + drift_y) * speed * wk;
                    }
                });
            let (mx, my) = (&map_x, &map_y);
            next_x
                .par_chunks_mut(w)
                .zip(next_y.par_chunks_mut(w))
                .enumerate()
                .for_each(|(y, (ox, oy))| {
                    for x in 0..w {
                        let i = y * w + x;
                        let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                        let ux = grid(&vx, fw, fh, px / sp as f64, py / sp as f64);
                        let uy = grid(&vy, fw, fh, px / sp as f64, py / sp as f64);
                        if ux * ux + uy * uy < 1e-8 {
                            ox[x] = mx[i];
                            oy[x] = my[i];
                            continue;
                        }
                        // die Farbe hier kam von stromaufwärts: die Koordinaten von dort übernehmen
                        ox[x] = grid(mx, w, h, px - ux - 0.5, py - uy - 0.5) as f32;
                        oy[x] = grid(my, w, h, px - ux - 0.5, py - uy - 0.5) as f32;
                    }
                });
            std::mem::swap(&mut map_x, &mut next_x);
            std::mem::swap(&mut map_y, &mut next_y);
        }

        // lesen, mit Filmfarben; wo Nachbarn von weit auseinander kommen, mehrfach
        let amount = v.num("amount") / 100.0;
        let film = v.num("film") / 100.0;
        let bands = v.num("film_bands");
        let ramp = v.gradient("film_gradient");
        let lut: Vec<[f32; 4]> = (0..256).map(|i| ramp.sample(i as f32 / 255.0)).collect();
        let sub = sub_of(v.choice("antialias"));
        let color_at = |sx: f64, sy: f64, weight: f32| {
            let p = img.bilinear(sx, sy, Edge::Clamp);
            if film <= 0.0 || weight <= 0.0 || p[3] <= 1e-6 {
                return p;
            }
            let c = unpremul(p);
            let f = (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) * bands;
            let fc = lut[((f - f.floor()) * 255.0).round().clamp(0.0, 255.0) as usize];
            let a = film * weight;
            let screen = |p: f32, q: f32| {
                let p = p.clamp(0.0, 1.0);
                p + (1.0 - (1.0 - p) * (1.0 - q) - p) * a
            };
            let k = c[3];
            [
                screen(c[0], fc[0]) * k,
                screen(c[1], fc[1]) * k,
                screen(c[2], fc[2]) * k,
                k,
            ]
        };
        let data = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let weight = region.as_ref().map_or(1.0, |r| r[i]);
                let right = if x + 1 < w { i + 1 } else { i };
                let down = if y + 1 < h { i + w } else { i };
                let spread = ((map_x[right] - map_x[i]).abs() + (map_y[right] - map_y[i]).abs())
                    .max((map_x[down] - map_x[i]).abs() + (map_y[down] - map_y[i]).abs());
                let c = if sub == 1 || spread < 1.5 {
                    color_at(map_x[i] as f64, map_y[i] as f64, weight)
                } else {
                    let mut s = [0.0f32; 4];
                    for j in 0..sub {
                        for k in 0..sub {
                            let fx = (k as f64 + 0.5) / sub as f64 - 0.5;
                            let fy = (j as f64 + 0.5) / sub as f64 - 0.5;
                            let qx = grid(&map_x, w, h, x as f64 + fx, y as f64 + fy);
                            let qy = grid(&map_y, w, h, x as f64 + fx, y as f64 + fy);
                            let c = color_at(qx, qy, weight);
                            for ch in 0..4 {
                                s[ch] += c[ch];
                            }
                        }
                    }
                    s.map(|v| v / (sub * sub) as f32)
                };
                if amount >= 1.0 {
                    c
                } else {
                    lerp4(img.data[i], c, amount)
                }
            })
            .collect();
        Img { w, h, data }.into_raster(src.depth())
    }
}

// --- Twist --------------------------------------------------------------------------------

/// Dreht das Bild um eine Mitte, innen stärker als außen – ein Wirbel.
pub struct Twist;

static TWIST_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("angle", "Twist", -1800.0, 1800.0, 180.0)
            .unit("°")
            .decimals(2)
            .tip("How far the middle is turned against the outside"),
        Param::slider("radius", "Radius", 1.0, 3000.0, 400.0)
            .unit(" px")
            .tip("How far the whirl reaches"),
        Param::choice(
            "profile",
            "Profile",
            &["Smooth", "Linear", "Sharp center", "Whole picture", "Growing outwards"],
            0,
        )
        .tip("How the turn fades towards the radius: smoothly, evenly, mostly in the middle, not at all (everything turns), or the other way round – still in the middle, more and more outwards like a spiral"),
        Param::choice("rings", "Rings", &["None", "Waves", "Steps"], 0)
            .tip("Rings that turn alternately left and right: smoothly as waves, or in hard steps"),
        Param::slider("ring_count", "Ring count", 1.0, 100.0, 4.0).tip("Rings within the radius"),
        Param::slider("center_x", "Center X", -5000.0, 5000.0, 0.0)
            .unit(" px")
            .decimals(1)
            .tip("From the middle of the canvas"),
        Param::slider("center_y", "Center Y", -5000.0, 5000.0, 0.0)
            .unit(" px")
            .decimals(1),
        Param::choice("edge", "Edge", EDGES, 3).tip("What comes in from outside the picture"),
        Param::choice("antialias", "Anti-aliasing", ANTIALIAS, 1)
            .tip("Smoother where the whirl winds tightly"),
    ]
});

impl Effect for Twist {
    fn id(&self) -> &'static str {
        "twist"
    }
    fn name(&self) -> &'static str {
        "Twist"
    }
    fn params(&self) -> &'static [Param] {
        &TWIST_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let img = Img::of(src);
        let (w, h) = (img.w as f64, img.h as f64);
        let num = |k: &str| v.num(k) as f64;
        let angle = num("angle").to_radians();
        let radius = num("radius").max(1.0);
        let profile = v.choice("profile");
        let rings = v.choice("rings");
        let ring_count = num("ring_count").round().max(1.0);
        let (cx, cy) = (w / 2.0 + num("center_x"), h / 2.0 + num("center_y"));
        let edge = edge_of(v.choice("edge"));

        // Anteil der vollen Drehung im Abstand r
        let amount = |r: f64| {
            let t = r / radius;
            let mut f = match profile {
                1 => (1.0 - t).max(0.0),
                2 => (1.0 - t).max(0.0).powi(3),
                3 => 1.0,
                4 => t,
                _ => {
                    if t >= 1.0 {
                        0.0
                    } else {
                        1.0 - t * t * (3.0 - 2.0 * t)
                    }
                }
            };
            match rings {
                1 => f *= (PI * t * ring_count).cos(),
                2 if (t * ring_count).floor() as i64 % 2 == 1 => f = -f,
                _ => {}
            }
            f
        };
        let untouched = profile <= 2 && rings == 0;
        resample(img.w, img.h, sub_of(v.choice("antialias")), |x, y| {
            let (dx, dy) = (x - cx, y - cy);
            let r = dx.hypot(dy);
            // jenseits des Radius bleibt das Bild bei den abklingenden Profilen genau, wie es ist
            if untouched && r > radius + 1.0 {
                return img.at(x.floor() as i64, y.floor() as i64, Edge::Clamp);
            }
            let (s, c) = (-angle * amount(r)).sin_cos();
            img.bilinear(cx + dx * c - dy * s, cy + dx * s + dy * c, edge)
        })
        .into_raster(src.depth())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::params::Value;

    /// Effekt und die Werte, die vom Standard abweichen.
    pub type Case<'a> = (&'a dyn Effect, Vec<(&'a str, Value)>);

    /// Links rot, rechts blau, oben hell, unten dunkel – damit jede Verschiebung auffällt.
    pub fn test_image() -> Raster {
        Raster::from_fn(64, 48, BitDepth::U8, |x, y| {
            let l = 1.0 - y as f32 / 47.0 * 0.6;
            if x < 32 {
                [l, 0.1, 0.1, 1.0]
            } else {
                [0.1, 0.1, l, 1.0]
            }
        })
    }

    pub fn changed(a: &Raster, b: &Raster) -> usize {
        let (w, h) = a.dimensions();
        (0..w * h)
            .filter(|&i| {
                let (p, q) = (a.color_at(i % w, i / w), b.color_at(i % w, i / w));
                (0..4).any(|k| (p[k] - q[k]).abs() > 0.02)
            })
            .count()
    }

    fn run(e: &dyn Effect, set: &[(&str, Value)]) -> (Raster, Raster) {
        let src = test_image();
        let mut v = Values::defaults(e.params());
        for (k, val) in set {
            v.set(k, val.clone());
        }
        let out = e.apply(&src, &v, At::whole(&src));
        assert_eq!(out.dimensions(), src.dimensions());
        (src, out)
    }

    #[test]
    fn edges_resolve() {
        assert_eq!(Edge::Mirror.resolve(-1, 4), Some(0));
        assert_eq!(Edge::Mirror.resolve(4, 4), Some(3));
        assert_eq!(Edge::Wrap.resolve(-1, 4), Some(3));
        assert_eq!(Edge::Clamp.resolve(9, 4), Some(3));
        assert_eq!(Edge::Transparent.resolve(4, 4), None);
    }

    #[test]
    fn every_warp_changes_the_picture() {
        let cases: [Case; 6] = [
            (&NoiseDisplace, vec![("size", Value::Num(10.0))]),
            (&Kaleidoscope, vec![]),
            (&Polar, vec![]),
            (&SphereTransform, vec![]),
            (
                &Turbulence,
                vec![("passes", Value::Num(10.0)), ("swirl", Value::Num(8.0))],
            ),
            (&Twist, vec![("radius", Value::Num(30.0))]),
        ];
        for (e, set) in cases {
            let (src, out) = run(e, &set);
            assert!(changed(&src, &out) > 50, "{} changes nothing", e.name());
        }
    }

    #[test]
    fn twist_leaves_the_outside_alone() {
        let (src, out) = run(
            &Twist,
            &[("radius", Value::Num(10.0)), ("angle", Value::Num(90.0))],
        );
        assert!(out.region_eq(&src, 0, 0, 10, 10), "corner untouched");
        assert!(changed(&src, &out) > 0);
    }

    #[test]
    fn polar_roundtrip_keeps_the_middle_color() {
        // gerade nach polar: die Oberkante (hell) landet in der Mitte
        let (_, out) = run(&Polar, &[]);
        let mid = out.color_at(32, 24);
        assert!(mid[0].max(mid[2]) > 0.8, "{mid:?}");
    }

    #[test]
    fn turbulence_threshold_range_can_be_empty() {
        // nichts liegt im Bereich → unverändert
        let (src, out) = run(
            &Turbulence,
            &[
                ("region", Value::Choice(1)),
                ("source", Value::Choice(8)),
                ("lower", Value::Num(250.0)),
                ("soft", Value::Num(0.0)),
            ],
        );
        assert!(out.region_eq(&src, 0, 0, 64, 48));
    }
}
