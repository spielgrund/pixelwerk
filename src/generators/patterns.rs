//! Kachelmuster aus GlitchR: „Color Pattern“ (Streifen, Schachbrett, Sechsecke, Ringe,
//! Truchet …) und „Geometric“ (Op-Art aus Bändern, Linien und Stücken).
//!
//! Viele Muster bestehen aus abwechselnden Bändern in einer Kachel; eine Kachel zeigt dann
//! ihre Farbe und die nächste im Wechsel („shade“). Gefärbt wird mit einem Verlauf zwischen
//! zwei Farben über das Bild, pro Band, über jedes Streifenpaar – oder schwarz-weiß.

use std::f64::consts::PI;
use std::sync::LazyLock;

use rayon::prelude::*;

use super::Generator;
use crate::effects::pixels::Px;
use crate::params::{Param, Values};
use crate::raster::{BitDepth, Raster};

pub struct ColorPattern;
pub struct Geometric;

const MAPPINGS: &[&str] = &[
    "Gradient",
    "Gradient per band",
    "Stripe gradient",
    "Black/white",
];
const MAPPING_TIP: &str = "Gradient: from color 1 to color 2 across the picture · Gradient per band: every band one step further · Stripe gradient: every pair of stripes runs from color 1 to color 2 · Black/white: plain black and white";

fn common(names: &'static [&'static str], mapping: usize, size: f32, bands: bool) -> Vec<Param> {
    let mut p = vec![
        Param::choice("pattern", "Pattern", names, 0),
        Param::slider("size", "Size", 4.0, 600.0, size)
            .unit(" px")
            .decimals(1)
            .logarithmic(),
        Param::slider("angle", "Angle", 0.0, 180.0, 0.0).unit("°"),
        Param::choice("mapping", "Colors", MAPPINGS, mapping).tip(MAPPING_TIP),
        Param::color("color1", "Color 1", [0.078, 0.071, 0.353, 1.0]),
        Param::color("color2", "Color 2", [0.098, 0.765, 0.627, 1.0]),
        Param::color("background", "Background", [1.0; 4])
            .tip("For the gradients: color between the lines"),
        Param::slider("gradient_angle", "Gradient angle", 0.0, 360.0, 45.0)
            .unit("°")
            .tip("Direction of the gradient across the picture"),
        Param::choice(
            "smoothing",
            "Anti-aliasing",
            &["Off", "Normal (3×3)", "High (5×5)"],
            1,
        )
        .tip("Several samples per pixel for smooth edges"),
    ];
    if bands {
        p.push(
            Param::slider("bands", "Bands", 2.0, 24.0, 8.0)
                .decimals(0)
                .tip(
                "Lines in nested patterns (angles, meander, diamonds, squares, triangles, cubes)",
            ),
        );
        p.push(
            Param::slider("stroke", "Line width", 5.0, 50.0, 22.0)
                .unit(" %")
                .tip("Joints for shards, walls for the maze, arms for the Y pattern"),
        );
        p.push(
            Param::slider("length", "Line length", 5.0, 300.0, 100.0)
                .unit(" %")
                .tip("Y pattern only: how far the arms reach – from about 125 % into the neighboring cells"),
        );
    }
    p
}

static COLOR_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    common(
        &[
            "Stripes",
            "Checkerboard",
            "Triangles",
            "Hexagons",
            "Dots",
            "Diamonds",
            "Zigzag",
            "Rings",
            "Truchet",
        ],
        0,
        40.0,
        false,
    )
});

static GEOMETRIC_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    common(
        &[
            "Angle",
            "Woven check",
            "Meander",
            "Nested diamonds",
            "Nested squares",
            "Triangle bands",
            "Cubes",
            "Shards",
            "Maze",
            "Y pattern",
        ],
        3,
        70.0,
        true,
    )
});

impl Generator for ColorPattern {
    fn id(&self) -> &'static str {
        "color_pattern"
    }
    fn name(&self) -> &'static str {
        "Color Pattern"
    }
    fn params(&self) -> &'static [Param] {
        &COLOR_PARAMS
    }
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values) -> Raster {
        render(w, h, depth, v, 0, false)
    }
}

impl Generator for Geometric {
    fn id(&self) -> &'static str {
        "geometric"
    }
    fn name(&self) -> &'static str {
        "Geometric"
    }
    fn params(&self) -> &'static [Param] {
        &GEOMETRIC_PARAMS
    }
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values) -> Raster {
        render(w, h, depth, v, 9, true)
    }
}

/// Eine Kachel: Kennung, Mitte, Index für den Wechsel, „shade“ (0 = ihre Farbe, 1/2 = die
/// nächsten), ob sie aus Bändern besteht, Platz des Bandes 0..1 (`pos`, −1 = keiner) und die
/// Lage 0..1 in einem Streifenpaar (`phase`, −1 = keine Streifen).
struct Tile {
    seq: i64,
    shade: i64,
    bands: bool,
    pos: f64,
    phase: f64,
}

impl Tile {
    fn new(seq: i64, shade: i64) -> Self {
        Tile {
            seq,
            shade,
            bands: false,
            pos: -1.0,
            phase: -1.0,
        }
    }
    fn banded(mut self, pos: f64) -> Self {
        self.bands = true;
        self.pos = pos;
        self
    }
    fn phase(mut self, b: f64) -> Self {
        self.phase = (b - 2.0 * (b / 2.0).floor()) / 2.0;
        self
    }
}

fn hash(i: i64, j: i64, part: i64, seed: i64) -> i64 {
    let mut h = i
        .wrapping_mul(374_761_393)
        .wrapping_add(j.wrapping_mul(668_265_263))
        .wrapping_add(part.wrapping_mul(2_246_822_519))
        .wrapping_add(seed);
    h = (h ^ ((h as u64) >> 13) as i64).wrapping_mul(1_274_126_177);
    (h ^ ((h as u64) >> 16) as i64) & 0x7FFF_FFFF
}

/// Axiale Koordinaten des spitzen Sechsecks (Radius `s`) um (u, v).
fn hex(u: f64, v: f64, s: f64) -> (i64, i64) {
    let q = (3f64.sqrt() / 3.0 * u - v / 3.0) / s;
    let r = (2.0 / 3.0 * v) / s;
    let (mut rq, mut rr, rs) = (q.round(), r.round(), (-q - r).round());
    let (dq, dr, ds) = ((rq - q).abs(), (rr - r).abs(), (rs - (-q - r)).abs());
    if dq > dr && dq > ds {
        rq = -rr - rs;
    } else if dr > ds {
        rr = -rq - rs;
    }
    (rq as i64, rr as i64)
}

fn odd(b: i64) -> i64 {
    b.rem_euclid(2)
}

fn tile(pattern: usize, u: f64, v: f64, s: f64, n: i64, stroke: f64, arm: f64) -> Tile {
    let cell = |p: f64| (p / s).floor() as i64;
    if pattern >= 9 {
        return band_tile(pattern, u, v, s, n, stroke, arm);
    }
    match pattern {
        1 => Tile::new(cell(u) + cell(v), 0),
        2 => {
            let (i, j) = (cell(u), cell(v));
            let (fu, fv) = (u / s - i as f64, v / s - j as f64);
            let flip = (i + j) & 1 == 1;
            let part = if flip {
                (fu + fv > 1.0) as i64
            } else {
                (fu > fv) as i64
            };
            Tile::new(i + 2 * j + part, 0)
        }
        3 => {
            let (q, r) = hex(u, v, s);
            Tile::new(q + 2 * r, 0)
        }
        4 => {
            let (i, j) = (cell(u), cell(v));
            let (cu, cv) = ((i as f64 + 0.5) * s, (j as f64 + 0.5) * s);
            Tile::new(i + j, ((u - cu).hypot(v - cv) > s * 0.38) as i64).banded(-1.0)
        }
        5 => {
            let r2 = 2f64.sqrt() / 2.0;
            Tile::new(cell((u + v) * r2) + cell((v - u) * r2), 0)
        }
        6 => {
            let period = 2.0 * s;
            let m = u - (u / period).floor() * period;
            let shifted = v + (m - s).abs();
            Tile::new(cell(shifted), 0).phase(shifted / s)
        }
        7 => {
            let d = u.hypot(v);
            Tile::new(cell(d), 0).phase(d / s)
        }
        8 => {
            let (i, j) = (cell(u), cell(v));
            let (fu, fv) = (u / s - i as f64, v / s - j as f64);
            let turned = hash(i, j, 7, 12345) & 1 == 1;
            let d1 = if turned {
                fu.hypot(fv)
            } else {
                (1.0 - fu).hypot(fv)
            };
            let d2 = if turned {
                (1.0 - fu).hypot(1.0 - fv)
            } else {
                fu.hypot(1.0 - fv)
            };
            Tile::new(i + j, !(d1 < 0.5 || d2 < 0.5) as i64).banded(-1.0)
        }
        _ => Tile::new(cell(u), 0).phase(u / s),
    }
}

/// Die Op-Art-Muster aus Bändern, Linien oder Stücken in Kacheln.
fn band_tile(pattern: usize, u: f64, v: f64, s: f64, n: i64, stroke: f64, arm: f64) -> Tile {
    let (i, j) = ((u / s).floor() as i64, (v / s).floor() as i64);
    let x = u / s - i as f64 - 0.5;
    let y = v / s - j as f64 - 0.5;
    let nf = n as f64;
    let sq3 = 3f64.sqrt();
    match pattern {
        9 => {
            let b = (y + x.abs() + 0.5) * nf;
            let band = b.floor() as i64;
            Tile::new(i + j, odd(band))
                .banded((band as f64 / (1.5 * nf)).clamp(0.0, 1.0))
                .phase(b)
        }
        10 => {
            let a = ((u / (s / 2.0)).floor() as i64).rem_euclid(2);
            let b = ((v / (s / 2.0)).floor() as i64).rem_euclid(2);
            Tile::new(i + j, a + b).banded((a + b) as f64 / 2.0)
        }
        11 => {
            let mx = if (i + j) & 1 == 1 { -x } else { x };
            let d = mx.abs().max(y.abs()) * 2.0;
            let turn = (y.atan2(mx) + PI) / (2.0 * PI);
            let b = d * nf + turn;
            let band = b.floor() as i64;
            Tile::new(i + j, odd(band))
                .banded((band as f64 / (nf + 1.0)).clamp(0.0, 1.0))
                .phase(b)
        }
        12 | 13 => {
            let b = if pattern == 12 {
                (x.abs() + y.abs()) * nf
            } else {
                x.abs().max(y.abs()) * 2.0 * nf
            };
            let band = b.floor() as i64;
            Tile::new(i + j, odd(band))
                .banded((band as f64 / (nf - 1.0)).clamp(0.0, 1.0))
                .phase(b)
        }
        14 => {
            let th = s * sq3 / 2.0;
            let a = v / th;
            let b = (sq3 * u - v) / (2.0 * th);
            let c = (-sq3 * u - v) / (2.0 * th);
            let (fa, fb, fc) = (a - a.floor(), b - b.floor(), c - c.floor());
            let up = fa + fb + fc < 1.5;
            let edge = if up {
                fa.min(fb).min(fc)
            } else {
                (1.0 - fa).min(1.0 - fb).min(1.0 - fc)
            };
            let band = (edge * 3.0 * nf).floor() as i64;
            Tile::new(i + j, odd(band))
                .banded((band as f64 / (nf - 1.0)).clamp(0.0, 1.0))
                .phase(edge * 3.0 * nf)
        }
        15 => {
            let (q, r) = hex(u, v, s);
            let hx = s * sq3 * (q as f64 + r as f64 / 2.0);
            let hy = s * 1.5 * r as f64;
            let (lx, ly) = ((u - hx) / s, (v - hy) / s);
            let mut deg = ly.atan2(lx).to_degrees();
            if deg < 0.0 {
                deg += 360.0;
            }
            let face = if (210.0..330.0).contains(&deg) {
                0
            } else if !(90.0..330.0).contains(&deg) {
                1
            } else {
                2
            };
            let proj = match face {
                0 => lx * 0.5 + ly * sq3 / 2.0,
                1 => -lx * 0.5 + ly * sq3 / 2.0,
                _ => lx,
            };
            let line = stroke * 0.25;
            let mut outline = false;
            for a in [90.0f64, 210.0, 330.0] {
                let rad = a.to_radians();
                let along = lx * rad.cos() + ly * rad.sin();
                if along > 0.0 && (lx * rad.sin() - ly * rad.cos()).abs() < line / 2.0 {
                    outline = true;
                }
            }
            let to_border = (0..6)
                .map(|e| {
                    let rad = (e as f64 * 60.0).to_radians();
                    lx * rad.cos() + ly * rad.sin()
                })
                .fold(0.0f64, f64::max);
            if sq3 / 2.0 - to_border < line / 2.0 {
                outline = true;
            }
            let band = (proj * nf).floor() as i64;
            let t =
                Tile::new(q + 2 * r, if outline { 0 } else { odd(band) }).banded(face as f64 / 2.0);
            if outline {
                Tile { phase: 0.0, ..t }
            } else {
                t.phase(proj * nf)
            }
        }
        16 => shard(u, v, s, i, j, stroke),
        17 => {
            let top = hash(i, j, 3, 777) & 1 == 0;
            let (fu, fv) = (x + 0.5, y + 0.5);
            let wall = if top { fv < stroke } else { fu < stroke };
            Tile::new(i + j, (!wall) as i64).banded(-1.0)
        }
        _ => {
            let (q, r) = hex(u, v, s);
            let reach = (0.92 - stroke * 0.5) * arm;
            let ring: i64 = if reach + stroke < 1.0 {
                0
            } else if reach + stroke < sq3 + 0.5 {
                1
            } else {
                2
            };
            let mut nearest = f64::MAX;
            for dq in -ring..=ring {
                for dr in (-ring).max(-dq - ring)..=ring.min(-dq + ring) {
                    let cx = s * sq3 * ((q + dq) as f64 + (r + dr) as f64 / 2.0);
                    let cy = s * 1.5 * (r + dr) as f64;
                    let (lx, ly) = ((u - cx) / s, (v - cy) / s);
                    for k in 0..3 {
                        let a = PI / 2.0 + k as f64 * 2.0 * PI / 3.0;
                        let (dx, dy) = (a.cos(), a.sin());
                        let along = lx * dx + ly * dy;
                        if !(0.0..=reach).contains(&along) {
                            continue;
                        }
                        nearest = nearest.min((lx * dy - ly * dx).abs());
                    }
                }
            }
            Tile::new(q + 2 * r, (nearest >= stroke * 0.5) as i64).banded(-1.0)
        }
    }
}

/// Scherben: zufällig verschobene Gitterpunkte, jedes Quadrat entlang einer zufälligen
/// Diagonale in zwei Dreiecke geteilt; ein Streifen an den Kanten bleibt Hintergrund.
fn shard(u: f64, v: f64, s: f64, i: i64, j: i64, stroke: f64) -> Tile {
    let corner = |a: i64, b: i64| {
        let jx = (hash(a, b, 1, 99) % 1000) as f64 / 1000.0 - 0.5;
        let jy = (hash(a, b, 2, 99) % 1000) as f64 / 1000.0 - 0.5;
        ((a as f64 + jx * 0.7) * s, (b as f64 + jy * 0.7) * s)
    };
    let (a, b, c, d) = (
        corner(i, j),
        corner(i + 1, j),
        corner(i + 1, j + 1),
        corner(i, j + 1),
    );
    let tris = if hash(i, j, 5, 99) & 1 == 0 {
        [[a, b, c], [a, c, d]]
    } else {
        [[a, b, d], [b, c, d]]
    };
    let mut best = f64::MIN;
    let mut part = 0;
    for (t, tri) in tris.iter().enumerate() {
        let cx = tri.iter().map(|p| p.0).sum::<f64>() / 3.0;
        let cy = tri.iter().map(|p| p.1).sum::<f64>() / 3.0;
        let mut inside = f64::MAX;
        for e in 0..3 {
            let (x1, y1) = tri[e];
            let (x2, y2) = tri[(e + 1) % 3];
            let len = (x2 - x1).hypot(y2 - y1);
            let mut dist = ((x2 - x1) * (v - y1) - (y2 - y1) * (u - x1)) / len;
            if (x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1) < 0.0 {
                dist = -dist;
            }
            inside = inside.min(dist);
        }
        if inside > best {
            best = inside;
            part = t as i64;
        }
    }
    Tile::new(i + j + part, (best < stroke * s * 0.5) as i64).banded(-1.0)
}

fn mix(a: [f32; 4], b: [f32; 4], t: f64) -> [f32; 4] {
    std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t as f32)
}

/// Schwarz-Weiß-Vichy: kein Streifen, ein Streifen, beide.
const GINGHAM: [[f32; 4]; 3] = [[1.0; 4], [0.55, 0.55, 0.55, 1.0], [0.0, 0.0, 0.0, 1.0]];

fn render(w: u32, h: u32, depth: BitDepth, v: &Values, first: usize, with_bands: bool) -> Raster {
    // 0 Verlauf, 1 pro Band, 2 Streifenverlauf, 3 Schwarz-Weiß
    let mapping = v.choice("mapping");
    let (n, stroke, arm) = if with_bands {
        (
            v.num("bands").round() as i64,
            v.num("stroke") as f64 / 100.0,
            v.num("length") as f64 / 100.0,
        )
    } else {
        (8, 0.22, 1.0)
    };
    let s = v.num("size") as f64;
    let a = (v.num("angle") as f64).to_radians();
    let (ca, sa) = (a.cos(), a.sin());
    let pattern = first + v.choice("pattern");
    let (ox, oy) = (w as f64 / 2.0, h as f64 / 2.0);
    let (c1, c2, back) = (v.color("color1"), v.color("color2"), v.color("background"));
    let ga = (v.num("gradient_angle") as f64).to_radians();
    let (gx, gy) = (ga.cos(), ga.sin());
    let reach = ((w as f64 * gx).abs() + (h as f64 * gy).abs()).max(2.0) / 2.0;
    let samples = match v.choice("smoothing") {
        0 => 1,
        1 => 3,
        _ => 5,
    };
    let color_at = |px: f64, py: f64| -> [f32; 4] {
        let (dx, dy) = (px - ox, py - oy);
        let t = tile(
            pattern,
            dx * ca + dy * sa,
            -dx * sa + dy * ca,
            s,
            n,
            stroke,
            arm,
        );
        match mapping {
            2 => {
                if t.phase >= 0.0 {
                    mix(c1, c2, t.phase)
                } else if t.shade == 0 {
                    c1
                } else {
                    c2
                }
            }
            3 => {
                if pattern == 10 {
                    return GINGHAM[t.shade.clamp(0, 2) as usize];
                }
                let index = if t.bands { 0 } else { t.seq.rem_euclid(2) };
                if (index + t.shade) % 2 == 0 {
                    [0.0, 0.0, 0.0, 1.0]
                } else {
                    [1.0; 4]
                }
            }
            _ => {
                let shade = if t.bands {
                    t.shade
                } else {
                    (t.seq + t.shade).rem_euclid(2)
                };
                let k = if mapping == 1 && t.pos >= 0.0 {
                    t.pos
                } else {
                    ((dx * gx + dy * gy) / (2.0 * reach) + 0.5).clamp(0.0, 1.0)
                };
                let line = mix(c1, c2, k);
                match shade {
                    0 => line,
                    1 => back,
                    _ => mix(line, back, 0.5),
                }
            }
        }
    };
    let (wu, hu) = (w as usize, h as usize);
    let data = (0..wu * hu)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % wu) as f64, (i / wu) as f64);
            let mut sum = [0.0f32; 4];
            for sy in 0..samples {
                for sx in 0..samples {
                    let c = color_at(
                        x + (sx as f64 + 0.5) / samples as f64,
                        y + (sy as f64 + 0.5) / samples as f64,
                    );
                    // vormultipliziert mitteln (durchsichtige Farben)
                    sum[0] += c[0] * c[3];
                    sum[1] += c[1] * c[3];
                    sum[2] += c[2] * c[3];
                    sum[3] += c[3];
                }
            }
            if sum[3] <= 0.0 {
                [0.0; 4]
            } else {
                let k = (samples * samples) as f32;
                [
                    sum[0] / sum[3],
                    sum[1] / sum[3],
                    sum[2] / sum[3],
                    sum[3] / k,
                ]
            }
        })
        .collect();
    Px { w: wu, h: hu, data }.into_raster(depth)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Value;

    #[test]
    fn every_pattern_renders_both_shades() {
        for (g, count) in [(&ColorPattern as &dyn Generator, 9), (&Geometric, 10)] {
            for p in 0..count {
                let mut v = Values::defaults(g.params());
                v.set("pattern", Value::Choice(p));
                v.set("size", Value::Num(12.0));
                v.set("mapping", Value::Choice(3));
                let r = g.generate(64, 64, BitDepth::U8, &v);
                let mut dark = 0;
                let mut light = 0;
                for y in 0..64 {
                    for x in 0..64 {
                        let c = r.color_at(x, y)[0];
                        dark += (c < 0.2) as u32;
                        light += (c > 0.8) as u32;
                    }
                }
                assert!(dark > 20 && light > 20, "{} {p}: {dark} {light}", g.name());
            }
        }
    }

    #[test]
    fn gradient_runs_between_the_colors() {
        let mut v = Values::defaults(ColorPattern.params());
        v.set("gradient_angle", Value::Num(0.0));
        v.set("pattern", Value::Choice(1));
        v.set("background", Value::Color([0.078, 0.071, 0.353, 1.0]));
        let r = ColorPattern.generate(100, 20, BitDepth::U8, &v);
        let left = r.color_at(2, 2);
        let right = r.color_at(97, 2);
        assert!(right[1] > left[1] || r.color_at(97, 19)[1] > left[1]);
    }
}
