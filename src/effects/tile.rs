//! Geometrie aus GlitchR: Raster aus Kopien (Grid), Verschieben mit Wiederholung (Shift),
//! Kacheln – nahtlos oder stochastisch (Tiling) – und Transformieren (Transform).
//!
//! Wie die Verzerrungen lesen sie das Bild an beliebigen Stellen und rechnen daher immer
//! die ganze Leinwand ([`WHOLE`]).

use std::sync::LazyLock;

use rayon::prelude::*;

use super::warp::{edge_of, resample, Edge, Img, EDGES};
use super::{At, Effect, WHOLE};
use crate::noise::Noise;
use crate::params::{Param, Values};
use crate::raster::Raster;
use crate::rng;

fn variation() -> Param {
    Param::slider("variation", "Variation", 0.0, 100.0, 0.0).tip("Another random arrangement")
}

// --- Grid ---------------------------------------------------------------------------------

/// Wiederholt das ganze Bild in einem Raster aus Spalten und Zeilen.
pub struct Grid;

static GRID_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("columns", "Columns", 1.0, 64.0, 3.0),
        Param::slider("rows", "Rows", 1.0, 64.0, 3.0),
        Param::choice("fit", "Fit", &["Stretch", "Fit whole picture", "Fill cell"], 0)
            .tip("How the picture goes into a cell: distorted, whole with empty bands, or cut to fill"),
        Param::slider("gap", "Gap", 0.0, 500.0, 0.0)
            .unit(" px")
            .tip("Space between the cells"),
        Param::choice("gap_fill", "Gaps", &["Transparent", "Color"], 0)
            .tip("What is in the gaps and empty bands"),
        Param::color("gap_color", "Gap color", [0.0, 0.0, 0.0, 1.0]),
        Param::slider("row_offset", "Row offset", -100.0, 100.0, 0.0)
            .unit(" %")
            .decimals(2)
            .tip("Every second row shifted by part of a cell, like bricks"),
        Param::slider("column_offset", "Column offset", -100.0, 100.0, 0.0)
            .unit(" %")
            .decimals(2)
            .tip("Every second column shifted by part of a cell"),
        Param::slider("shift_x", "Shift X", -5000.0, 5000.0, 0.0)
            .unit(" px")
            .decimals(1)
            .tip("Moves the whole grid; it repeats at the edge"),
        Param::slider("shift_y", "Shift Y", -5000.0, 5000.0, 0.0)
            .unit(" px")
            .decimals(1),
        Param::choice(
            "mirror",
            "Mirror",
            &["None", "Every second column", "Every second row", "Both"],
            0,
        )
        .tip("Mirrors every second copy, so neighbours meet seamlessly"),
        Param::toggle("random_mirror", "Random mirror", false)
            .tip("Mirrors copies at random, horizontally and vertically"),
        Param::slider("grid_rotation", "Grid rotation", -180.0, 180.0, 0.0)
            .unit("°")
            .decimals(2)
            .tip("Turns the whole grid around the middle of the canvas"),
        Param::slider("tile_rotation", "Copy rotation", -180.0, 180.0, 0.0)
            .unit("°")
            .decimals(2)
            .tip("Turns every copy inside its cell"),
        Param::choice(
            "rotation_pattern",
            "Per copy",
            &[
                "All the same",
                "Alternating",
                "Increasing",
                "Random",
                "Random 90° steps",
            ],
            0,
        )
        .tip("All the same angle; alternating left and right like a checkerboard; growing from copy to copy; a random angle up to the copy rotation; or the copy rotation plus random quarter turns"),
        Param::slider("tile_scale", "Copy scale", 10.0, 400.0, 100.0)
            .unit(" %")
            .decimals(2)
            .tip("Size of the copy in its cell; above 100 % it is cut at the cell, e.g. to fill the corners of turned copies"),
        variation(),
    ]
});

/// `src` um den ganzen Faktor `k` verkleinert: je k×k Pixel gemittelt.
fn shrink(src: &Img, k: usize) -> Img {
    let (sw, sh) = ((src.w / k).max(1), (src.h / k).max(1));
    let data = (0..sw * sh)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % sw, i / sw);
            let mut s = [0.0f32; 4];
            let mut n = 0.0f32;
            for yy in y * k..((y + 1) * k).min(src.h) {
                for xx in x * k..((x + 1) * k).min(src.w) {
                    let c = src.data[yy * src.w + xx];
                    for ch in 0..4 {
                        s[ch] += c[ch];
                    }
                    n += 1.0;
                }
            }
            s.map(|v| v / n.max(1.0))
        })
        .collect();
    Img { w: sw, h: sh, data }
}

impl Effect for Grid {
    fn id(&self) -> &'static str {
        "grid"
    }
    fn name(&self) -> &'static str {
        "Grid"
    }
    fn params(&self) -> &'static [Param] {
        &GRID_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let img = Img::of(src);
        let (w, h) = (img.w as f64, img.h as f64);
        let num = |k: &str| v.num(k) as f64;
        let cols = num("columns").round().max(1.0) as i64;
        let rows = num("rows").round().max(1.0) as i64;
        let (cell_w, cell_h) = (w / cols as f64, h / rows as f64);
        let gap = num("gap");
        let (cw, ch) = (cell_w - gap, cell_h - gap);
        let empty = if v.choice("gap_fill") == 1 {
            let c = v.color("gap_color");
            [c[0], c[1], c[2], 1.0]
        } else {
            [0.0; 4]
        };
        if cw < 0.5 || ch < 0.5 {
            return Img {
                w: img.w,
                h: img.h,
                data: vec![empty; img.w * img.h],
            }
            .into_raster(src.depth());
        }
        // Bildpixel je Zellenpixel, je nach Einpassung
        let (stretch_x, stretch_y) = (w / cw, h / ch);
        let (scale_x, scale_y) = match v.choice("fit") {
            1 => (stretch_x.max(stretch_y), stretch_x.max(stretch_y)),
            2 => (stretch_x.min(stretch_y), stretch_x.min(stretch_y)),
            _ => (stretch_x, stretch_y),
        };
        // vorab um ganze Stufen verkleinert, damit kleine Kopien gemittelt statt flimmernd sind
        let tile_scale = num("tile_scale").max(1.0) / 100.0;
        let k = ((scale_x.min(scale_y) / tile_scale).floor() as usize).max(1);
        let small = if k > 1 { shrink(&img, k) } else { img };

        let row_offset = num("row_offset") / 100.0 * cell_w;
        let column_offset = num("column_offset") / 100.0 * cell_h;
        let (shift_x, shift_y) = (num("shift_x"), num("shift_y"));
        let mirror = v.choice("mirror");
        let random_mirror = v.bool("random_mirror");
        let (grid_sin, grid_cos) = num("grid_rotation").to_radians().sin_cos();
        let tile_rot = num("tile_rotation");
        let pattern = v.choice("rotation_pattern");
        let seed = v.num("variation") as u64;
        let cell_of =
            |col: i64, row: i64| (col.rem_euclid(cols) as u32, row.rem_euclid(rows) as u32);

        let angle_of = |col: i64, row: i64| {
            let (c, r) = cell_of(col, row);
            let degrees = match pattern {
                1 => {
                    if (col + row).rem_euclid(2) == 0 {
                        tile_rot
                    } else {
                        -tile_rot
                    }
                }
                2 => tile_rot * (c as f64 + r as f64 * cols as f64),
                3 => tile_rot * (rng::unit(seed + 1, c, r) as f64 * 2.0 - 1.0),
                4 => tile_rot + 90.0 * ((rng::hash3(seed + 1, c, r) >> 4) & 3) as f64,
                _ => tile_rot,
            };
            degrees.to_radians()
        };

        let (out_w, out_h) = (w as usize, h as usize);
        resample(out_w, out_h, 1, |x, y| {
            // um die Mitte der Leinwand zurückgedreht, dann verschoben
            let (px, py) = (x - w / 2.0, y - h / 2.0);
            let mut gx = px * grid_cos + py * grid_sin + w / 2.0 - shift_x;
            let mut gy = -px * grid_sin + py * grid_cos + h / 2.0 - shift_y;
            let row = (gy / cell_h).floor() as i64;
            if row.rem_euclid(2) == 1 {
                gx -= row_offset;
            }
            let col = (gx / cell_w).floor() as i64;
            if col.rem_euclid(2) == 1 {
                gy -= column_offset;
            }
            let row = (gy / cell_h).floor() as i64;
            // Stelle innerhalb der Bildfläche der Zelle
            let u = gx - col as f64 * cell_w - gap / 2.0;
            let t = gy - row as f64 * cell_h - gap / 2.0;
            if u < 0.0 || u >= cw || t < 0.0 || t >= ch {
                return empty;
            }
            let mut flip_x = (mirror == 1 || mirror == 3) && col.rem_euclid(2) == 1;
            let mut flip_y = (mirror == 2 || mirror == 3) && row.rem_euclid(2) == 1;
            if random_mirror {
                let (c, r) = cell_of(col, row);
                let bits = rng::hash3(seed, c, r);
                flip_x ^= bits & 1 == 1;
                flip_y ^= bits & 2 == 2;
            }
            // von der Zellenmitte aus: zurückgedreht, skaliert, gespiegelt
            let (sa, ca) = angle_of(col, row).sin_cos();
            let (du, dt) = (u - cw / 2.0, t - ch / 2.0);
            let mut ru = (du * ca + dt * sa) / tile_scale;
            let mut rt = (-du * sa + dt * ca) / tile_scale;
            if flip_x {
                ru = -ru;
            }
            if flip_y {
                rt = -rt;
            }
            let sx = ru * scale_x + w / 2.0;
            let sy = rt * scale_y + h / 2.0;
            if sx < 0.0 || sx >= w || sy < 0.0 || sy >= h {
                return empty;
            }
            small.bilinear(
                sx * small.w as f64 / w,
                sy * small.h as f64 / h,
                Edge::Clamp,
            )
        })
        .into_raster(src.depth())
    }
}

// --- Shift --------------------------------------------------------------------------------

/// Verschiebt das Bild (auch um Bruchteile eines Pixels), am Rand wiederholt, und spiegelt es.
pub struct Shift;

static SHIFT_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("shift_x", "Shift X", -3000.0, 3000.0, 100.0)
            .unit(" px")
            .decimals(2)
            .tip("The picture repeats at the edge"),
        Param::slider("shift_y", "Shift Y", -3000.0, 3000.0, 0.0)
            .unit(" px")
            .decimals(2)
            .tip("The picture repeats at the edge"),
        Param::toggle("flip_x", "Mirror X", false).tip("Swap left and right"),
        Param::toggle("flip_y", "Mirror Y", false).tip("Swap top and bottom"),
    ]
});

impl Effect for Shift {
    fn id(&self) -> &'static str {
        "shift"
    }
    fn name(&self) -> &'static str {
        "Shift"
    }
    fn params(&self) -> &'static [Param] {
        &SHIFT_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let img = Img::of(src);
        let (sx, sy) = (v.num("shift_x") as f64, v.num("shift_y") as f64);
        let (flip_x, flip_y) = (v.bool("flip_x"), v.bool("flip_y"));
        let (w, h) = (img.w as f64, img.h as f64);
        // erst gespiegelt, dann verschoben – zwischen den Pixeln gemischt
        resample(img.w, img.h, 1, |x, y| {
            let (mut qx, mut qy) = (x - sx, y - sy);
            if flip_x {
                qx = w - qx.rem_euclid(w);
            }
            if flip_y {
                qy = h - qy.rem_euclid(h);
            }
            img.bilinear(qx, qy, Edge::Wrap)
        })
        .into_raster(src.depth())
    }
}

// --- Tiling -------------------------------------------------------------------------------

/// Das Bild als Kacheln: nahtlos durch Überblenden der Ränder, stochastisch durch zufällig
/// verschobene (und gedrehte) Stücke, die so gemischt werden, dass der Kontrast bleibt.
pub struct Tiling;

static TILING_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("repeats", "Repeats", 1.0, 32.0, 3.0)
            .tip("How many times the picture repeats across the width; its proportions stay"),
        Param::toggle("seamless", "Seamless", true)
            .tip("Hides the picture's own edges: towards them it cross-fades into a copy shifted by half a picture"),
        Param::toggle("stochastic", "Stochastic", true)
            .tip("Breaks up the repetition: randomly shifted parts of the picture blended into each other (Variation = another arrangement)"),
        Param::slider("cells", "Cells", 1.0, 8.0, 2.0)
            .tip("Random patches per repeat of the picture: more = mixed in smaller pieces"),
        Param::slider("rotation", "Random rotation", 0.0, 180.0, 0.0)
            .unit("°")
            .decimals(2)
            .tip("Each patch is turned by a random angle up to ± this much; 180° = any direction"),
        Param::slider("blend", "Transition width", 1.0, 50.0, 25.0)
            .unit(" %")
            .tip("Width of the transitions: small = hard borders, large = softly blended"),
        Param::slider("blend_noise", "Transition noise", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("Makes the transitions irregular, so even narrow ones look natural"),
        Param::slider("even_light", "Even out brightness", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("Evens out bright and dark areas (light falloff in a photo), fine structure stays"),
        Param::slider("even_color", "Even out color", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("Removes large color casts, brightness and fine structure stay"),
        Param::slider("even_size", "Area size", 3.0, 50.0, 12.0)
            .unit(" %")
            .decimals(2)
            .tip("Size of the evened-out areas, of the picture: small = also smaller patches, large = only gradients"),
        variation(),
    ]
});

/// Das Bild mit seinen halbierten Stufen, damit es ohne Flimmern in viele Kacheln schrumpft.
struct Mipmap {
    levels: Vec<Img>,
    width: f64,
    aspect: f64,
    mean: [f32; 4],
}

impl Mipmap {
    fn new(src: Img) -> Self {
        let (width, aspect) = (src.w as f64, src.w as f64 / src.h as f64);
        let mut levels = vec![src];
        loop {
            let l = levels.last().expect("mindestens eine Stufe");
            if l.w <= 1 && l.h <= 1 {
                break;
            }
            let (w, h) = ((l.w / 2).max(1), (l.h / 2).max(1));
            let data = (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let mut s = [0.0f32; 4];
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let c =
                                l.data[(y * 2 + dy).min(l.h - 1) * l.w + (x * 2 + dx).min(l.w - 1)];
                            for ch in 0..4 {
                                s[ch] += c[ch] / 4.0;
                            }
                        }
                    }
                    s
                })
                .collect();
            levels.push(Img { w, h, data });
        }
        let mean = levels.last().expect("mindestens eine Stufe").data[0];
        Self {
            levels,
            width,
            aspect,
            mean,
        }
    }

    /// Bilinear bei (x, y), das Bild wiederholt sich alle 1; `footprint`: wie viele Bildpixel
    /// ein Ausgabepixel deckt. `clamp`: der Filter endet an den Bildrändern.
    fn sample(&self, x: f64, y: f64, footprint: f64, clamp: bool) -> [f32; 4] {
        let index = if footprint <= 1.0 {
            0
        } else {
            (footprint.log2() as usize).min(self.levels.len() - 1)
        };
        let l = &self.levels[index];
        let (x, y) = if clamp {
            (x - x.floor(), y - y.floor())
        } else {
            (x, y)
        };
        let edge = if clamp { Edge::Clamp } else { Edge::Wrap };
        l.bilinear(x * l.w as f64, y * l.h as f64, edge)
    }
}

fn smooth(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

fn luminance(c: [f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

impl Effect for Tiling {
    fn id(&self) -> &'static str {
        "tiling"
    }
    fn name(&self) -> &'static str {
        "Tiling"
    }
    fn params(&self) -> &'static [Param] {
        &TILING_PARAMS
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
        let image = Mipmap::new(img);
        let num = |k: &str| v.num(k) as f64;
        // Kachelgröße in Ausgabepixeln, Seitenverhältnis des Bildes
        let tile_w = w as f64 / num("repeats").round().max(1.0);
        let tile_h = tile_w / image.aspect;
        let footprint = image.width / tile_w;
        let seamless = v.bool("seamless");
        let stochastic = v.bool("stochastic");
        let cells = num("cells").round().max(1.0);
        let rotation = num("rotation");
        let blend = (num("blend") / 100.0).clamp(0.01, 0.5);
        let blend_noise = num("blend_noise") / 100.0;
        let even_light = v.num("even_light") / 100.0;
        let even_color = v.num("even_color") / 100.0;
        let even_size = (num("even_size") / 100.0).clamp(0.03, 0.5);
        let evening = even_light > 0.0 || even_color > 0.0;
        let seed = v.num("variation") as u64;
        let hash01 = |x: i64, y: i64, k: u64| rng::unit(seed ^ k, x as u32, y as u32) as f64;
        let noise = Noise::new(seed + 401);
        let fbm01 = |x: f64, y: f64| (noise.fbm(x, y, 3) * 0.5 + 0.5).clamp(0.0, 1.0);
        let mean = image.mean;
        let mean_luma = luminance(mean);

        // großflächige Helligkeits- und Farbunterschiede ausgeglichen, feine Struktur bleibt
        let evened = |x: f64, y: f64| {
            let mut out = image.sample(x, y, footprint, false);
            if !evening {
                return out;
            }
            let blur = image.sample(x, y, footprint.max(image.width * even_size), true);
            let blur_luma = luminance(blur);
            if even_color > 0.0 {
                for c in 0..3 {
                    out[c] += even_color * ((mean[c] - mean_luma) - (blur[c] - blur_luma));
                }
            }
            if even_light > 0.0 {
                let f = 1.0 + even_light * (mean_luma / blur_luma.max(0.02) - 1.0);
                for c in &mut out[..3] {
                    *c *= f;
                }
            }
            for c in &mut out[..3] {
                *c = c.clamp(0.0, 1.0);
            }
            out
        };

        // nahtlos, auch wenn das Bild es nicht ist: zum Rand hin in eine um ein halbes Bild
        // verschobene Kopie überblendet, deren Naht in der Mitte liegt
        let tileable = |x: f64, y: f64| {
            if !seamless {
                return evened(x, y);
            }
            let (fx, fy) = (x - x.floor(), y - y.floor());
            let shift = if blend_noise > 0.0 {
                (0.5 - blend)
                    * blend_noise
                    * fbm01(fx * 6.0 + x.floor() * 13.1, fy * 6.0 + y.floor() * 7.7)
            } else {
                0.0
            };
            let wx = smooth(((fx.min(1.0 - fx) - shift) / blend).clamp(0.0, 1.0));
            let wy = smooth(((fy.min(1.0 - fy) - shift) / blend).clamp(0.0, 1.0));
            let mut out = [0.0f32; 4];
            for sx in 0..2 {
                for sy in 0..2 {
                    let wgt =
                        if sx == 0 { wx } else { 1.0 - wx } * if sy == 0 { wy } else { 1.0 - wy };
                    if wgt <= 0.0 {
                        continue;
                    }
                    let c = evened(fx + sx as f64 * 0.5, fy + sy as f64 * 0.5);
                    for ch in 0..4 {
                        out[ch] += wgt as f32 * c[ch];
                    }
                }
            }
            out
        };

        let sharpness = (1.0 / blend).clamp(2.0, 64.0);
        resample(w, h, 1, |px, py| {
            let (x, y) = (px / tile_w, py / tile_h);
            if !stochastic {
                return tileable(x, y);
            }
            // ein Dreiecksgitter: jedes Quadrat zweigeteilt, das Pixel mischt die drei Ecken
            let (gx, gy) = (x * cells, y * cells);
            let (i, j) = (gx.floor() as i64, gy.floor() as i64);
            let (fx, fy) = (gx - i as f64, gy - j as f64);
            let lower = fx + fy < 1.0;
            let ac = if lower { 0 } else { 1 };
            let corners = [
                (
                    i + ac,
                    j + ac,
                    if lower { 1.0 - fx - fy } else { fx + fy - 1.0 },
                ),
                (i + 1, j, if lower { fx } else { 1.0 - fy }),
                (i, j + 1, if lower { fy } else { 1.0 - fx }),
            ];
            let mut color = [0.0f32; 4];
            let mut squares = 0.0f64;
            for (ci, cj, w_in) in corners {
                if w_in <= 0.0 {
                    continue;
                }
                let mut weight = w_in;
                // Rauschen je Ecke: die Grenzen zwischen den Stücken wandern
                if blend_noise > 0.0 {
                    weight *= (blend_noise
                        * 4.0
                        * (fbm01(gx * 2.0 + hash01(ci, cj, 303) * 50.0, gy * 2.0) - 0.5))
                        .exp();
                }
                let sharp = weight.powf(sharpness);
                if sharp <= 0.0 {
                    continue;
                }
                let (mut sx, mut sy) = (x, y);
                if rotation > 0.0 {
                    // das Stück um seine Ecke gedreht, in den Proportionen des Bildes
                    let (cx, cy) = (ci as f64 / cells, cj as f64 / cells);
                    let turn = ((hash01(ci, cj, 304) * 2.0 - 1.0) * rotation).to_radians();
                    let (s, c) = turn.sin_cos();
                    let (dx, dy) = ((x - cx) * image.aspect, y - cy);
                    sx = cx + (dx * c - dy * s) / image.aspect;
                    sy = cy + (dx * s + dy * c);
                }
                let t = tileable(sx + hash01(ci, cj, 301), sy + hash01(ci, cj, 302));
                for ch in 0..4 {
                    color[ch] += sharp as f32 * (t[ch] - mean[ch]);
                }
                squares += sharp * sharp;
            }
            // die Abweichungen vom Mittel so skaliert, dass der Kontrast bleibt
            let scale = (1.0 / squares.max(1e-12).sqrt()) as f32;
            let a = (mean[3] + color[3] * scale).clamp(0.0, 1.0);
            std::array::from_fn(|ch| {
                if ch == 3 {
                    a
                } else {
                    (mean[ch] + color[ch] * scale).clamp(0.0, a)
                }
            })
        })
        .into_raster(src.depth())
    }
}

// --- Transform ----------------------------------------------------------------------------

/// Verschiebt, skaliert, schert, dreht und spiegelt das Bild um eine Mitte.
pub struct Transform;

static TRANSFORM_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let pct = |key, label, min, max, default| {
        Param::slider(key, label, min, max, default)
            .unit(" %")
            .decimals(1)
    };
    let deg = |key, label, max: f32| {
        Param::slider(key, label, -max, max, 0.0)
            .unit("°")
            .decimals(2)
    };
    vec![
        Param::slider("offset_x", "Shift X", -5000.0, 5000.0, 0.0)
            .unit(" px")
            .decimals(1),
        Param::slider("offset_y", "Shift Y", -5000.0, 5000.0, 0.0)
            .unit(" px")
            .decimals(1),
        pct("scale", "Scale", 1.0, 1000.0, 100.0).logarithmic(),
        pct("stretch_x", "Stretch X", 1.0, 1000.0, 100.0)
            .logarithmic()
            .tip("Additionally scale only in X"),
        pct("stretch_y", "Stretch Y", 1.0, 1000.0, 100.0)
            .logarithmic()
            .tip("Additionally scale only in Y"),
        deg("shear_x", "Shear X", 85.0)
            .tip("Slants the picture sideways: the top and bottom shift against each other"),
        deg("shear_y", "Shear Y", 85.0)
            .tip("Slants the picture up and down: the left and right shift against each other"),
        deg("rotation", "Rotation", 180.0),
        pct("center_x", "Center X", -100.0, 200.0, 50.0)
            .tip("Scaling and rotation happen around this point"),
        pct("center_y", "Center Y", -100.0, 200.0, 50.0),
        Param::toggle("mirror_x", "Mirror X", false).tip("Swap left and right"),
        Param::toggle("mirror_y", "Mirror Y", false).tip("Swap top and bottom"),
        Param::choice("edge", "Edge", EDGES, 0).tip("What comes in from outside the picture"),
        Param::toggle("smooth", "Smooth", true)
            .tip("Off: hard pixels (nearest neighbor) instead of smooth interpolation"),
    ]
});

impl Effect for Transform {
    fn id(&self) -> &'static str {
        "transform"
    }
    fn name(&self) -> &'static str {
        "Transform"
    }
    fn params(&self) -> &'static [Param] {
        &TRANSFORM_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let num = |k: &str| v.num(k) as f64;
        let scale = num("scale") / 100.0;
        let scale_x = scale * num("stretch_x") / 100.0;
        let scale_y = scale * num("stretch_y") / 100.0;
        let (mirror_x, mirror_y) = (v.bool("mirror_x"), v.bool("mirror_y"));
        let (ox, oy) = (num("offset_x"), num("offset_y"));
        let (rot, shx, shy) = (num("rotation"), num("shear_x"), num("shear_y"));
        if ox == 0.0
            && oy == 0.0
            && scale_x == 1.0
            && scale_y == 1.0
            && rot == 0.0
            && shx == 0.0
            && shy == 0.0
            && !mirror_x
            && !mirror_y
        {
            return src.clone();
        }
        let img = Img::of(src);
        let (w, h) = (img.w as f64, img.h as f64);
        let (cx, cy) = (w * num("center_x") / 100.0, h * num("center_y") / 100.0);
        let (sa, ca) = rot.to_radians().sin_cos();
        // zurück von der Ausgabe ins Bild: Verschiebung, Drehung, Scherung, Skalierung, Spiegelung
        let sx = if mirror_x { -1.0 } else { 1.0 } * scale_x.max(1e-6);
        let sy = if mirror_y { -1.0 } else { 1.0 } * scale_y.max(1e-6);
        let (kx, ky) = (shx.to_radians().tan(), shy.to_radians().tan());
        let det = 1.0 - kx * ky;
        let det = if det.abs() < 1e-3 {
            1e-3f64.copysign(det)
        } else {
            det
        };
        let edge = edge_of(v.choice("edge"));
        let smooth = v.bool("smooth");
        resample(img.w, img.h, 1, |x, y| {
            let (dx, dy) = (x - cx - ox, y - cy - oy);
            let rx = dx * ca + dy * sa;
            let ry = -dx * sa + dy * ca;
            let qx = cx + (rx - kx * ry) / det / sx;
            let qy = cy + (ry - ky * rx) / det / sy;
            if smooth {
                img.bilinear(qx, qy, edge)
            } else {
                img.nearest(qx, qy, edge)
            }
        })
        .into_raster(src.depth())
    }
}

#[cfg(test)]
mod tests {
    use super::super::warp::tests::{changed, test_image, Case};
    use super::*;
    use crate::params::Value;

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
    fn every_tiling_effect_changes_the_picture() {
        let cases: [Case; 4] = [
            (&Grid, vec![]),
            (&Shift, vec![("shift_x", Value::Num(10.0))]),
            (&Tiling, vec![]),
            (&Transform, vec![("rotation", Value::Num(30.0))]),
        ];
        for (e, set) in cases {
            let (src, out) = run(e, &set);
            assert!(changed(&src, &out) > 50, "{} changes nothing", e.name());
        }
    }

    #[test]
    fn shift_by_half_swaps_the_halves() {
        let (src, out) = run(&Shift, &[("shift_x", Value::Num(32.0))]);
        assert!(out.color_at(5, 5)[2] > 0.5, "blue now left");
        assert!(out.color_at(40, 5)[0] > 0.5, "red now right");
        // ganz herum: wieder gleich
        let (_, round) = run(&Shift, &[("shift_x", Value::Num(64.0))]);
        assert!(round.region_eq(&src, 0, 0, 64, 48));
    }

    #[test]
    fn mirrored_shift_swaps_sides() {
        let (_, out) = run(
            &Shift,
            &[("shift_x", Value::Num(0.0)), ("flip_x", Value::Bool(true))],
        );
        assert!(out.color_at(2, 5)[2] > 0.5 && out.color_at(60, 5)[0] > 0.5);
    }

    #[test]
    fn transform_mirror_and_transparent_edge() {
        let (_, out) = run(&Transform, &[("mirror_x", Value::Bool(true))]);
        assert!(out.color_at(2, 5)[2] > 0.5, "mirrored");
        let (_, small) = run(&Transform, &[("scale", Value::Num(50.0))]);
        assert_eq!(small.color_at(1, 1)[3], 0.0, "transparent outside");
        assert!(small.color_at(32, 24)[3] > 0.99);
    }

    #[test]
    fn grid_two_columns_show_the_picture_twice() {
        let (_, out) = run(
            &Grid,
            &[("columns", Value::Num(2.0)), ("rows", Value::Num(1.0))],
        );
        // jede Hälfte: links rot, rechts blau
        assert!(out.color_at(4, 10)[0] > 0.5 && out.color_at(28, 10)[2] > 0.5);
        assert!(out.color_at(36, 10)[0] > 0.5 && out.color_at(60, 10)[2] > 0.5);
    }

    #[test]
    fn tiling_keeps_the_average_color() {
        let (src, out) = run(&Tiling, &[]);
        let avg = |r: &Raster| {
            let mut s = 0.0;
            for i in 0..64 * 48 {
                s += r.color_at(i % 64, i / 64)[0];
            }
            s / (64.0 * 48.0)
        };
        assert!(
            (avg(&src) - avg(&out)).abs() < 0.08,
            "{} vs {}",
            avg(&src),
            avg(&out)
        );
    }
}
