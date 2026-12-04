//! Keys aus GlitchR: Teile des Bildes transparent machen – nach Helligkeit (Luma Key), nach
//! einer Farbe wie bei einem Green Screen (Color Key) oder nach einer einfachen Bildanalyse,
//! die Motiv, Hintergrund, Himmel oder Nahes findet (Find Key). Alle teilen die Matte-
//! Einstellungen: Kante weichzeichnen, Choke (Kante hinein- oder herausschieben), umkehren und
//! die Matte selbst zeigen.
//!
//! Die Analyse von Find Key ist kein gelerntes Modell, sondern Hinweise, die für die meisten
//! Fotos passen: Das Bild wird in Flächen zerlegt; der Hintergrund breitet sich vom Rand in
//! ähnlich gefärbte Nachbarflächen aus, die übrigen Flächen werden nach Farbe gegenüber dem
//! Rand, Detail, geschätzter Nähe (Z-Map) und Randberührung beurteilt. Himmel: helle,
//! bläuliche oder graue, ruhige, ferne Flächen, die mit der Oberkante verbunden sind.

use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, LazyLock, Mutex};

use rayon::prelude::*;

use super::depth::{estimate, zmap_params};
use super::pixels::{dominant_colors, gauss, gauss_margin, luma, Px};
use super::{At, Effect, WHOLE};
use crate::params::{Param, Values};
use crate::raster::Raster;

// --- Matte --------------------------------------------------------------------------------

fn matte_params() -> Vec<Param> {
    vec![
        Param::slider("edge_blur", "Edge blur", 0.0, 20.0, 0.0)
            .unit(" px")
            .decimals(2)
            .tip("Softens the key's edge"),
        Param::slider("choke", "Choke", -50.0, 50.0, 0.0)
            .unit(" px")
            .decimals(2)
            .tip("Positive: the kept part shrinks by that much · negative: it grows"),
        Param::toggle("invert_key", "Invert", false)
            .tip("Keeps what would be keyed out, and keys out the rest"),
        Param::toggle("matte", "Show matte", false)
            .tip("Shows the key itself: white stays, black is keyed out"),
    ]
}

fn matte_margin(v: &Values) -> u32 {
    gauss_margin(v.num("choke").abs() as f64 * 1.5)
        + gauss_margin(v.num("edge_blur") as f64 / 2.0)
        + 1
}

fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    if e1 <= e0 {
        return if x >= e0 { 1.0 } else { 0.0 };
    }
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `keep` (wie viel von jedem Pixel bleibt, 0..1) geformt und angewendet oder gezeigt.
fn apply_matte(mut px: Px, mut keep: Vec<f32>, v: &Values) -> Px {
    let (w, h) = (px.w, px.h);
    if v.bool("invert_key") {
        keep.iter_mut().for_each(|k| *k = 1.0 - *k);
    }
    // Choke: weichgezeichnet, dann über oder unter der Mitte geschnitten – die Kante wandert
    let choke = v.num("choke") as f64;
    if choke.abs() >= 0.5 {
        let b = gauss(&keep, w, h, choke.abs() * 1.5);
        let t = 0.5 + if choke > 0.0 { 0.248 } else { -0.248 };
        keep = b.iter().map(|&x| smooth(t - 0.08, t + 0.08, x)).collect();
    }
    let keep = gauss(&keep, w, h, v.num("edge_blur") as f64 / 2.0);
    let show = v.bool("matte");
    px.data.par_iter_mut().zip(keep).for_each(|(c, k)| {
        let k = k.clamp(0.0, 1.0);
        if show {
            let g = k * c[3];
            *c = [g, g, g, 1.0];
        } else {
            c[3] *= k;
        }
    });
    px
}

// --- Luma Key -----------------------------------------------------------------------------

/// Macht die dunklen oder hellen Teile des Bildes transparent.
pub struct LumaKey;

static LUMA_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let mut p = vec![
        Param::choice("key_out", "Key out", &["Dark", "Bright"], 0)
            .tip("Which parts become transparent"),
        Param::slider("threshold", "Threshold", 0.0, 100.0, 25.0)
            .unit(" %")
            .tip("Brightness where it turns"),
        Param::slider("softness", "Softness", 0.0, 100.0, 10.0)
            .unit(" %")
            .tip("How gradually: 0 = a hard cut"),
    ];
    p.extend(matte_params());
    p
});

impl Effect for LumaKey {
    fn id(&self) -> &'static str {
        "luma_key"
    }
    fn name(&self) -> &'static str {
        "Luma Key"
    }
    fn params(&self) -> &'static [Param] {
        &LUMA_PARAMS
    }
    fn margin(&self, v: &Values) -> u32 {
        matte_margin(v)
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let px = Px::of(src);
        let t = v.num("threshold") / 100.0;
        let soft = v.num("softness") / 100.0;
        let bright = v.choice("key_out") == 1;
        let keep = px
            .data
            .par_iter()
            .map(|&c| {
                let dark = smooth(t - soft / 2.0, t + soft / 2.0, luma(c));
                if bright {
                    1.0 - dark
                } else {
                    dark
                }
            })
            .collect();
        apply_matte(px, keep, v).into_raster(src.depth())
    }
}

// --- Color Key ----------------------------------------------------------------------------

/// Macht eine Farbe transparent (Green Screen) – mit Toleranz, Weichheit und Spill-Unterdrückung.
pub struct ColorKey;

static COLOR_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let mut p = vec![
        Param::color("key_color", "Key color", [0.0, 1.0, 0.0, 1.0]),
        Param::slider("tolerance", "Tolerance", 0.0, 100.0, 25.0)
            .unit(" %")
            .tip("How far a color may be from the key color and still go"),
        Param::slider("softness", "Softness", 0.0, 100.0, 10.0)
            .unit(" %")
            .tip("How gradually: 0 = a hard cut"),
        Param::slider("luma_weight", "Brightness weight", 0.0, 100.0, 30.0)
            .unit(" %")
            .tip(
                "How much brightness counts: low = shadows and highlights of the key color go too",
            ),
        Param::slider("spill", "Spill suppression", 0.0, 100.0, 50.0)
            .unit(" %")
            .tip("Takes the key color's tint out of what stays (green fringes on hair)"),
    ];
    p.extend(matte_params());
    p
});

/// Helligkeit und zwei Farbdifferenzen (YCbCr), Werte wie 0..255.
fn ycc(r: f32, g: f32, b: f32) -> [f32; 3] {
    [
        0.299 * r + 0.587 * g + 0.114 * b,
        -0.1687 * r - 0.3313 * g + 0.5 * b,
        0.5 * r - 0.4187 * g - 0.0813 * b,
    ]
}

impl Effect for ColorKey {
    fn id(&self) -> &'static str {
        "color_key"
    }
    fn name(&self) -> &'static str {
        "Color Key"
    }
    fn params(&self) -> &'static [Param] {
        &COLOR_PARAMS
    }
    fn margin(&self, v: &Values) -> u32 {
        matte_margin(v)
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let mut px = Px::of(src);
        let key = v.color("key_color").map(|c| c.clamp(0.0, 1.0) * 255.0);
        let tol = v.num("tolerance") / 100.0;
        let soft = v.num("softness") / 100.0;
        let lw = v.num("luma_weight") / 100.0;
        let spill = v.num("spill") / 100.0;
        let k = ycc(key[0], key[1], key[2]);
        let strongest = key[0].max(key[1]).max(key[2]) - 8.0;
        // der Farbanteil des Keys: dorthin zeigt Spill
        let key_chroma = (k[1] * k[1] + k[2] * k[2]).sqrt().max(1.0);
        let keep = px
            .data
            .par_iter_mut()
            .map(|c| {
                let [r, g, b] = [c[0], c[1], c[2]].map(|v| v.clamp(0.0, 1.0) * 255.0);
                let p = ycc(r, g, b);
                let dy = (p[0] - k[0]) * lw;
                let d = (dy * dy + (p[1] - k[1]).powi(2) + (p[2] - k[2]).powi(2)).sqrt() / 255.0;
                let keep = smooth(tol * 0.6, tol * 0.6 + soft * 0.6 + 1e-4, d);
                if spill > 0.0 {
                    // so viel vom Farbton des Pixels in Richtung des Keys zeigt, so viel wird grau
                    let along = (p[1] * k[1] + p[2] * k[2]) / key_chroma;
                    let s = (along / key_chroma).clamp(0.0, 1.0) * spill;
                    if s > 0.0 {
                        // die starken Kanäle des Keys auf die anderen heruntergezogen
                        let pull = |ch: f32, key_ch: f32, o1: f32, o2: f32| {
                            if key_ch >= strongest {
                                ch - (ch - o1.max(o2).min(ch)) * s
                            } else {
                                ch
                            }
                        };
                        let out = [
                            pull(r, key[0], g, b),
                            pull(g, key[1], r, b),
                            pull(b, key[2], r, g),
                        ];
                        for (ch, o) in c.iter_mut().zip(out) {
                            *ch = o / 255.0;
                        }
                    }
                }
                keep
            })
            .collect();
        apply_matte(px, keep, v).into_raster(src.depth())
    }
}

// --- Find Key: Flächen --------------------------------------------------------------------

/// Bild in zusammenhängende Flächen gleicher (vereinfachter) Farbe zerlegt: erst
/// weichgezeichnet und auf 20 bis 4 Hauptfarben reduziert (mehr `abstraction` = gröber), dann
/// beschriftet; zu kleine Flächen gehen in ihrem größten Nachbarn auf. −1: transparent.
fn blobify(px: &Px, abstraction: f64, seed: u64) -> (Vec<i32>, usize) {
    let (w, h) = (px.w, px.h);
    let n = w * h;
    let radius = (abstraction.powf(1.3) * w.min(h) as f64 / 30.0) as usize;
    let blurred = if radius > 0 {
        let channels: Vec<Vec<f32>> = (0..4)
            .into_par_iter()
            .map(|ch| {
                let a: Vec<f32> = px.data.iter().map(|c| c[ch]).collect();
                gauss(&a, w, h, radius as f64 * 0.58)
            })
            .collect();
        Px {
            w,
            h,
            data: (0..n)
                .map(|i| {
                    [
                        channels[0][i],
                        channels[1][i],
                        channels[2][i],
                        channels[3][i],
                    ]
                })
                .collect(),
        }
    } else {
        Px {
            w,
            h,
            data: px.data.clone(),
        }
    };
    let k = (20.0 - 16.0 * abstraction).round().clamp(2.0, 20.0) as usize;
    let palette = dominant_colors(&blurred, k, seed);
    let quantized: Vec<i32> = (0..n)
        .into_par_iter()
        .map(|i| {
            if px.data[i][3] <= 0.0 {
                return -1;
            }
            let c = blurred.data[i];
            let d = |p: &[f32; 3]| (0..3).map(|k| (p[k] - c[k]).powi(2)).sum::<f32>();
            (0..palette.len())
                .min_by(|&a, &b| d(&palette[a]).total_cmp(&d(&palette[b])))
                .unwrap_or(0) as i32
        })
        .collect();

    // zusammenhängende Flächen gleicher Farbe
    let mut label = vec![-1i32; n];
    let mut count = 0usize;
    let mut stack = Vec::new();
    for start in 0..n {
        if label[start] >= 0 || quantized[start] < 0 {
            continue;
        }
        let id = count as i32;
        count += 1;
        let q = quantized[start];
        label[start] = id;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let x = i % w;
            let mut visit = |j: usize| {
                if label[j] < 0 && quantized[j] == q {
                    label[j] = id;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if i >= w {
                visit(i - w);
            }
            if i + w < n {
                visit(i + w);
            }
        }
    }

    // kleine Flächen in ihren größten Nachbarn (Union-Find über die Beschriftungen)
    let mut parent: Vec<usize> = (0..count).collect();
    let mut size = vec![0usize; count];
    for &l in &label {
        if l >= 0 {
            size[l as usize] += 1;
        }
    }
    fn find(parent: &mut [usize], a: usize) -> usize {
        let mut r = a;
        while parent[r] != r {
            r = parent[r];
        }
        let mut c = a;
        while parent[c] != r {
            let next = parent[c];
            parent[c] = r;
            c = next;
        }
        r
    }
    let min_area = (1.0 + abstraction * w.min(h) as f64 / 40.0).powi(2) as usize;
    if min_area > 1 {
        for _ in 0..4 {
            for i in 0..n {
                if label[i] < 0 {
                    continue;
                }
                let a = find(&mut parent, label[i] as usize);
                if size[a] >= min_area {
                    continue;
                }
                let x = i % w;
                let mut best: Option<usize> = None;
                let neighbours = [
                    (x > 0).then(|| i - 1),
                    (x + 1 < w).then_some(i + 1),
                    i.checked_sub(w),
                    (i + w < n).then_some(i + w),
                ];
                for j in neighbours.into_iter().flatten() {
                    if label[j] < 0 {
                        continue;
                    }
                    let b = find(&mut parent, label[j] as usize);
                    if b != a && best.is_none_or(|best| size[b] > size[best]) {
                        best = Some(b);
                    }
                }
                if let Some(best) = best {
                    parent[a] = best;
                    size[best] += size[a];
                }
            }
        }
    }
    let mut ids = vec![-1i32; count];
    let mut blobs = 0usize;
    for l in label.iter_mut() {
        if *l >= 0 {
            let r = find(&mut parent, *l as usize);
            if ids[r] < 0 {
                ids[r] = blobs as i32;
                blobs += 1;
            }
            *l = ids[r];
        }
    }
    (label, blobs)
}

/// Je Fläche: Pixelzahl, mittlere Farbe (0..255), Randpixel, Detail und Nähe.
struct Areas {
    w: usize,
    h: usize,
    label: Vec<i32>,
    count: usize,
    size: Vec<usize>,
    r: Vec<f64>,
    g: Vec<f64>,
    b: Vec<f64>,
    border: Vec<usize>,
    top: Vec<usize>,
    detail: Vec<f64>,
    depth: Vec<f64>,
}

/// Wie verschieden zwei Farben (0..255) sind, etwa 0..1 – der Farbton zählt mehr als die
/// Helligkeit, damit Licht und Schatten auf demselben Ding nah bleiben.
fn difference(c1: [f64; 3], c2: [f64; 3]) -> f64 {
    let l = |c: [f64; 3]| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    let hue = ((c1[0] - c1[1]) - (c2[0] - c2[1])).abs() + ((c1[2] - c1[1]) - (c2[2] - c2[1])).abs();
    (hue * 1.5 + (l(c1) - l(c2)).abs() * 0.5) / 255.0
}

fn rgb255(c: [f32; 4]) -> [f64; 3] {
    [c[0], c[1], c[2]].map(|v| v.clamp(0.0, 1.0) as f64 * 255.0)
}

impl Areas {
    fn new(px: &Px, abstraction: f64) -> Self {
        let (w, h) = (px.w, px.h);
        let (label, count) = blobify(px, abstraction, 7);
        let near = estimate(px, &Values::defaults(&zmap_params()));
        let mut a = Areas {
            w,
            h,
            label,
            count,
            size: vec![0; count],
            r: vec![0.0; count],
            g: vec![0.0; count],
            b: vec![0.0; count],
            border: vec![0; count],
            top: vec![0; count],
            detail: vec![0.0; count],
            depth: vec![0.0; count],
        };
        let l255 = |c: [f32; 4]| luma(c).clamp(0.0, 1.0) as f64 * 255.0;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let Ok(k) = usize::try_from(a.label[i]) else {
                    continue;
                };
                let c = px.data[i];
                let [r, g, b] = rgb255(c);
                a.size[k] += 1;
                a.r[k] += r;
                a.g[k] += g;
                a.b[k] += b;
                if x == 0 || y == 0 || x == w - 1 || y == h - 1 {
                    a.border[k] += 1;
                }
                if y == 0 {
                    a.top[k] += 1;
                }
                let right = px.data[y * w + (x + 1).min(w - 1)];
                let below = px.data[(y + 1).min(h - 1) * w + x];
                a.detail[k] += (l255(c) - l255(right)).abs() + (l255(c) - l255(below)).abs();
                a.depth[k] += near[i] as f64;
            }
        }
        for k in 0..count {
            if a.size[k] > 0 {
                let s = a.size[k] as f64;
                a.r[k] /= s;
                a.g[k] /= s;
                a.b[k] /= s;
                a.detail[k] /= s;
                a.depth[k] /= s;
            }
        }
        a
    }

    fn color(&self, k: usize) -> [f64; 3] {
        [self.r[k], self.g[k], self.b[k]]
    }

    fn between(&self, a: usize, b: usize) -> f64 {
        difference(self.color(a), self.color(b))
    }

    /// Flächen, die sich berühren.
    fn neighbours(&self) -> Vec<Vec<usize>> {
        let mut n = vec![std::collections::BTreeSet::new(); self.count];
        let (w, h) = (self.w, self.h);
        for y in 0..h {
            for x in 0..w {
                let a = self.label[y * w + x];
                if a < 0 {
                    continue;
                }
                let mut link = |b: i32| {
                    if b >= 0 && b != a {
                        n[a as usize].insert(b as usize);
                        n[b as usize].insert(a as usize);
                    }
                };
                if x + 1 < w {
                    link(self.label[y * w + x + 1]);
                }
                if y + 1 < h {
                    link(self.label[(y + 1) * w + x]);
                }
            }
        }
        n.into_iter().map(|s| s.into_iter().collect()).collect()
    }

    /// Der Wert jeder Fläche auf ihre Pixel verteilt, mit weichen Kanten.
    fn paint(&self, value: &[f64]) -> Vec<f32> {
        let m: Vec<f32> = self
            .label
            .iter()
            .map(|&l| if l < 0 { 0.0 } else { value[l as usize] as f32 })
            .collect();
        gauss(
            &m,
            self.w,
            self.h,
            (self.w.min(self.h) as f64 / 400.0).max(1.0),
        )
    }
}

/// Die Schwelle, die die Werte der Flächen am besten in zwei Gruppen teilt (Otsu).
fn otsu(score: &[f64], weight: &[usize]) -> f64 {
    let mut order: Vec<usize> = (0..score.len()).filter(|&i| weight[i] > 0).collect();
    if order.len() < 2 {
        return 0.5;
    }
    order.sort_by(|&a, &b| score[a].total_cmp(&score[b]));
    let total: f64 = order.iter().map(|&i| weight[i] as f64).sum();
    let mean = order
        .iter()
        .map(|&i| score[i] * weight[i] as f64)
        .sum::<f64>()
        / total;
    let (mut best_t, mut best) = (mean, -1.0);
    let (mut w0, mut s0) = (0.0, 0.0);
    for k in 0..order.len() - 1 {
        let a = order[k];
        w0 += weight[a] as f64;
        s0 += score[a] * weight[a] as f64;
        let w1 = total - w0;
        if w0 <= 0.0 || w1 <= 0.0 {
            continue;
        }
        let (m0, m1) = (s0 / w0, (mean * total - s0) / w1);
        let between = w0 * w1 * (m0 - m1).powi(2);
        if between > best {
            best = between;
            best_t = (score[a] + score[order[k + 1]]) / 2.0;
        }
    }
    best_t
}

/// Die Werte der Flächen als Maske, deren Kante genau auf der Bildkante liegt: in einem Band
/// entlang der Flächengrenze wird jedes Pixel mit den Farben der beiden Seiten in der Nähe
/// verglichen und dazwischen eingeordnet. `amount` mischt mit den bloßen Flächen.
fn exact(px: &Px, areas: &Areas, coarse: f64, amount: f64, value: &[f64]) -> Vec<f32> {
    let plain = areas.paint(value);
    if amount <= 0.0 {
        return plain;
    }
    let (w, h) = (px.w, px.h);
    let hard: Vec<f32> = areas
        .label
        .iter()
        .map(|&l| {
            if l >= 0 && value[l as usize] >= 0.5 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let band = (coarse.powf(1.3) * w.min(h) as f64 / 30.0 + 2.0).max(2.0);
    let spread = gauss(&hard, w, h, band * 0.6);
    let sure_in: Vec<f32> = spread
        .iter()
        .map(|&s| if s > 0.97 { 1.0 } else { 0.0 })
        .collect();
    let sure_out: Vec<f32> = spread
        .iter()
        .map(|&s| if s < 0.03 { 1.0 } else { 0.0 })
        .collect();
    let reach = band * 3.0;
    let local = |weight: &[f32], ch: usize| {
        let c: Vec<f32> = px
            .data
            .iter()
            .zip(weight)
            .map(|(p, &k)| p[ch].clamp(0.0, 1.0) * 255.0 * k)
            .collect();
        gauss(&c, w, h, reach)
    };
    let in_w = gauss(&sure_in, w, h, reach);
    let out_w = gauss(&sure_out, w, h, reach);
    let ins: Vec<Vec<f32>> = (0..3).map(|ch| local(&sure_in, ch)).collect();
    let outs: Vec<Vec<f32>> = (0..3).map(|ch| local(&sure_out, ch)).collect();
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let s = spread[i];
            if s >= 0.97 || s <= 0.03 || in_w[i] < 1e-4 || out_w[i] < 1e-4 {
                return plain[i];
            }
            let f = [0, 1, 2].map(|c| (ins[c][i] / in_w[i]) as f64);
            let b = [0, 1, 2].map(|c| (outs[c][i] / out_w[i]) as f64);
            // die beiden Seiten sehen hier gleich aus: die Farben entscheiden nicht
            if difference(f, b) < 0.06 {
                return plain[i];
            }
            let c = rgb255(px.data[i]);
            let (to_in, to_out) = (difference(c, f), difference(c, b));
            let t = (to_out / (to_in + to_out).max(1e-6)) as f32;
            let k = ((t - 0.5) * 2.2 + 0.5).clamp(0.0, 1.0);
            let e = k * k * (3.0 - 2.0 * k);
            plain[i] + (e - plain[i]) * amount as f32
        })
        .collect()
}

/// Das Motiv: alles, was der Hintergrund vom Rand aus nicht erreicht, und Flächen, die auffallen.
fn subject(px: &Px, v: &Values) -> Vec<f32> {
    let coarse = v.num("coarse") as f64 / 100.0;
    let areas = Areas::new(px, coarse);
    let (w, h) = (px.w, px.h);
    // die Farben am Bildrand gelten als die des Hintergrunds
    let border: Vec<[f32; 4]> = (0..w)
        .map(|x| px.data[x])
        .chain((0..w).map(|x| px.data[(h - 1) * w + x]))
        .chain((0..h).map(|y| px.data[y * w]))
        .chain((0..h).map(|y| px.data[y * w + w - 1]))
        .collect();
    let palette: Vec<[f64; 3]> = dominant_colors(
        &Px {
            w: border.len(),
            h: 1,
            data: border,
        },
        5,
        3,
    )
    .into_iter()
    .map(|c| c.map(|v| v as f64 * 255.0))
    .collect();
    let to_border = |a: usize| {
        palette
            .iter()
            .map(|&p| difference(areas.color(a), p))
            .fold(f64::MAX, f64::min)
    };
    let perimeter = 2.0 * (w + h) as f64;
    let max_detail = (0..areas.count)
        .filter(|&a| areas.size[a] > 0)
        .map(|a| areas.detail[a])
        .fold(0.0f64, f64::max)
        .max(1e-6);
    let wt = [
        v.num("color_weight"),
        v.num("detail_weight"),
        v.num("depth_weight"),
        v.num("border_weight"),
    ]
    .map(|x| x as f64);
    let total = wt.iter().sum::<f64>().max(1e-6);
    let score: Vec<f64> = (0..areas.count)
        .map(|a| {
            if areas.size[a] == 0 {
                return 0.0;
            }
            // ein wenig Rand ist in Ordnung (vom Bildrand angeschnitten), viel nicht
            let on_border = (areas.border[a] as f64 / perimeter * 6.0).clamp(0.0, 1.0);
            (wt[0] * (to_border(a) * 2.0).clamp(0.0, 1.0)
                + wt[1] * areas.detail[a] / max_detail
                + wt[2] * areas.depth[a]
                + wt[3] * (1.0 - on_border))
                / total
        })
        .collect();
    let line = otsu(&score, &areas.size) + v.num("threshold") as f64 / 100.0 * 0.5;

    // der Hintergrund breitet sich von seinen Randflächen in ähnlich gefärbte Nachbarn aus
    let spread = v.num("spread") as f64 / 100.0 * 0.4;
    let mut background = vec![false; areas.count];
    if spread > 0.0 {
        let neighbours = areas.neighbours();
        let mut queue = VecDeque::new();
        for a in 0..areas.count {
            if areas.size[a] > 0 && areas.border[a] > 0 && score[a] < line {
                background[a] = true;
                queue.push_back(a);
            }
        }
        let grow = |queue: &mut VecDeque<usize>, background: &mut Vec<bool>| {
            while let Some(a) = queue.pop_front() {
                for &n in &neighbours[a] {
                    if background[n] || areas.size[n] == 0 {
                        continue;
                    }
                    if areas.between(n, a) < spread && score[n] < line + spread {
                        background[n] = true;
                        queue.push_back(n);
                    }
                }
            }
        };
        grow(&mut queue, &mut background);
        // vom Motiv abgeschnittene Stücke desselben Hintergrunds (eine Wand zwischen den Beinen)
        let found: Vec<usize> = (0..areas.count)
            .filter(|&a| background[a] && areas.size[a] * 200 > w * h)
            .collect();
        for a in 0..areas.count {
            if background[a] || areas.size[a] == 0 {
                continue;
            }
            if found.iter().any(|&f| areas.between(a, f) < spread * 0.6) {
                background[a] = true;
                queue.push_back(a);
            }
        }
        grow(&mut queue, &mut background);
    }
    let value: Vec<f64> = (0..areas.count)
        .map(|a| {
            if background[a] {
                0.0
            } else {
                ((score[a] - line) / 0.03 + 0.5).clamp(0.0, 1.0)
            }
        })
        .collect();
    exact(px, &areas, coarse, v.num("edges") as f64 / 100.0, &value)
}

/// Der Himmel: helle, bläuliche oder graue, ruhige Flächen, über einander mit der Oberkante verbunden.
fn sky(px: &Px, v: &Values) -> Vec<f32> {
    let coarse = v.num("sky_coarse") as f64 / 100.0;
    let areas = Areas::new(px, coarse);
    let min_light = v.num("sky_light") as f64 / 100.0;
    let blue = v.num("sky_blue") as f64;
    let grey = v.num("sky_grey") as f64 / 100.0;
    let calm = v.num("sky_calm") as f64;
    let far = v.num("sky_far") as f64 / 100.0;
    let likely: Vec<bool> = (0..areas.count)
        .map(|a| {
            if areas.size[a] == 0 {
                return false;
            }
            let [r, g, b] = areas.color(a);
            let light = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
            let sat = (r.max(g).max(b) - r.min(g).min(b)) / 255.0;
            let sky_color = (b >= r - blue && b >= g - blue * 0.75 && light > min_light)
                || (sat < grey && light > min_light + 0.15);
            sky_color && areas.detail[a] < calm && areas.depth[a] < far
        })
        .collect();
    let neighbours = areas.neighbours();
    let mut is_sky = vec![false; areas.count];
    let mut queue = VecDeque::new();
    for a in 0..areas.count {
        if likely[a] && areas.top[a] > 0 {
            is_sky[a] = true;
            queue.push_back(a);
        }
    }
    while let Some(a) = queue.pop_front() {
        for &n in &neighbours[a] {
            if !is_sky[n] && likely[n] {
                is_sky[n] = true;
                queue.push_back(n);
            }
        }
    }
    let value: Vec<f64> = is_sky.iter().map(|&s| if s { 1.0 } else { 0.0 }).collect();
    exact(
        px,
        &areas,
        coarse,
        v.num("sky_edges") as f64 / 100.0,
        &value,
    )
}

// --- Find Key -----------------------------------------------------------------------------

/// Behält, was die Bildanalyse findet – Motiv, Hintergrund, Himmel oder Nahes – der Rest wird transparent.
pub struct FindKey;

const SUBJECT: &[usize] = &[0, 1];
const SKY: &[usize] = &[2];
const DEPTH: &[usize] = &[3];

/// Die Schlüssel der Tiefen-Einstellungen hier; dieselben ohne `depth_` bei Z-Map.
const DEPTH_KEYS: &[&str] = &[
    "depth_sharp",
    "depth_low",
    "depth_light",
    "depth_saturation",
    "depth_center",
    "depth_smooth",
    "depth_edges",
    "depth_contrast",
    "depth_invert",
];

static FIND_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let pct = |key, label, default| Param::slider(key, label, 0.0, 100.0, default).unit(" %");
    let mut p = vec![
        Param::choice(
            "find",
            "Find",
            &["Subject", "Background", "Sky", "Depth (near = full)"],
            0,
        )
        .tip("What stays: found by simple analysis of the picture – its settings below steer it"),
        pct("coarse", "Area size", 35.0)
            .tip("How coarsely the picture is split into areas: finer follows small shapes, coarser is calmer"),
        pct("spread", "Background spread", 35.0)
            .tip("How different a neighbouring area may be to still count as the same background, starting from the picture's border – raise it for walls in light and shadow"),
        pct("color_weight", "Color against border", 40.0)
            .tip("Areas whose color differs from the border's colors count as subject"),
        pct("detail_weight", "Detail", 20.0)
            .tip("Detailed, sharp areas count as subject (backgrounds are often smooth or blurred)"),
        pct("depth_weight", "Nearness", 20.0)
            .tip("Areas that seem near (estimated depth) count as subject"),
        pct("border_weight", "Off the border", 20.0)
            .tip("Areas that touch much of the picture's border count as background"),
        Param::slider("threshold", "Threshold", -100.0, 100.0, 0.0)
            .unit(" %")
            .tip("Moves the line between subject and background; 0 = found automatically"),
        pct("edges", "Exact edges", 100.0)
            .tip("Lays the edge pixel by pixel onto the picture's real edge, from the colors on both sides; 0 = the rounder edge of the areas"),
    ];
    for q in p.iter_mut().skip(1) {
        q.shown = Some(("find", SUBJECT));
    }
    p.extend([
        pct("sky_coarse", "Area size", 30.0).tip("How coarsely the picture is split into areas"),
        pct("sky_light", "Min. brightness", 30.0),
        Param::slider("sky_blue", "Blue tolerance", 0.0, 60.0, 8.0)
            .tip("How far blue may fall behind red and green and still count as sky blue"),
        pct("sky_grey", "Grey up to", 18.0)
            .tip("Clouds: colors this pale (and bright) count as sky too"),
        Param::slider("sky_calm", "Max. detail", 0.0, 100.0, 18.0).tip("Busier areas are not sky"),
        pct("sky_far", "Max. nearness", 60.0).tip("Nearer areas (estimated depth) are not sky"),
        pct("sky_edges", "Exact edges", 100.0)
            .tip("Lays the edge pixel by pixel onto the picture's real edge; 0 = the rounder edge of the areas"),
    ]
    .map(|q| q.shown_when("find", SKY)));
    p.extend(
        zmap_params()
            .into_iter()
            .zip(DEPTH_KEYS)
            .map(|(q, &key)| q.rekey(key).shown_when("find", DEPTH)),
    );
    p.extend(matte_params());
    p
});

/// Das letzte Ergebnis der Analyse: solange nur die Matte-Einstellungen sich ändern, bleibt es.
static LAST: Mutex<Option<(u64, Arc<Vec<f32>>)>> = Mutex::new(None);

impl FindKey {
    fn analyse(px: &Px, v: &Values) -> Arc<Vec<f32>> {
        let kind = v.choice("find").min(3);
        let used: Vec<&'static str> = FIND_PARAMS
            .iter()
            .filter(|p| p.shown.is_some_and(|(_, o)| o.contains(&kind)))
            .map(|p| p.key)
            .collect();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (px.w, px.h, kind).hash(&mut hasher);
        for c in &px.data {
            for ch in c {
                ch.to_bits().hash(&mut hasher);
            }
        }
        for key in &used {
            format!("{key}={:?}", v.value(key)).hash(&mut hasher);
        }
        let id = hasher.finish();
        if let Some((last, found)) = LAST.lock().expect("Cache").as_ref() {
            if *last == id {
                return found.clone();
            }
        }
        let found = Arc::new(match kind {
            0 => subject(px, v),
            1 => subject(px, v).into_iter().map(|m| 1.0 - m).collect(),
            2 => sky(px, v),
            _ => {
                let params = zmap_params();
                let mut z = Values::defaults(&params);
                for (p, key) in params.iter().zip(DEPTH_KEYS) {
                    z.set(p.key, v.value(key).clone());
                }
                estimate(px, &z)
            }
        });
        *LAST.lock().expect("Cache") = Some((id, found.clone()));
        found
    }
}

impl Effect for FindKey {
    fn id(&self) -> &'static str {
        "find_key"
    }
    fn name(&self) -> &'static str {
        "Find Key"
    }
    fn params(&self) -> &'static [Param] {
        &FIND_PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let px = Px::of(src);
        if px.w == 0 || px.h == 0 {
            return src.clone();
        }
        let found = Self::analyse(&px, v);
        apply_matte(px, found.to_vec(), v).into_raster(src.depth())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Value;
    use crate::raster::BitDepth;

    fn alpha_at(r: &Raster, x: u32, y: u32) -> f32 {
        r.color_at(x, y)[3]
    }

    fn with(e: &dyn Effect, set: &[(&str, Value)]) -> Values {
        let mut v = Values::defaults(e.params());
        for (k, val) in set {
            v.set(k, val.clone());
        }
        v
    }

    #[test]
    fn luma_key_removes_the_dark_half() {
        let src = Raster::from_fn(20, 4, BitDepth::U8, |x, _| {
            if x < 10 {
                [0.05, 0.05, 0.05, 1.0]
            } else {
                [0.9, 0.9, 0.9, 1.0]
            }
        });
        let v = with(&LumaKey, &[]);
        let out = LumaKey.apply(&src, &v, At::whole(&src));
        assert!(alpha_at(&out, 2, 1) < 0.01 && alpha_at(&out, 15, 1) > 0.99);
        let inv = with(&LumaKey, &[("key_out", Value::Choice(1))]);
        let out = LumaKey.apply(&src, &inv, At::whole(&src));
        assert!(alpha_at(&out, 2, 1) > 0.99 && alpha_at(&out, 15, 1) < 0.01);
        let matte = with(&LumaKey, &[("matte", Value::Bool(true))]);
        let out = LumaKey.apply(&src, &matte, At::whole(&src));
        assert!(out.color_at(2, 1)[0] < 0.01 && out.color_at(15, 1)[0] > 0.99);
    }

    #[test]
    fn color_key_removes_green_and_its_spill() {
        let src = Raster::from_fn(20, 4, BitDepth::U8, |x, _| {
            if x < 10 {
                [0.0, 1.0, 0.0, 1.0]
            } else {
                [0.8, 0.9, 0.6, 1.0]
            }
        });
        let v = with(&ColorKey, &[("spill", Value::Num(100.0))]);
        let out = ColorKey.apply(&src, &v, At::whole(&src));
        assert!(alpha_at(&out, 2, 1) < 0.01, "green gone");
        let kept = out.color_at(15, 1);
        assert!(kept[3] > 0.99, "rest stays");
        assert!(
            kept[1] < 0.895 && kept[0] > 0.79,
            "green tint pulled down: {kept:?}"
        );
    }

    #[test]
    fn choke_shrinks_what_stays() {
        let src = Raster::from_fn(40, 4, BitDepth::U8, |x, _| {
            if x < 20 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                [1.0; 4]
            }
        });
        let v = with(&LumaKey, &[("choke", Value::Num(4.0))]);
        let out = LumaKey.apply(&src, &v, At::whole(&src));
        assert!(alpha_at(&out, 21, 1) < 0.5, "edge moved in");
        assert!(alpha_at(&out, 35, 1) > 0.99);
    }

    #[test]
    fn find_key_keeps_a_subject_and_finds_the_sky() {
        // grauer Hintergrund, ein buntes Quadrat in der Mitte
        let src = Raster::from_fn(80, 60, BitDepth::U8, |x, y| {
            if (25..55).contains(&x) && (18..45).contains(&y) {
                let k = if (x / 3 + y / 3) % 2 == 0 { 1.0 } else { 0.6 };
                [0.9 * k, 0.2, 0.1, 1.0]
            } else {
                [0.45, 0.47, 0.5, 1.0]
            }
        });
        let v = with(&FindKey, &[]);
        let out = FindKey.apply(&src, &v, At::whole(&src));
        assert!(alpha_at(&out, 40, 30) > 0.8, "subject stays");
        assert!(alpha_at(&out, 3, 3) < 0.2, "background goes");
        // Himmel: oben hellblau, unten dunkle Wiese
        let land = Raster::from_fn(80, 60, BitDepth::U8, |_, y| {
            if y < 30 {
                [0.55, 0.75, 0.95, 1.0]
            } else {
                [0.15, 0.35, 0.1, 1.0]
            }
        });
        let v = with(&FindKey, &[("find", Value::Choice(2))]);
        let out = FindKey.apply(&land, &v, At::whole(&land));
        assert!(alpha_at(&out, 40, 5) > 0.8 && alpha_at(&out, 40, 55) < 0.2);
    }
}
