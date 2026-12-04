//! Bausteine für Effekte, die das ganze Bild als Pixelfeld brauchen (aus GlitchR portiert):
//! Pixel wahrnehmungsnah (sRGB 0..1, gerade Deckkraft), Unschärfe einer Ebene, die
//! Hauptfarben eines Bildes.

use rayon::prelude::*;

use crate::raster::{linear_to_srgb, rebuild, srgb_to_linear, BitDepth, Raster};
use crate::rng;

/// Bild als Feld von sRGB-Farben (0..1, gerade Deckkraft); 32-Bit-Werte über 1 bleiben.
pub(crate) struct Px {
    pub w: usize,
    pub h: usize,
    pub data: Vec<[f32; 4]>,
}

impl Px {
    pub fn of(src: &Raster) -> Self {
        let f = src.to_depth(BitDepth::F32, false);
        let Raster::F32(img) = f else {
            unreachable!("F32 erwartet")
        };
        let (w, h) = (img.width() as usize, img.height() as usize);
        let data = img
            .as_raw()
            .par_chunks_exact(4)
            .map(|p| {
                let s = |v: f32| linear_to_srgb(v.max(0.0));
                [s(p[0]), s(p[1]), s(p[2]), p[3]]
            })
            .collect();
        Self { w, h, data }
    }

    /// Zurück in ein Bild der Bit-Tiefe `depth`.
    pub fn into_raster(self, depth: BitDepth) -> Raster {
        let raw: Vec<f32> = self
            .data
            .par_iter()
            .flat_map_iter(|p| {
                let l = |v: f32| srgb_to_linear(v.max(0.0));
                [l(p[0]), l(p[1]), l(p[2]), p[3].clamp(0.0, 1.0)]
            })
            .collect();
        Raster::F32(rebuild(self.w as u32, self.h as u32, raw)).to_depth(depth, false)
    }

    /// Farbe bei (x, y), bilinear, am Rand festgehalten.
    pub fn bilinear(&self, x: f32, y: f32) -> [f32; 4] {
        let (fx, fy) = (x - 0.5, y - 0.5);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0, fy - y0);
        let at = |xx: f32, yy: f32| {
            let xi = (xx as i64).clamp(0, self.w as i64 - 1) as usize;
            let yi = (yy as i64).clamp(0, self.h as i64 - 1) as usize;
            self.data[yi * self.w + xi]
        };
        let (a, b, c, d) = (
            at(x0, y0),
            at(x0 + 1.0, y0),
            at(x0, y0 + 1.0),
            at(x0 + 1.0, y0 + 1.0),
        );
        std::array::from_fn(|k| {
            (a[k] * (1.0 - tx) + b[k] * tx) * (1.0 - ty) + (c[k] * (1.0 - tx) + d[k] * tx) * ty
        })
    }
}

pub(crate) fn luma(c: [f32; 4]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

pub(crate) fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Kastenunschärfe mit Radius `r`, dreimal hintereinander (≈ Gauß); am Rand festgehalten.
pub(crate) fn box_blur(a: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 || w == 0 || h == 0 {
        return a.to_vec();
    }
    let mut cur = a.to_vec();
    let norm = 1.0 / (2 * r + 1) as f32;
    let ri = r as i64;
    for _ in 0..3 {
        let mut tmp = vec![0.0f32; w * h];
        tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let src = &cur[y * w..(y + 1) * w];
            let at = |x: i64| src[x.clamp(0, w as i64 - 1) as usize];
            let mut sum: f32 = (-ri..=ri).map(at).sum();
            for (x, out) in row.iter_mut().enumerate() {
                *out = sum * norm;
                let x = x as i64;
                sum += at(x + ri + 1) - at(x - ri);
            }
        });
        // senkrecht: spaltenweise über Zeilenblöcke
        let mut out = vec![0.0f32; w * h];
        let cols: Vec<Vec<f32>> = (0..w)
            .into_par_iter()
            .map(|x| {
                let at = |y: i64| tmp[y.clamp(0, h as i64 - 1) as usize * w + x];
                let mut col = vec![0.0f32; h];
                let mut sum: f32 = (-ri..=ri).map(at).sum();
                for (y, o) in col.iter_mut().enumerate() {
                    *o = sum * norm;
                    let y = y as i64;
                    sum += at(y + ri + 1) - at(y - ri);
                }
                col
            })
            .collect();
        for (x, col) in cols.into_iter().enumerate() {
            for (y, v) in col.into_iter().enumerate() {
                out[y * w + x] = v;
            }
        }
        cur = out;
    }
    cur
}

/// Gauß-ähnliche Unschärfe einer Ebene mit Standardabweichung `sigma` (drei Kastenfilter).
pub(crate) fn gauss(a: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    if sigma < 0.3 {
        return a.to_vec();
    }
    // drei Kästen der Breite 2r+1 haben die Varianz 3·((2r+1)² − 1)/12 = r(r+1)
    let r = ((0.25 + sigma * sigma).sqrt() - 0.5).round().max(1.0) as usize;
    box_blur(a, w, h, r)
}

/// Wie weit [`gauss`] liest.
pub(crate) fn gauss_margin(sigma: f64) -> u32 {
    if sigma < 0.3 {
        0
    } else {
        (((0.25 + sigma * sigma).sqrt() - 0.5).round().max(1.0) * 3.0) as u32 + 1
    }
}

/// Die `k` auffälligsten Farben (sRGB 0..1): k-means auf einer Stichprobe der sichtbaren
/// Pixel, häufigste zuerst. Liefert immer `k` deckende Farben.
pub(crate) fn dominant_colors(px: &Px, k: usize, seed: u64) -> Vec<[f32; 3]> {
    let k = k.max(1);
    let n = px.data.len();
    let mut sample: Vec<[f32; 3]> = Vec::new();
    let tries = n.min(60_000);
    for i in 0..tries {
        if n == 0 {
            break;
        }
        let c = px.data[(rng::hash3(seed, i as u32, 77) % n as u64) as usize];
        if c[3] > 0.5 {
            sample.push([c[0], c[1], c[2]]);
        }
        if sample.len() >= 6000 {
            break;
        }
    }
    if sample.is_empty() {
        return vec![[0.5; 3]; k];
    }
    let dist = |a: [f32; 3], b: [f32; 3]| {
        let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    };
    let mut r = rng::stream(seed, 0xC010);
    let mut next = || {
        r = rng::mix(r);
        (r >> 11) as f64 / (1u64 << 53) as f64
    };
    // k-means++: die ersten Mitten über den Farbraum verteilen
    let mut centers = vec![sample[(next() * sample.len() as f64) as usize % sample.len()]];
    let mut nearest = vec![f32::MAX; sample.len()];
    for c in 1..k {
        let mut total = 0.0f64;
        for (i, s) in sample.iter().enumerate() {
            nearest[i] = nearest[i].min(dist(*s, centers[c - 1]));
            total += nearest[i] as f64;
        }
        let mut pick = next() * total;
        let mut chosen = *sample.last().expect("nicht leer");
        for (i, s) in sample.iter().enumerate() {
            pick -= nearest[i] as f64;
            if pick <= 0.0 {
                chosen = *s;
                break;
            }
        }
        centers.push(chosen);
    }
    let mut counts = vec![0usize; k];
    for _ in 0..12 {
        let mut sums = vec![[0.0f64; 3]; k];
        counts.iter_mut().for_each(|c| *c = 0);
        for s in &sample {
            let best = (0..k)
                .min_by(|&a, &b| dist(*s, centers[a]).total_cmp(&dist(*s, centers[b])))
                .unwrap_or(0);
            counts[best] += 1;
            for ch in 0..3 {
                sums[best][ch] += s[ch] as f64;
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                centers[c] = std::array::from_fn(|ch| (sums[c][ch] / counts[c] as f64) as f32);
            }
        }
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| counts[b].cmp(&counts[a]));
    order.into_iter().map(|i| centers[i]).collect()
}

/// Farbe als 0xRRGGBB → sRGB 0..1.
pub(crate) fn hex(c: u32) -> [f32; 3] {
    [
        ((c >> 16) & 0xFF) as f32 / 255.0,
        ((c >> 8) & 0xFF) as f32 / 255.0,
        (c & 0xFF) as f32 / 255.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_keeps_the_sum_and_spreads() {
        let (w, h) = (31, 31);
        let mut a = vec![0.0f32; w * h];
        a[15 * w + 15] = 1.0;
        let b = gauss(&a, w, h, 3.0);
        let sum: f32 = b.iter().sum();
        assert!((sum - 1.0).abs() < 1e-3, "{sum}");
        assert!(b[15 * w + 15] < 0.1 && b[15 * w + 18] > 0.0);
    }

    #[test]
    fn px_roundtrips_u8() {
        let r = Raster::from_fn(8, 4, BitDepth::U8, |x, y| {
            [x as f32 / 7.0, y as f32 / 3.0, 0.3, 1.0]
        });
        let back = Px::of(&r).into_raster(BitDepth::U8);
        assert!(back.region_eq(&r, 0, 0, 8, 4));
    }

    #[test]
    fn dominant_colors_finds_both_halves() {
        let r = Raster::from_fn(20, 10, BitDepth::U8, |x, _| {
            if x < 14 {
                [1.0, 0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, 1.0, 1.0]
            }
        });
        let c = dominant_colors(&Px::of(&r), 2, 1);
        assert!(c[0][0] > 0.9 && c[1][2] > 0.9, "{c:?}");
    }
}
