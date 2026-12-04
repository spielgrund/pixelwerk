//! Z-Map aus GlitchR: eine Tiefenkarte, nur aus dem Bild geschätzt (kein gelerntes Modell).
//! Mehrere Hinweise werden je zu „wie nah“ 0..1 und gewichtet – Schärfe, Lage (unten ist
//! näher), Helligkeit, Sättigung (Fernes ist dunstig) und Mitte. Die Summe wird kantentreu
//! mit einem Guided Filter entlang der Bildkanten geglättet. Weiß = nah, Schwarz = fern.

use std::sync::LazyLock;

use rayon::prelude::*;

use super::pixels::{box_blur, luma, Px};
use super::{At, Effect, WHOLE};
use crate::params::{Param, Values};
use crate::raster::Raster;

pub struct ZMap;

static PARAMS: LazyLock<Vec<Param>> = LazyLock::new(zmap_params);

/// Die Einstellungen der Tiefenschätzung (auch für Find Key).
pub(crate) fn zmap_params() -> Vec<Param> {
    let cue = |key, label, default, tip| {
        Param::slider(key, label, -100.0, 100.0, default)
            .unit(" %")
            .tip(tip)
    };
    vec![
        cue(
            "sharp",
            "Sharpness",
            60.0,
            "Sharp, detailed areas are near (photos with a blurred background)",
        ),
        cue(
            "low",
            "Low is near",
            40.0,
            "Like a floor: what lies further down is nearer",
        ),
        cue("light", "Bright is near", 0.0, "Negative: dark is near"),
        cue(
            "saturation",
            "Colorful is near",
            20.0,
            "Distant things are paler (haze)",
        ),
        cue(
            "center",
            "Middle is near",
            20.0,
            "The subject in the middle is near",
        ),
        Param::slider("smooth", "Smooth", 1.0, 300.0, 24.0)
            .unit(" px")
            .logarithmic()
            .tip("How far the depth is smoothed – it follows the edges in the picture"),
        Param::slider("edges", "Edge fidelity", 0.0, 100.0, 60.0)
            .unit(" %")
            .tip("How closely the depth follows the edges in the picture"),
        Param::slider("contrast", "Depth contrast", 10.0, 400.0, 100.0)
            .unit(" %")
            .tip("More: the depth separates near and far more clearly"),
        Param::toggle("invert", "Invert depth", false),
    ]
}

/// Auf 0..1 gestreckt zwischen dem 1. und 99. Perzentil.
fn normalize(a: &[f32]) -> Vec<f32> {
    let mut sorted = a.to_vec();
    sorted.sort_by(f32::total_cmp);
    let lo = sorted[(sorted.len() as f32 * 0.01) as usize];
    let hi = sorted[((sorted.len() as f32 * 0.99) as usize).min(sorted.len() - 1)];
    let span = hi - lo;
    a.iter()
        .map(|&v| {
            if span < 1e-6 {
                0.5
            } else {
                ((v - lo) / span).clamp(0.0, 1.0)
            }
        })
        .collect()
}

/// Guided Filter (He et al.): `p` über `r` geglättet, aber den Kanten der Führung `g` folgend.
fn guided(g: &[f32], p: &[f32], w: usize, h: usize, r: usize, edges: f32) -> Vec<f32> {
    let n = g.len();
    let eps = (0.2 * (1.0 - edges)).powi(2) + 1e-4;
    let blur = |a: &[f32]| box_blur(a, w, h, r);
    let mg = blur(g);
    let mp = blur(p);
    let gp: Vec<f32> = (0..n).map(|i| g[i] * p[i]).collect();
    let gg: Vec<f32> = (0..n).map(|i| g[i] * g[i]).collect();
    let (mgp, mgg) = (blur(&gp), blur(&gg));
    let a: Vec<f32> = (0..n)
        .map(|i| (mgp[i] - mg[i] * mp[i]) / (mgg[i] - mg[i] * mg[i] + eps))
        .collect();
    let b: Vec<f32> = (0..n).map(|i| mp[i] - a[i] * mg[i]).collect();
    let (ma, mb) = (blur(&a), blur(&b));
    (0..n).map(|i| ma[i] * g[i] + mb[i]).collect()
}

/// Wie nah jedes Pixel ist, 0..1.
pub(crate) fn estimate(px: &Px, v: &Values) -> Vec<f32> {
    let (w, h) = (px.w, px.h);
    let n = w * h;
    let l: Vec<f32> = px.data.iter().map(|&c| luma(c).clamp(0.0, 1.0)).collect();
    let mut sum = vec![0.0f32; n];
    let size = w.max(h);
    let mut add = |weight: f32, cue: &dyn Fn() -> Vec<f32>| {
        if weight == 0.0 {
            return;
        }
        let c = normalize(&cue());
        let k = weight / 100.0;
        for i in 0..n {
            sum[i] += k * c[i];
        }
    };
    add(v.num("sharp"), &|| {
        // lokaler Kontrast: der Gradient, über ein paar Prozent des Bildes gesammelt
        let g: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as i64, (i / w) as i64);
                let at = |xx: i64, yy: i64| {
                    l[yy.clamp(0, h as i64 - 1) as usize * w + xx.clamp(0, w as i64 - 1) as usize]
                };
                (at(x + 1, y) - at(x - 1, y)).hypot(at(x, y + 1) - at(x, y - 1))
            })
            .collect();
        box_blur(&g, w, h, (size / 60).max(2))
    });
    add(v.num("low"), &|| {
        (0..n).map(|i| ((i / w) as f32 + 0.5) / h as f32).collect()
    });
    add(v.num("light"), &|| l.clone());
    add(v.num("saturation"), &|| {
        let s: Vec<f32> = px
            .data
            .iter()
            .map(|c| {
                let mx = c[0].max(c[1]).max(c[2]);
                let mn = c[0].min(c[1]).min(c[2]);
                if mx <= 0.0 {
                    0.0
                } else {
                    (mx - mn) / mx
                }
            })
            .collect();
        box_blur(&s, w, h, (size / 80).max(2))
    });
    add(v.num("center"), &|| {
        (0..n)
            .map(|i| {
                let dx = (((i % w) as f64 + 0.5) / w as f64 - 0.5) * 2.0;
                let dy = (((i / w) as f64 + 0.5) / h as f64 - 0.5) * 2.0;
                (1.0 - (dx.hypot(dy) / 1.2).min(1.0)) as f32
            })
            .collect()
    });
    let depth = normalize(&sum);
    let r = ((v.num("smooth") / 2.0).round() as usize).max(1);
    let depth = normalize(&guided(&l, &depth, w, h, r, v.num("edges") / 100.0));
    let gamma = 100.0 / v.num("contrast").max(1.0);
    let invert = v.bool("invert");
    depth
        .into_iter()
        .map(|d| {
            let c = if d < 0.5 {
                0.5 * (2.0 * d).powf(gamma)
            } else {
                1.0 - 0.5 * (2.0 * (1.0 - d)).powf(gamma)
            };
            if invert {
                1.0 - c
            } else {
                c
            }
        })
        .collect()
}

impl Effect for ZMap {
    fn id(&self) -> &'static str {
        "zmap"
    }
    fn name(&self) -> &'static str {
        "Z-Map"
    }
    fn params(&self) -> &'static [Param] {
        &PARAMS
    }
    fn margin(&self, _: &Values) -> u32 {
        WHOLE
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let px = Px::of(src);
        let depth = estimate(&px, v);
        let data = px
            .data
            .iter()
            .zip(depth)
            .map(|(c, d)| [d, d, d, c[3]])
            .collect();
        Px {
            w: px.w,
            h: px.h,
            data,
        }
        .into_raster(src.depth())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::BitDepth;

    #[test]
    fn lower_and_sharper_is_nearer() {
        // oben glatt, unten ein feines Schachbrett
        let src = Raster::from_fn(40, 40, BitDepth::U8, |x, y| {
            if y >= 20 && (x + y) % 2 == 0 {
                [1.0; 4]
            } else {
                [0.5, 0.5, 0.5, 1.0]
            }
        });
        let out = ZMap.apply(&src, &Values::defaults(ZMap.params()), At::whole(&src));
        assert!(out.color_at(20, 35)[0] > out.color_at(20, 5)[0] + 0.3);
        let c = out.color_at(3, 3);
        assert!((c[0] - c[1]).abs() < 1e-6, "gray");
    }
}
