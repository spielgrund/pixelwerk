//! Blendmodi und das Übereinanderlegen von Ebenen.
//!
//! Gerechnet wird in der Kodierung der Bit-Tiefe: bei 8/16 Bit mit sRGB-Werten (wie in
//! Photoshop), bei 32 Bit in linearem Licht.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::raster::{rebuild, Raster, Sample};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    Add,
    Difference,
}

impl BlendMode {
    pub const ALL: [BlendMode; 8] = [
        BlendMode::Normal,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::Darken,
        BlendMode::Lighten,
        BlendMode::Add,
        BlendMode::Difference,
    ];

    pub fn label(self) -> &'static str {
        match self {
            BlendMode::Normal => "Normal",
            BlendMode::Multiply => "Multiply",
            BlendMode::Screen => "Screen",
            BlendMode::Overlay => "Overlay",
            BlendMode::Darken => "Darken",
            BlendMode::Lighten => "Lighten",
            BlendMode::Add => "Add",
            BlendMode::Difference => "Difference",
        }
    }

    /// Mischfunktion B(unten, oben) für einen Farbkanal.
    fn mix(self, b: f32, s: f32) -> f32 {
        match self {
            BlendMode::Normal => s,
            BlendMode::Multiply => b * s,
            BlendMode::Screen => b + s - b * s,
            BlendMode::Overlay => {
                if b <= 0.5 {
                    2.0 * b * s
                } else {
                    1.0 - 2.0 * (1.0 - b) * (1.0 - s)
                }
            }
            BlendMode::Darken => b.min(s),
            BlendMode::Lighten => b.max(s),
            BlendMode::Add => b + s,
            BlendMode::Difference => (b - s).abs(),
        }
    }
}

const CHUNK: usize = 4 * 2048;

fn px<S: Sample>(p: &[S]) -> [f32; 4] {
    [p[0].to_f32(), p[1].to_f32(), p[2].to_f32(), p[3].to_f32()]
}

/// Deckkraft-Faktor aus einer ausgewerteten Maske (16 Bit RGBA, Kanal R) für Pixel `i`.
#[inline]
fn mask_at(mask: Option<&[u16]>, i: usize) -> f32 {
    mask.map_or(1.0, |m| m[i * 4] as f32 / 65535.0)
}

/// `src` mit Deckkraft `opacity` (pro Pixel mal `mask`) und Modus `mode` über `dst` legen
/// (W3C-Compositing).
fn composite<S: Sample>(
    dst: &mut [S],
    src: &[S],
    opacity: f32,
    mode: BlendMode,
    mask: Option<&[u16]>,
) {
    dst.par_chunks_mut(CHUNK)
        .zip(src.par_chunks(CHUNK))
        .enumerate()
        .for_each(|(n, (d, s))| {
            let first = n * CHUNK / 4;
            for (i, (dp, sp)) in d.chunks_exact_mut(4).zip(s.chunks_exact(4)).enumerate() {
                let (b, t) = (px(dp), px(sp));
                let a_s = t[3] * opacity * mask_at(mask, first + i);
                if a_s <= 0.0 {
                    continue;
                }
                let a_b = b[3];
                let a_o = a_s + a_b * (1.0 - a_s);
                for c in 0..3 {
                    let mixed = mode.mix(b[c], t[c]);
                    let v =
                        (a_s * (1.0 - a_b) * t[c] + a_s * a_b * mixed + (1.0 - a_s) * a_b * b[c])
                            / a_o;
                    dp[c] = S::from_f32(v);
                }
                dp[3] = S::from_f32(a_o);
            }
        });
}

/// Überblenden: `t` (pro Pixel mal `mask`) = 0 gibt `a`, 1 gibt `b` (alle Kanäle inklusive
/// Transparenz).
fn lerp<S: Sample>(a: &[S], b: &[S], t: f32, mask: Option<&[u16]>) -> Vec<S> {
    let mut out = a.to_vec();
    out.par_chunks_mut(CHUNK)
        .zip(b.par_chunks(CHUNK))
        .enumerate()
        .for_each(|(n, (o, b))| {
            let first = n * CHUNK / 4;
            for (i, (op, bp)) in o.chunks_exact_mut(4).zip(b.chunks_exact(4)).enumerate() {
                let t = t * mask_at(mask, first + i);
                for (o, b) in op.iter_mut().zip(bp) {
                    let x = o.to_f32();
                    // (*b): sonst greift `ToPrimitive::to_f32(&self) -> Option<f32>`
                    *o = S::from_f32(x + (Sample::to_f32(*b) - x) * t);
                }
            }
        });
    out
}

impl Raster {
    /// `src` über dieses Bild legen. Größe und Bit-Tiefe müssen übereinstimmen.
    #[cfg(test)]
    pub fn composite(&mut self, src: &Raster, opacity: f32, mode: BlendMode) {
        self.composite_masked(src, opacity, mode, None);
    }

    /// Wie [`Raster::composite`], die Deckkraft pro Pixel mal `mask` (ausgewertete Maske).
    pub fn composite_masked(
        &mut self,
        src: &Raster,
        opacity: f32,
        mode: BlendMode,
        mask: Option<&Raster>,
    ) {
        let m = mask.map(crate::mask::factors);
        match (self, src) {
            (Raster::U8(d), Raster::U8(s)) => composite(d, s, opacity, mode, m),
            (Raster::U16(d), Raster::U16(s)) => composite(d, s, opacity, mode, m),
            (Raster::F32(d), Raster::F32(s)) => composite(d, s, opacity, mode, m),
            _ => panic!("composite: unterschiedliche Bit-Tiefen"),
        }
    }

    fn lerp_masked(&self, other: &Raster, t: f32, mask: Option<&Raster>) -> Raster {
        let (w, h) = self.dimensions();
        let m = mask.map(crate::mask::factors);
        match (self, other) {
            (Raster::U8(a), Raster::U8(b)) => Raster::U8(rebuild(w, h, lerp(a, b, t, m))),
            (Raster::U16(a), Raster::U16(b)) => Raster::U16(rebuild(w, h, lerp(a, b, t, m))),
            (Raster::F32(a), Raster::F32(b)) => Raster::F32(rebuild(w, h, lerp(a, b, t, m))),
            _ => panic!("lerp: unterschiedliche Bit-Tiefen"),
        }
    }

    /// Wie eine Effekt- oder Einstellungsebene über ihre Eingabe gelegt wird:
    /// Normal blendet über (auch Transparenz), andere Modi werden aufgelegt.
    /// Die Deckkraft pro Pixel mal `mask` (ausgewertete Maske).
    pub fn apply_layer_result_masked(
        &self,
        result: &Raster,
        opacity: f32,
        mode: BlendMode,
        mask: Option<&Raster>,
    ) -> Raster {
        if mode == BlendMode::Normal {
            if opacity >= 1.0 && mask.is_none() {
                return result.clone();
            }
            return self.lerp_masked(result, opacity, mask);
        }
        let mut out = self.clone();
        out.composite_masked(result, opacity, mode, mask);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::BitDepth;

    fn c(r: &Raster) -> [f32; 4] {
        r.color_at(0, 0)
    }

    #[test]
    fn normal_over_transparent_is_source() {
        for d in BitDepth::ALL {
            let mut dst = Raster::filled(1, 1, d, [0.0; 4]);
            dst.composite(
                &Raster::filled(1, 1, d, [1.0, 0.0, 0.0, 1.0]),
                1.0,
                BlendMode::Normal,
            );
            let v = c(&dst);
            assert!((v[0] - 1.0).abs() < 1e-3 && v[3] > 0.999, "{d:?} {v:?}");
        }
    }

    #[test]
    fn half_opacity_mixes() {
        let mut dst = Raster::filled(1, 1, BitDepth::U16, [0.0, 0.0, 0.0, 1.0]);
        dst.composite(
            &Raster::filled(1, 1, BitDepth::U16, [1.0; 4]),
            0.5,
            BlendMode::Normal,
        );
        assert!((c(&dst)[0] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn multiply_and_screen() {
        let base = Raster::filled(1, 1, BitDepth::U16, [0.5, 0.5, 0.5, 1.0]);
        let top = Raster::filled(1, 1, BitDepth::U16, [0.5, 0.5, 0.5, 1.0]);
        let mut m = base.clone();
        m.composite(&top, 1.0, BlendMode::Multiply);
        assert!((c(&m)[0] - 0.25).abs() < 1e-3);
        let mut s = base.clone();
        s.composite(&top, 1.0, BlendMode::Screen);
        assert!((c(&s)[0] - 0.75).abs() < 1e-3);
    }

    #[test]
    fn transparent_source_changes_nothing() {
        let base = Raster::filled(2, 2, BitDepth::U8, [0.2, 0.4, 0.6, 1.0]);
        let mut out = base.clone();
        out.composite(
            &Raster::filled(2, 2, BitDepth::U8, [1.0, 1.0, 1.0, 0.0]),
            1.0,
            BlendMode::Difference,
        );
        assert!(out.region_eq(&base, 0, 0, 2, 2));
    }
}
