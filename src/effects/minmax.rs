//! Minimum / Maximum wie in After Effects (aus GlitchR): jedes Pixel nimmt den hellsten
//! (Maximum – weiße Flächen wachsen) oder dunkelsten Wert um sich herum, innerhalb eines
//! Quadrats, Kreises, einer Raute oder einer gedrehten Linie bzw. Ellipse.
//!
//! Jede konvexe Form ist ein Stapel von Zeilen: das Extrem über die Zeilen eines gleitenden
//! Extrems entlang jeder Zeile (für jede Lauflänge einmal, van Herk / Gil–Werman) – auch
//! große Formen sind so schnell.

use std::sync::LazyLock;

use rayon::prelude::*;

use super::pixels::{luma, Px};
use super::{At, Effect};
use crate::params::{Param, Values};
use crate::raster::Raster;

pub struct MinMax;

#[cfg(test)]
const LINE: usize = 3;
const ELLIPSE: usize = 4;

static PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice(
            "operation",
            "Operation",
            &[
                "Maximum (white grows)",
                "Minimum (black grows)",
                "Maximum, then minimum",
                "Minimum, then maximum",
            ],
            0,
        )
        .tip("Maximum then minimum: closes small dark gaps · Minimum then maximum: removes small bright specks"),
        Param::slider("radius", "Radius", 0.0, 300.0, 6.0)
            .unit(" px")
            .decimals(1)
            .logarithmic()
            .tip("How far the areas grow"),
        Param::choice("shape", "Shape", &["Square", "Circle", "Diamond", "Line", "Ellipse"], 1)
            .tip("Line or ellipse: turned by the angle, so it grows in that direction only, into streaks"),
        Param::slider("angle", "Angle", -180.0, 180.0, 90.0)
            .unit("°")
            .tip("Of the line or ellipse: 90° grows up and down"),
        Param::slider("aspect", "Width", 1.0, 100.0, 30.0)
            .unit(" %")
            .tip("Of the ellipse across its direction"),
        Param::slider("balance", "Balance", -100.0, 100.0, 0.0)
            .unit(" %")
            .tip("Line and ellipse: grows more one way than the other – 100 %: only forwards, like a smear"),
        Param::choice(
            "channels",
            "On",
            &[
                "Each color channel",
                "Brightness (keeps the colors)",
                "Transparency only",
                "Colors and transparency",
            ],
            0,
        )
        .tip("Each channel on its own (colors shift where they meet) · Brightness: the brightest or darkest pixel taken whole"),
    ]
});

/// Die Form: für jeden Zeilenversatz dy (−reach..reach) der Lauf der x-Versätze x0..=x1;
/// ein leerer Lauf hat x1 < x0.
struct Blob {
    reach: i64,
    x0: Vec<i64>,
    x1: Vec<i64>,
}

fn blob(v: &Values) -> Blob {
    let r = v.num("radius") as f64;
    let shape = v.choice("shape");
    let a = (v.num("angle") as f64).to_radians();
    let (ca, sa) = (a.cos(), a.sin());
    let balance = v.num("balance") as f64 / 100.0;
    let back = if balance < 0.0 {
        r
    } else {
        r * (1.0 - balance).clamp(0.0, 1.0)
    };
    let fwd = if balance > 0.0 {
        r
    } else {
        r * (1.0 + balance).clamp(0.0, 2.0)
    };
    let minor = if shape == ELLIPSE {
        (r * v.num("aspect") as f64 / 100.0).max(0.5)
    } else {
        0.5
    };
    let reach = r.ceil() as i64;
    let rows = (2 * reach + 1) as usize;
    let (mut x0, mut x1) = (vec![1; rows], vec![0; rows]);
    for j in 0..rows {
        let dy = (j as i64 - reach) as f64;
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        for dxi in -reach..=reach {
            let dx = dxi as f64;
            let inside = match shape {
                0 => true,
                1 => dx * dx + dy * dy <= r * r + 0.25,
                2 => dx.abs() + dy.abs() <= r + 0.5,
                _ => {
                    // gespiegelt: ein Pixel nimmt aus der Form hinter sich, die Flächen wachsen nach vorn
                    let u = -(dx * ca + dy * sa);
                    let w = dx * sa - dy * ca;
                    let half = if u >= 0.0 { fwd } else { back };
                    if half <= 0.0 {
                        u == 0.0 && w.abs() <= minor
                    } else {
                        (u / half).powi(2) + (w / minor).powi(2) <= 1.0 + 1e-9
                            || (u.abs() < 0.5 && w.abs() <= minor)
                    }
                }
            };
            if inside {
                lo = lo.min(dxi);
                hi = hi.max(dxi);
            }
        }
        if lo <= hi {
            x0[j] = lo;
            x1[j] = hi;
        }
    }
    Blob { reach, x0, x1 }
}

fn pick<T: PartialOrd + Copy>(a: T, b: T, max: bool) -> T {
    if max == (a > b) {
        a
    } else {
        b
    }
}

/// Maximum (oder Minimum) von `a` über die Form um jedes Pixel; außerhalb des Bildes zählt nichts.
fn extreme<T: PartialOrd + Copy + Send + Sync>(
    a: &[T],
    w: usize,
    h: usize,
    b: &Blob,
    max: bool,
    none: T,
) -> Vec<T> {
    let rows = b.x0.len();
    let mut result = vec![none; w * h];
    let mut lengths: Vec<usize> = (0..rows)
        .filter(|&j| b.x1[j] >= b.x0[j])
        .map(|j| (b.x1[j] - b.x0[j] + 1) as usize)
        .collect();
    lengths.sort_unstable();
    lengths.dedup();
    // vom linken Rand bis x in jeder Zeile: für Läufe, die links vom Bild beginnen
    let mut prefix = vec![none; w * h];
    prefix.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let mut acc = none;
        for (x, p) in row.iter_mut().enumerate() {
            acc = pick(acc, a[y * w + x], max);
            *p = acc;
        }
    });
    for len in lengths {
        // runs[y·w + x] = Extrem von a[x .. x+len−1] in Zeile y
        let mut runs = vec![none; w * h];
        runs.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
            let row = &a[y * w..(y + 1) * w];
            let (mut g, mut hh) = (vec![none; w], vec![none; w]);
            let mut start = 0;
            while start < w {
                let end = (start + len).min(w);
                let mut acc = none;
                for x in start..end {
                    acc = pick(acc, row[x], max);
                    g[x] = acc;
                }
                acc = none;
                for x in (start..end).rev() {
                    acc = pick(acc, row[x], max);
                    hh[x] = acc;
                }
                start = end;
            }
            for x in 0..w {
                let last = x + len - 1;
                out[x] = if last < w {
                    pick(hh[x], g[last], max)
                } else {
                    hh[x]
                };
            }
        });
        for j in 0..rows {
            if b.x1[j] < b.x0[j] || (b.x1[j] - b.x0[j] + 1) as usize != len {
                continue;
            }
            let dy = j as i64 - b.reach;
            let dx0 = b.x0[j];
            result.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
                let sy = y as i64 + dy;
                if sy < 0 || sy >= h as i64 {
                    return;
                }
                let srow = sy as usize * w;
                for (x, o) in out.iter_mut().enumerate() {
                    let sx = x as i64 + dx0;
                    let value = if sx < 0 {
                        let inside = len as i64 + sx;
                        if inside <= 0 {
                            continue;
                        }
                        prefix[srow + (inside as usize).min(w) - 1]
                    } else if sx >= w as i64 {
                        continue;
                    } else {
                        runs[srow + sx as usize]
                    };
                    *o = pick(*o, value, max);
                }
            });
        }
    }
    // ein Pixel, das kein Lauf erreichte: bleibt
    for (i, r) in result.iter_mut().enumerate() {
        if *r == none {
            *r = a[i];
        }
    }
    result
}

/// Ein Maximum oder Minimum über die Form im Kanal-Modus `mode`.
fn pass(px: &Px, b: &Blob, max: bool, mode: usize) -> Px {
    let (w, h) = (px.w, px.h);
    let mut out = px.data.clone();
    if mode == 1 {
        // erst die Helligkeit, die Farbe dahinter: das extreme Pixel kommt ganz mit
        let key: Vec<u64> = px
            .data
            .iter()
            .enumerate()
            .map(|(i, &c)| ((luma(c).clamp(0.0, 1.0) * 65535.0) as u64) << 32 | i as u64)
            .collect();
        let none = if max { 0 } else { u64::MAX };
        let r = extreme(&key, w, h, b, max, none);
        for (i, k) in r.into_iter().enumerate() {
            let src = px.data[(k & 0xFFFF_FFFF) as usize];
            out[i] = [src[0], src[1], src[2], px.data[i][3]];
        }
    } else {
        let channels: &[usize] = match mode {
            2 => &[3],
            3 => &[0, 1, 2, 3],
            _ => &[0, 1, 2],
        };
        let none = if max {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
        for &ch in channels {
            let a: Vec<f32> = px.data.iter().map(|c| c[ch]).collect();
            for (i, v) in extreme(&a, w, h, b, max, none).into_iter().enumerate() {
                out[i][ch] = v;
            }
        }
    }
    Px { w, h, data: out }
}

impl Effect for MinMax {
    fn id(&self) -> &'static str {
        "minmax"
    }
    fn name(&self) -> &'static str {
        "Minimum / Maximum"
    }
    fn params(&self) -> &'static [Param] {
        &PARAMS
    }
    fn margin(&self, v: &Values) -> u32 {
        let r = v.num("radius").ceil() as u32 + 1;
        if v.choice("operation") >= 2 {
            2 * r
        } else {
            r
        }
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        if v.num("radius") < 0.5 {
            return src.clone();
        }
        let px = Px::of(src);
        let b = blob(v);
        let mode = v.choice("channels");
        let out = match v.choice("operation") {
            0 => pass(&px, &b, true, mode),
            1 => pass(&px, &b, false, mode),
            2 => pass(&pass(&px, &b, true, mode), &b, false, mode),
            _ => pass(&pass(&px, &b, false, mode), &b, true, mode),
        };
        out.into_raster(src.depth())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Value;
    use crate::raster::BitDepth;

    fn dot() -> Raster {
        Raster::from_fn(21, 21, BitDepth::U8, |x, y| {
            if x == 10 && y == 10 {
                [1.0; 4]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        })
    }

    #[test]
    fn maximum_grows_a_circle() {
        let src = dot();
        let mut v = Values::defaults(MinMax.params());
        v.set("radius", Value::Num(4.0));
        let out = MinMax.apply(&src, &v, At::whole(&src));
        assert!(out.color_at(14, 10)[0] > 0.99);
        assert!(out.color_at(13, 13)[0] < 0.01, "outside the circle");
        assert!(out.color_at(16, 10)[0] < 0.01);
        // Minimum, dann Maximum entfernt den Punkt
        v.set("operation", Value::Choice(3));
        let out = MinMax.apply(&src, &v, At::whole(&src));
        assert!(out.color_at(10, 10)[0] < 0.01);
    }

    #[test]
    fn a_line_grows_in_one_direction() {
        let src = dot();
        let mut v = Values::defaults(MinMax.params());
        v.set("radius", Value::Num(5.0));
        v.set("shape", Value::Choice(LINE));
        v.set("angle", Value::Num(0.0));
        v.set("balance", Value::Num(100.0));
        let out = MinMax.apply(&src, &v, At::whole(&src));
        let right = out.color_at(14, 10)[0];
        let left = out.color_at(6, 10)[0];
        assert!(right > 0.99 && left < 0.01, "{right} {left}");
        assert!(out.color_at(10, 12)[0] < 0.01);
    }

    #[test]
    fn brightness_mode_keeps_whole_colors() {
        let src = Raster::from_fn(9, 9, BitDepth::U8, |x, _| {
            if x == 4 {
                [1.0, 0.8, 0.2, 1.0]
            } else {
                [0.1, 0.2, 0.9, 1.0]
            }
        });
        let mut v = Values::defaults(MinMax.params());
        v.set("radius", Value::Num(2.0));
        v.set("channels", Value::Choice(1));
        let out = MinMax.apply(&src, &v, At::whole(&src));
        let c = out.color_at(5, 4);
        assert!(
            (c[0] - 1.0).abs() < 0.01 && (c[2] - 0.2).abs() < 0.01,
            "{c:?}"
        );
    }
}
