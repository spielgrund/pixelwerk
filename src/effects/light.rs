//! Licht aus GlitchR: Glow, Light Leaks, Light Rays, Light Streaks und Drop Shadow.
//!
//! Gerechnet wird wahrnehmungsnah (sRGB 0..1) wie im Original. Effekte, die weit lesen
//! (Unschärfe, Streifen), melden ihre Reichweite über `margin`.

use std::f64::consts::PI;
use std::sync::LazyLock;

use rayon::prelude::*;

use super::pixels::{gauss, gauss_margin, luma, Px};
use super::{At, Effect, WHOLE};
use crate::noise::Noise;
use crate::params::{Param, Values};
use crate::raster::Raster;
use crate::rng::Seq;

const COLOR_MODES: &[&str] = &["From picture", "White", "Custom"];
const BLENDS: &[&str] = &["Screen", "Add"];
const BLEND_TIP: &str = "Screen: soft, never above white · Add: stronger, burns out sooner";

/// Die hellen Teile als Rot-, Grün- und Blauebene: weich an der Schwelle über `knee`
/// abgeschnitten, in ihrer Farbe (0), weiß (1) oder `custom` (2).
fn bright_parts(
    px: &Px,
    threshold: f64,
    knee: f64,
    mode: usize,
    custom: [f32; 4],
    saturation: f64,
) -> [Vec<f32>; 3] {
    let n = px.data.len();
    let rgb: Vec<[f32; 3]> = px
        .data
        .par_iter()
        .map(|&c| {
            let light = luma(c).clamp(0.0, 1.0) as f64;
            let t = if knee <= 0.0 {
                if light >= threshold {
                    1.0
                } else {
                    0.0
                }
            } else {
                let t = ((light - threshold + knee) / (2.0 * knee)).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let amount = t * c[3] as f64;
            if amount <= 0.0 {
                return [0.0; 3];
            }
            let mut v = match mode {
                1 => [light; 3],
                2 => [custom[0], custom[1], custom[2]].map(|k| k as f64 * light),
                _ => [c[0], c[1], c[2]].map(|k| k.max(0.0) as f64),
            };
            if saturation != 1.0 {
                let m = 0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2];
                v = v.map(|k| (m + (k - m) * saturation).max(0.0));
            }
            v.map(|k| (k * amount) as f32)
        })
        .collect();
    let mut planes = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for (i, c) in rgb.into_iter().enumerate() {
        for k in 0..3 {
            planes[k][i] = c[k];
        }
    }
    planes
}

/// Ebene bei (x, y), bilinear, außerhalb 0.
fn sample(plane: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = ((x - x0) as f32, (y - y0) as f32);
    let at = |xx: f64, yy: f64| {
        if xx < 0.0 || yy < 0.0 || xx >= w as f64 || yy >= h as f64 {
            0.0
        } else {
            plane[yy as usize * w + xx as usize]
        }
    };
    let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1.0, y0) * fx;
    let bottom = at(x0, y0 + 1.0) * (1.0 - fx) + at(x0 + 1.0, y0 + 1.0) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// Summe über n von decay^n · Ebene n Pixel zurück entlang des Streifens – ein exponentieller
/// Streifen von etwa `length` Pixeln, in Durchgängen mit sich verdoppelnden Schritten. `back`
/// liefert den Einheitsschritt zurück an einem Pixel (`None`: der Streifen endet davor).
fn streak(
    plane: &[f32],
    w: usize,
    h: usize,
    length: f64,
    back: &(dyn Fn(usize, usize, f64) -> Option<[f64; 2]> + Sync),
) -> Vec<f32> {
    let decay = (-3.0 / length.max(1.0)).exp();
    let passes = ((length * 1.3).max(2.0).ln() / 2f64.ln()).ceil() as u32;
    let mut cur = plane.to_vec();
    let mut step = 1.0;
    for _ in 0..passes {
        let k = decay.powf(step) as f32;
        let src = &cur;
        let next: Vec<f32> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                match back(x, y, step) {
                    None => src[i],
                    Some(d) => {
                        src[i]
                            + k * sample(src, w, h, x as f64 - d[0] * step, y as f64 - d[1] * step)
                    }
                }
            })
            .collect();
        cur = next;
        step *= 2.0;
    }
    cur
}

/// Wie weit [`streak`] zurückliest.
fn streak_reach(length: f64) -> u32 {
    let passes = ((length * 1.3).max(2.0).ln() / 2f64.ln()).ceil() as i32;
    2f64.powi(passes) as u32 + 1
}

/// Lichtebenen über das Bild: aufgehellt (Screen), addiert oder allein auf Schwarz.
fn lay(px: &Px, light: &[Vec<f32>; 3], add: bool, only: bool) -> Px {
    let data = px
        .data
        .par_iter()
        .enumerate()
        .map(|(i, &c)| {
            let ch = |base: f32, l: f32| {
                let e = (-l as f64).exp() as f32;
                if only {
                    1.0 - e
                } else if add {
                    base + l
                } else {
                    base + (1.0 - base.min(1.0)) * (1.0 - e)
                }
            };
            [
                ch(c[0], light[0][i]),
                ch(c[1], light[1][i]),
                ch(c[2], light[2][i]),
                if only { 1.0 } else { c[3] },
            ]
        })
        .collect();
    Px {
        w: px.w,
        h: px.h,
        data,
    }
}

/// Filmische Tonkurve (ACES nach Narkowicz) mit Belichtung, Lichtern und Tiefen.
fn tonemap(px: &mut Px, exposure: f64, highlights: f64, shadows: f64) {
    let gain = 2f64.powf(exposure);
    let table: Vec<f64> = (0..1024)
        .map(|k| {
            let x = k as f64 / 1023.0 * 4.0;
            let aces = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
            let shoulder = highlights.min(1.0);
            let mut y = x.min(1.0) * (1.0 - shoulder) + aces * shoulder;
            if highlights > 1.0 {
                let e = highlights - 1.0;
                let s = ((y - 0.3) / 0.4).clamp(0.0, 1.0);
                y += e * 1.2 * (y - 0.5) * s * s * (3.0 - 2.0 * s);
            }
            if shadows != 0.0 {
                y += (y.powf(2f64.powf(-shadows)) - y) * (1.0 - y) * (1.0 - y);
            }
            y.clamp(0.0, 1.0)
        })
        .collect();
    let curve = |x: f64| {
        let pos = (x / 4.0 * 1023.0).clamp(0.0, 1023.0);
        let k = (pos as usize).min(1022);
        let f = pos - k as f64;
        table[k] * (1.0 - f) + table[k + 1] * f
    };
    px.data.par_iter_mut().for_each(|p| {
        let lin = |c: f32| (c.max(0.0) as f64).powf(2.2) * gain;
        let (r, g, b) = (lin(p[0]), lin(p[1]), lin(p[2]));
        let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if l <= 1e-6 {
            p[0] = 0.0;
            p[1] = 0.0;
            p[2] = 0.0;
            return;
        }
        let cl = curve(l);
        let k = cl / l;
        let over = ((l * k - 0.8) / 0.2).clamp(0.0, 1.0) * highlights.min(1.0) * 0.5;
        let ch = |v0: f64| {
            (v0 * k + (cl - v0 * k) * over)
                .clamp(0.0, 1.0)
                .powf(1.0 / 2.2) as f32
        };
        p[0] = ch(r);
        p[1] = ch(g);
        p[2] = ch(b);
    });
}

// --- Glow ---------------------------------------------------------------------

/// Die hellen Teile strahlen in ihre Umgebung: weich in drei Größen, mit Farbsaum, Streifen
/// wie durch ein anamorphotisches Objektiv und filmischer Tonkurve.
pub struct Glow;

static GLOW_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("threshold", "Threshold", 0.0, 100.0, 60.0)
            .unit(" %")
            .tip("From which brightness on the picture glows"),
        Param::slider("knee", "Softness", 0.0, 100.0, 30.0)
            .unit(" %")
            .tip("How gently the glow sets in around the threshold"),
        Param::slider("strength", "Strength", 0.0, 300.0, 100.0).unit(" %"),
        Param::slider("radius", "Radius", 1.0, 300.0, 20.0)
            .unit(" px")
            .logarithmic()
            .tip("How far the glow reaches; it falls off in three sizes for a soft, deep halo"),
        Param::choice("color", "Color", COLOR_MODES, 0)
            .tip("From picture: every light glows in its own color"),
        Param::color("glow_color", "Glow color", [1.0, 0.69, 0.376, 1.0]).tip("For “Custom”"),
        Param::slider("saturation", "Saturation", 0.0, 300.0, 100.0).unit(" %"),
        Param::slider("fringe", "Color fringe", 0.0, 100.0, 20.0)
            .unit(" %")
            .tip("Red reaches further than blue: colored rims around the lights"),
        Param::choice("blend", "Blend", BLENDS, 0).tip(BLEND_TIP),
        Param::toggle("glow_only", "Glow only", false)
            .tip("Shows only the glow on black, e.g. to blend it yourself in the layer"),
        Param::slider("streak", "Streaks", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("Long light streaks through the brightest spots, like with an anamorphic lens"),
        Param::slider("streak_length", "Streak length", 10.0, 2000.0, 300.0)
            .unit(" px")
            .logarithmic(),
        Param::slider("streak_angle", "Streak angle", 0.0, 180.0, 0.0)
            .unit("°")
            .tip("0° = horizontal"),
        Param::choice("tonemap", "Tone mapping", &["Off", "Filmic"], 0)
            .tip("Filmic: bright parts roll off softly instead of burning out"),
        Param::slider("exposure", "Exposure", -200.0, 200.0, 0.0)
            .unit(" %")
            .tip("Hundredths of a stop: −100 % halves the light, +100 % doubles it"),
        Param::slider("highlights", "Highlights", 0.0, 300.0, 60.0)
            .unit(" %")
            .tip("Filmic shoulder up to 100 %; above, more contrast in the lights"),
        Param::slider("shadows", "Shadows", -100.0, 100.0, 0.0)
            .unit(" %")
            .tip("Negative: deeper shadows · positive: lifted shadows"),
    ]
});

/// Streifen durch die hellsten Stellen (über 0.5), in beide Richtungen.
fn glow_streaks(plane: &[f32], w: usize, h: usize, dx: f64, dy: f64, length: f64) -> Vec<f32> {
    const TAPS: i32 = 40;
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as f64, (i / w) as f64);
            let (mut sum, mut weights) = (0.0, 0.0);
            for k in -TAPS..=TAPS {
                let t = k as f64 / TAPS as f64;
                let weight = (1.0 - t.abs()).powi(3);
                let sx = (x + dx * t * length).round();
                let sy = (y + dy * t * length).round();
                weights += weight;
                if sx < 0.0 || sy < 0.0 || sx >= w as f64 || sy >= h as f64 {
                    continue;
                }
                let l = plane[sy as usize * w + sx as usize] - 0.5;
                if l > 0.0 {
                    sum += l as f64 * 2.0 * weight;
                }
            }
            (sum / weights * 2.5) as f32
        })
        .collect()
}

impl Effect for Glow {
    fn id(&self) -> &'static str {
        "glow"
    }
    fn name(&self) -> &'static str {
        "Glow"
    }
    fn params(&self) -> &'static [Param] {
        &GLOW_PARAMS
    }
    fn margin(&self, v: &Values) -> u32 {
        let r = v.num("radius") as f64 * (1.0 + v.num("fringe") as f64 / 100.0 * 0.8);
        let streak = if v.num("streak") > 0.0 {
            (v.num("streak_length") * 1.3) as u32 + 1
        } else {
            0
        };
        gauss_margin(r * 6.0).max(streak)
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let px = Px::of(src);
        let (w, h, n) = (px.w, px.h, px.data.len());
        let lights = bright_parts(
            &px,
            v.num("threshold") as f64 / 100.0,
            v.num("knee") as f64 / 200.0,
            v.choice("color"),
            v.color("glow_color"),
            v.num("saturation") as f64 / 100.0,
        );
        let radius = v.num("radius") as f64;
        let fringe = v.num("fringe") as f64 / 100.0;
        let bloom = |plane: &[f32], stretch: f64| {
            let a = gauss(plane, w, h, radius * stretch);
            let b = gauss(plane, w, h, radius * stretch * 2.5);
            let c = gauss(plane, w, h, radius * stretch * 6.0);
            (0..n)
                .map(|i| 0.55 * a[i] + 0.3 * b[i] + 0.25 * c[i])
                .collect::<Vec<f32>>()
        };
        let glow = [
            bloom(&lights[0], 1.0 + fringe * 0.8),
            bloom(&lights[1], 1.0),
            bloom(&lights[2], 1.0 - fringe * 0.45),
        ];
        let streak = v.num("streak") as f64 / 100.0;
        let streaks = (streak > 0.0).then(|| {
            let a = (v.num("streak_angle") as f64).to_radians();
            let len = v.num("streak_length") as f64;
            [
                glow_streaks(
                    &lights[0],
                    w,
                    h,
                    a.cos(),
                    a.sin(),
                    len * (1.0 + fringe * 0.3),
                ),
                glow_streaks(&lights[1], w, h, a.cos(), a.sin(), len),
                glow_streaks(
                    &lights[2],
                    w,
                    h,
                    a.cos(),
                    a.sin(),
                    len * (1.0 - fringe * 0.2),
                ),
            ]
        });
        // Unschärfe verteilt ein Licht dünn: kleine Lichter brauchen viel Verstärkung
        let k = v.num("strength") / 100.0 * 3.5;
        let ks = (streak * 3.0) as f32;
        let light: [Vec<f32>; 3] = std::array::from_fn(|c| {
            (0..n)
                .map(|i| glow[c][i] * k + streaks.as_ref().map_or(0.0, |s| s[c][i]) * ks)
                .collect()
        });
        let add = v.choice("blend") == 1;
        let only = v.bool("glow_only");
        // Wie im Original: Screen ohne Exponentialkurve
        let mut out = Px {
            w,
            h,
            data: px
                .data
                .par_iter()
                .enumerate()
                .map(|(i, &c)| {
                    let ch = |base: f32, l: f32| {
                        let base = if only { 0.0 } else { base };
                        if add {
                            base + l
                        } else {
                            base + (1.0 - base.min(1.0)) * l.min(1.0)
                        }
                    };
                    [
                        ch(c[0], light[0][i]),
                        ch(c[1], light[1][i]),
                        ch(c[2], light[2][i]),
                        if only { 1.0 } else { c[3] },
                    ]
                })
                .collect(),
        };
        if v.choice("tonemap") == 1 {
            tonemap(
                &mut out,
                v.num("exposure") as f64 / 100.0,
                v.num("highlights") as f64 / 100.0,
                v.num("shadows") as f64 / 100.0,
            );
        }
        out.into_raster(src.depth())
    }
}

// --- Light Streaks --------------------------------------------------------------

/// Streifen aus den hellen Teilen: Stern wie ein Sternfilter, anamorphotischer Flare oder
/// Bewegungsstreifen in eine Richtung.
pub struct LightStreaks;

static STREAKS_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("mode", "Streaks", &["Star", "Anamorphic", "One direction"], 0).tip(
            "Star: rays like a star filter · Anamorphic: a long horizontal flare both ways · One direction: a motion streak",
        ),
        Param::slider("rays", "Rays", 2.0, 16.0, 6.0)
            .decimals(0)
            .tip("Star: how many rays every light gets"),
        Param::slider("angle", "Angle", 0.0, 360.0, 15.0).unit("°"),
        Param::slider("length", "Length", 5.0, 3000.0, 250.0)
            .unit(" px")
            .logarithmic(),
        Param::slider("strength", "Strength", 0.0, 400.0, 100.0).unit(" %"),
        Param::slider("threshold", "Threshold", 0.0, 100.0, 70.0)
            .unit(" %")
            .tip("From which brightness on the picture streaks"),
        Param::slider("knee", "Softness", 0.0, 100.0, 30.0)
            .unit(" %")
            .tip("How gently it sets in around the threshold"),
        Param::slider("thickness", "Thickness", 0.0, 100.0, 0.0)
            .unit(" px")
            .tip("Softens the lights first: wider, smoother streaks"),
        Param::choice("color", "Color", COLOR_MODES, 0).tip(
            "From picture: every light streaks in its own color · Custom: e.g. blue for the anamorphic look",
        ),
        Param::color("streak_color", "Streak color", [0.353, 0.608, 1.0, 1.0]).tip("For “Custom”"),
        Param::slider("saturation", "Saturation", 0.0, 300.0, 100.0).unit(" %"),
        Param::slider("fringe", "Color fringe", 0.0, 100.0, 20.0)
            .unit(" %")
            .tip("Red reaches further than blue: colored ends"),
        Param::choice("blend", "Blend", BLENDS, 0).tip(BLEND_TIP),
        Param::toggle("streaks_only", "Streaks only", false)
            .tip("Shows only the streaks on black, e.g. to blend them yourself in the layer"),
    ]
});

impl Effect for LightStreaks {
    fn id(&self) -> &'static str {
        "light_streaks"
    }
    fn name(&self) -> &'static str {
        "Light Streaks"
    }
    fn params(&self) -> &'static [Param] {
        &STREAKS_PARAMS
    }
    fn margin(&self, v: &Values) -> u32 {
        let len = v.num("length") as f64 * (1.0 + v.num("fringe") as f64 / 100.0 * 0.3);
        streak_reach(len) + gauss_margin(v.num("thickness") as f64 * 0.5)
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let px = Px::of(src);
        let (w, h, n) = (px.w, px.h, px.data.len());
        let mut planes = bright_parts(
            &px,
            v.num("threshold") as f64 / 100.0,
            v.num("knee") as f64 / 200.0,
            v.choice("color"),
            v.color("streak_color"),
            v.num("saturation") as f64 / 100.0,
        );
        let thickness = v.num("thickness") as f64;
        if thickness > 0.0 {
            planes = std::array::from_fn(|c| gauss(&planes[c], w, h, thickness * 0.5));
        }
        let mode = v.choice("mode");
        let length = v.num("length") as f64;
        let fringe = v.num("fringe") as f64 / 100.0;
        let angle = (v.num("angle") as f64).to_radians();
        let rays = v.num("rays").round().max(2.0) as usize;
        let dirs: Vec<[f64; 2]> = match mode {
            0 => (0..rays)
                .map(|k| {
                    let a = angle + 2.0 * PI * k as f64 / rays as f64;
                    [a.cos(), -a.sin()]
                })
                .collect(),
            1 => vec![[angle.cos(), -angle.sin()], [-angle.cos(), angle.sin()]],
            _ => vec![[angle.cos(), -angle.sin()]],
        };
        let gain = v.num("strength") / 100.0
            * match mode {
                1 => 0.14,
                2 => 0.12,
                _ => 0.09,
            };
        let light: [Vec<f32>; 3] = std::array::from_fn(|ch| {
            let l = length
                * (1.0
                    + fringe
                        * match ch {
                            0 => 0.3,
                            2 => -0.2,
                            _ => 0.0,
                        });
            let plane = &planes[ch];
            let mut sum = vec![0.0f32; n];
            for &d in &dirs {
                let s = streak(plane, w, h, l, &move |_, _, _| Some(d));
                for i in 0..n {
                    sum[i] += s[i] - plane[i];
                }
            }
            sum.iter_mut().for_each(|s| *s *= gain);
            sum
        });
        lay(&px, &light, v.choice("blend") == 1, v.bool("streaks_only")).into_raster(src.depth())
    }
}

// --- Light Rays -----------------------------------------------------------------

/// Strahlen aus einem Punkt wie Sonnenstrahlen im Dunst: aus den hellen Teilen oder von einem
/// Licht hinter dem Bild, das durch die hellen Teile scheint.
pub struct LightRays;

static RAYS_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("x", "Point X", -50.0, 150.0, 50.0)
            .unit(" %")
            .decimals(1)
            .tip("Where the rays come from, in percent of the canvas"),
        Param::slider("y", "Point Y", -50.0, 150.0, 35.0)
            .unit(" %")
            .decimals(1),
        Param::choice("source", "Rays from", &["Bright parts", "Light behind the picture"], 0).tip(
            "Bright parts: the bright parts streak away from the point · Light behind the picture: a light at the point shines through the bright parts, the dark ones cast shadows",
        ),
        Param::slider("light_size", "Light size", 1.0, 100.0, 20.0)
            .unit(" %")
            .tip("Light behind the picture: of the shorter side"),
        Param::slider("length", "Length", 5.0, 3000.0, 400.0)
            .unit(" px")
            .logarithmic(),
        Param::slider("strength", "Strength", 0.0, 400.0, 100.0).unit(" %"),
        Param::slider("breakup", "Breakup", 0.0, 100.0, 40.0)
            .unit(" %")
            .tip("Breaks the light up into single beams"),
        Param::slider("beams", "Beams", 2.0, 200.0, 40.0)
            .decimals(0)
            .tip("How many beams around the point"),
        Param::slider("threshold", "Threshold", 0.0, 100.0, 65.0)
            .unit(" %")
            .tip("From which brightness on the picture gives rays (or lets the light through)"),
        Param::slider("knee", "Softness", 0.0, 100.0, 30.0).unit(" %"),
        Param::choice("color", "Color", COLOR_MODES, 0),
        Param::color("ray_color", "Ray color", [1.0, 0.89, 0.69, 1.0])
            .tip("For “Custom” and the light behind the picture"),
        Param::slider("saturation", "Saturation", 0.0, 300.0, 100.0).unit(" %"),
        Param::choice("blend", "Blend", BLENDS, 0).tip(BLEND_TIP),
        Param::toggle("rays_only", "Rays only", false)
            .tip("Shows only the rays on black, e.g. to blend them yourself in the layer"),
        Param::slider("variation", "Variation", 0.0, 100.0, 0.0)
            .tip("Other beams with the same look"),
    ]
});

impl Effect for LightRays {
    fn id(&self) -> &'static str {
        "light_rays"
    }
    fn name(&self) -> &'static str {
        "Light Rays"
    }
    fn params(&self) -> &'static [Param] {
        &RAYS_PARAMS
    }
    fn margin(&self, v: &Values) -> u32 {
        streak_reach(v.num("length") as f64)
    }
    fn apply(&self, src: &Raster, v: &Values, at: At) -> Raster {
        let px = Px::of(src);
        let (w, h, n) = (px.w, px.h, px.data.len());
        let [cx, cy] = at.center(v.num("x"), v.num("y")).map(|c| c as f64 + 0.5);
        let behind = v.choice("source") == 1;
        let ray_color = v.color("ray_color");
        let mut planes = bright_parts(
            &px,
            v.num("threshold") as f64 / 100.0,
            v.num("knee") as f64 / 200.0,
            if behind { 1 } else { v.choice("color") },
            ray_color,
            v.num("saturation") as f64 / 100.0,
        );
        let [cw, chh] = at.canvas;
        let light_r = cw.min(chh) as f64 * v.num("light_size") as f64 / 100.0;
        let breakup = v.num("breakup") as f64 / 100.0;
        let ring = v.num("beams") as f64 / (2.0 * PI);
        let noise = Noise::new(v.num("variation") as u64);
        let factors: Vec<(f32, f32)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let dx = (i % w) as f64 + 0.5 - cx;
                let dy = (i / w) as f64 + 0.5 - cy;
                let disk = if behind {
                    let d = (dx * dx + dy * dy).sqrt() / light_r;
                    (1.0 - d * d).max(0.0).powf(1.5)
                } else {
                    1.0
                };
                let mut k = 1.0;
                if breakup > 0.0 {
                    let a = dy.atan2(dx);
                    let b = noise.fbm(a.cos() * ring + 3.3, a.sin() * ring, 3);
                    k *= 1.0 - breakup + breakup * (b * 1.8 + 0.5).clamp(0.0, 1.0).powf(1.5);
                }
                (disk as f32, k as f32)
            })
            .collect();
        for i in 0..n {
            let (disk, k) = factors[i];
            if behind {
                // Ein weiches Licht am Punkt, durchgelassen, wo das Bild hell ist
                let through = planes[0][i];
                for (c, plane) in planes.iter_mut().enumerate() {
                    plane[i] = through * disk * ray_color[c] * k;
                }
            } else {
                for plane in planes.iter_mut() {
                    plane[i] *= k;
                }
            }
        }
        let gain = v.num("strength") / 100.0 * if behind { 0.05 } else { 0.04 };
        let length = v.num("length") as f64;
        let back = move |x: usize, y: usize, step: f64| {
            let dx = x as f64 + 0.5 - cx;
            let dy = y as f64 + 0.5 - cy;
            let d = (dx * dx + dy * dy).sqrt();
            // nicht über den Punkt hinaus zurück
            (d >= step).then(|| [dx / d, dy / d])
        };
        let light: [Vec<f32>; 3] = std::array::from_fn(|c| {
            let mut s = streak(&planes[c], w, h, length, &back);
            s.iter_mut().for_each(|v| *v *= gain);
            s
        });
        lay(&px, &light, v.choice("blend") == 1, v.bool("rays_only")).into_raster(src.depth())
    }
}

// --- Light Leaks ----------------------------------------------------------------

/// Lichtlecks wie auf Film: warmes Licht, das von den Rändern, aus einer Ecke, als Band oder
/// in Flecken über das Bild blutet – vom Rand zum Kern durch eine Palette, der Kern brennt aus.
pub struct LightLeaks;

static LEAKS_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice(
            "style",
            "Leaks",
            &["From the edges", "Corner burst", "Band across", "Blobs"],
            0,
        )
        .tip("From the edges: bleeding in from a side · Corner burst: flaring out of a corner · Band across: a glowing band through the picture · Blobs: patches anywhere"),
        Param::choice(
            "side",
            "Side",
            &["Left", "Right", "Top", "Bottom", "Left and right", "All around"],
            4,
        )
        .tip("From the edges"),
        Param::slider("count", "Count", 1.0, 12.0, 3.0)
            .decimals(0)
            .tip("How many leaks"),
        Param::slider("size", "Size", 5.0, 200.0, 55.0)
            .unit(" %")
            .tip("Of the shorter side"),
        Param::slider("angle", "Angle", 0.0, 180.0, 60.0)
            .unit("°")
            .tip("Of the band"),
        Param::slider("ragged", "Ragged", 0.0, 100.0, 45.0)
            .unit(" %")
            .tip("Uneven, torn outlines"),
        Param::choice(
            "palette",
            "Palette",
            &["Warm", "Sunset", "Magenta", "Cool", "Rainbow", "Custom"],
            0,
        )
        .tip("From the rim to the core of every leak"),
        Param::color("color1", "Rim color", [0.847, 0.063, 0.29, 1.0]).tip("For “Custom”"),
        Param::color("color2", "Core color", [1.0, 0.69, 0.25, 1.0]).tip("For “Custom”"),
        Param::slider("strength", "Strength", 0.0, 300.0, 100.0).unit(" %"),
        Param::slider("burn", "Burn", 0.0, 100.0, 40.0)
            .unit(" %")
            .tip("The cores burn out towards white"),
        Param::slider("wash", "Wash out", 0.0, 100.0, 30.0)
            .unit(" %")
            .tip("The picture loses contrast under the leaks, like fogged film"),
        Param::choice("blend", "Blend", BLENDS, 0).tip(BLEND_TIP),
        Param::toggle("leaks_only", "Leaks only", false)
            .tip("Shows only the light on black, e.g. to blend it yourself in the layer"),
        Param::slider("variation", "Variation", 0.0, 100.0, 0.0)
            .tip("Other leaks with the same look"),
    ]
});

/// Palette vom Rand (0) zum Kern (1).
fn leak_color(palette: usize, t: f64, c1: [f32; 4], c2: [f32; 4]) -> [f64; 3] {
    let hexes: &[u32] = match palette {
        1 => &[0xB0106E, 0xFF2A30, 0xFF8A2C, 0xFFE0A0],
        2 => &[0x6A10FF, 0xF0189A, 0xFF5AA8, 0xFFD6EC],
        3 => &[0x1030FF, 0x1488FF, 0x40D8FF, 0xD8FAFF],
        4 => {
            let h = (t * 0.85 + 0.95) % 1.0;
            let f = |n: f64| {
                let k = (n + h * 6.0) % 6.0;
                1.0 - k.min(4.0 - k).clamp(0.0, 1.0)
            };
            return [f(5.0), f(3.0), f(1.0)];
        }
        5 => &[],
        _ => &[0xFF1800, 0xFF4A00, 0xFF9A18, 0xFFE2A0],
    };
    let stops: Vec<[f64; 3]> = if palette == 5 {
        let c = |k: [f32; 4]| [k[0] as f64, k[1] as f64, k[2] as f64];
        vec![c(c1), c(c2), c(c2), [1.0; 3]]
    } else {
        hexes
            .iter()
            .map(|&x| super::pixels::hex(x).map(|k| k as f64))
            .collect()
    };
    let p = t.clamp(0.0, 1.0) * (stops.len() - 1) as f64;
    let i = (p as usize).min(stops.len() - 2);
    let f = p - i as f64;
    std::array::from_fn(|k| stops[i][k] * (1.0 - f) + stops[i + 1][k] * f)
}

struct Leak {
    x: f64,
    y: f64,
    along: f64,
    across: f64,
    cos: f64,
    sin: f64,
    power: f64,
    hue: f64,
    salt: f64,
}

impl Effect for LightLeaks {
    fn id(&self) -> &'static str {
        "light_leaks"
    }
    fn name(&self) -> &'static str {
        "Light Leaks"
    }
    fn params(&self) -> &'static [Param] {
        &LEAKS_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, at: At) -> Raster {
        let px = Px::of(src);
        let [w, h] = at.canvas.map(|c| c as f64);
        let [ox, oy] = at.origin.map(|c| c as f64);
        let seed = v.num("variation") as u64;
        let mut random = Seq::new(seed);
        let noise = Noise::new(seed);
        let short = w.min(h);
        let size = short * v.num("size") as f64 / 100.0;
        let style = v.choice("style");
        let side = v.choice("side");
        let band = (v.num("angle") as f64).to_radians();
        let count = v.num("count").round().max(1.0) as usize;
        let leaks: Vec<Leak> = (0..count)
            .map(|k| {
                let r = size * (0.6 + random.f64() * 0.8);
                let power = 0.7 + 0.5 * random.f64();
                let hue = random.f64() * 0.35;
                let salt = random.f64() * 100.0;
                let leak = |x, y, along, across, cos, sin| Leak {
                    x,
                    y,
                    along,
                    across,
                    cos,
                    sin,
                    power,
                    hue,
                    salt,
                };
                match style {
                    0 => {
                        let s = match side {
                            4 => k % 2,
                            5 => k % 4,
                            s => s,
                        };
                        let pos = random.f64();
                        let out = r * (0.15 + 0.25 * random.f64());
                        match s {
                            0 => leak(-out, pos * h, r * 1.6, r, 0.0, 1.0),
                            1 => leak(w + out, pos * h, r * 1.6, r, 0.0, 1.0),
                            2 => leak(pos * w, -out, r * 1.6, r, 1.0, 0.0),
                            _ => leak(pos * w, h + out, r * 1.6, r, 1.0, 0.0),
                        }
                    }
                    1 => {
                        let c = (k + random.below(4)) % 4;
                        let cx = if c % 2 == 0 { 0.0 } else { w };
                        let cy = if c < 2 { 0.0 } else { h };
                        let a = random.f64() * PI;
                        leak(
                            cx + a.cos() * r * 0.2,
                            cy + a.sin() * r * 0.2,
                            r * 1.3,
                            r * 0.9,
                            a.cos(),
                            a.sin(),
                        )
                    }
                    2 => {
                        let off = (k as f64 - (count - 1) as f64 / 2.0) * r * 0.9;
                        let along = (random.f64() - 0.5) * w.max(h) * 0.8;
                        let (ca, sa) = (band.cos(), -band.sin());
                        leak(
                            w / 2.0 + ca * along - sa * off,
                            h / 2.0 + sa * along + ca * off,
                            w.max(h) * 0.7,
                            r * 0.3,
                            ca,
                            sa,
                        )
                    }
                    _ => {
                        let (x, y) = (random.f64() * w, random.f64() * h);
                        let along = r * (0.5 + random.f64() * 0.4);
                        let across = r * (0.35 + random.f64() * 0.3);
                        let a = random.f64() * PI;
                        leak(x, y, along, across, a.cos(), a.sin())
                    }
                }
            })
            .collect();
        let palette = v.choice("palette");
        let (c1, c2) = (v.color("color1"), v.color("color2"));
        let strength = v.num("strength") as f64 / 100.0;
        let burn = v.num("burn") as f64 / 100.0;
        let wash = v.num("wash") as f64 / 100.0;
        let ragged = v.num("ragged") as f64 / 100.0;
        let add = v.choice("blend") == 1;
        let only = v.bool("leaks_only");
        let pw = px.w;
        let data = px
            .data
            .par_iter()
            .enumerate()
            .map(|(i, &c)| {
                let x = ox + (i % pw) as f64 + 0.5;
                let y = oy + (i / pw) as f64 + 0.5;
                let (mut l, mut cover) = ([0.0f64; 3], 0.0);
                for leak in &leaks {
                    let (dx, dy) = (x - leak.x, y - leak.y);
                    let u = (dx * leak.cos + dy * leak.sin) / leak.along;
                    let q = (-dx * leak.sin + dy * leak.cos) / leak.across;
                    let mut d2 = u * u + q * q;
                    if d2 > 9.0 {
                        continue;
                    }
                    if ragged > 0.0 {
                        let s = leak.across * 0.7;
                        d2 *=
                            1.0 + ragged * 0.9 * noise.fbm(x / s + leak.salt, y / s - leak.salt, 3);
                    }
                    let f = (-d2 * 2.2).exp() * leak.power;
                    if f < 0.002 {
                        continue;
                    }
                    let col =
                        leak_color(palette, (f * 1.1 + leak.hue - 0.15).clamp(0.0, 1.0), c1, c2);
                    let white = burn * f.powf(2.5);
                    for k in 0..3 {
                        l[k] += (col[k] * (1.0 - white) + white) * f;
                    }
                    cover += f;
                }
                let l = l.map(|v| v * strength * 2.2);
                if only {
                    let e = |k: usize| (1.0 - (-l[k]).exp()) as f32;
                    return [e(0), e(1), e(2), 1.0];
                }
                // Verschleierter Film: das Bild flacht unter den Lecks zum Mittelgrau ab
                let kw = (wash * (cover * strength).min(1.0)).clamp(0.0, 1.0) * 0.35;
                let ch = |base: f32, l: f64| {
                    let base = base as f64;
                    let b = base + (0.5 - base) * kw * if base < 0.5 { 1.0 } else { 0.4 };
                    (if add {
                        b + l
                    } else {
                        b + (1.0 - b.min(1.0)) * (1.0 - (-l).exp())
                    }) as f32
                };
                [ch(c[0], l[0]), ch(c[1], l[1]), ch(c[2], l[2]), c[3]]
            })
            .collect();
        Px {
            w: px.w,
            h: px.h,
            data,
        }
        .into_raster(src.depth())
    }
}

// --- Drop Shadow ----------------------------------------------------------------

/// Schatten des Ebeneninhalts: Schlagschatten, Schatten nach innen oder langer Schatten wie im
/// Flat Design – geworfen von den deckenden Teilen oder den hellen bzw. dunklen Teilen.
pub struct DropShadow;

static SHADOW_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("kind", "Kind", &["Drop shadow", "Inner shadow", "Long shadow"], 0).tip(
            "Drop shadow: cast away from the content · Inner shadow: inside, along its edges · Long shadow: stretching far in one direction",
        ),
        Param::choice("source", "Cast by", &["Transparency", "Bright parts", "Dark parts"], 0).tip(
            "Transparency: the opaque parts of the layer (a layer without any transparency: its dark parts) · Bright parts / Dark parts: for a picture without transparency – the shadow falls on the rest of it",
        ),
        Param::slider("threshold", "Threshold", 0.0, 100.0, 50.0)
            .unit(" %")
            .tip("Bright or dark parts: from which brightness on a part casts a shadow"),
        Param::slider("angle", "Falls to", 0.0, 360.0, 315.0)
            .unit("°")
            .tip("Where the shadow falls: 0° right, 270° down"),
        Param::slider("distance", "Distance", 0.0, 2000.0, 20.0)
            .unit(" px")
            .logarithmic()
            .tip("How far it is moved – the length of a long shadow"),
        Param::slider("softness", "Softness", 0.0, 300.0, 12.0)
            .unit(" px")
            .logarithmic(),
        Param::slider("spread", "Spread", 0.0, 100.0, 0.0)
            .unit(" %")
            .tip("Fills the shadow's soft edge in: harder and bigger"),
        Param::slider("opacity", "Opacity", 0.0, 100.0, 60.0).unit(" %"),
        Param::color("color", "Color", [0.0, 0.0, 0.0, 1.0]),
        Param::slider("fade", "Fade", 0.0, 100.0, 60.0)
            .unit(" %")
            .tip("How much the long shadow fades towards its end"),
        Param::choice("blend", "Blend", &["Multiply", "Normal"], 0).tip(
            "Multiply: darkens what lies below, keeps its colors · Normal: the shadow color over it",
        ),
        Param::toggle("shadow_only", "Shadow only", false)
            .tip("Only the shadow, without the content"),
    ]
});

impl Effect for DropShadow {
    fn id(&self) -> &'static str {
        "drop_shadow"
    }
    fn name(&self) -> &'static str {
        "Drop Shadow"
    }
    fn params(&self) -> &'static [Param] {
        &SHADOW_PARAMS
    }
    fn margin(&self, v: &Values) -> u32 {
        // Ob die Ebene überhaupt Transparenz hat, entscheidet das ganze Bild
        if v.choice("source") == 0 {
            return WHOLE;
        }
        v.num("distance").ceil() as u32 + gauss_margin(v.num("softness") as f64 * 0.5) + 2
    }
    fn apply(&self, src: &Raster, v: &Values, at: At) -> Raster {
        let px = Px::of(src);
        let (w, h, n) = (px.w, px.h, px.data.len());
        let opaque = px.data.iter().all(|c| c[3] >= 0.999);
        let source = match v.choice("source") {
            0 if opaque => 2,
            s => s,
        };
        let threshold = v.num("threshold") as f64 / 100.0;
        let caster: Vec<f32> = px
            .data
            .iter()
            .map(|&c| {
                if source == 0 {
                    return c[3];
                }
                let l = luma(c) as f64;
                // weich über ein paar Stufen, damit die Schattenkante glatt ist
                let k = ((l - threshold) / 0.04 + 0.5).clamp(0.0, 1.0);
                ((if source == 2 { 1.0 - k } else { k }) * c[3] as f64) as f32
            })
            .collect();
        let kind = v.choice("kind");
        let angle = (v.num("angle") as f64).to_radians();
        let distance = v.num("distance") as f64;
        let (dx, dy) = (angle.cos(), -angle.sin());
        let base: Vec<f32> = if kind == 1 {
            caster.iter().map(|c| 1.0 - c).collect()
        } else {
            caster.clone()
        };
        let [ox, oy] = at.origin.map(|c| c as f64);
        let [cw, ch] = at.canvas.map(|c| c as f64);
        let moved: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
                if kind == 2 {
                    let fade = v.num("fade") as f64 / 100.0;
                    let steps = distance.ceil().max(1.0) as usize;
                    let mut m = 0.0f32;
                    for k in 0..=steps {
                        let kf = k as f64;
                        let s = sample(&base, w, h, x - 0.5 - dx * kf, y - 0.5 - dy * kf)
                            * (1.0 - fade * kf / steps as f64) as f32;
                        m = m.max(s);
                        if m >= 0.999 {
                            break;
                        }
                    }
                    m
                } else {
                    let (sx, sy) = (x - dx * distance, y - dy * distance);
                    // jenseits der Leinwand zählt ein Innenschatten als „außen“
                    let outside = sx + ox < 0.0 || sy + oy < 0.0 || sx + ox >= cw || sy + oy >= ch;
                    if kind == 1 && outside {
                        1.0
                    } else {
                        sample(&base, w, h, sx - 0.5, sy - 0.5)
                    }
                }
            })
            .collect();
        let softness = v.num("softness") as f64;
        let soft = if softness >= 0.5 {
            gauss(&moved, w, h, softness * 0.5)
        } else {
            moved
        };
        let spread = v.num("spread") as f64 / 100.0;
        let opacity = v.num("opacity") as f64 / 100.0;
        let color = v.color("color");
        let multiply = v.choice("blend") == 0;
        let only = v.bool("shadow_only");
        let data = px
            .data
            .par_iter()
            .enumerate()
            .map(|(i, &c)| {
                let m = caster[i] as f64;
                let mut s =
                    (soft[i] as f64 / (1.0 - spread * 0.95).max(0.05)).clamp(0.0, 1.0) * opacity;
                s *= if kind == 1 { m } else { 1.0 - m };
                let s32 = s as f32;
                if only {
                    return [color[0], color[1], color[2], s32];
                }
                if source == 0 && kind != 1 {
                    // hinter durchsichtigem Inhalt scheint der Schatten durch
                    let a = c[3];
                    let total = a + s32 * (1.0 - a);
                    if total <= 0.0 {
                        return [0.0; 4];
                    }
                    let mix = |k: usize| (c[k] * a + color[k] * s32 * (1.0 - a)) / total;
                    return [mix(0), mix(1), mix(2), total];
                }
                let shade = |k: usize| {
                    if multiply {
                        c[k] * (1.0 - s32 + s32 * color[k])
                    } else {
                        c[k] * (1.0 - s32) + color[k] * s32
                    }
                };
                [shade(0), shade(1), shade(2), c[3]]
            })
            .collect();
        Px { w, h, data }.into_raster(src.depth())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Value;
    use crate::raster::BitDepth;

    fn spot() -> Raster {
        Raster::from_fn(48, 48, BitDepth::U8, |x, y| {
            let d = ((x as f32 - 24.0).powi(2) + (y as f32 - 24.0).powi(2)).sqrt();
            if d < 3.0 {
                [1.0; 4]
            } else {
                [0.1, 0.1, 0.1, 1.0]
            }
        })
    }

    #[test]
    fn glow_brightens_around_a_light() {
        let src = spot();
        let mut v = Values::defaults(Glow.params());
        v.set("radius", Value::Num(4.0));
        let out = Glow.apply(&src, &v, At::whole(&src));
        assert!(out.color_at(24, 31)[0] > src.color_at(24, 31)[0] + 0.02);
        assert!((out.color_at(0, 0)[0] - 0.1).abs() < 0.05);
    }

    #[test]
    fn streaks_and_rays_reach_out() {
        let src = spot();
        let mut v = Values::defaults(LightStreaks.params());
        v.set("mode", Value::Choice(2));
        v.set("angle", Value::Num(0.0));
        v.set("length", Value::Num(20.0));
        let out = LightStreaks.apply(&src, &v, At::whole(&src));
        // Bewegungsstreifen nach rechts
        assert!(out.color_at(34, 24)[0] > 0.15, "{:?}", out.color_at(34, 24));
        let v = Values::defaults(LightRays.params());
        let out = LightRays.apply(&src, &v, At::whole(&src));
        assert!(out.color_at(24, 36)[0] >= src.color_at(24, 36)[0]);
    }

    #[test]
    fn leaks_add_warm_light() {
        let src = Raster::filled(40, 30, BitDepth::U8, [0.2, 0.2, 0.2, 1.0]);
        let out = LightLeaks.apply(
            &src,
            &Values::defaults(LightLeaks.params()),
            At::whole(&src),
        );
        let (mut r, mut b) = (0.0, 0.0);
        for y in 0..30 {
            for x in 0..40 {
                let c = out.color_at(x, y);
                r += c[0];
                b += c[2];
            }
        }
        assert!(r > b * 1.2, "{r} {b}");
    }

    #[test]
    fn drop_shadow_falls_down_right() {
        let src = Raster::from_fn(40, 40, BitDepth::U8, |x, y| {
            if (10..20).contains(&x) && (10..20).contains(&y) {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.0; 4]
            }
        });
        let mut v = Values::defaults(DropShadow.params());
        v.set("softness", Value::Num(0.0));
        v.set("distance", Value::Num(6.0));
        let out = DropShadow.apply(&src, &v, At::whole(&src));
        assert!(out.color_at(23, 23)[3] > 0.4, "{:?}", out.color_at(23, 23));
        assert!(out.color_at(5, 5)[3] < 0.01);
        assert!(out.color_at(15, 15)[0] > 0.99);
    }
}
