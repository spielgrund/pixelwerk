//! Eine geometrische Form aus GlitchR – Linie, Dreieck, Vieleck, Stern, Kreis oder Ring –,
//! gefüllt mit einer Farbe oder einem Verlauf, mit Kontur. Jede Form ist ein vorzeichenbehaftetes
//! Distanzfeld (innen negativ): saubere Kanten, weiche Kanten, runde Ecken, Konturen und der
//! Verlauf „vom Rand“ kommen aus denselben Zahlen.

use std::f64::consts::PI;
use std::sync::LazyLock;

use rayon::prelude::*;

use super::Generator;
use crate::effects::pixels::Px;
use crate::effects::reduce::{gradient_of, SUNSET};
use crate::params::{Param, Values};
use crate::raster::{BitDepth, Raster};

pub struct Shape;

static PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice(
            "shape",
            "Shape",
            &["Line", "Triangle", "Polygon", "Star", "Circle", "Ring"],
            3,
        ),
        Param::slider("size", "Size", 1.0, 3000.0, 250.0)
            .unit(" px")
            .decimals(1)
            .logarithmic()
            .tip("Radius; for a line: half its length"),
        Param::slider("stretch", "Stretch", 10.0, 1000.0, 100.0)
            .unit(" %")
            .logarithmic()
            .tip("Width against height; 100 % = regular"),
        Param::slider("rotation", "Rotation", -180.0, 180.0, 0.0).unit("°"),
        Param::slider("x", "Center X", -100.0, 200.0, 50.0)
            .unit(" %")
            .decimals(1),
        Param::slider("y", "Center Y", -100.0, 200.0, 50.0)
            .unit(" %")
            .decimals(1),
        Param::slider("sides", "Corners", 3.0, 64.0, 6.0)
            .decimals(0)
            .tip("Corners of the polygon, points of the star"),
        Param::slider("inner", "Star depth", 1.0, 99.0, 45.0)
            .unit(" %")
            .tip("Inner radius of the star against the outer one"),
        Param::slider("thickness", "Thickness", 1.0, 3000.0, 40.0)
            .unit(" px")
            .logarithmic()
            .tip("Line width; ring width"),
        Param::toggle("round_caps", "Round line ends", true),
        Param::slider("rounding", "Rounding", 0.0, 1000.0, 0.0)
            .unit(" px")
            .tip("Rounds the corners; the shape grows by that much"),
        Param::slider("softness", "Softness", 0.0, 500.0, 0.0)
            .unit(" px")
            .tip("Soft edge"),
        Param::choice("fill", "Fill", &["Color", "Gradient", "None"], 1),
        Param::color("color", "Color", [1.0, 0.31, 0.64, 1.0]),
        Param::choice(
            "gradient_type",
            "Gradient",
            &["Linear", "Radial", "Angle", "From the edge"],
            0,
        )
        .tip("Linear, around the center, around like a clock, or inwards from the edge"),
        Param::gradient("gradient", "Gradient colors", gradient_of(SUNSET)),
        Param::slider("gradient_angle", "Gradient angle", 0.0, 360.0, 90.0)
            .unit("°")
            .tip("Turns with the shape"),
        Param::slider("gradient_repeats", "Gradient repeats", 1.0, 32.0, 1.0).decimals(0),
        Param::toggle("gradient_mirror", "Mirror repeats", true),
        Param::slider("outline", "Outline", 0.0, 500.0, 0.0)
            .unit(" px")
            .tip("Width of the outline, centered on the edge; 0 = none"),
        Param::color("outline_color", "Outline color", [1.0; 4]),
        Param::color("background", "Background", [0.0, 0.0, 0.0, 1.0])
            .tip("What the shape lies on – make it transparent for the shape alone"),
    ]
});

/// Distanz zu einem Rechteck mit halben Seiten hx, hy um den Ursprung.
fn rect(x: f64, y: f64, hx: f64, hy: f64) -> f64 {
    let (qx, qy) = (x.abs() - hx, y.abs() - hy);
    qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0)
}

/// Distanz zum geschlossenen Vieleck (innen negativ, nach Inigo Quilez).
fn polygon(c: &[[f64; 2]], x: f64, y: f64) -> f64 {
    let n = c.len();
    let mut d = (x - c[0][0]).powi(2) + (y - c[0][1]).powi(2);
    let mut s = 1.0;
    let mut j = n - 1;
    for i in 0..n {
        let [vx, vy] = c[i];
        let (ex, ey) = (c[j][0] - vx, c[j][1] - vy);
        let (wx, wy) = (x - vx, y - vy);
        let t = ((wx * ex + wy * ey) / (ex * ex + ey * ey)).clamp(0.0, 1.0);
        let (bx, by) = (wx - ex * t, wy - ey * t);
        d = d.min(bx * bx + by * by);
        let c1 = y >= vy;
        let c2 = y < c[j][1];
        let c3 = ex * wy > ey * wx;
        if (c1 && c2 && c3) || (!c1 && !c2 && !c3) {
            s = -s;
        }
        j = i;
    }
    s * d.sqrt()
}

impl Generator for Shape {
    fn id(&self) -> &'static str {
        "shape"
    }
    fn name(&self) -> &'static str {
        "Shape"
    }
    fn params(&self) -> &'static [Param] {
        &PARAMS
    }
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values) -> Raster {
        let shape = v.choice("shape");
        let r = (v.num("size") as f64).max(0.5);
        let stretch = v.num("stretch") as f64 / 100.0;
        let (sx, sy) = if stretch >= 1.0 {
            (stretch, 1.0)
        } else {
            (1.0, 1.0 / stretch)
        };
        let rot = (v.num("rotation") as f64).to_radians();
        let (cos_r, sin_r) = (rot.cos(), rot.sin());
        let cx = v.num("x") as f64 / 100.0 * w as f64;
        let cy = v.num("y") as f64 / 100.0 * h as f64;
        let thickness = v.num("thickness") as f64;
        let rounding = v.num("rounding") as f64;
        let soft = v.num("softness") as f64;
        let outline = v.num("outline") as f64;
        let fill = v.choice("fill");
        let gradient_type = v.choice("gradient_type");
        let gradient = v.gradient("gradient");
        let ga = (v.num("gradient_angle") as f64).to_radians();
        let (gux, guy) = (ga.cos(), ga.sin());
        let repeats = v.num("gradient_repeats").round().max(1.0) as f64;
        let mirror = v.bool("gradient_mirror");
        let color = v.color("color");
        let outline_color = v.color("outline_color");
        let background = v.color("background");
        let round_caps = v.bool("round_caps");

        // Ecken der Vielecke, schon gestreckt; Spitze oben
        let mut corners: Vec<[f64; 2]> = match shape {
            1 | 2 => {
                let n = if shape == 1 {
                    3
                } else {
                    v.num("sides").round() as usize
                };
                (0..n)
                    .map(|k| {
                        let a = -PI / 2.0 + 2.0 * PI * k as f64 / n as f64;
                        [a.cos() * r * sx, a.sin() * r * sy]
                    })
                    .collect()
            }
            3 => {
                let n = v.num("sides").round() as usize * 2;
                let inner = v.num("inner") as f64 / 100.0;
                (0..n)
                    .map(|i| {
                        let a = -PI / 2.0 + 2.0 * PI * i as f64 / n as f64;
                        let rr = if i % 2 == 0 { r } else { r * inner };
                        [a.cos() * rr * sx, a.sin() * rr * sy]
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        if !corners.is_empty() {
            // auf ihre Ausdehnung zentriert, nicht auf den Umkreis: ein Dreieck säße sonst zu tief
            let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            for c in &corners {
                x0 = x0.min(c[0]);
                x1 = x1.max(c[0]);
                y0 = y0.min(c[1]);
                y1 = y1.max(c[1]);
            }
            let (mx, my) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
            for c in &mut corners {
                c[0] -= mx;
                c[1] -= my;
            }
        }
        let ellipse = sx.min(sy);
        let distance = |x: f64, y: f64| -> f64 {
            let d = match shape {
                0 => {
                    if round_caps {
                        (x.abs() - r).max(0.0).hypot(y) - thickness / 2.0
                    } else {
                        rect(x, y, r, thickness / 2.0)
                    }
                }
                4 => ((x / sx).hypot(y / sy) - r) * ellipse,
                5 => {
                    (((x / sx).hypot(y / sy) - (r - thickness / 2.0)).abs() - thickness / 2.0)
                        * ellipse
                }
                _ => polygon(&corners, x, y),
            };
            d - rounding
        };
        let reach = match shape {
            0 => r + thickness / 2.0,
            1..=3 => corners.iter().map(|c| c[0].hypot(c[1])).fold(0.0, f64::max),
            _ => r * sx.max(sy),
        } + rounding;
        // der tiefste Punkt innen, für den Verlauf vom Rand
        let depth_in = if fill == 1 && gradient_type == 3 {
            let mut deepest = 1.0f64;
            let step = (reach / 200.0).max(1.0);
            let mut yy = -reach;
            while yy <= reach {
                let mut xx = -reach;
                while xx <= reach {
                    deepest = deepest.max(-distance(xx, yy));
                    xx += step;
                }
                yy += step;
            }
            deepest
        } else {
            1.0
        };
        let gradient_at = |x: f64, y: f64, d: f64| -> [f32; 4] {
            let t = match gradient_type {
                1 => x.hypot(y) / reach,
                2 => (x * guy - y * gux).atan2(x * gux + y * guy) / (2.0 * PI) + 0.5,
                3 => -d / depth_in,
                _ => (x * gux + y * guy) / (2.0 * reach) + 0.5,
            }
            .clamp(0.0, 1.0);
            let rt = t * repeats;
            let p = if repeats == 1.0 {
                rt
            } else if mirror {
                let m = rt - 2.0 * (rt / 2.0).floor();
                if m > 1.0 {
                    2.0 - m
                } else {
                    m
                }
            } else if rt >= repeats {
                1.0
            } else {
                rt - rt.floor()
            };
            gradient.sample(p as f32)
        };
        // Deckung einer Kante im Abstand d: ein Pixel Kantenglättung plus die Weichheit
        let feather = 1.0 + soft;
        let cover = |d: f64| (0.5 - d / feather).clamp(0.0, 1.0) as f32;
        let (wu, hu) = (w as usize, h as usize);
        let data = (0..wu * hu)
            .into_par_iter()
            .map(|i| {
                let dx = (i % wu) as f64 + 0.5 - cx;
                let dy = (i / wu) as f64 + 0.5 - cy;
                if dx.abs().max(dy.abs()) > reach + outline / 2.0 + soft + 2.0 {
                    return background;
                }
                let lx = dx * cos_r + dy * sin_r;
                let ly = -dx * sin_r + dy * cos_r;
                let d = distance(lx, ly);
                // Füllung, darüber die Kontur (gerade Farben mit Deckung)
                let (mut a, mut c) = (0.0f32, [0.0f32; 3]);
                let mut over = |rgb: [f32; 4], alpha: f32| {
                    let alpha = alpha * rgb[3];
                    if alpha <= 0.0 {
                        return;
                    }
                    let na = alpha + a * (1.0 - alpha);
                    for k in 0..3 {
                        c[k] = (rgb[k] * alpha + c[k] * a * (1.0 - alpha)) / na;
                    }
                    a = na;
                };
                if fill != 2 {
                    let col = if fill == 0 {
                        color
                    } else {
                        gradient_at(lx, ly, d)
                    };
                    over(col, cover(d));
                }
                if outline > 0.0 {
                    over(outline_color, cover(d.abs() - outline / 2.0));
                }
                if a <= 0.0 {
                    return background;
                }
                let ua = background[3];
                let oa = a + ua * (1.0 - a);
                if oa <= 0.0 {
                    return [0.0; 4];
                }
                let m = |k: usize| (c[k] * a + background[k] * ua * (1.0 - a)) / oa;
                [m(0), m(1), m(2), oa]
            })
            .collect();
        Px { w: wu, h: hu, data }.into_raster(depth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Value;

    #[test]
    fn circle_is_filled_inside_and_background_outside() {
        let mut v = Values::defaults(Shape.params());
        v.set("shape", Value::Choice(4));
        v.set("size", Value::Num(10.0));
        v.set("fill", Value::Choice(0));
        v.set("background", Value::Color([0.0; 4]));
        let r = Shape.generate(40, 40, BitDepth::U8, &v);
        assert!(r.color_at(20, 20)[3] > 0.99);
        assert!((r.color_at(20, 20)[0] - 1.0).abs() < 0.01);
        assert!(r.color_at(20, 33)[3] < 0.01);
        assert!(r.color_at(2, 2)[3] < 0.01);
        // Stern mit Kontur auf Schwarz
        let mut v = Values::defaults(Shape.params());
        v.set("size", Value::Num(15.0));
        v.set("outline", Value::Num(2.0));
        let r = Shape.generate(40, 40, BitDepth::U16, &v);
        assert!(r.color_at(20, 20)[3] > 0.99 && r.color_at(0, 0)[0] < 0.01);
    }
}
