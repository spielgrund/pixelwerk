//! Ein Himmel durch eine virtuelle Kamera aus GlitchR – gedreht (Richtung, Neigung, Rollen)
//! mit Blickwinkel, als 360°-Panorama (equirektangular, wie ein HDRI) oder als Fischauge
//! senkrecht nach oben. Der Himmel wie in 3D-Programmen:
//! - Verlauf: Zenit-, Horizont- und Bodenfarbe mit Schein um die Sonne;
//! - Preetham: das klassische analytische Tageslichtmodell, Dunst über die Trübung;
//! - physikalisch (Nishita): in der Atmosphäre gestreutes Licht entlang jedes Strahls – Luft
//!   (Rayleigh: blauer Himmel, rote Abende), Staub (Mie: weißer Dunst um die Sonne), Ozon
//!   (das Blau der Dämmerung) und die Höhe der Kamera.
//!
//! Darüber die Sonnenscheibe, prozedurale Wolken (flach oder aufgetürmt), Blitze und Sterne;
//! unter dem Horizont Boden, spiegelndes Wasser oder mehr Himmel. Das Licht wird in hohem
//! Umfang gerechnet, dann belichtet und tonegemappt (filmisch oder linear).

use std::f64::consts::PI;
use std::sync::LazyLock;

use rayon::prelude::*;

use super::Generator;
use crate::effects::pixels::{gauss, smoothstep, Px};
use crate::noise::Noise;
use crate::params::{Param, Values};
use crate::raster::{BitDepth, Raster};
use crate::rng::Seq;

pub struct Sky;

fn rgb(c: u32) -> [f32; 4] {
    let ch = |s: u32| ((c >> s) & 0xFF) as f32 / 255.0;
    [ch(16), ch(8), ch(0), 1.0]
}

static PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let pct = |key, label, max, default| Param::slider(key, label, 0.0, max, default).unit(" %");
    let angle = |key, label, min, max, default| {
        Param::slider(key, label, min, max, default)
            .unit("°")
            .decimals(2)
    };
    vec![
        Param::choice(
            "projection",
            "Projection",
            &["Camera", "Panorama (360°)", "Fisheye (looking up)"],
            0,
        )
        .tip("Camera: a view with the field of view below · Panorama: the whole sky around, left to right 360°, top to bottom zenith to nadir – an HDRI-like backdrop · Fisheye: straight up, the horizon around the edge"),
        angle("heading", "Heading", -180.0, 180.0, 0.0)
            .tip("Where the camera looks around the horizon: 0° = north, 90° = east"),
        angle("tilt", "Tilt", -90.0, 90.0, 12.0).tip("Up (positive) or down from the horizon (camera only)"),
        angle("roll", "Roll", -180.0, 180.0, 0.0).tip("Turns the view around its axis"),
        angle("fov", "Field of view", 5.0, 170.0, 75.0)
            .tip("Across the picture: small = telephoto, large = wide angle (camera only)"),
        Param::choice("model", "Sky model", &["Gradient", "Preetham", "Physical (Nishita)"], 2)
            .tip("Gradient: three colors and a glow · Preetham: the classic analytic daylight sky · Physical: light scattered in the atmosphere – sunsets, twilight, haze"),
        Param::color("zenith", "Zenith", rgb(0x2A5EB8)).tip("Gradient model"),
        Param::color("horizon", "Horizon", rgb(0xB8D4EC)).tip("Gradient model"),
        Param::slider("gradient_curve", "Gradient curve", 10.0, 400.0, 100.0)
            .unit(" %")
            .tip("Gradient model: how quickly the horizon color gives way to the zenith's"),
        Param::slider("turbidity", "Turbidity", 1.7, 10.0, 2.5)
            .decimals(2)
            .tip("Preetham model – haze: 2 = clear mountain air, 10 = thick haze"),
        pct("air", "Air", 1000.0, 100.0)
            .tip("Physical model – Rayleigh scattering: the blue of the sky, the red of sunsets"),
        pct("dust", "Dust", 1000.0, 100.0)
            .tip("Physical model – Mie scattering: white haze, glare around the sun"),
        pct("ozone", "Ozone", 1000.0, 100.0)
            .tip("Physical model – the deep blue of the sky at twilight"),
        Param::slider("altitude", "Altitude", 0.0, 60000.0, 0.0)
            .unit(" m")
            .tip("Physical model – of the camera: high up the sky darkens and the haze sinks below"),
        angle("sun_elevation", "Sun elevation", -20.0, 90.0, 12.0)
            .tip("Above the horizon – below it: dusk and night"),
        angle("sun_azimuth", "Sun direction", -180.0, 180.0, 20.0)
            .tip("Around the horizon, as the heading"),
        angle("sun_size", "Sun disk size", 0.0, 20.0, 0.53)
            .tip("Its apparent diameter: the real sun is 0.53°"),
        pct("sun_strength", "Sun strength", 500.0, 100.0)
            .tip("Of the sunlight – the disk, the sky it lights, the clouds"),
        pct("clouds", "Cloud coverage", 100.0, 35.0),
        pct("cloud_density", "Cloud density", 100.0, 65.0)
            .tip("Thin veils to thick, dark-bottomed clouds"),
        Param::slider("cloud_size", "Cloud size", 10.0, 1000.0, 100.0)
            .unit(" %")
            .logarithmic(),
        Param::slider("cloud_height", "Cloud height", 0.3, 12.0, 2.0)
            .unit(" km")
            .decimals(2)
            .tip("Of the cloud layer's base: low clouds rush past, high ones stay put"),
        Param::slider("cloud_thickness", "Cloud thickness", 0.0, 12.0, 1.5)
            .unit(" km")
            .decimals(2)
            .tip("How tall the clouds tower: 0 = a flat layer · thick: billowing towers, narrowing upwards, bright tops"),
        pct("dark_bases", "Dark bases", 100.0, 35.0)
            .tip("How dark the clouds' undersides are – high for a storm"),
        angle("wind", "Wind direction", -180.0, 180.0, 0.0),
        Param::slider("drift", "Cloud drift", 0.0, 1000.0, 0.0)
            .unit(" s")
            .decimals(2)
            .tip("Moves the clouds with the wind, as time going by"),
        pct("lightning", "Lightning", 100.0, 0.0)
            .tip("Bolts from the clouds' base to the ground, lighting up the clouds"),
        Param::slider("bolts", "Bolts", 1.0, 40.0, 3.0).decimals(0),
        Param::slider("bolt_near", "Bolts from", 0.5, 50.0, 2.5)
            .unit(" km")
            .decimals(2)
            .tip("The nearest the bolts strike: near ones reach high up in the view and are thicker"),
        Param::slider("bolt_far", "Bolts to", 0.5, 50.0, 15.0)
            .unit(" km")
            .decimals(2)
            .tip("The farthest: far ones are small, thin and low over the horizon"),
        pct("branching", "Branching", 100.0, 50.0),
        Param::color("bolt_color", "Bolt color", rgb(0xD8E0FF)),
        Param::choice("below", "Below the horizon", &["Ground", "Water (mirror)", "Sky"], 0)
            .tip("Ground fading into the haze · Water mirroring the sky, with ripples · More sky"),
        Param::color("ground", "Ground", rgb(0x2E2A26)),
        pct("ripples", "Ripples", 100.0, 40.0).tip("On the water"),
        pct("stars", "Stars", 100.0, 60.0).tip("Coming out as the sun goes down"),
        Param::slider("exposure", "Exposure", -6.0, 6.0, 0.0)
            .unit(" EV")
            .decimals(2)
            .tip("Brighter or darker, in stops"),
        Param::choice("tonemap", "Tone mapping", &["Filmic", "Linear"], 0)
            .tip("Filmic: bright light rolls off softly, like film · Linear: clipped"),
        Param::slider("variation", "Variation", 0.0, 100.0, 0.0)
            .tip("Other clouds, stars and bolts with the same look"),
    ]
});

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: V3) -> V3 {
    let l = dot(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Zellen des Sternengitters je Richtungseinheit: je etwa ein Drittel Grad.
const STAR_GRID: f64 = 160.0;

/// Gut gemischte Zufallszahl 0..1 für eine Gitterzelle und ein Salz.
fn hash3(x: i64, y: i64, z: i64, salt: i64) -> f64 {
    let mut h = x
        .wrapping_mul(-0x61c8_8646_80b5_83eb)
        .wrapping_add(y.wrapping_mul(-0x3d4d_51c2_d82b_14b1))
        .wrapping_add(z.wrapping_mul(0x1656_67B1_9E37_79F9))
        .wrapping_add(salt.wrapping_mul(0x27D4_EB2F_1656_67C5));
    h = (h ^ ((h as u64 >> 31) as i64)).wrapping_mul(-0x6b2f_b644_ecce_ee15);
    h ^= (h as u64 >> 29) as i64;
    ((h as u64) >> 11) as f64 / (1u64 << 53) as f64
}

/// Was die Projektion über die Ansicht wissen muss.
struct View {
    w: f64,
    h: f64,
    projection: usize,
    heading: f64,
    roll: f64,
    half: f64,
    fwd: V3,
    right: V3,
    up: V3,
}

impl View {
    /// Blickrichtung des Pixels (px, py).
    fn ray(&self, px: f64, py: f64) -> V3 {
        let (w, h) = (self.w, self.h);
        match self.projection {
            1 => {
                let lon = (px / w * 2.0 - 1.0) * PI + self.heading;
                let lat = (0.5 - py / h) * PI;
                [lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()]
            }
            2 => {
                let s = w.min(h) / 2.0;
                let (dx, dy) = ((px - w / 2.0) / s, (py - h / 2.0) / s);
                // der Zenit in der Mitte, der Horizont auf dem Kreis, dahinter unten
                let zen = dx.hypot(dy) * PI / 2.0;
                let az = dx.atan2(-dy) + self.heading + self.roll;
                [zen.sin() * az.sin(), zen.cos(), zen.sin() * az.cos()]
            }
            _ => {
                let sx = (px / w * 2.0 - 1.0) * self.half;
                let sy = (1.0 - py / h * 2.0) * self.half * h / w;
                norm(std::array::from_fn(|k| {
                    self.fwd[k] + self.right[k] * sx + self.up[k] * sy
                }))
            }
        }
    }

    /// Wo die Richtung `d` im Bild landet, oder None außerhalb der Sicht.
    fn project(&self, d: V3) -> Option<[f64; 2]> {
        let (w, h) = (self.w, self.h);
        match self.projection {
            1 => {
                let mut lon = d[0].atan2(d[2]) - self.heading;
                lon = (lon + PI).rem_euclid(2.0 * PI) - PI;
                let lat = d[1].clamp(-1.0, 1.0).asin();
                Some([(lon / PI + 1.0) / 2.0 * w, (0.5 - lat / PI) * h])
            }
            2 => {
                let s = w.min(h) / 2.0;
                let zen = d[1].clamp(-1.0, 1.0).acos();
                let az = d[0].atan2(d[2]) - self.heading - self.roll;
                let rr = zen / (PI / 2.0);
                Some([w / 2.0 + az.sin() * rr * s, h / 2.0 - az.cos() * rr * s])
            }
            _ => {
                let dz = dot(d, self.fwd);
                if dz <= 1e-4 {
                    return None;
                }
                let sx = dot(d, self.right) / dz;
                let sy = dot(d, self.up) / dz;
                Some([
                    (sx / self.half + 1.0) / 2.0 * w,
                    (1.0 - sy / (self.half * h / w)) / 2.0 * h,
                ])
            }
        }
    }
}

/// Zeichnet Blitze als Helligkeit je Pixel (0..1), mit kantengeglätteten runden Strichen.
struct Bolts<'a> {
    view: &'a View,
    buf: Vec<f32>,
    branching: f64,
    base: f64,
    drawn: bool,
}

impl Bolts<'_> {
    /// Ein Strich von a nach b, `width` breit, mit runden Enden.
    fn line(&mut self, a: [f64; 2], b: [f64; 2], width: f64, alpha: f64) {
        let (w, h) = (self.view.w as i64, self.view.h as i64);
        let r = width / 2.0;
        let x0 = (a[0].min(b[0]) - r - 1.0).floor().max(0.0) as i64;
        let x1 = (a[0].max(b[0]) + r + 1.0).ceil().min(w as f64 - 1.0) as i64;
        let y0 = (a[1].min(b[1]) - r - 1.0).floor().max(0.0) as i64;
        let y1 = (a[1].max(b[1]) + r + 1.0).ceil().min(h as f64 - 1.0) as i64;
        let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
        let len2 = (ex * ex + ey * ey).max(1e-12);
        // dünner als ein Pixel: schwächer statt schmaler
        let thin = width.min(1.0);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f64 + 0.5 - a[0], y as f64 + 0.5 - a[1]);
                let t = ((px * ex + py * ey) / len2).clamp(0.0, 1.0);
                let d = (px - ex * t).hypot(py - ey * t);
                let cov = ((r.max(0.5) + 0.5 - d).clamp(0.0, 1.0) * thin * alpha) as f32;
                let i = (y * w + x) as usize;
                if cov > self.buf[i] {
                    self.buf[i] = cov;
                }
            }
        }
    }

    /// Zickzack von a nach b: die Mitte zur Seite geschoben, immer wieder, bis zu kurzen Stücken.
    fn zig(&self, a: V3, b: V3, out: &mut Vec<V3>, rnd: &mut Seq) {
        let d: V3 = std::array::from_fn(|k| b[k] - a[k]);
        let len = dot(d, d).sqrt();
        if len < self.base * 0.005 {
            out.push(b);
            return;
        }
        let off = len * 0.22;
        let mid = [
            (a[0] + b[0]) / 2.0 + (rnd.f64() * 2.0 - 1.0) * off,
            (a[1] + b[1]) / 2.0 + (rnd.f64() * 2.0 - 1.0) * off * 0.3,
            (a[2] + b[2]) / 2.0 + (rnd.f64() * 2.0 - 1.0) * off,
        ];
        self.zig(a, mid, out, rnd);
        self.zig(mid, b, out, rnd);
    }

    /// Ein Blitz von a nach b, am Anfang `width` breit und zum Ende dünner; er gabelt sich in
    /// dünnere, schwächere Äste – meist nahe seinem Anfang –, die sich wieder gabeln können.
    fn bolt(&mut self, a: V3, b: V3, width: f64, depth: u32, alpha: f64, rnd: &mut Seq) {
        let mut path = vec![a];
        self.zig(a, b, &mut path, rnd);
        let n_pts = path.len();
        let mut prev: Option<[f64; 2]> = None;
        for n in 0..n_pts {
            let q = path[n];
            let t = n as f64 / (n_pts as f64 - 1.0).max(1.0);
            let pt = self.view.project(norm(q));
            if let (Some(p), Some(o)) = (pt, prev) {
                if (p[0] - o[0]).abs() < self.view.w / 2.0 {
                    self.line(o, p, (width * (1.0 - 0.75 * t)).max(0.35), alpha);
                    self.drawn = true;
                }
            }
            prev = pt;
            if depth >= 3 || self.branching <= 0.0 || n < 1 || n + 2 >= n_pts {
                continue;
            }
            // die Chance je Stück: ein Blitz gabelt sich etwa gleich oft, wie fein er auch zackt
            if rnd.f64() > self.branching * 4.0 / n_pts as f64 * (1.2 - t) {
                continue;
            }
            let nxt = path[n + 1];
            let pr = path[n - 1];
            let dir = norm([nxt[0] - pr[0], nxt[1] - pr[1], nxt[2] - pr[2]]);
            let side = if rnd.f64() < 0.5 { 1.0 } else { -1.0 } * (0.4 + rnd.f64() * 0.7);
            let ang = rnd.f64() * 2.0 * PI;
            let bd = norm([
                dir[0] + side * ang.cos(),
                dir[1] - 0.2 * side.abs(),
                dir[2] + side * ang.sin(),
            ]);
            let whole: V3 = std::array::from_fn(|k| b[k] - a[k]);
            let reach = (1.0 - t) * dot(whole, whole).sqrt() * (0.25 + 0.4 * rnd.f64());
            if reach < self.base * 0.03 {
                continue;
            }
            let end = std::array::from_fn(|k| q[k] + bd[k] * reach);
            let wd = (width * (1.0 - 0.75 * t) * 0.55).max(0.35);
            self.bolt(q, end, wd, depth + 1, alpha * 0.75, rnd);
        }
    }
}

/// Blitze von der Wolkenunterseite (`base` Meter über der Kamera) bis zum Boden (`ground`
/// Meter darunter), zwischen `near` und `far` entfernt in Blickrichtung – nur unter Wolken.
#[allow(clippy::too_many_arguments)]
fn lightning(
    seed: u64,
    count: usize,
    near: f64,
    far: f64,
    branching: f64,
    base: f64,
    ground: f64,
    view: &View,
    cloud_at: Option<&dyn Fn(f64, f64) -> f64>,
) -> Option<Vec<f32>> {
    let mut random = Seq::new(seed.wrapping_add(991));
    let mut bolts = Bolts {
        view,
        buf: vec![0.0; (view.w * view.h) as usize],
        branching,
        base,
        drawn: false,
    };
    // wohin die Kamera schaut (rundum für Panorama und Fischauge)
    let spread = if view.projection == 0 {
        view.half.atan() * 0.85
    } else {
        PI
    };
    for _ in 0..count {
        let (r_az, r_dist, r_lean_x, r_lean_z) =
            (random.f64(), random.f64(), random.f64(), random.f64());
        let r_seed = random.u64();
        let mut place = Seq::new(r_seed.wrapping_add(17));
        let mut az = view.heading + (r_az * 2.0 - 1.0) * spread;
        let mut dist = near + (far - near) * r_dist;
        let under = |az: f64, dist: f64| {
            cloud_at.is_none_or(|f| f(az.sin() * dist, az.cos() * dist) > 0.35)
        };
        let mut found = under(az, dist);
        let mut tries = 0;
        while !found && tries < 30 {
            tries += 1;
            az = view.heading + (place.f64() * 2.0 - 1.0) * spread;
            dist = near + (far - near) * place.f64();
            found = under(az, dist);
        }
        if !found {
            continue;
        }
        let top = [az.sin() * dist, base, az.cos() * dist];
        let bottom = [
            top[0] + (r_lean_x * 2.0 - 1.0) * base * 0.45,
            -ground,
            top[2] + (r_lean_z * 2.0 - 1.0) * base * 0.45,
        ];
        let mut rnd = Seq::new(r_seed);
        // nähere Blitze sind dicker – aber fein, wie echte
        let width = (view.w.min(view.h) * 0.0012 * 5000.0 / dist).max(0.5);
        bolts.bolt(top, bottom, width, 0, 1.0, &mut rnd);
    }
    bolts.drawn.then_some(bolts.buf)
}

// ---- die physikalische Atmosphäre (Nishita) ----
const EARTH: f64 = 6360e3;
const ATMOSPHERE: f64 = 6420e3;
const RAYLEIGH: [f64; 3] = [5.802e-6, 13.558e-6, 33.1e-6];
const MIE: f64 = 3.996e-6;
const OZONE: [f64; 3] = [0.650e-6, 1.881e-6, 0.085e-6];
const HR: f64 = 8000.0;
const HM: f64 = 1200.0;

/// Wo ein Strahl von o entlang d eine Kugel mit Radius r verlässt; −1, wenn er sie verfehlt.
fn exit_sphere(o: V3, d: V3, r: f64) -> f64 {
    let b = dot(o, d);
    let c = dot(o, o) - r * r;
    let disc = b * b - c;
    if disc < 0.0 {
        -1.0
    } else {
        -b + disc.sqrt()
    }
}

/// Wo er zuerst den Boden trifft, oder −1.
fn hit_ground(o: V3, d: V3) -> f64 {
    let b = dot(o, d);
    let c = dot(o, o) - EARTH * EARTH;
    let disc = b * b - c;
    if disc < 0.0 {
        return -1.0;
    }
    let t = -b - disc.sqrt();
    if t > 0.0 {
        t
    } else {
        -1.0
    }
}

fn ozone_density(h: f64) -> f64 {
    (1.0 - (h - 25000.0).abs() / 15000.0).max(0.0)
}

struct Air {
    rayleigh: [f64; 3],
    mie: f64,
    ozone: [f64; 3],
    altitude: f64,
}

impl Air {
    /// Zur Kamera gestreutes Licht entlang d (Strahldichte je Einheit Sonne), Einfachstreuung.
    fn scatter(&self, d: V3, sun: V3) -> [f64; 3] {
        let o = [0.0, EARTH + self.altitude + 1.0, 0.0];
        let mut end = exit_sphere(o, d, ATMOSPHERE);
        if end <= 0.0 {
            return [0.0; 3];
        }
        let ground = hit_ground(o, d);
        if ground > 0.0 {
            end = ground;
        }
        let steps = 16;
        let seg = end / steps as f64;
        let (mut opt_r, mut opt_m, mut opt_o) = (0.0, 0.0, 0.0);
        let (mut sr, mut sm) = ([0.0f64; 3], [0.0f64; 3]);
        for i in 0..steps {
            let t = seg * (i as f64 + 0.5);
            let p = [d[0] * t, o[1] + d[1] * t, d[2] * t];
            let hgt = dot(p, p).sqrt() - EARTH;
            let hr = (-hgt / HR).exp() * seg;
            let hm = (-hgt / HM).exp() * seg;
            opt_r += hr;
            opt_m += hm;
            opt_o += ozone_density(hgt) * seg;
            // im Erdschatten kein Licht
            if hit_ground(p, sun) > 0.0 {
                continue;
            }
            let lseg = exit_sphere(p, sun, ATMOSPHERE) / 8.0;
            let (mut lr, mut lm, mut lo) = (0.0, 0.0, 0.0);
            for j in 0..8 {
                let tl = lseg * (j as f64 + 0.5);
                let q = [p[0] + sun[0] * tl, p[1] + sun[1] * tl, p[2] + sun[2] * tl];
                let lh = dot(q, q).sqrt() - EARTH;
                lr += (-lh / HR).exp() * lseg;
                lm += (-lh / HM).exp() * lseg;
                lo += ozone_density(lh) * lseg;
            }
            for k in 0..3 {
                let att = (-(self.rayleigh[k] * (opt_r + lr)
                    + self.mie * 1.11 * (opt_m + lm)
                    + self.ozone[k] * (opt_o + lo)))
                    .exp();
                sr[k] += att * hr;
                sm[k] += att * hm;
            }
        }
        let mu = dot(d, sun);
        let phase_r = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
        let g: f64 = 0.76;
        let phase_m = 3.0 / (8.0 * PI) * ((1.0 - g * g) * (1.0 + mu * mu))
            / ((2.0 + g * g) * (1.0 + g * g - 2.0 * g * mu).powf(1.5));
        std::array::from_fn(|k| sr[k] * self.rayleigh[k] * phase_r + sm[k] * self.mie * phase_m)
    }

    /// Wie viel Sonnenlicht aus Richtung d durch die Atmosphäre zur Kamera kommt.
    fn transmittance(&self, d: V3) -> [f64; 3] {
        let o = [0.0, EARTH + self.altitude + 1.0, 0.0];
        if hit_ground(o, d) > 0.0 {
            return [0.0; 3];
        }
        let seg = exit_sphere(o, d, ATMOSPHERE) / 32.0;
        let (mut r, mut m, mut oz) = (0.0, 0.0, 0.0);
        for i in 0..32 {
            let t = seg * (i as f64 + 0.5);
            let p = [d[0] * t, o[1] + d[1] * t, d[2] * t];
            let hgt = dot(p, p).sqrt() - EARTH;
            r += (-hgt / HR).exp() * seg;
            m += (-hgt / HM).exp() * seg;
            oz += ozone_density(hgt) * seg;
        }
        std::array::from_fn(|k| {
            (-(self.rayleigh[k] * r + self.mie * 1.11 * m + self.ozone[k] * oz)).exp()
        })
    }
}

// ---- Preetham: die Perez-Verteilung mit trübungsabhängigen Koeffizienten ----
fn perez(cos_theta: f64, gamma: f64, cos_gamma: f64, c: &[f64; 5]) -> f64 {
    (1.0 + c[0] * (c[1] / cos_theta.max(0.01)).exp())
        * (1.0 + c[2] * (c[3] * gamma).exp() + c[4] * cos_gamma * cos_gamma)
}

struct Preetham {
    sun: V3,
    theta_s: f64,
    c_y: [f64; 5],
    cx: [f64; 5],
    cy: [f64; 5],
    z_y: f64,
    zx: f64,
    zy: f64,
}

impl Preetham {
    fn new(sun: V3, t: f64) -> Self {
        let theta_s = sun[1].clamp(-1.0, 1.0).acos().min(PI / 2.0 - 0.001);
        let chi = (4.0 / 9.0 - t / 120.0) * (PI - 2.0 * theta_s);
        let th = theta_s;
        let t2 = t * t;
        let (th2, th3) = (th * th, th * th * th);
        Preetham {
            sun,
            theta_s,
            c_y: [
                0.1787 * t - 1.4630,
                -0.3554 * t + 0.4275,
                -0.0227 * t + 5.3251,
                0.1206 * t - 2.5771,
                -0.0670 * t + 0.3703,
            ],
            cx: [
                -0.0193 * t - 0.2592,
                -0.0665 * t + 0.0008,
                -0.0004 * t + 0.2125,
                -0.0641 * t - 0.8989,
                -0.0033 * t + 0.0452,
            ],
            cy: [
                -0.0167 * t - 0.2608,
                -0.0950 * t + 0.0092,
                -0.0079 * t + 0.2102,
                -0.0441 * t - 1.6537,
                -0.0109 * t + 0.0529,
            ],
            z_y: ((4.0453 * t - 4.9710) * chi.tan() - 0.2155 * t + 2.4192).max(0.0),
            zx: (0.00166 * th3 - 0.00375 * th2 + 0.00209 * th) * t2
                + (-0.02903 * th3 + 0.06377 * th2 - 0.03202 * th + 0.00394) * t
                + (0.11693 * th3 - 0.21196 * th2 + 0.06052 * th + 0.25886),
            zy: (0.00275 * th3 - 0.00610 * th2 + 0.00317 * th) * t2
                + (-0.04214 * th3 + 0.08970 * th2 - 0.04153 * th + 0.00516) * t
                + (0.15346 * th3 - 0.26756 * th2 + 0.06670 * th + 0.26688),
        }
    }

    /// Himmelsfarbe entlang d, lineares sRGB.
    fn color(&self, d: V3) -> [f64; 3] {
        let cos_theta = d[1].max(0.001);
        let cos_gamma = dot(d, self.sun).clamp(-1.0, 1.0);
        let gamma = cos_gamma.acos();
        let ts = self.theta_s;
        let f0 = |c: &[f64; 5]| perez(1.0, ts, ts.cos(), c);
        let f = |c: &[f64; 5]| perez(cos_theta, gamma, cos_gamma, c);
        let big_y = self.z_y * f(&self.c_y) / f0(&self.c_y);
        let x = self.zx * f(&self.cx) / f0(&self.cx);
        let y = (self.zy * f(&self.cy) / f0(&self.cy)).max(1e-4);
        // xyY → XYZ → lineares sRGB
        let bx = x * big_y / y;
        let bz = (1.0 - x - y) * big_y / y;
        [
            (3.2406 * bx - 1.5372 * big_y - 0.4986 * bz).max(0.0),
            (-0.9689 * bx + 1.8758 * big_y + 0.0415 * bz).max(0.0),
            (0.0557 * bx - 0.2040 * big_y + 1.0570 * bz).max(0.0),
        ]
    }
}

/// Henyey-Greenstein-Phase für die Wolken.
fn hg(mu: f64) -> f64 {
    let g: f64 = 0.55;
    (1.0 - g * g) / (4.0 * PI * (1.0 + g * g - 2.0 * g * mu).powf(1.5))
}

impl Generator for Sky {
    fn id(&self) -> &'static str {
        "sky"
    }
    fn name(&self) -> &'static str {
        "Sky"
    }
    fn params(&self) -> &'static [Param] {
        &PARAMS
    }
    fn generate(&self, w: u32, h: u32, depth: BitDepth, v: &Values) -> Raster {
        let num = |k: &str| v.num(k) as f64;
        let seed = v.num("variation") as u64;
        let noise = Noise::new(seed);
        let (wu, hu) = (w as usize, h as usize);
        let (wf, hf) = (w as f64, h as f64);
        let projection = v.choice("projection");
        let model = v.choice("model");
        let below = v.choice("below");

        // der Rahmen der Kamera: vorwärts, rechts, oben (y oben, z Norden, x Osten)
        let heading = num("heading").to_radians();
        let tilt = num("tilt").to_radians();
        let roll = num("roll").to_radians();
        let fov = num("fov").to_radians().clamp(0.01, 3.0);
        let fwd = [
            heading.sin() * tilt.cos(),
            tilt.sin(),
            heading.cos() * tilt.cos(),
        ];
        let right0 = [heading.cos(), 0.0, -heading.sin()];
        let up0 = [
            -heading.sin() * tilt.sin(),
            tilt.cos(),
            -heading.cos() * tilt.sin(),
        ];
        let (cr, sr) = (roll.cos(), roll.sin());
        let view = View {
            w: wf,
            h: hf,
            projection,
            heading,
            roll,
            half: (fov / 2.0).tan(),
            fwd,
            right: std::array::from_fn(|k| right0[k] * cr + up0[k] * sr),
            up: std::array::from_fn(|k| up0[k] * cr - right0[k] * sr),
        };

        // die Sonne
        let el = num("sun_elevation").to_radians();
        let az_s = num("sun_azimuth").to_radians();
        let sun = [el.cos() * az_s.sin(), el.sin(), el.cos() * az_s.cos()];
        let strength = num("sun_strength") / 100.0;
        let phys = model == 2;
        let air = Air {
            rayleigh: RAYLEIGH.map(|r| r * if phys { num("air") / 100.0 } else { 1.0 }),
            mie: MIE
                * match model {
                    2 => num("dust") / 100.0,
                    1 => (num("turbidity") - 1.0) / 1.5,
                    _ => 1.0,
                },
            ozone: OZONE.map(|o| o * if phys { num("ozone") / 100.0 } else { 1.0 }),
            altitude: if phys { num("altitude") } else { 0.0 },
        };
        // das Sonnenlicht, wie es ankommt: gerötet, wenn tief, weg unter dem Horizont
        let sun_color = air.transmittance(sun).map(|c| c * strength);
        let preetham = (model == 1).then(|| Preetham::new(sun, num("turbidity")));
        let lin = |c: [f32; 4]| -> [f64; 3] { std::array::from_fn(|k| (c[k] as f64).powf(2.2)) };
        let (zenith, horizon, ground_color) = (
            lin(v.color("zenith")),
            lin(v.color("horizon")),
            lin(v.color("ground")),
        );
        let curve = num("gradient_curve") / 100.0;
        // Tageslicht: wie sehr die Sonne den Himmel noch erhellt
        let day = smoothstep(-0.12, 0.08, sun[1]);

        // der Himmel allein entlang d (über dem Horizont), in hohem Umfang
        let sky = |d: V3| -> [f64; 3] {
            match model {
                0 => {
                    let k = d[1].max(0.0).powf(0.5 / curve);
                    let glow = (-dot(d, sun).clamp(-1.0, 1.0).acos() / 0.35).exp() * 0.8;
                    std::array::from_fn(|c| {
                        ((horizon[c] + (zenith[c] - horizon[c]) * k) * (0.05 + 0.95 * day)
                            + sun_color[c] * glow)
                            * 0.6
                    })
                }
                1 => {
                    let p = preetham.as_ref().unwrap();
                    p.color([d[0], d[1].max(0.001), d[2]])
                        .map(|c| c * 0.025 * strength * day.max(0.02))
                }
                _ => air
                    .scatter(norm([d[0], d[1].max(-0.02), d[2]]), sun)
                    .map(|c| c * 9.0 * strength),
            }
        };

        // der glatte Himmel auf einem groben Gitter, dazwischen interpoliert
        let step = if phys { 4 } else { 1 };
        let gw = wu / step + 2;
        let gh = hu / step + 2;
        let grid: Vec<[f32; 3]> = (0..gw * gh)
            .into_par_iter()
            .map(|i| {
                let (gx, gy) = (i % gw, i / gw);
                let mut d = view.ray((gx * step) as f64 + 0.5, (gy * step) as f64 + 0.5);
                if d[1] < 0.0 && below != 2 {
                    d[1] = -d[1];
                }
                sky([d[0], d[1].max(0.0), d[2]]).map(|c| c as f32)
            })
            .collect();
        let grid_at = |px: f64, py: f64| -> [f64; 3] {
            let fx = ((px - 0.5) / step as f64).clamp(0.0, gw as f64 - 1.001);
            let fy = ((py - 0.5) / step as f64).clamp(0.0, gh as f64 - 1.001);
            let (x0, y0) = (fx as usize, fy as usize);
            let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
            let g = |x: usize, y: usize, k: usize| grid[y * gw + x][k] as f64;
            std::array::from_fn(|k| {
                (g(x0, y0, k) * (1.0 - tx) + g(x0 + 1, y0, k) * tx) * (1.0 - ty)
                    + (g(x0, y0 + 1, k) * (1.0 - tx) + g(x0 + 1, y0 + 1, k) * tx) * ty
            })
        };
        // das Licht des Himmels von oben, für die Schattenseiten der Wolken und den Boden
        let ambient = sky([0.0, 1.0, 0.0]);
        let horizon_light = sky(norm([sun[0], 0.02, sun[2]]));
        // der Winkel, den ein Pixel überspannt
        let pixel_angle = if projection == 0 {
            fov / wf
        } else {
            PI / wf.min(hf)
        }
        .max(1e-5);

        // Wolken: eine Schicht in einer Höhe, ihre Dichte aus verzerrtem Rauschen
        let coverage = num("clouds") / 100.0;
        let density = num("cloud_density") / 100.0;
        let cloud_scale = 2500.0 * num("cloud_size") / 100.0;
        let cloud_height = num("cloud_height") * 1000.0;
        let time = num("drift");
        let wind = num("wind").to_radians();
        let drift = time * 0.08;
        let (wind_x, wind_z) = (wind.sin() * drift, wind.cos() * drift);
        // das Rauschen der Wolken bei (x, z), 0..1, so detailliert, wie ein Pixel dort es zulässt
        let cloud_noise = |x: f64, z: f64, footprint: f64| -> f64 {
            let octaves = (5.0 - (footprint * 12.0).max(1.0).log2()).clamp(1.0, 5.0) as u32;
            let q = noise.fbm(x * 0.5 + 3.1, z * 0.5 - 7.3, octaves.min(3)) * 0.6;
            noise.fbm(x + q + wind_x * 1.3, z - q + wind_z * 1.3, octaves) * 0.5 + 0.5
        };
        let threshold = 0.72 - coverage * 0.62;
        let cover = |n: f64, footprint: f64, lift: f64| -> f64 {
            let edge = 0.12 + footprint.min(0.5);
            let sharp = smoothstep(threshold + lift, threshold + lift + edge, n);
            sharp
                + (coverage * 0.75 * (1.0 - lift * 2.0).max(0.0) - sharp)
                    * smoothstep(0.3, 1.5, footprint)
        };
        let cloud_field =
            |x: f64, z: f64, footprint: f64| cover(cloud_noise(x, z, footprint), footprint, 0.0);
        let thickness = num("cloud_thickness") * 1000.0;
        let dark_bases = num("dark_bases") / 100.0;
        // unter schweren, dunklen Wolken wird der Himmel selbst trüber
        let overcast = 1.0 - 0.6 * dark_bases * coverage * coverage;
        // über den Wolken liegen sie unten als Wolkenmeer
        let above_clouds = air.altitude > cloud_height + thickness;
        let gap = (cloud_height - air.altitude).abs();
        let sun_lift = (sun[1] + 0.1).clamp(0.0, 1.0);

        // aufgetürmte Wolken entlang d: der Strahl durch die Schicht marschiert
        let volume = |d: V3, jitter: f64| -> [f64; 4] {
            let toward = if above_clouds { -d[1] } else { d[1] };
            if toward <= 0.002 {
                return [0.0; 4];
            }
            let near = if above_clouds {
                (air.altitude - (cloud_height + thickness)).max(0.0) / toward
            } else {
                gap / toward
            };
            let far = if above_clouds {
                gap / toward
            } else {
                (gap + thickness) / toward
            };
            let steps = ((12.0 + thickness / 250.0) as usize).min(40);
            let dt = (far - near) / steps as f64;
            let footprint = near * pixel_angle / cloud_scale / toward.max(0.05);
            let forward = hg(dot(d, sun));
            let mut trans = 1.0;
            let mut acc = [0.0f64; 3];
            for i in 0..steps {
                let t = near + dt * (i as f64 + jitter);
                let x = d[0] * t / cloud_scale + wind_x;
                let z = d[2] * t / cloud_scale + wind_z;
                let height = air.altitude + d[1] * t;
                let n = cloud_noise(x, z, footprint * (1.0 + i as f64 * 0.2));
                // je dicker die Wolke hier, desto tiefer hängt ihre Unterseite
                let thick = smoothstep(threshold, 1.0, n);
                let base = cloud_height - thickness * 0.2 * thick;
                if height < base {
                    continue;
                }
                let up = ((height - base) / thickness.max(1.0)).clamp(0.0, 1.0);
                // Türme: die Schwelle steigt mit der Höhe
                let dens = cover(n, footprint, 0.32 * up * up)
                    * smoothstep(0.0, 0.05, up)
                    * (0.6 + 0.8 * thick);
                if dens <= 0.002 {
                    continue;
                }
                let sigma = dens * (0.4 + 2.6 * density) * dt / thickness.max(1.0) * 4.0;
                let a = 1.0 - (-sigma).exp();
                let top = up.powf(0.7);
                let shaded = (-3.0 * density * coverage * (1.0 - top)).exp();
                let sun_lit = sun_lift * (0.1 + 0.9 * top) * shaded + forward * (1.0 - dens) * 3.0;
                let dark = (1.0 - dark_bases * 0.9 * (1.0 - top))
                    * (1.0 - dark_bases * 0.6 * thick * (1.0 - top));
                for k in 0..3 {
                    let lit = (sun_color[k] * sun_lit * 1.5
                        + ambient[k] * (0.3 + 0.5 * top)
                        + horizon_light[k] * 0.1)
                        * dark;
                    acc[k] += trans * a * lit;
                }
                trans *= 1.0 - a;
                if trans < 0.02 {
                    break;
                }
            }
            // weit weg verlieren sie sich im Dunst
            let fade = smoothstep(0.0, 0.12, toward) * (-near / (gap.max(thickness) * 22.0)).exp();
            [
                acc[0] * fade,
                acc[1] * fade,
                acc[2] * fade,
                (1.0 - trans) * fade,
            ]
        };

        // Wolken entlang d: ihr Licht (schon mit der Deckung gewichtet) und ihre Deckung
        let clouds = |d: V3, jitter: f64| -> [f64; 4] {
            if coverage <= 0.0 {
                return [0.0; 4];
            }
            if thickness > 1.0 {
                return volume(d, jitter);
            }
            let toward = if above_clouds { -d[1] } else { d[1] };
            if toward <= 0.002 {
                return [0.0; 4];
            }
            let t = gap / toward;
            let x = d[0] * t / cloud_scale + wind_x;
            let z = d[2] * t / cloud_scale + wind_z;
            let footprint = t * pixel_angle / cloud_scale / toward.max(0.05);
            let dens = cloud_field(x, z, footprint);
            if dens <= 0.001 {
                return [0.0; 4];
            }
            // zur Sonne hin dicker: die abgewandte Seite im Schatten, die Ränder leuchten
            let sunward = cloud_field(x + sun[0] * 0.06, z + sun[2] * 0.06, footprint);
            let shade = (-sunward * density * 3.0).exp() * (1.0 - dark_bases * 0.7 * sunward);
            let silver = hg(dot(d, sun)) * (1.0 - dens) * 6.0;
            let alpha = dens
                * (0.35 + 0.65 * density)
                * smoothstep(0.0, 0.12, toward)
                * (-t / (gap * 22.0)).exp();
            let mut col = [0.0; 4];
            for k in 0..3 {
                let lit = sun_color[k] * sun_lift * (0.25 + 0.75 * shade + silver) * 1.6
                    + ambient[k] * 0.8
                    + horizon_light[k] * 0.4 * (1.0 - shade);
                col[k] = lit * alpha;
            }
            col[3] = alpha;
            col
        };
        let sun_size = (num("sun_size") / 2.0).to_radians();
        let stars = num("stars") / 100.0 * (1.0 - smoothstep(-0.15, 0.03, sun[1]));
        let ripples = num("ripples") / 100.0;
        let exposure = 2f64.powf(num("exposure"));
        let filmic = v.choice("tonemap") == 0;
        let salt = seed as i64;

        // erst der Himmel mit Sonne und Sternen, die Wolken getrennt (Licht und Deckung), damit
        // sie vor dem Auflegen leicht geglättet werden können
        struct Pre {
            sky: [f32; 3],
            disk: [f32; 3],
            cloud: [f32; 4],
            mirror: f32,
        }
        let pre: Vec<Pre> = (0..wu * hu)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % wu, i / wu);
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let d = view.ray(px, py);
                let mut look = d;
                let mut mirror = 1.0;
                let mut ground = false;
                if d[1] < 0.0 && below != 2 {
                    if below == 1 {
                        // Wasser: der Himmel gespiegelt, gekräuselt; nach unten weniger (Fresnel)
                        let dist = 1.0 / (-d[1]).max(0.002);
                        let (wx, wz) = (d[0] * dist * 20.0, d[2] * dist * 20.0);
                        let nx = noise.fbm(wx * 0.3 + time * 0.2, wz * 0.3, 3) * ripples * 0.12;
                        let nz =
                            noise.fbm(wx * 0.3 - 9.0, wz * 0.3 + time * 0.2, 3) * ripples * 0.12;
                        look = norm([d[0] + nx, -d[1], d[2] + nz]);
                        mirror = 0.02 + 0.98 * (1.0 + d[1]).powi(5);
                    } else {
                        ground = true;
                    }
                }
                let mut c = grid_at(px, py).map(|c| c * overcast);
                let mut disk = [0.0f64; 3];
                let cl = if ground {
                    // Boden: von Sonne und Himmel beleuchtet, im Dunst des Horizonts verschwindend
                    let haze = (d[1] * 12.0).exp();
                    for k in 0..3 {
                        let gc = ground_color[k]
                            * (sun_color[k] * sun[1].max(0.0) * 0.6 + ambient[k] * 0.6);
                        c[k] = gc + (c[k] - gc) * haze;
                    }
                    if above_clouds {
                        clouds(d, 0.5)
                    } else {
                        [0.0; 4]
                    }
                } else {
                    // Sterne: fest am Himmel, in manchen Zellen eines Gitters um ihn herum
                    if stars > 0.0 && look[1] > 0.0 {
                        let g = look.map(|c| (c * STAR_GRID).floor() as i64);
                        let hs = |s: i64| hash3(g[0], g[1], g[2], salt.wrapping_add(s));
                        if hs(0) < 0.18 * stars {
                            let star = norm(std::array::from_fn(|k| {
                                (g[k] as f64 + 0.1 + 0.8 * hs(k as i64 + 1)) / STAR_GRID
                            }));
                            let ang = dot(look, star).clamp(-1.0, 1.0).acos();
                            let spot = (1.0 - ang / (pixel_angle * 0.9)).clamp(0.0, 1.0);
                            if spot > 0.0 {
                                let magnitude = hs(4);
                                let twinkle = 1.0 + 0.3 * (time * 9.0 + magnitude * 400.0).sin();
                                let bright = (0.08 + 3.0 * magnitude.powi(8))
                                    * twinkle
                                    * stars
                                    * spot
                                    * smoothstep(0.0, 0.12, look[1]);
                                let tint = hs(5) - 0.5;
                                disk = [
                                    bright * (1.0 + 0.25 * tint),
                                    bright,
                                    bright * (1.0 - 0.25 * tint),
                                ];
                            }
                        }
                    }
                    // die Sonnenscheibe, zum Rand dunkler, in der Farbe, die die Luft ihr lässt
                    if sun_size > 0.0 {
                        let ang = dot(look, sun).clamp(-1.0, 1.0).acos();
                        let edge = sun_size + pixel_angle;
                        if ang < edge {
                            let k = ((edge - ang) / (pixel_angle * 1.5)).clamp(0.0, 1.0);
                            let limb = (1.0 - (ang / sun_size.max(1e-6)).powi(2))
                                .max(0.0)
                                .sqrt()
                                .max(0.4);
                            disk = sun_color.map(|s| s * 40.0 * limb * k);
                        }
                    }
                    // die Schritte durch die Wolken je Pixel fein versetzt, damit sie keine Schichten zeigen
                    let jitter = (52.982_918_9
                        * ((0.067_110_56 * x as f64 + 0.005_837_15 * y as f64) % 1.0))
                        % 1.0;
                    clouds(look, jitter)
                };
                Pre {
                    sky: c.map(|c| c as f32),
                    disk: disk.map(|c| c as f32),
                    cloud: cl.map(|c| c as f32),
                    mirror: mirror as f32,
                }
            })
            .collect();
        let mut cloud: [Vec<f32>; 4] =
            std::array::from_fn(|k| pre.iter().map(|p| p.cloud[k]).collect());
        if thickness > 1.0 && coverage > 0.0 {
            cloud = cloud.map(|c| gauss(&c, wu, hu, 0.8));
        }

        // Blitze: in der Szene, von der Wolkenunterseite zum Boden, projiziert wie der Himmel
        let lightning_amount = num("lightning") / 100.0;
        let field =
            |x: f64, z: f64| cloud_field(x / cloud_scale + wind_x, z / cloud_scale + wind_z, 0.05);
        let bolt = if lightning_amount > 0.0 && air.altitude < cloud_height {
            let (a, b) = (num("bolt_near") * 1000.0, num("bolt_far") * 1000.0);
            lightning(
                seed,
                v.num("bolts").round().max(1.0) as usize,
                a.min(b),
                a.max(b),
                num("branching") / 100.0,
                cloud_height - air.altitude,
                (air.altitude + 1.0).max(1.0),
                &view,
                (coverage > 0.0).then_some(&field as &dyn Fn(f64, f64) -> f64),
            )
        } else {
            None
        };
        let bolt_color = lin(v.color("bolt_color"));
        let short = wf.min(hf);
        let glows = bolt.as_ref().map(|b| {
            (
                gauss(b, wu, hu, (short * 0.003).max(1.0)),
                gauss(b, wu, hu, (short * 0.1).max(2.0)),
            )
        });
        let dark: [f64; 3] = std::array::from_fn(|k| ground_color[k] * 0.15 * (ambient[k] + 0.02));
        let tone = |q: f64| -> f32 {
            let e = (q * exposure).max(0.0);
            let m = if filmic {
                (e * (2.51 * e + 0.03)) / (e * (2.43 * e + 0.59) + 0.14)
            } else {
                e
            };
            m.clamp(0.0, 1.0).powf(1.0 / 2.2) as f32
        };
        let data = (0..wu * hu)
            .into_par_iter()
            .map(|i| {
                let p = &pre[i];
                let a = (cloud[3][i] as f64).clamp(0.0, 1.0);
                // Sonne und Sterne verschwinden hinter Wolken viel schneller als der Himmel
                let through = (1.0 - a).powi(8);
                let mut c: [f64; 3] = std::array::from_fn(|k| {
                    p.sky[k] as f64 * (1.0 - a) + cloud[k][i] as f64 + p.disk[k] as f64 * through
                });
                if let (Some(b), Some((glow, flash))) = (&bolt, &glows) {
                    let core = b[i] as f64;
                    let gl = (glow[i] as f64 * 3.0).min(1.0);
                    let fl = (flash[i] as f64 * 7.0).min(1.0);
                    for k in 0..3 {
                        c[k] += lightning_amount
                            * (core * 3.0 + bolt_color[k] * (gl * 0.6 + fl * (0.06 + 3.0 * a)));
                    }
                }
                // Wasser: der gespiegelte Himmel über dem dunklen Wasser
                let mirror = p.mirror as f64;
                if mirror < 1.0 {
                    for k in 0..3 {
                        c[k] = dark[k] + (c[k] - dark[k]) * (0.15 + 0.85 * mirror);
                    }
                }
                [tone(c[0]), tone(c[1]), tone(c[2]), 1.0]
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
    fn day_sky_is_blue_above_and_ground_below() {
        let mut v = Values::defaults(Sky.params());
        v.set("clouds", Value::Num(0.0));
        v.set("tilt", Value::Num(0.0));
        for model in 0..3 {
            v.set("model", Value::Choice(model));
            v.set("sun_elevation", Value::Num(40.0));
            let r = Sky.generate(40, 30, BitDepth::U8, &v);
            let top = r.color_at(20, 1);
            assert!(top[2] > top[0], "model {model}: blue above {top:?}");
            let low = r.color_at(20, 28);
            assert!(low[2] < top[2], "model {model}: ground below {low:?}");
        }
        // Nacht mit Sternen und ein Blitz unter Wolken
        v.set("sun_elevation", Value::Num(-15.0));
        v.set("clouds", Value::Num(80.0));
        v.set("lightning", Value::Num(100.0));
        v.set("bolt_near", Value::Num(1.0));
        v.set("bolt_far", Value::Num(2.0));
        let lit = Sky.generate(60, 40, BitDepth::U8, &v);
        v.set("lightning", Value::Num(0.0));
        let unlit = Sky.generate(60, 40, BitDepth::U8, &v);
        assert!(!lit.region_eq(&unlit, 0, 0, 60, 40), "bolts show");
    }
}
