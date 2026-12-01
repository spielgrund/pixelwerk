//! Gradationskurven und Farbverläufe als Einstellungswerte (siehe `params::Value`).
//!
//! Eine [`Curve`] ist eine Liste von Punkten (x, y) in 0..1, verbunden durch einen monotonen
//! kubischen Spline (Fritsch–Carlson): glatt, aber ohne Überschwinger zwischen den Punkten.
//! Ein [`Gradient`] ist eine Liste von Farbstopps, linear dazwischen.

use serde::{Deserialize, Serialize};

/// Punkte einer Kurve, nach x sortiert; mindestens zwei.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Curve(pub Vec<[f32; 2]>);

impl Default for Curve {
    fn default() -> Self {
        Curve(vec![[0.0, 0.0], [1.0, 1.0]])
    }
}

impl Curve {
    pub fn is_identity(&self) -> bool {
        self.0.iter().all(|p| (p[0] - p[1]).abs() < 1e-6)
    }

    /// Sortieren, auf 0..1 begrenzen, doppelte x entfernen.
    pub fn normalize(&mut self) {
        for p in &mut self.0 {
            p[0] = p[0].clamp(0.0, 1.0);
            p[1] = p[1].clamp(0.0, 1.0);
        }
        self.0.sort_by(|a, b| a[0].total_cmp(&b[0]));
        self.0.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-4);
        if self.0.len() < 2 {
            *self = Curve::default();
        }
    }

    /// Steigungen an den Punkten (Fritsch–Carlson, monoton).
    fn tangents(&self) -> Vec<f32> {
        let p = &self.0;
        let n = p.len();
        let d: Vec<f32> = p
            .windows(2)
            .map(|w| (w[1][1] - w[0][1]) / (w[1][0] - w[0][0]).max(1e-6))
            .collect();
        let mut m = vec![0.0; n];
        m[0] = d[0];
        m[n - 1] = d[n - 2];
        for i in 1..n - 1 {
            m[i] = if d[i - 1] * d[i] <= 0.0 {
                0.0
            } else {
                (d[i - 1] + d[i]) / 2.0
            };
        }
        for i in 0..n - 1 {
            if d[i] == 0.0 {
                m[i] = 0.0;
                m[i + 1] = 0.0;
                continue;
            }
            let (a, b) = (m[i] / d[i], m[i + 1] / d[i]);
            let s = a * a + b * b;
            if s > 9.0 {
                let t = 3.0 / s.sqrt();
                m[i] = t * a * d[i];
                m[i + 1] = t * b * d[i];
            }
        }
        m
    }

    /// Zum Auswerten: Tabelle mit 1024 Stufen. Außerhalb der Punkte waagerecht; über 1
    /// (32 Bit) mit der Steigung am Ende weiter, damit helle HDR-Werte nicht abgeschnitten werden.
    pub fn sampler(&self) -> CurveSampler {
        let p = &self.0;
        let m = self.tangents();
        let exact = |x: f32| -> f32 {
            if x <= p[0][0] {
                return p[0][1];
            }
            if x >= p[p.len() - 1][0] {
                return p[p.len() - 1][1];
            }
            let i = p
                .windows(2)
                .position(|w| x <= w[1][0])
                .unwrap_or(p.len() - 2);
            let (a, b) = (p[i], p[i + 1]);
            let h = (b[0] - a[0]).max(1e-6);
            let t = (x - a[0]) / h;
            let (t2, t3) = (t * t, t * t * t);
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            (h00 * a[1] + h10 * h * m[i] + h01 * b[1] + h11 * h * m[i + 1]).clamp(0.0, 1.0)
        };
        let table: Vec<f32> = (0..LUT)
            .map(|i| exact(i as f32 / (LUT - 1) as f32))
            .collect();
        let last = p[p.len() - 1];
        let end_slope = if last[0] >= 1.0 { m[m.len() - 1] } else { 0.0 };
        CurveSampler {
            table,
            end_slope,
            identity: self.is_identity(),
        }
    }
}

const LUT: usize = 1024;

pub struct CurveSampler {
    table: Vec<f32>,
    end_slope: f32,
    identity: bool,
}

impl CurveSampler {
    pub fn eval(&self, x: f32) -> f32 {
        if self.identity {
            return x;
        }
        if x > 1.0 {
            return self.table[LUT - 1] + (x - 1.0) * self.end_slope;
        }
        let f = x.max(0.0) * (LUT - 1) as f32;
        let i = (f as usize).min(LUT - 2);
        let t = f - i as f32;
        self.table[i] + (self.table[i + 1] - self.table[i]) * t
    }
}

/// Gesamtkurve (RGB) und je eine Kurve für Rot, Grün und Blau.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Curves {
    pub master: Curve,
    pub red: Curve,
    pub green: Curve,
    pub blue: Curve,
}

impl Curves {
    pub const CHANNELS: [&'static str; 4] = ["RGB", "Red", "Green", "Blue"];

    pub fn channel(&self, i: usize) -> &Curve {
        match i {
            1 => &self.red,
            2 => &self.green,
            3 => &self.blue,
            _ => &self.master,
        }
    }

    pub fn channel_mut(&mut self, i: usize) -> &mut Curve {
        match i {
            1 => &mut self.red,
            2 => &mut self.green,
            3 => &mut self.blue,
            _ => &mut self.master,
        }
    }
}

/// Ein Farbstopp: Position 0..1 und sRGB-Farbe mit Deckkraft.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stop {
    pub pos: f32,
    pub color: [f32; 4],
}

/// Farbverlauf, Stopps nach Position sortiert; mindestens zwei.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gradient(pub Vec<Stop>);

impl Gradient {
    pub fn two(a: [f32; 4], b: [f32; 4]) -> Self {
        Gradient(vec![
            Stop { pos: 0.0, color: a },
            Stop { pos: 1.0, color: b },
        ])
    }

    pub fn sort(&mut self) {
        for s in &mut self.0 {
            s.pos = s.pos.clamp(0.0, 1.0);
        }
        self.0.sort_by(|a, b| a.pos.total_cmp(&b.pos));
    }

    /// Farbe bei `t` (0..1).
    pub fn sample(&self, t: f32) -> [f32; 4] {
        let s = &self.0;
        let Some(first) = s.first() else {
            return [0.0; 4];
        };
        if t <= first.pos {
            return first.color;
        }
        for w in s.windows(2) {
            if t <= w[1].pos {
                let span = (w[1].pos - w[0].pos).max(1e-6);
                let k = (t - w[0].pos) / span;
                return std::array::from_fn(|c| {
                    w[0].color[c] + (w[1].color[c] - w[0].color[c]) * k
                });
            }
        }
        s[s.len() - 1].color
    }

    /// Reihenfolge umkehren.
    pub fn reverse(&mut self) {
        for s in &mut self.0 {
            s.pos = 1.0 - s.pos;
        }
        self.sort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_curve_passes_through() {
        let s = Curve::default().sampler();
        for x in [0.0, 0.25, 0.5, 1.0, 2.0] {
            assert!((s.eval(x) - x).abs() < 1e-5);
        }
    }

    #[test]
    fn curve_hits_its_points_and_stays_monotone() {
        let mut c = Curve(vec![[0.0, 0.0], [0.5, 0.8], [0.25, 0.3], [1.0, 1.0]]);
        c.normalize();
        assert_eq!(c.0[1], [0.25, 0.3]);
        let s = c.sampler();
        assert!((s.eval(0.5) - 0.8).abs() < 2e-3);
        assert!((s.eval(0.25) - 0.3).abs() < 2e-3);
        let mut last = -1.0;
        for i in 0..=100 {
            let v = s.eval(i as f32 / 100.0);
            assert!(v >= last - 1e-5, "monotone");
            last = v;
        }
        // Flache Stelle ohne Überschwinger
        let flat = Curve(vec![[0.0, 0.0], [0.3, 0.5], [0.7, 0.5], [1.0, 1.0]]).sampler();
        assert!((flat.eval(0.5) - 0.5).abs() < 1e-3);
    }

    #[test]
    fn gradient_interpolates_between_stops() {
        let mut g = Gradient::two([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        g.0.push(Stop {
            pos: 0.5,
            color: [1.0, 0.0, 0.0, 1.0],
        });
        g.sort();
        assert_eq!(g.sample(0.5), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(g.sample(0.25), [0.5, 0.0, 0.0, 1.0]);
        assert_eq!(g.sample(2.0), [1.0; 4]);
        g.reverse();
        assert_eq!(g.sample(0.0), [1.0; 4]);
    }
}
