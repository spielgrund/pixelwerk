//! Rauschfunktionen mit Seed (wie in GlitchR): Perlin, Wert-Rauschen, Fraktal, Ridged,
//! Worley, Voronoi und weißes Rauschen. Alle liefern Werte etwa in −1..1; gleicher Seed und
//! gleiche Position ergeben immer denselben Wert.

use crate::rng;

pub struct Noise {
    perm: [u8; 512],
    salt: u64,
}

fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

fn grad(h: u8, x: f64, y: f64) -> f64 {
    match h & 7 {
        0 => x + y,
        1 => -x + y,
        2 => x - y,
        3 => -x - y,
        4 => x,
        5 => -x,
        6 => y,
        _ => -y,
    }
}

impl Noise {
    pub fn new(seed: u64) -> Self {
        // Permutation 0..255, mit dem Seed gemischt (Fisher–Yates)
        let mut p: [u8; 256] = std::array::from_fn(|i| i as u8);
        let mut state = rng::stream(seed, 0x0153);
        for i in (1..256).rev() {
            state = rng::mix(state);
            let j = (state % (i as u64 + 1)) as usize;
            p.swap(i, j);
        }
        let perm = std::array::from_fn(|i| p[i & 255]);
        Self {
            perm,
            salt: rng::stream(seed, 0x5A17),
        }
    }

    fn hash(&self, x: i64, y: i64) -> u8 {
        self.perm[self.perm[(x & 255) as usize] as usize + (y & 255) as usize]
    }

    /// Klassisches Gradienten-Rauschen (Perlin).
    pub fn perlin(&self, x: f64, y: f64) -> f64 {
        let (xi, yi) = (x.floor() as i64, y.floor() as i64);
        let (xf, yf) = (x - xi as f64, y - yi as f64);
        let (u, v) = (fade(xf), fade(yf));
        let a = lerp(
            grad(self.hash(xi, yi), xf, yf),
            grad(self.hash(xi + 1, yi), xf - 1.0, yf),
            u,
        );
        let b = lerp(
            grad(self.hash(xi, yi + 1), xf, yf - 1.0),
            grad(self.hash(xi + 1, yi + 1), xf - 1.0, yf - 1.0),
            u,
        );
        lerp(a, b, v).clamp(-1.0, 1.0)
    }

    /// Weich interpolierte Zufallswerte auf einem Gitter.
    pub fn value(&self, x: f64, y: f64) -> f64 {
        let (xi, yi) = (x.floor() as i64, y.floor() as i64);
        let (u, v) = (fade(x - xi as f64), fade(y - yi as f64));
        let at = |i: i64, j: i64| self.hash(i, j) as f64 / 127.5 - 1.0;
        lerp(
            lerp(at(xi, yi), at(xi + 1, yi), u),
            lerp(at(xi, yi + 1), at(xi + 1, yi + 1), u),
            v,
        )
    }

    /// Mehrere Oktaven Perlin (fraktales Rauschen).
    pub fn fbm(&self, x: f64, y: f64, octaves: u32) -> f64 {
        let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, 1.0, 0.0);
        for o in 0..octaves.max(1) {
            let o = o as f64;
            sum += self.perlin(x * freq + o * 17.3, y * freq + o * 31.7) * amp;
            norm += amp;
            amp *= 0.5;
            freq *= 2.0;
        }
        sum / norm
    }

    /// Fraktales Rauschen mit gebrochener Oktavenzahl (Detail ändert sich stufenlos);
    /// `ridged`: scharfe Grate, wo das Rauschen durch null geht.
    pub fn fractal(&self, x: f64, y: f64, octaves: f64, ridged: bool) -> f64 {
        let (mut sum, mut norm, mut amp, mut freq) = (0.0, 0.0, 1.0, 1.0);
        let full = octaves.floor() as i32;
        for o in 0..=full {
            let weight = if o < full { 1.0 } else { octaves - full as f64 };
            if weight <= 0.0 {
                break;
            }
            let p = self.perlin(x * freq + o as f64 * 17.3, y * freq + o as f64 * 31.7);
            let n = if ridged {
                let r = 1.0 - p.abs();
                r * r * 2.0 - 1.0
            } else {
                p
            };
            sum += n * amp * weight;
            norm += amp * weight;
            amp *= 0.5;
            freq *= 2.0;
        }
        if norm == 0.0 {
            0.0
        } else {
            sum / norm
        }
    }

    /// Zufälliger Merkmalspunkt der Zelle (cx, cy).
    fn feature(&self, cx: i64, cy: i64) -> (f64, f64) {
        (
            cx as f64 + self.hash(cx, cy) as f64 / 255.0,
            cy as f64 + self.hash(cx + 101, cy + 57) as f64 / 255.0,
        )
    }

    /// Zellen-Rauschen (Worley): Abstand zum nächsten Merkmalspunkt.
    pub fn worley(&self, x: f64, y: f64) -> f64 {
        let (xi, yi) = (x.floor() as i64, y.floor() as i64);
        let mut best = 9.0f64;
        for j in -1..=1 {
            for i in -1..=1 {
                let (px, py) = self.feature(xi + i, yi + j);
                best = best.min((x - px).hypot(y - py));
            }
        }
        (best.min(1.0) / (2f64.sqrt() / 2.0)).min(1.0) * 2.0 - 1.0
    }

    /// Voronoi: dieselben Punkte wie [`Noise::worley`], jede Zelle ein flacher Zufallswert.
    pub fn voronoi(&self, x: f64, y: f64) -> f64 {
        let (xi, yi) = (x.floor() as i64, y.floor() as i64);
        let (mut best, mut value) = (9.0f64, 0.0);
        for j in -1..=1 {
            for i in -1..=1 {
                let (cx, cy) = (xi + i, yi + j);
                let (px, py) = self.feature(cx, cy);
                let d = (x - px).hypot(y - py);
                if d < best {
                    best = d;
                    value = self.white(cx, cy);
                }
            }
        }
        value
    }

    /// Unabhängiger Zufallswert pro Gitterzelle (weißes Rauschen), ohne Periode.
    pub fn white(&self, x: i64, y: i64) -> f64 {
        let h = rng::mix(
            (x as u64)
                .wrapping_mul(0x632B_E59B_D9B4_E019)
                .wrapping_add((y as u64).wrapping_mul(0x7F4A_7C15))
                .wrapping_add(self.salt),
        );
        (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_in_range() {
        let a = Noise::new(3);
        let b = Noise::new(3);
        let c = Noise::new(4);
        let mut differs = false;
        for i in 0..500 {
            let (x, y) = (i as f64 * 0.37, i as f64 * 0.11 - 4.0);
            for v in [
                a.perlin(x, y),
                a.value(x, y),
                a.fbm(x, y, 4),
                a.fractal(x, y, 2.5, true),
                a.worley(x, y),
                a.voronoi(x, y),
                a.white(i, -i),
            ] {
                assert!((-1.0..=1.0).contains(&v), "{v}");
            }
            assert_eq!(a.perlin(x, y), b.perlin(x, y));
            differs |= a.value(x, y) != c.value(x, y);
        }
        assert!(differs);
    }
}
