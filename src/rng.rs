//! Reproduzierbarer Zufall: gleicher Seed + gleiche Position → gleicher Wert.
//! Damit sehen Effekte mit Zufall bei jedem Rendern gleich aus; ein anderes Muster gibt es
//! über den Regler „Variation“ (Noise, Grain).

/// SplitMix64 – schnell und gut genug für Bildrauschen.
pub fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Unabhängiger Zufallsstrom `n` aus einem Seed (z. B. pro Farbkanal oder Detailstufe).
/// Nicht einfach `seed ^ n` verwenden: Dann ergeben Seed 1 und 2 dieselben Ströme.
pub fn stream(seed: u64, n: u64) -> u64 {
    mix(seed ^ mix(n.wrapping_add(0x5EED)))
}

pub fn hash3(seed: u64, a: u32, b: u32) -> u64 {
    mix(seed ^ mix(((a as u64) << 32) | b as u64))
}

/// Zufallswert in 0..1 für (seed, a, b).
pub fn unit(seed: u64, a: u32, b: u32) -> f32 {
    (hash3(seed, a, b) >> 40) as f32 / (1u64 << 24) as f32
}

/// Folge von Zufallszahlen aus einem Seed (für Effekte, die nacheinander würfeln).
pub struct Seq(u64);

impl Seq {
    pub fn new(seed: u64) -> Self {
        Seq(stream(seed, 0x5E9))
    }

    /// Zufallswert in 0..1.
    pub fn f64(&mut self) -> f64 {
        self.0 = mix(self.0);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Ganze Zahl in 0..n.
    pub fn below(&mut self, n: usize) -> usize {
        ((self.f64() * n as f64) as usize).min(n.saturating_sub(1))
    }

    pub fn u64(&mut self) -> u64 {
        self.0 = mix(self.0);
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_in_range() {
        assert_eq!(unit(7, 1, 2), unit(7, 1, 2));
        assert_ne!(unit(7, 1, 2), unit(8, 1, 2));
        let mean = (0..10_000).map(|i| unit(3, i, 0) as f64).sum::<f64>() / 10_000.0;
        assert!((mean - 0.5).abs() < 0.02);
        assert!((0..1000).all(|i| (0.0..1.0).contains(&unit(1, i, i))));
    }

    #[test]
    fn streams_of_different_seeds_do_not_overlap() {
        let a: std::collections::HashSet<_> = (0..8).map(|n| stream(1, n)).collect();
        let b: std::collections::HashSet<_> = (0..8).map(|n| stream(2, n)).collect();
        assert!(a.is_disjoint(&b));
    }
}
