//! Reproduzierbarer Zufall: gleicher Seed + gleiche Position → gleicher Wert.
//! Damit sehen Effekte mit Zufall bei jedem Rendern gleich aus, und „Neu würfeln“
//! ändert nur den Seed.

use std::sync::atomic::{AtomicU64, Ordering};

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

/// Ein neuer, nicht vorhersagbarer Seed (für neue Ebenen und „Neu würfeln“).
pub fn fresh_seed() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    mix(time ^ mix(COUNTER.fetch_add(1, Ordering::Relaxed)))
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
