//! Undo/Redo auf Kachelbasis.
//!
//! Statt das ganze Bild zu kopieren, wird nach jeder Aktion verglichen, welche
//! 256×256-Kacheln sich geändert haben – nur deren *alter* Inhalt wird gespeichert.
//! Ein Pinselstrich in einem 32-Bit-Bild kostet so wenige MB statt Hunderte.
//! Die Historie ist durch ein Speicherbudget begrenzt, nicht nur durch die Schrittzahl.

use std::collections::{HashSet, VecDeque};

use rayon::prelude::*;

use crate::raster::Raster;

pub const TILE: u32 = 256;

pub struct Tile {
    x: u32,
    y: u32,
    pixels: Raster,
}

pub enum Change {
    /// Früherer Inhalt einzelner Kacheln (Größe und Bit-Tiefe unverändert).
    Tiles(Vec<Tile>),
    /// Das ganze frühere Bild (Größe oder Bit-Tiefe hat sich geändert).
    Full(Raster),
}

impl Change {
    /// Was `before` von `after` unterscheidet; `None`, wenn nichts geändert wurde.
    pub fn diff(before: Raster, after: &Raster) -> Option<Change> {
        if before.dimensions() != after.dimensions() || before.depth() != after.depth() {
            return Some(Change::Full(before));
        }
        let (w, h) = after.dimensions();
        let positions: Vec<(u32, u32)> = (0..h)
            .step_by(TILE as usize)
            .flat_map(|y| (0..w).step_by(TILE as usize).map(move |x| (x, y)))
            .collect();

        let tiles: Vec<Tile> = positions
            .into_par_iter()
            .filter_map(|(x, y)| {
                let (tw, th) = (TILE.min(w - x), TILE.min(h - y));
                (!before.region_eq(after, x, y, tw, th)).then(|| Tile {
                    x,
                    y,
                    pixels: before.crop(x, y, tw, th),
                })
            })
            .collect();

        (!tiles.is_empty()).then_some(Change::Tiles(tiles))
    }

    /// Auf `target` anwenden; gibt die Gegenrichtung (für Redo bzw. Undo) zurück.
    pub fn apply(self, target: &mut Raster) -> Change {
        match self {
            Change::Full(raster) => Change::Full(std::mem::replace(target, raster)),
            Change::Tiles(tiles) => Change::Tiles(
                tiles
                    .into_iter()
                    .map(|t| {
                        let (w, h) = t.pixels.dimensions();
                        let current = target.crop(t.x, t.y, w, h);
                        target.paste(&t.pixels, t.x, t.y);
                        Tile {
                            x: t.x,
                            y: t.y,
                            pixels: current,
                        }
                    })
                    .collect(),
            ),
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            Change::Full(r) => r.byte_size(),
            Change::Tiles(tiles) => tiles.iter().map(|t| t.pixels.byte_size()).sum(),
        }
    }
}

/// Ein Undo-Schritt. `bytes` meldet den belegten Speicher; über `seen` (Adressen geteilter
/// Puffer) wird Speicher, den sich mehrere Schritte teilen, nur einmal gezählt.
pub trait Step {
    fn bytes(&self, seen: &mut HashSet<usize>) -> usize;
}

impl Step for Change {
    fn bytes(&self, _seen: &mut HashSet<usize>) -> usize {
        self.byte_size()
    }
}

/// Undo/Redo-Stapel mit Höchstzahl an Schritten und Speicherbudget.
/// Anwenden und Umkehren eines Schritts übernimmt der Aufrufer.
pub struct History<S: Step> {
    undo: VecDeque<S>,
    redo: Vec<S>,
    max_steps: usize,
    max_bytes: usize,
}

impl<S: Step> History<S> {
    pub fn new(max_steps: usize, max_bytes: usize) -> Self {
        Self {
            undo: VecDeque::new(),
            redo: Vec::new(),
            max_steps: max_steps.max(1),
            max_bytes,
        }
    }

    /// Neuer Schritt; Redo verfällt.
    pub fn push(&mut self, step: S) {
        self.redo.clear();
        self.undo.push_back(step);
        // Älteste Schritte verwerfen, aber den neuesten immer behalten.
        while self.undo.len() > 1
            && (self.undo.len() > self.max_steps || self.bytes() > self.max_bytes)
        {
            self.undo.pop_front();
        }
    }

    /// Schritt zum Rückgängigmachen holen; die Gegenrichtung mit [`History::push_redo`] ablegen.
    pub fn pop_undo(&mut self) -> Option<S> {
        self.undo.pop_back()
    }

    pub fn push_redo(&mut self, step: S) {
        self.redo.push(step);
    }

    /// Schritt zum Wiederholen holen; die Gegenrichtung mit [`History::push_undo`] ablegen.
    pub fn pop_redo(&mut self) -> Option<S> {
        self.redo.pop()
    }

    /// Wie [`History::push`], lässt Redo aber stehen (nach einem Wiederholen).
    pub fn push_undo(&mut self, step: S) {
        self.undo.push_back(step);
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Speicher, den die Historie gerade belegt.
    pub fn bytes(&self) -> usize {
        let mut seen = HashSet::new();
        self.undo
            .iter()
            .chain(&self.redo)
            .map(|s| s.bytes(&mut seen))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::BitDepth;

    fn white(w: u32, h: u32) -> Raster {
        Raster::filled(w, h, BitDepth::U16, [1.0; 4])
    }

    fn undo(h: &mut History<Change>, target: &mut Raster) -> bool {
        let Some(c) = h.pop_undo() else { return false };
        let inverse = c.apply(target);
        h.push_redo(inverse);
        true
    }

    fn redo(h: &mut History<Change>, target: &mut Raster) -> bool {
        let Some(c) = h.pop_redo() else { return false };
        let inverse = c.apply(target);
        h.push_undo(inverse);
        true
    }

    #[test]
    fn only_changed_tiles_are_stored() {
        let before = white(1000, 600);
        let mut after = before.clone();
        after.paste(&Raster::filled(3, 3, BitDepth::U16, [0.0; 4]), 300, 10);
        let change = Change::diff(before, &after).unwrap();
        let Change::Tiles(tiles) = &change else {
            panic!("erwartet Kacheln")
        };
        assert_eq!(tiles.len(), 1);
        assert!(change.byte_size() <= (TILE * TILE * 8) as usize);
    }

    #[test]
    fn unchanged_gives_nothing() {
        assert!(Change::diff(white(10, 10), &white(10, 10)).is_none());
    }

    #[test]
    fn undo_redo_restores_exactly() {
        let original = white(600, 300);
        let mut img = original.clone();
        img.paste(
            &Raster::filled(50, 50, BitDepth::U16, [0.2, 0.4, 0.6, 1.0]),
            240,
            240,
        );
        let edited = img.clone();

        let mut h = History::new(10, usize::MAX);
        h.push(Change::diff(original.clone(), &img).unwrap());

        assert!(undo(&mut h, &mut img));
        assert!(img.region_eq(&original, 0, 0, 600, 300));
        assert!(redo(&mut h, &mut img));
        assert!(img.region_eq(&edited, 0, 0, 600, 300));
    }

    #[test]
    fn depth_change_is_a_full_step() {
        let a = white(4, 4);
        let b = a.to_depth(BitDepth::F32, false);
        assert!(matches!(Change::diff(a, &b), Some(Change::Full(_))));
    }

    #[test]
    fn respects_step_and_byte_limits() {
        let mut h = History::new(3, usize::MAX);
        for _ in 0..5 {
            h.push(Change::Full(white(2, 2)));
        }
        let mut t = white(2, 2);
        assert!((0..3).all(|_| undo(&mut h, &mut t)));
        assert!(!undo(&mut h, &mut t));

        let mut h = History::new(100, white(2, 2).byte_size() * 2);
        for _ in 0..5 {
            h.push(Change::Full(white(2, 2)));
        }
        assert!(h.bytes() <= white(2, 2).byte_size() * 2);
    }
}
