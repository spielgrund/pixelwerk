//! Vektorebenen: Bezier-Pfade, gefüllt mit einer Farbe (wie Formebenen in Photoshop).
//!
//! Ein Pfad besteht aus Teilpfaden, jeder aus Ankerpunkten mit zwei Griffen (absolute
//! Bildkoordinaten). Liegt ein Griff auf seinem Anker, ist die Kurve dort eckig. Gefüllt
//! wird nach der Gerade-Ungerade-Regel – ein Teilpfad in einem anderen ist also ein Loch;
//! offene Teilpfade werden zum Füllen geschlossen. Aus den Pfaden wird auf Knopfdruck auch
//! eine Auswahl.

use std::hash::Hasher;

use serde::{Deserialize, Serialize};

use crate::raster::{BitDepth, Raster};
use crate::selection::rasterize_contours;
use crate::tools::Point;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Anchor {
    pub pos: Point,
    /// Griff zur Kurve davor.
    #[serde(rename = "in")]
    pub in_h: Point,
    /// Griff zur Kurve danach.
    #[serde(rename = "out")]
    pub out_h: Point,
}

impl Anchor {
    /// Eckpunkt ohne Griffe.
    pub fn corner(pos: Point) -> Self {
        Self {
            pos,
            in_h: pos,
            out_h: pos,
        }
    }

    pub fn is_corner(&self) -> bool {
        self.in_h == self.pos && self.out_h == self.pos
    }

    /// Verschieben samt Griffen.
    pub fn translate(&mut self, d: Point) {
        for p in [&mut self.pos, &mut self.in_h, &mut self.out_h] {
            p[0] += d[0];
            p[1] += d[1];
        }
    }

    fn map(&mut self, f: impl Fn(Point) -> Point) {
        self.pos = f(self.pos);
        self.in_h = f(self.in_h);
        self.out_h = f(self.out_h);
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SubPath {
    pub anchors: Vec<Anchor>,
    pub closed: bool,
}

impl SubPath {
    /// Anzahl der Kurvensegmente.
    pub fn segment_count(&self) -> usize {
        match self.anchors.len() {
            0 | 1 => 0,
            n if self.closed => n,
            n => n - 1,
        }
    }

    /// Kontrollpunkte von Segment `i` (vom Anker `i` zum nächsten).
    pub fn segment(&self, i: usize) -> [Point; 4] {
        let a = &self.anchors[i];
        let b = &self.anchors[(i + 1) % self.anchors.len()];
        [a.pos, a.out_h, b.in_h, b.pos]
    }

    /// Als Linienzug (für Anzeige und Füllen).
    pub fn flatten(&self) -> Vec<Point> {
        let mut out = Vec::new();
        if let Some(first) = self.anchors.first() {
            out.push(first.pos);
        }
        for i in 0..self.segment_count() {
            let seg = self.segment(i);
            let n = steps(&seg);
            for k in 1..=n {
                out.push(bezier(&seg, k as f32 / n as f32));
            }
        }
        if self.closed && out.len() > 1 {
            out.pop(); // letzter Punkt = erster
        }
        out
    }

    /// Nächstes Segment zu `p`: (Segment, t, Abstand).
    pub fn nearest(&self, p: Point) -> Option<(usize, f32, f32)> {
        let mut best: Option<(usize, f32, f32)> = None;
        for i in 0..self.segment_count() {
            let seg = self.segment(i);
            let n = steps(&seg) * 4;
            for k in 0..=n {
                let t = k as f32 / n as f32;
                let d = dist(bezier(&seg, t), p);
                if best.map_or(true, |(_, _, b)| d < b) {
                    best = Some((i, t, d));
                }
            }
        }
        best
    }

    /// Segment `i` bei `t` teilen: neuer Anker dazwischen, Kurvenform bleibt gleich.
    /// Gibt den Index des neuen Ankers zurück.
    pub fn split(&mut self, i: usize, t: f32) -> usize {
        let [p0, p1, p2, p3] = self.segment(i);
        let l = |a: Point, b: Point| lerp(a, b, t);
        let (q0, q1, q2) = (l(p0, p1), l(p1, p2), l(p2, p3));
        let (r0, r1) = (l(q0, q1), l(q1, q2));
        let s = l(r0, r1);
        let next = (i + 1) % self.anchors.len();
        self.anchors[i].out_h = q0;
        self.anchors[next].in_h = q2;
        let at = i + 1;
        self.anchors.insert(
            at,
            Anchor {
                pos: s,
                in_h: r0,
                out_h: r1,
            },
        );
        at
    }
}

/// Inhalt einer Vektorebene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorShape {
    pub paths: Vec<SubPath>,
    /// Füllfarbe (sRGB, mit Deckkraft).
    pub color: [f32; 4],
}

impl VectorShape {
    pub fn new(color: [f32; 4]) -> Self {
        Self {
            paths: Vec::new(),
            color,
        }
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        for c in self.color {
            h.write_u32(c.to_bits());
        }
        for sp in &self.paths {
            h.write_u8(sp.closed as u8);
            h.write_usize(sp.anchors.len());
            for a in &sp.anchors {
                for p in [a.pos, a.in_h, a.out_h] {
                    h.write_u32(p[0].to_bits());
                    h.write_u32(p[1].to_bits());
                }
            }
        }
    }

    /// Die Teilpfade als Linienzüge (zum Füllen; mindestens 3 Punkte).
    pub fn contours(&self) -> Vec<Vec<Point>> {
        self.paths
            .iter()
            .map(SubPath::flatten)
            .filter(|c| c.len() >= 3)
            .collect()
    }

    /// Abdeckung 0..1 pro Pixel (kantengeglättet).
    pub fn coverage(&self, width: u32, height: u32) -> Vec<f32> {
        rasterize_contours(&self.contours(), width, height)
    }

    /// Als Bild in Leinwandgröße: Füllfarbe, wo die Pfade sind, sonst transparent.
    pub fn render(&self, width: u32, height: u32, depth: BitDepth) -> Raster {
        let cov = self.coverage(width, height);
        let c = self.color;
        Raster::from_fn(width, height, depth, |x, y| {
            let k = cov[(y * width + x) as usize];
            [c[0], c[1], c[2], c[3] * k]
        })
    }

    /// Jeden Punkt abbilden (Drehen, Spiegeln).
    pub fn map_points(&mut self, f: impl Fn(Point) -> Point) {
        for sp in &mut self.paths {
            for a in &mut sp.anchors {
                a.map(&f);
            }
        }
    }
}

fn lerp(a: Point, b: Point, t: f32) -> Point {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

pub fn dist(a: Point, b: Point) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// Punkt auf der kubischen Bezierkurve bei `t`.
pub fn bezier(seg: &[Point; 4], t: f32) -> Point {
    let u = 1.0 - t;
    let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    let [p0, p1, p2, p3] = seg;
    [
        a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
        a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1],
    ]
}

/// Wie viele Linien ein Segment braucht: gerade Strecken eine, Kurven nach Länge.
fn steps(seg: &[Point; 4]) -> usize {
    let [p0, p1, p2, p3] = *seg;
    if p1 == p0 && p2 == p3 {
        return 1;
    }
    let len = dist(p0, p1) + dist(p1, p2) + dist(p2, p3);
    ((len / 3.0).ceil() as usize).clamp(4, 256)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(a: f32, b: f32) -> SubPath {
        SubPath {
            anchors: [[a, a], [b, a], [b, b], [a, b]]
                .map(Anchor::corner)
                .to_vec(),
            closed: true,
        }
    }

    #[test]
    fn straight_square_fills_exactly() {
        let mut shape = VectorShape::new([1.0, 0.0, 0.0, 1.0]);
        shape.paths.push(square(2.0, 6.0));
        let cov = shape.coverage(8, 8);
        assert_eq!(cov[3 * 8 + 3], 1.0);
        assert_eq!(cov[0], 0.0);
        let area: f32 = cov.iter().sum();
        assert!((area - 16.0).abs() < 0.01, "{area}");
        let img = shape.render(8, 8, BitDepth::U16);
        assert_eq!(img.color_at(3, 3), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(img.color_at(0, 0)[3], 0.0);
    }

    #[test]
    fn inner_path_is_a_hole() {
        let mut shape = VectorShape::new([1.0; 4]);
        shape.paths.push(square(0.0, 10.0));
        shape.paths.push(square(3.0, 7.0));
        let cov = shape.coverage(10, 10);
        assert_eq!(cov[5 * 10 + 5], 0.0, "hole");
        assert_eq!(cov[10 + 1], 1.0);
    }

    #[test]
    fn split_keeps_the_curve() {
        let mut sp = SubPath {
            anchors: vec![
                Anchor {
                    pos: [0.0, 0.0],
                    in_h: [0.0, 0.0],
                    out_h: [0.0, 10.0],
                },
                Anchor {
                    pos: [10.0, 0.0],
                    in_h: [10.0, 10.0],
                    out_h: [10.0, 0.0],
                },
            ],
            closed: false,
        };
        let before = bezier(&sp.segment(0), 0.25);
        let mid = sp.split(0, 0.5);
        assert_eq!(mid, 1);
        assert_eq!(sp.anchors.len(), 3);
        assert!((sp.anchors[1].pos[1] - 7.5).abs() < 1e-4, "top of the arc");
        let after = bezier(&sp.segment(0), 0.5);
        assert!(dist(before, after) < 1e-3);
        let (seg, _, d) = sp.nearest([10.0, 1.0]).unwrap();
        assert_eq!(seg, 1);
        assert!(d < 1.5);
    }
}
