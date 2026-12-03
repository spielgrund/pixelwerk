//! Vektorebenen: Bezier-Pfade mit Füllung und Kontur (wie Formebenen in Photoshop).
//!
//! Ein Pfad besteht aus Teilpfaden, jeder aus Ankerpunkten mit zwei Griffen (absolute
//! Bildkoordinaten). Liegt ein Griff auf seinem Anker, ist die Kurve dort eckig. Gefüllt
//! wird nach der Gerade-Ungerade-Regel – ein Teilpfad in einem anderen ist also ein Loch;
//! offene Teilpfade werden zum Füllen geschlossen. Die Kontur folgt dem Pfad mit runden
//! Ecken und Enden, offene Teilpfade bleiben dabei offen (so entstehen Linien). Aus den
//! Pfaden wird auf Knopfdruck eine Auswahl – und aus einer Auswahl Pfade ([`trace`]).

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
                if best.is_none_or(|(_, _, b)| d < b) {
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
    /// Füllen?
    pub fill: bool,
    /// Füllfarbe (sRGB, mit Deckkraft).
    pub color: [f32; 4],
    /// Breite der Kontur in Pixeln (0: keine).
    pub stroke: f32,
    /// Farbe der Kontur (sRGB, mit Deckkraft).
    pub stroke_color: [f32; 4],
}

impl VectorShape {
    /// Gefüllt mit `color`, ohne Kontur.
    pub fn new(color: [f32; 4]) -> Self {
        Self {
            paths: Vec::new(),
            fill: true,
            color,
            stroke: 0.0,
            stroke_color: [0.0, 0.0, 0.0, 1.0],
        }
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        h.write_u8(self.fill as u8);
        h.write_u32(self.stroke.to_bits());
        for c in self.color.iter().chain(&self.stroke_color) {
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

    /// Fläche der Pfade, 0..1 pro Pixel (kantengeglättet) – auch ohne Füllung (für Auswahlen).
    pub fn coverage(&self, width: u32, height: u32) -> Vec<f32> {
        rasterize_contours(&self.contours(), width, height)
    }

    /// Die Kontur, 0..1 pro Pixel (leer ohne Kontur).
    pub fn stroke_coverage(&self, width: u32, height: u32) -> Vec<f32> {
        let mut cov = vec![0.0; (width * height) as usize];
        if self.stroke <= 0.0 {
            return cov;
        }
        for sp in &self.paths {
            let mut line = sp.flatten();
            if sp.closed && line.len() > 2 {
                line.push(line[0]);
            }
            for pair in line.windows(2) {
                stroke_segment(&mut cov, width, height, pair[0], pair[1], self.stroke / 2.0);
            }
        }
        cov
    }

    /// Als Bild in Leinwandgröße: Kontur über Füllung, sonst transparent.
    pub fn render(&self, width: u32, height: u32, depth: BitDepth) -> Raster {
        let fill = if self.fill {
            self.coverage(width, height)
        } else {
            vec![0.0; (width * height) as usize]
        };
        let stroke = self.stroke_coverage(width, height);
        let (f, s) = (self.color, self.stroke_color);
        Raster::from_fn(width, height, depth, |x, y| {
            let i = (y * width + x) as usize;
            let (fa, sa) = (f[3] * fill[i], s[3] * stroke[i]);
            // Kontur über die Füllung legen (normales Mischen, ohne Vormultiplikation)
            let a = sa + fa * (1.0 - sa);
            if a <= 0.0 {
                return [0.0; 4];
            }
            let mix = |c: usize| (s[c] * sa + f[c] * fa * (1.0 - sa)) / a;
            [mix(0), mix(1), mix(2), a]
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

/// Strecke a→b mit Radius `r` (runde Enden) in die Abdeckung eintragen (Maximum).
fn stroke_segment(cov: &mut [f32], width: u32, height: u32, a: Point, b: Point, r: f32) {
    // Lange Strecken in Stücke teilen, damit die Rechtecke um sie klein bleiben
    let len = dist(a, b);
    let pieces = (len / 16.0).ceil().max(1.0) as usize;
    for k in 0..pieces {
        let p = lerp(a, b, k as f32 / pieces as f32);
        let q = lerp(a, b, (k + 1) as f32 / pieces as f32);
        let reach = r + 1.0;
        let x0 = (p[0].min(q[0]) - reach).floor().max(0.0) as u32;
        let y0 = (p[1].min(q[1]) - reach).floor().max(0.0) as u32;
        let x1 = ((p[0].max(q[0]) + reach).ceil().max(0.0) as u32).min(width);
        let y1 = ((p[1].max(q[1]) + reach).ceil().max(0.0) as u32).min(height);
        let d = [q[0] - p[0], q[1] - p[1]];
        let len2 = d[0] * d[0] + d[1] * d[1];
        for y in y0..y1 {
            for x in x0..x1 {
                let c = [x as f32 + 0.5, y as f32 + 0.5];
                let t = if len2 > 0.0 {
                    (((c[0] - p[0]) * d[0] + (c[1] - p[1]) * d[1]) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let near = [p[0] + d[0] * t, p[1] + d[1] * t];
                let k = (r + 0.5 - dist(c, near)).clamp(0.0, 1.0);
                let i = (y * width + x) as usize;
                if k > cov[i] {
                    cov[i] = k;
                }
            }
        }
    }
}

/// Kante des Pixelmitten-Gitters: Startpunkt (x, y) und ob sie senkrecht verläuft.
type GridEdge = (i64, i64, bool);

/// Umriss einer Abdeckung (0..1 pro Pixel, z. B. eine Auswahl) als geschlossene Pfade aus
/// geraden Strecken: Linie bei 50 %, vereinfacht, Ecken gerade gezogen.
pub fn trace(coverage: &[f32], width: u32, height: u32) -> Vec<SubPath> {
    let (w, h) = (width as i64, height as i64);
    // Gitter der Pixelmitten mit einem leeren Rand ringsum
    let at = |x: i64, y: i64| -> f32 {
        if x < 0 || y < 0 || x >= w || y >= h {
            0.0
        } else {
            coverage[(y * w + x) as usize]
        }
    };
    let gw = w + 2; // Gitterpunkte pro Zeile (x = -1 ..= w)
                    // Kante des Gitters → Punkt auf der 50-%-Linie. Waagerecht: (x,y)–(x+1,y), senkrecht: (x,y)–(x,y+1)
    let edge_id = |x: i64, y: i64, vertical: bool| ((y + 1) * gw + (x + 1)) * 2 + vertical as i64;
    let edge_point = |x: i64, y: i64, vertical: bool| -> Point {
        let (x2, y2) = if vertical { (x, y + 1) } else { (x + 1, y) };
        let (a, b) = (at(x, y), at(x2, y2));
        let t = if (b - a).abs() > 1e-6 {
            ((0.5 - a) / (b - a)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        if vertical {
            [px, py + t]
        } else {
            [px + t, py]
        }
    };
    // Strecken pro Zelle (Marching Squares); jede Kante gehört zu genau zwei Strecken
    let mut links: std::collections::HashMap<i64, Vec<i64>> = std::collections::HashMap::new();
    let mut points: std::collections::HashMap<i64, Point> = std::collections::HashMap::new();
    for y in -1..h {
        for x in -1..w {
            let inside = |x, y| at(x, y) >= 0.5;
            let (tl, tr, br, bl) = (
                inside(x, y),
                inside(x + 1, y),
                inside(x + 1, y + 1),
                inside(x, y + 1),
            );
            let case = (tl as u8) << 3 | (tr as u8) << 2 | (br as u8) << 1 | bl as u8;
            if case == 0 || case == 15 {
                continue;
            }
            let top = (x, y, false);
            let right = (x + 1, y, true);
            let bottom = (x, y + 1, false);
            let left = (x, y, true);
            let center_in =
                (at(x, y) + at(x + 1, y) + at(x + 1, y + 1) + at(x, y + 1)) / 4.0 >= 0.5;
            let pairs: &[(GridEdge, GridEdge)] = match case {
                1 | 14 => &[(left, bottom)],
                2 | 13 => &[(bottom, right)],
                3 | 12 => &[(left, right)],
                4 | 11 => &[(top, right)],
                6 | 9 => &[(top, bottom)],
                7 | 8 => &[(left, top)],
                // Sattel: oben links und unten rechts innen
                10 if center_in => &[(left, bottom), (top, right)],
                10 => &[(left, top), (bottom, right)],
                // Sattel: oben rechts und unten links innen
                5 if center_in => &[(left, top), (bottom, right)],
                _ => &[(left, bottom), (top, right)],
            };
            for &(a, b) in pairs {
                let (ia, ib) = (edge_id(a.0, a.1, a.2), edge_id(b.0, b.1, b.2));
                points
                    .entry(ia)
                    .or_insert_with(|| edge_point(a.0, a.1, a.2));
                points
                    .entry(ib)
                    .or_insert_with(|| edge_point(b.0, b.1, b.2));
                links.entry(ia).or_default().push(ib);
                links.entry(ib).or_default().push(ia);
            }
        }
    }
    // Strecken zu Ringen verketten (in fester Reihenfolge, damit das Ergebnis gleich bleibt)
    let mut starts: Vec<i64> = links.keys().copied().collect();
    starts.sort_unstable();
    let mut used = std::collections::HashSet::new();
    let mut out = Vec::new();
    for start in starts {
        if used.contains(&start) {
            continue;
        }
        let mut ring = vec![start];
        used.insert(start);
        let (mut prev, mut cur) = (start, links[&start][0]);
        while cur != start && used.insert(cur) {
            ring.push(cur);
            let next = links[&cur]
                .iter()
                .copied()
                .find(|&n| n != prev)
                .unwrap_or(start);
            prev = cur;
            cur = next;
        }
        let line: Vec<Point> = ring.iter().map(|id| points[id]).collect();
        let line = straighten_corners(simplify_ring(&line, 0.3));
        if line.len() >= 3 {
            out.push(SubPath {
                anchors: line.into_iter().map(Anchor::corner).collect(),
                closed: true,
            });
        }
    }
    out
}

/// Douglas-Peucker für einen geschlossenen Linienzug.
fn simplify_ring(ring: &[Point], tolerance: f32) -> Vec<Point> {
    if ring.len() < 4 {
        return ring.to_vec();
    }
    // Vom ersten Punkt aus am weitesten entfernten Punkt teilen, beide Hälften vereinfachen
    let far = (1..ring.len())
        .max_by(|&a, &b| dist(ring[0], ring[a]).total_cmp(&dist(ring[0], ring[b])))
        .unwrap_or(1);
    let mut first: Vec<Point> = ring[..=far].to_vec();
    let mut second: Vec<Point> = ring[far..].to_vec();
    second.push(ring[0]);
    first = simplify_open(&first, tolerance);
    second = simplify_open(&second, tolerance);
    first.pop();
    second.pop();
    first.extend(second);
    first
}

fn simplify_open(line: &[Point], tolerance: f32) -> Vec<Point> {
    if line.len() < 3 {
        return line.to_vec();
    }
    let (a, b) = (line[0], line[line.len() - 1]);
    let (mut worst, mut index) = (0.0, 0);
    for (i, &p) in line.iter().enumerate().take(line.len() - 1).skip(1) {
        let d = distance_to_segment(p, a, b);
        if d > worst {
            (worst, index) = (d, i);
        }
    }
    if worst <= tolerance {
        return vec![a, b];
    }
    let mut left = simplify_open(&line[..=index], tolerance);
    let right = simplify_open(&line[index..], tolerance);
    left.pop();
    left.extend(right);
    left
}

fn distance_to_segment(p: Point, a: Point, b: Point) -> f32 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let len2 = d[0] * d[0] + d[1] * d[1];
    if len2 <= 0.0 {
        return dist(p, a);
    }
    let t = (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / len2).clamp(0.0, 1.0);
    dist(p, [a[0] + d[0] * t, a[1] + d[1] * t])
}

/// Kurze Schrägen an Ecken (die halben Pixel der 50-%-Linie) durch die echte Ecke ersetzen:
/// der Schnittpunkt der beiden Nachbarstrecken, wenn er nah genug liegt.
fn straighten_corners(mut ring: Vec<Point>) -> Vec<Point> {
    let mut i = 0;
    while ring.len() > 3 && i < ring.len() {
        let n = ring.len();
        let (p0, p1, p2, p3) = (
            ring[(i + n - 1) % n],
            ring[i],
            ring[(i + 1) % n],
            ring[(i + 2) % n],
        );
        let short = dist(p1, p2) < 2.5;
        let long = dist(p0, p1) > 2.0 && dist(p2, p3) > 2.0;
        match (short && long).then(|| intersect(p0, p1, p2, p3)).flatten() {
            Some(c) if dist(c, p1) < 1.75 && dist(c, p2) < 1.75 => {
                ring[i] = c;
                ring.remove((i + 1) % n);
                if (i + 1) % n < i {
                    i -= 1;
                }
            }
            _ => i += 1,
        }
    }
    ring
}

/// Schnittpunkt der Geraden durch a–b und c–d.
fn intersect(a: Point, b: Point, c: Point, d: Point) -> Option<Point> {
    let (r, s) = ([b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]]);
    let den = r[0] * s[1] - r[1] * s[0];
    if den.abs() < 1e-6 {
        return None;
    }
    let t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / den;
    Some([a[0] + r[0] * t, a[1] + r[1] * t])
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
    fn stroke_follows_open_paths_and_lies_over_the_fill() {
        let mut shape = VectorShape::new([1.0, 0.0, 0.0, 1.0]);
        shape.paths.push(SubPath {
            anchors: vec![Anchor::corner([2.0, 10.0]), Anchor::corner([18.0, 10.0])],
            closed: false,
        });
        shape.stroke = 4.0;
        shape.stroke_color = [0.0, 0.0, 1.0, 1.0];
        let img = shape.render(20, 20, BitDepth::U16);
        assert_eq!(img.color_at(10, 10), [0.0, 0.0, 1.0, 1.0], "on the line");
        assert_eq!(img.color_at(10, 9)[3], 1.0, "line is 4 px wide");
        assert_eq!(img.color_at(10, 14)[3], 0.0);
        let area: f32 = shape.stroke_coverage(20, 20).iter().sum();
        assert!(
            (area - (16.0 * 4.0 + 4.0 * std::f32::consts::PI)).abs() < 3.0,
            "{area}"
        );
        // Geschlossenes Quadrat: Kontur über der Füllung, innen die Füllfarbe
        let mut shape = VectorShape::new([1.0, 0.0, 0.0, 1.0]);
        shape.paths.push(square(4.0, 16.0));
        shape.stroke = 2.0;
        let img = shape.render(20, 20, BitDepth::U16);
        assert_eq!(img.color_at(10, 10), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(img.color_at(4, 10), [0.0, 0.0, 0.0, 1.0]);
        shape.fill = false;
        assert_eq!(shape.render(20, 20, BitDepth::U16).color_at(10, 10)[3], 0.0);
    }

    #[test]
    fn trace_turns_a_selection_back_into_paths() {
        // Rechteck mit Loch: zwei Ringe mit je vier Ecken genau auf den Pixelkanten
        let (w, h) = (20u32, 16u32);
        let mut cov = vec![0.0; (w * h) as usize];
        for y in 3..13 {
            for x in 2..18 {
                let hole = (7..11).contains(&x) && (6..10).contains(&y);
                cov[(y * w + x) as usize] = if hole { 0.0 } else { 1.0 };
            }
        }
        let paths = trace(&cov, w, h);
        assert_eq!(paths.len(), 2);
        assert!(paths.iter().all(|p| p.anchors.len() == 4), "{paths:?}");
        let mut corners: Vec<Point> = paths[0].anchors.iter().map(|a| a.pos).collect();
        corners.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(
            corners,
            vec![[2.0, 3.0], [2.0, 13.0], [18.0, 3.0], [18.0, 13.0]]
        );
        // Zurück in eine Fläche: dieselben Pixel
        let mut shape = VectorShape::new([1.0; 4]);
        shape.paths = paths;
        let back = shape.coverage(w, h);
        assert!(back.iter().zip(&cov).all(|(a, b)| (a - b).abs() < 0.01));
        // Kreis: wenige Punkte, glatte Form
        let circle: Vec<f32> = (0..64 * 64)
            .map(|i| {
                let (x, y) = ((i % 64) as f32 + 0.5 - 32.0, (i / 64) as f32 + 0.5 - 32.0);
                (20.0 - (x * x + y * y).sqrt() + 0.5).clamp(0.0, 1.0)
            })
            .collect();
        // Rechteck mit weichen Kanten (Auswahl zwischen den Pixeln): trotzdem vier Ecken
        let pts = crate::selection::rect_points([10.4, 8.7], [60.2, 40.5]);
        let soft = crate::selection::rasterize_polygon(&pts, 80, 60);
        let paths = trace(&soft, 80, 60);
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].anchors.len(), 4, "{:?}", paths[0].anchors);
        let paths = trace(&circle, 64, 64);
        assert_eq!(paths.len(), 1);
        assert!(
            (8..80).contains(&paths[0].anchors.len()),
            "{}",
            paths[0].anchors.len()
        );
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
