//! Werkzeuge für Vektorebenen: Zeichenstift (Pfade zeichnen) und Pfadauswahl (Punkte,
//! Griffe und ganze Teilpfade verschieben).

use super::{Point, Tool, ToolState, VectorKey};
use crate::vector::{dist, Anchor, SubPath, VectorShape};

fn mirror(center: Point, p: Point) -> Point {
    [2.0 * center[0] - p[0], 2.0 * center[1] - p[1]]
}

/// Gültiger Anker (Teilpfad, Index)? Nach Undo können sich Indizes geändert haben.
fn valid(shape: &VectorShape, (sp, i): (usize, usize)) -> bool {
    shape.paths.get(sp).is_some_and(|p| i < p.anchors.len())
}

/// Zeichenstift: Klicken setzt Eckpunkte, Ziehen glatte Punkte mit Griffen (Alt: nur der
/// Griff nach vorne). Ein Klick auf den ersten Punkt schließt den Pfad; Enter oder Esc
/// beendet ihn offen, Rücktaste nimmt den letzten Punkt zurück. Ein Klick auf eine
/// vorhandene Kurve fügt dort einen Punkt ein.
#[derive(Default)]
pub struct Pen {
    /// Teilpfad, der gerade gezeichnet wird.
    active: Option<usize>,
    /// Anker, dessen Griffe gerade gezogen werden.
    drag: Option<(usize, usize)>,
}

impl Pen {
    fn active(&self, shape: &VectorShape) -> Option<usize> {
        self.active.filter(|&sp| {
            shape
                .paths
                .get(sp)
                .is_some_and(|p| !p.closed && !p.anchors.is_empty())
        })
    }
}

impl Tool for Pen {
    fn name(&self) -> &'static str {
        "Pen"
    }

    fn key(&self) -> char {
        'P'
    }

    fn modifies_image(&self) -> bool {
        false
    }

    fn edits_vector(&self) -> bool {
        true
    }

    fn creates_vector_layer(&self) -> bool {
        true
    }

    fn hint(&self) -> &'static str {
        "Click: corner point · Drag: curve (Alt: one handle only)\n\
         Click the first point to close · Enter/Esc: finish · Backspace: remove last point\n\
         Click a curve to add a point. Without a vector layer, a new one is created."
    }

    fn vector_press(&mut self, shape: &mut VectorShape, pos: Point, state: &ToolState) -> bool {
        let r = state.pick_radius;
        if let Some(sp) = self.active(shape) {
            let path = &mut shape.paths[sp];
            if path.anchors.len() >= 2 && dist(pos, path.anchors[0].pos) <= r {
                path.closed = true;
                self.active = None;
                self.drag = Some((sp, 0));
                return true;
            }
            path.anchors.push(Anchor::corner(pos));
            self.drag = Some((sp, path.anchors.len() - 1));
            return true;
        }
        // Auf eine vorhandene Kurve geklickt: Punkt einfügen
        let hit = shape
            .paths
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.nearest(pos).map(|(seg, t, d)| (i, seg, t, d)))
            .filter(|&(.., d)| d <= r)
            .min_by(|a, b| a.3.total_cmp(&b.3));
        if let Some((i, seg, t, _)) = hit {
            shape.paths[i].split(seg, t);
            return true;
        }
        shape.paths.push(SubPath {
            anchors: vec![Anchor::corner(pos)],
            closed: false,
        });
        let sp = shape.paths.len() - 1;
        self.active = Some(sp);
        self.drag = Some((sp, 0));
        true
    }

    fn vector_drag(&mut self, shape: &mut VectorShape, pos: Point, state: &ToolState) -> bool {
        let Some((sp, i)) = self.drag.filter(|&a| valid(shape, a)) else {
            return false;
        };
        let a = &mut shape.paths[sp].anchors[i];
        if dist(a.pos, pos) < 0.5 && a.is_corner() {
            return false;
        }
        a.out_h = pos;
        if !state.alt {
            a.in_h = mirror(a.pos, pos);
        }
        true
    }

    fn release(&mut self) {
        self.drag = None;
    }

    fn vector_key(&mut self, shape: &mut VectorShape, key: VectorKey) -> bool {
        match key {
            VectorKey::Finish => self.active.take().is_some(),
            VectorKey::Backspace => {
                let Some(sp) = self.active(shape) else {
                    return false;
                };
                shape.paths[sp].anchors.pop();
                if shape.paths[sp].anchors.is_empty() {
                    shape.paths.remove(sp);
                    self.active = None;
                }
                true
            }
            VectorKey::Delete => false,
        }
    }

    fn vector_focus(&self) -> Option<(usize, usize)> {
        self.drag.or_else(|| {
            // Letzter Punkt des laufenden Pfads
            self.active.map(|sp| (sp, usize::MAX))
        })
    }

    fn vector_reset(&mut self) {
        self.active = None;
        self.drag = None;
    }
}

/// Was die Pfadauswahl gerade zieht.
#[derive(Clone, Copy)]
enum Grab {
    Anchor(usize, usize),
    In(usize, usize),
    Out(usize, usize),
    /// Griffe aus einem Eckpunkt herausziehen (Alt+Ziehen auf einem Punkt).
    Pull(usize, usize),
    Path(usize),
}

/// Pfadauswahl: Punkte und Griffe verschieben (der gegenüberliegende Griff dreht mit, Alt:
/// nicht), eine Kurve ziehen verschiebt den ganzen Teilpfad. Alt+Klick auf einen Punkt macht
/// ihn eckig, Alt+Ziehen zieht neue Griffe heraus. Entf löscht den gewählten Punkt.
#[derive(Default)]
pub struct PathSelect {
    selected: Option<(usize, usize)>,
    grab: Option<Grab>,
    last: Point,
}

impl Tool for PathSelect {
    fn name(&self) -> &'static str {
        "Path select"
    }

    fn key(&self) -> char {
        'A'
    }

    fn modifies_image(&self) -> bool {
        false
    }

    fn edits_vector(&self) -> bool {
        true
    }

    fn hint(&self) -> &'static str {
        "Drag points and handles · Drag a curve: move the whole path\n\
         Alt+click a point: corner · Alt+drag a point: new handles · Del: delete point"
    }

    fn vector_press(&mut self, shape: &mut VectorShape, pos: Point, state: &ToolState) -> bool {
        let r = state.pick_radius;
        self.last = pos;
        self.grab = None;
        // Griffe des gewählten Punkts zuerst
        if let Some((sp, i)) = self.selected.filter(|&a| valid(shape, a)) {
            let a = shape.paths[sp].anchors[i];
            if a.out_h != a.pos && dist(pos, a.out_h) <= r {
                self.grab = Some(Grab::Out(sp, i));
                return false;
            }
            if a.in_h != a.pos && dist(pos, a.in_h) <= r {
                self.grab = Some(Grab::In(sp, i));
                return false;
            }
        }
        // Punkte
        let anchor = shape
            .paths
            .iter()
            .enumerate()
            .flat_map(|(sp, p)| {
                p.anchors
                    .iter()
                    .enumerate()
                    .map(move |(i, a)| (sp, i, dist(a.pos, pos)))
            })
            .filter(|&(.., d)| d <= r)
            .min_by(|a, b| a.2.total_cmp(&b.2));
        if let Some((sp, i, _)) = anchor {
            self.selected = Some((sp, i));
            if state.alt {
                let a = &mut shape.paths[sp].anchors[i];
                let changed = !a.is_corner();
                *a = Anchor::corner(a.pos);
                self.grab = Some(Grab::Pull(sp, i));
                return changed;
            }
            self.grab = Some(Grab::Anchor(sp, i));
            return false;
        }
        // Kurve: ganzen Teilpfad verschieben
        let path = shape
            .paths
            .iter()
            .enumerate()
            .filter_map(|(sp, p)| p.nearest(pos).map(|(.., d)| (sp, d)))
            .filter(|&(_, d)| d <= r)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        self.selected = None;
        if let Some((sp, _)) = path {
            self.grab = Some(Grab::Path(sp));
        }
        false
    }

    fn vector_drag(&mut self, shape: &mut VectorShape, pos: Point, state: &ToolState) -> bool {
        let d = [pos[0] - self.last[0], pos[1] - self.last[1]];
        self.last = pos;
        if d == [0.0, 0.0] {
            return false;
        }
        let Some(grab) = self.grab else {
            return false;
        };
        let ok = |sp: usize, i: usize| valid(shape, (sp, i));
        match grab {
            Grab::Anchor(sp, i) if ok(sp, i) => shape.paths[sp].anchors[i].translate(d),
            Grab::Path(sp) if sp < shape.paths.len() => {
                shape.paths[sp]
                    .anchors
                    .iter_mut()
                    .for_each(|a| a.translate(d));
            }
            Grab::Out(sp, i) | Grab::In(sp, i) if ok(sp, i) => {
                let a = &mut shape.paths[sp].anchors[i];
                let out = matches!(grab, Grab::Out(..));
                let (moved, other) = if out {
                    (&mut a.out_h, &mut a.in_h)
                } else {
                    (&mut a.in_h, &mut a.out_h)
                };
                *moved = pos;
                // Gegenüberliegenden Griff mitdrehen (Länge bleibt)
                let len = dist(a.pos, *other);
                let away = dist(a.pos, pos);
                if !state.alt && len > 0.0 && away > 0.0 {
                    *other = [
                        a.pos[0] - (pos[0] - a.pos[0]) / away * len,
                        a.pos[1] - (pos[1] - a.pos[1]) / away * len,
                    ];
                }
            }
            Grab::Pull(sp, i) if ok(sp, i) => {
                let a = &mut shape.paths[sp].anchors[i];
                a.out_h = pos;
                a.in_h = mirror(a.pos, pos);
            }
            _ => return false,
        }
        true
    }

    fn release(&mut self) {
        self.grab = None;
    }

    fn vector_key(&mut self, shape: &mut VectorShape, key: VectorKey) -> bool {
        let VectorKey::Delete = key else {
            return false;
        };
        let Some((sp, i)) = self.selected.take().filter(|&a| valid(shape, a)) else {
            return false;
        };
        let path = &mut shape.paths[sp];
        path.anchors.remove(i);
        if path.anchors.len() < 2 {
            path.closed = false;
        }
        if path.anchors.is_empty() {
            shape.paths.remove(sp);
        }
        true
    }

    fn vector_focus(&self) -> Option<(usize, usize)> {
        self.selected
    }

    fn vector_reset(&mut self) {
        self.selected = None;
        self.grab = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> ToolState {
        ToolState {
            pick_radius: 2.0,
            ..ToolState::default()
        }
    }

    #[test]
    fn pen_draws_closes_and_curves() {
        let mut shape = VectorShape::new([1.0; 4]);
        let mut pen = Pen::default();
        let s = state();
        for p in [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]] {
            pen.vector_press(&mut shape, p, &s);
            pen.release();
        }
        // Letzten Punkt als Kurve ziehen
        pen.vector_press(&mut shape, [0.0, 10.0], &s);
        assert!(pen.vector_drag(&mut shape, [0.0, 14.0], &s));
        pen.release();
        let a = shape.paths[0].anchors[3];
        assert_eq!(
            (a.out_h, a.in_h),
            ([0.0, 14.0], [0.0, 6.0]),
            "mirrored handles"
        );
        // Auf den ersten Punkt: schließen
        pen.vector_press(&mut shape, [0.5, 0.5], &s);
        pen.release();
        assert!(shape.paths[0].closed);
        assert_eq!(shape.paths[0].anchors.len(), 4);
        // Nächster Klick beginnt einen neuen Teilpfad
        pen.vector_press(&mut shape, [50.0, 50.0], &s);
        assert_eq!(shape.paths.len(), 2);
        assert!(pen.vector_key(&mut shape, VectorKey::Backspace));
        assert_eq!(shape.paths.len(), 1, "empty path removed");
    }

    #[test]
    fn pen_adds_points_on_curves() {
        let mut shape = VectorShape::new([1.0; 4]);
        shape.paths.push(SubPath {
            anchors: vec![Anchor::corner([0.0, 0.0]), Anchor::corner([10.0, 0.0])],
            closed: false,
        });
        let mut pen = Pen::default();
        assert!(pen.vector_press(&mut shape, [5.0, 0.5], &state()));
        assert_eq!(shape.paths[0].anchors.len(), 3);
        assert_eq!(shape.paths[0].anchors[1].pos, [5.0, 0.0]);
    }

    #[test]
    fn path_select_moves_points_handles_and_paths() {
        let mut shape = VectorShape::new([1.0; 4]);
        shape.paths.push(SubPath {
            anchors: vec![
                Anchor::corner([0.0, 0.0]),
                Anchor {
                    pos: [10.0, 0.0],
                    in_h: [8.0, 0.0],
                    out_h: [12.0, 0.0],
                },
            ],
            closed: false,
        });
        let mut t = PathSelect::default();
        let s = state();
        // Punkt ziehen
        t.vector_press(&mut shape, [10.0, 0.0], &s);
        assert!(t.vector_drag(&mut shape, [10.0, 5.0], &s));
        t.release();
        assert_eq!(shape.paths[0].anchors[1].pos, [10.0, 5.0]);
        assert_eq!(
            shape.paths[0].anchors[1].out_h,
            [12.0, 5.0],
            "handles move along"
        );
        // Griff ziehen: der andere dreht mit
        t.vector_press(&mut shape, [12.0, 5.0], &s);
        t.vector_drag(&mut shape, [10.0, 7.0], &s);
        t.release();
        let a = shape.paths[0].anchors[1];
        assert_eq!(a.out_h, [10.0, 7.0]);
        assert!((a.in_h[1] - 3.0).abs() < 1e-4, "{:?}", a.in_h);
        // Kurve ziehen: ganzer Pfad
        t.vector_press(&mut shape, [5.0, 2.0], &s);
        t.vector_drag(&mut shape, [5.0, 12.0], &s);
        t.release();
        assert_eq!(shape.paths[0].anchors[0].pos, [0.0, 10.0]);
        // Punkt löschen
        t.vector_press(&mut shape, [0.0, 10.0], &s);
        t.release();
        assert!(t.vector_key(&mut shape, VectorKey::Delete));
        assert_eq!(shape.paths[0].anchors.len(), 1);
    }
}
