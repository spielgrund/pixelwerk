//! Auswahlwerkzeuge: ändern (über die App) die Auswahl des Dokuments – unabhängig von der
//! gewählten Ebene. Ohne Taste gilt die Einstellung im Werkzeugpanel (meist „Neu“), mit
//! Shift wird erweitert, mit Alt abgezogen, mit Shift + Alt die Schnittmenge gebildet.

use super::{pixel_at, Opt, Point, Tool, ToolResult, ToolState};
use crate::raster::Raster;
use crate::selection as sel;

/// Rechteck- oder Ellipsenauswahl.
pub struct Marquee {
    ellipse: bool,
    start: Option<Point>,
    end: Option<Point>,
    done: bool,
}

impl Marquee {
    pub fn rect() -> Self {
        Self::new(false)
    }

    pub fn ellipse() -> Self {
        Self::new(true)
    }

    fn new(ellipse: bool) -> Self {
        Self {
            ellipse,
            start: None,
            end: None,
            done: false,
        }
    }

    fn points(&self) -> Option<Vec<Point>> {
        let (a, b) = (self.start?, self.end?);
        Some(if self.ellipse {
            sel::ellipse_points(a, b)
        } else {
            sel::rect_points(a, b)
        })
    }
}

impl Tool for Marquee {
    fn name(&self) -> &'static str {
        if self.ellipse {
            "Ellipse select"
        } else {
            "Rectangle select"
        }
    }

    fn key(&self) -> char {
        if self.ellipse {
            'O'
        } else {
            'M'
        }
    }

    fn modifies_image(&self) -> bool {
        false
    }

    fn selects(&self) -> bool {
        true
    }

    fn options(&self) -> &'static [Opt] {
        &[Opt::Combine, Opt::Feather]
    }

    fn hint(&self) -> &'static str {
        SELECT_HINT
    }

    fn pick(&mut self, _composite: &Raster, pos: Point, _state: &mut ToolState, first: bool) {
        if first {
            self.start = Some(pos);
            self.done = false;
        }
        self.end = Some(pos);
    }

    fn release(&mut self) {
        self.done = true;
    }

    fn outline(&self) -> Option<(Vec<Point>, bool)> {
        (!self.done)
            .then(|| self.points().map(|p| (p, true)))
            .flatten()
    }

    fn take_result(&mut self) -> Option<ToolResult> {
        if !self.done {
            return None;
        }
        self.done = false;
        let points = self.points();
        let (a, b) = (self.start.take()?, self.end.take()?);
        // Nur geklickt, nicht gezogen: Auswahl aufheben
        if (a[0] - b[0]).abs() < 1.0 || (a[1] - b[1]).abs() < 1.0 {
            return Some(ToolResult::Deselect);
        }
        points.map(ToolResult::Polygon)
    }
}

const SELECT_HINT: &str = "Shift: add · Alt: subtract · Shift+Alt: intersect\n\
     Click without dragging: deselect (Ctrl+D)";

/// Freihand-Auswahl.
#[derive(Default)]
pub struct Lasso {
    points: Vec<Point>,
    done: bool,
}

impl Tool for Lasso {
    fn name(&self) -> &'static str {
        "Lasso"
    }

    fn key(&self) -> char {
        'L'
    }

    fn modifies_image(&self) -> bool {
        false
    }

    fn selects(&self) -> bool {
        true
    }

    fn options(&self) -> &'static [Opt] {
        &[Opt::Combine, Opt::Feather]
    }

    fn hint(&self) -> &'static str {
        SELECT_HINT
    }

    fn pick(&mut self, _composite: &Raster, pos: Point, _state: &mut ToolState, first: bool) {
        if first {
            self.points.clear();
            self.done = false;
        }
        let far_enough = self
            .points
            .last()
            .is_none_or(|l| (l[0] - pos[0]).abs() + (l[1] - pos[1]).abs() >= 1.0);
        if far_enough {
            self.points.push(pos);
        }
    }

    fn release(&mut self) {
        self.done = true;
    }

    fn outline(&self) -> Option<(Vec<Point>, bool)> {
        (!self.done && self.points.len() > 1).then(|| (self.points.clone(), false))
    }

    fn take_result(&mut self) -> Option<ToolResult> {
        if !self.done {
            return None;
        }
        self.done = false;
        let points = std::mem::take(&mut self.points);
        Some(if points.len() >= 3 {
            ToolResult::Polygon(points)
        } else {
            ToolResult::Deselect
        })
    }
}

/// Zauberstab: wählt ähnliche Farben aus dem sichtbaren Bild.
#[derive(Default)]
pub struct Wand {
    result: Option<Vec<f32>>,
}

impl Tool for Wand {
    fn name(&self) -> &'static str {
        "Magic wand"
    }

    fn key(&self) -> char {
        'W'
    }

    fn modifies_image(&self) -> bool {
        false
    }

    fn selects(&self) -> bool {
        true
    }

    fn options(&self) -> &'static [Opt] {
        &[Opt::Combine, Opt::Tolerance, Opt::Contiguous, Opt::Feather]
    }

    fn hint(&self) -> &'static str {
        "Selects similar colors of the visible image.\nShift: add · Alt: subtract · Shift+Alt: intersect"
    }

    fn pick(&mut self, composite: &Raster, pos: Point, state: &mut ToolState, first: bool) {
        if !first {
            return;
        }
        if let Some((x, y)) = pixel_at(composite, pos) {
            self.result = Some(sel::magic_wand(
                composite,
                x,
                y,
                state.tolerance,
                state.contiguous,
            ));
        }
    }

    fn take_result(&mut self) -> Option<ToolResult> {
        self.result.take().map(ToolResult::Coverage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::BitDepth;

    fn drag(tool: &mut dyn Tool, from: Point, to: Point) -> Option<ToolResult> {
        let img = Raster::filled(10, 10, BitDepth::U8, [1.0; 4]);
        let mut s = ToolState::default();
        tool.pick(&img, from, &mut s, true);
        tool.pick(&img, [(from[0] + to[0]) / 2.0, from[1]], &mut s, false);
        tool.pick(&img, to, &mut s, false);
        assert!(tool.outline().is_some());
        tool.release();
        tool.take_result()
    }

    #[test]
    fn marquee_gives_polygon_and_click_deselects() {
        let r = drag(&mut Marquee::rect(), [1.0, 1.0], [5.0, 6.0]);
        assert!(matches!(r, Some(ToolResult::Polygon(p)) if p.len() == 4));
        let mut m = Marquee::ellipse();
        assert!(matches!(
            drag(&mut m, [1.0, 1.0], [1.2, 1.1]),
            Some(ToolResult::Deselect)
        ));
    }

    #[test]
    fn lasso_gives_polygon() {
        assert!(matches!(
            drag(&mut Lasso::default(), [1.0, 1.0], [6.0, 7.0]),
            Some(ToolResult::Polygon(p)) if p.len() == 3
        ));
    }

    #[test]
    fn wand_selects_on_click() {
        let img = Raster::filled(4, 4, BitDepth::U16, [0.3, 0.3, 0.3, 1.0]);
        let mut w = Wand::default();
        w.pick(&img, [1.0, 1.0], &mut ToolState::default(), true);
        let Some(ToolResult::Coverage(c)) = w.take_result() else {
            panic!("coverage expected")
        };
        assert!(c.iter().all(|&v| v == 1.0));
    }
}
