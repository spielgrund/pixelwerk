use super::{pixel_at, Opt, Point, Tool, ToolState};
use crate::raster::Raster;

/// Farbe aus dem sichtbaren Gesamtbild aufnehmen.
pub struct Pipette;

impl Tool for Pipette {
    fn name(&self) -> &'static str {
        "Eyedropper"
    }

    fn key(&self) -> char {
        'I'
    }

    fn modifies_image(&self) -> bool {
        false
    }

    fn options(&self) -> &'static [Opt] {
        &[Opt::Color]
    }

    fn pick(&mut self, composite: &Raster, pos: Point, state: &mut ToolState, _first: bool) {
        if let Some((x, y)) = pixel_at(composite, pos) {
            state.color = composite.color_at(x, y);
        }
    }
}
