//! Werkzeuge, die mit der Maus direkt auf dem Bild arbeiten.
//!
//! Neues Werkzeug hinzufügen:
//! 1. Struct anlegen und `Tool` implementieren – die Pixelarbeit generisch über
//!    `S: Sample` schreiben und mit `with_raster!` aufrufen, dann geht es in 8, 16 und 32 Bit
//! 2. In `default_tools()` registrieren
//!
//! Es gibt drei Arten:
//! - **Malen** (`modifies_image`): bekommen die Pixel der gewählten Ebene oder ihrer Maske.
//!   Gibt es eine Auswahl, wirken sie nur darin ([`ToolState::selection`]).
//! - **Aufnehmen** (Pipette): bekommen über `pick` das sichtbare Gesamtbild.
//! - **Auswählen** (Rechteck, Ellipse, Lasso, Zauberstab): bekommen ebenfalls `pick`, zeigen
//!   beim Ziehen eine `outline` und liefern nach dem Loslassen ein [`ToolResult`], das die
//!   App mit der Auswahl des Dokuments verrechnet.
//! - **Vektor** (Zeichenstift, Pfadauswahl, `edits_vector`): bearbeiten die Pfade der
//!   gewählten Vektorebene.
//! - **Rahmen** (Verschieben/Transformieren, Freistellen, Text, `special`): die App zeigt einen
//!   Rahmen mit Griffen und rechnet selbst (siehe `geometry`).

mod brush;
mod fill;
mod pen;
mod pipette;
mod select;

use std::sync::Arc;

use brush::Brush;
use fill::Fill;
use pen::{PathSelect, Pen};
use pipette::Pipette;
use select::{Lasso, Marquee, Wand};

use crate::raster::Raster;
use crate::selection::Combine;
use crate::vector::VectorShape;

/// Position in Bildkoordinaten (Pixel, Ursprung oben links, Subpixel möglich).
pub type Point = [f32; 2];

/// Gemeinsamer Zustand, den alle Werkzeuge lesen/schreiben dürfen.
pub struct ToolState {
    /// Vordergrundfarbe als sRGB 0..1 (unabhängig von der Bit-Tiefe des Bildes).
    pub color: [f32; 4],
    /// Hintergrundfarbe (Radierer auf Masken, Strg+Rücktaste).
    pub background: [f32; 4],
    pub size: f32,
    /// 1 = harte Kante, 0 = ganz weich (0..1).
    pub hardness: f32,
    /// Deckkraft eines Strichs (0..1).
    pub strength: f32,
    /// Weiche Kante der Auswahl in Pixeln.
    pub feather: f32,
    /// Zauberstab: erlaubte Abweichung pro Kanal (0..1).
    pub tolerance: f32,
    /// Füllen: erlaubte Abweichung pro Kanal (0..1).
    pub fill_tolerance: f32,
    /// Zauberstab: nur zusammenhängende Pixel.
    pub contiguous: bool,
    /// Auswahlwerkzeuge ohne gedrückte Taste: neu, hinzufügen, abziehen, Schnittmenge.
    pub combine: Combine,
    /// Wird von der App gesetzt: es wird auf eine Maske gemalt (Farben zählen als Grau).
    pub on_mask: bool,
    /// Wird von der App gesetzt: die Auswahl des Dokuments (8-Bit-Grau), falls es eine gibt.
    pub selection: Option<Arc<Raster>>,
    /// Wird von der App gesetzt: wie nah (in Bildpixeln) ein Klick an einem Punkt sein muss.
    pub pick_radius: f32,
    /// Wird von der App gesetzt: Alt gedrückt.
    pub alt: bool,
}

impl ToolState {
    /// Schwarz als Vorder-, Weiß als Hintergrundfarbe (Taste D).
    pub fn default_colors(&mut self) {
        self.color = [0.0, 0.0, 0.0, 1.0];
        self.background = [1.0; 4];
    }

    /// Vorder- und Hintergrundfarbe tauschen (Taste X).
    pub fn swap_colors(&mut self) {
        std::mem::swap(&mut self.color, &mut self.background);
    }

    /// Rohdaten der Auswahl (RGBA, Kanal R = Abdeckung), passend zur Bildgröße.
    pub fn selection_for(&self, image: &Raster) -> Option<&[u8]> {
        self.selection
            .as_deref()
            .filter(|s| s.dimensions() == image.dimensions())
            .map(crate::selection::raw)
    }
}

impl Default for ToolState {
    fn default() -> Self {
        Self {
            color: [0.0, 0.0, 0.0, 1.0],
            background: [1.0; 4],
            size: 8.0,
            hardness: 0.8,
            strength: 1.0,
            feather: 0.0,
            tolerance: 0.12,
            fill_tolerance: 0.12,
            contiguous: true,
            combine: Combine::Replace,
            on_mask: false,
            selection: None,
            pick_radius: 5.0,
            alt: false,
        }
    }
}

/// Welche Einstellungen ein Werkzeug im Werkzeugpanel zeigt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opt {
    Color,
    Size,
    Hardness,
    Strength,
    Feather,
    Tolerance,
    FillTolerance,
    Contiguous,
    /// Neu / Hinzufügen / Abziehen / Schnittmenge.
    Combine,
}

/// Ergebnis eines Auswahlwerkzeugs nach dem Loslassen.
pub enum ToolResult {
    /// Geschlossenes Polygon in Bildkoordinaten.
    Polygon(Vec<Point>),
    /// Fertige Abdeckung 0..1 pro Pixel (Zauberstab).
    Coverage(Vec<f32>),
    /// Nur geklickt, nicht gezogen: Auswahl aufheben (wie in Photoshop).
    Deselect,
}

/// Werkzeuge, die die App selbst behandelt (Rahmen mit Griffen statt Pixelarbeit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Special {
    /// Ebene verschieben, skalieren, drehen.
    Transform,
    /// Bild freistellen.
    Crop,
    /// Textebenen anlegen und verschieben.
    Text,
}

/// Tasten, die Vektorwerkzeuge bekommen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorKey {
    /// Enter oder Esc: laufenden Pfad beenden.
    Finish,
    Backspace,
    Delete,
}

pub trait Tool {
    fn name(&self) -> &'static str;

    /// Taste zum Auswählen.
    fn key(&self) -> char;

    /// Ob das Werkzeug Pixel der gewählten Ebene (oder ihrer Maske) verändert.
    fn modifies_image(&self) -> bool {
        true
    }

    /// Ob das Werkzeug eine Auswahl macht.
    fn selects(&self) -> bool {
        false
    }

    fn options(&self) -> &'static [Opt] {
        &[]
    }

    /// Ob die Pinselgröße relevant ist (für Cursor-Vorschau).
    fn uses_size(&self) -> bool {
        self.options().contains(&Opt::Size)
    }

    /// Kurzer Hinweis für das Werkzeugpanel.
    fn hint(&self) -> &'static str {
        ""
    }

    /// Maustaste gedrückt. Rückgabe: wurde das Bild verändert?
    fn press(&mut self, _image: &mut Raster, _pos: Point, _state: &mut ToolState) -> bool {
        false
    }

    /// Maus bei gedrückter Taste bewegt.
    fn drag(&mut self, _image: &mut Raster, _pos: Point, _state: &mut ToolState) -> bool {
        false
    }

    /// Maustaste losgelassen.
    fn release(&mut self) {}

    /// Für Werkzeuge, die nichts malen: bekommt beim Drücken (`first`) und Ziehen das
    /// sichtbare Gesamtbild.
    fn pick(&mut self, _composite: &Raster, _pos: Point, _state: &mut ToolState, _first: bool) {}

    /// Was beim Ziehen angezeigt wird (Punkte, geschlossen?), z. B. Auswahlrahmen.
    fn outline(&self) -> Option<(Vec<Point>, bool)> {
        None
    }

    /// Auswahlwerkzeuge: Ergebnis nach dem Loslassen (einmal abholen).
    fn take_result(&mut self) -> Option<ToolResult> {
        None
    }

    /// Bearbeitet die Pfade einer Vektorebene (statt Pixel).
    fn edits_vector(&self) -> bool {
        false
    }

    /// Legt beim Klicken eine Vektorebene an, wenn keine gewählt ist (Zeichenstift).
    fn creates_vector_layer(&self) -> bool {
        false
    }

    /// Vektorwerkzeuge: Maustaste gedrückt. Rückgabe: wurden die Pfade verändert?
    fn vector_press(&mut self, _shape: &mut VectorShape, _pos: Point, _state: &ToolState) -> bool {
        false
    }

    /// Vektorwerkzeuge: Maus bei gedrückter Taste bewegt.
    fn vector_drag(&mut self, _shape: &mut VectorShape, _pos: Point, _state: &ToolState) -> bool {
        false
    }

    /// Vektorwerkzeuge: Taste gedrückt.
    fn vector_key(&mut self, _shape: &mut VectorShape, _key: VectorKey) -> bool {
        false
    }

    /// Punkt (Teilpfad, Anker), dessen Griffe gezeigt werden; Anker `usize::MAX`: der letzte.
    fn vector_focus(&self) -> Option<(usize, usize)> {
        None
    }

    /// Eine andere Ebene ist gewählt: laufende Bearbeitung vergessen.
    fn vector_reset(&mut self) {}

    /// Rahmenwerkzeug, das die App behandelt.
    fn special(&self) -> Option<Special> {
        None
    }
}

/// Verschieben und frei Transformieren (V).
pub struct MoveTool;

impl Tool for MoveTool {
    fn name(&self) -> &'static str {
        "Move / Transform"
    }
    fn key(&self) -> char {
        'V'
    }
    fn modifies_image(&self) -> bool {
        false
    }
    fn hint(&self) -> &'static str {
        "Drag inside: move. Drag a handle: scale (Shift: keep proportions). Drag the round knob or outside: rotate (Shift: 15° steps). Enter applies, Esc cancels. With a selection only the selected pixels move."
    }
    fn special(&self) -> Option<Special> {
        Some(Special::Transform)
    }
}

/// Freistellen (C).
pub struct CropTool;

impl Tool for CropTool {
    fn name(&self) -> &'static str {
        "Crop"
    }
    fn key(&self) -> char {
        'C'
    }
    fn modifies_image(&self) -> bool {
        false
    }
    fn hint(&self) -> &'static str {
        "Drag a rectangle, adjust it with the handles, Enter crops, Esc cancels. Drag past the image to enlarge the canvas (transparent)."
    }
    fn special(&self) -> Option<Special> {
        Some(Special::Crop)
    }
}

/// Text (T).
pub struct TextTool;

impl Tool for TextTool {
    fn name(&self) -> &'static str {
        "Text"
    }
    fn key(&self) -> char {
        'T'
    }
    fn modifies_image(&self) -> bool {
        false
    }
    fn options(&self) -> &'static [Opt] {
        &[Opt::Color]
    }
    fn hint(&self) -> &'static str {
        "Click on the canvas: new text layer in the foreground color – type in the Properties panel. Drag a text to move it. Scale and rotate it with Move / Transform (V)."
    }
    fn special(&self) -> Option<Special> {
        Some(Special::Text)
    }
}

pub fn default_tools() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(MoveTool),
        Box::new(CropTool),
        Box::new(Brush::paint()),
        Box::new(Brush::eraser()),
        Box::new(Fill),
        Box::new(Pipette),
        Box::new(Marquee::rect()),
        Box::new(Marquee::ellipse()),
        Box::new(Lasso::default()),
        Box::new(Wand::default()),
        Box::new(Pen::default()),
        Box::new(PathSelect::default()),
        Box::new(TextTool),
    ]
}

/// Bildkoordinate in Pixelindex umwandeln, falls innerhalb des Bildes.
pub(crate) fn pixel_at(image: &Raster, pos: Point) -> Option<(u32, u32)> {
    let (w, h) = image.dimensions();
    let (x, y) = (pos[0].floor(), pos[1].floor());
    if x < 0.0 || y < 0.0 {
        return None;
    }
    let (x, y) = (x as u32, y as u32);
    (x < w && y < h).then_some((x, y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_unique() {
        let tools = default_tools();
        let mut keys: Vec<char> = tools.iter().map(|t| t.key()).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), tools.len());
    }
}
