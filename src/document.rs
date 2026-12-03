//! Ein geöffnetes Projekt: Ebenenstapel, Auswahl, Dateipfad und Historie.
//!
//! Änderungen laufen über drei Wege, damit Undo immer sinnvolle Schritte hat:
//! - [`Document::apply`] für einzelne Aktionen (Ebene hinzufügen, löschen, Modus …)
//! - [`Document::interact`] für Bedienelemente: alles von „Maus runter“ bis „Maus hoch“
//!   (z. B. ein ganzer Slider-Zug) wird ein Schritt
//! - [`Document::begin_paint`] … [`Document::end_paint`] für Pinselstriche: es werden nur
//!   die geänderten Kacheln der Ebene gespeichert
//!
//! Die Auswahl (siehe [`crate::selection`]) gehört zum Dokument; ihre Änderungen sind
//! ebenfalls Undo-Schritte ([`Document::set_selection`]).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::export;
use crate::history::{self, Change, History};
use crate::layers::{Layer, LayerId, LayerKind, StackState};
use crate::project;
use crate::raster::{BitDepth, Raster};

const HISTORY_STEPS: usize = 100;
/// Höchstens so viel Speicher für Undo (1 GiB).
const HISTORY_BYTES: usize = 1 << 30;

/// Was gemalt wird: die Pixel einer Bildebene oder die Maske einer Ebene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Pixels,
    Mask,
}

pub enum Step {
    /// Der ganze Stapel und die Auswahl vorher (Pixel werden über `Arc` geteilt, kosten also
    /// nur bei Änderung).
    State {
        stack: StackState,
        selection: Option<Arc<Raster>>,
    },
    /// Frühere Kacheln einer Bildebene oder Maske.
    Pixels {
        layer: LayerId,
        target: Target,
        change: Change,
    },
}

impl history::Step for Step {
    fn bytes(&self, seen: &mut HashSet<usize>) -> usize {
        match self {
            Step::State { stack, selection } => {
                let mut rasters: Vec<Arc<Raster>> = Vec::new();
                stack.for_each(|l| {
                    if let LayerKind::Image(r) = &l.kind {
                        rasters.push(r.clone());
                    }
                    if let Some(m) = &l.mask {
                        rasters.push(m.map.clone());
                    }
                });
                rasters.extend(selection.clone());
                rasters
                    .into_iter()
                    .filter(|r| seen.insert(Arc::as_ptr(r) as usize))
                    .map(|r| r.byte_size())
                    .sum()
            }
            Step::Pixels { change, .. } => change.byte_size(),
        }
    }
}

pub struct Document {
    state: StackState,
    selected: Option<LayerId>,
    /// Auswahl (8-Bit-Grau in Leinwandgröße); `None`: keine.
    selection: Option<Arc<Raster>>,
    /// Pfad der Projektdatei (nicht eines exportierten Bildes).
    path: Option<PathBuf>,
    name: String,
    dirty: bool,
    /// Wird bei jeder Änderung erhöht; dann wird neu gerendert.
    revision: u64,
    history: History<Step>,
    pending_state: Option<StackState>,
    pending_paint: Option<(LayerId, Target, Raster)>,
}

impl Document {
    pub fn new(state: StackState, name: impl Into<String>) -> Self {
        let selected = state.layers.last().map(|l| l.id);
        Self {
            state,
            selected,
            selection: None,
            path: None,
            name: name.into(),
            dirty: false,
            revision: 0,
            history: History::new(HISTORY_STEPS, HISTORY_BYTES),
            pending_state: None,
            pending_paint: None,
        }
    }

    /// Bild oder Projekt öffnen. Die Hinweise nennen übersprungene Ebenen.
    pub fn open(path: &Path) -> anyhow::Result<(Self, Vec<String>)> {
        let stem = path.file_stem().map_or_else(
            || "Untitled".to_owned(),
            |s| s.to_string_lossy().into_owned(),
        );
        if project::is_project(path) {
            let (state, warnings) = project::load(path)?;
            let mut doc = Self::new(state, stem);
            doc.path = Some(path.to_path_buf());
            Ok((doc, warnings))
        } else if crate::formats::is_psd(path) {
            // Photoshop: Ebenen und Gruppen übernehmen
            let psd = crate::formats::load_psd(path)?;
            let layers = if psd.layers.is_empty() {
                vec![Layer::image(stem.clone(), psd.composite)]
            } else {
                psd.layers
            };
            let state = StackState::new(psd.width, psd.height, BitDepth::U8, layers);
            Ok((Self::new(state, stem), Vec::new()))
        } else {
            let raster = export::load_image(path)?;
            let (w, h) = raster.dimensions();
            let depth = raster.depth();
            let state = StackState::new(w, h, depth, vec![Layer::image(stem.clone(), raster)]);
            Ok((Self::new(state, stem), Vec::new()))
        }
    }

    pub fn save_project(&mut self, path: &Path) -> anyhow::Result<()> {
        self.finish_interaction();
        self.end_paint();
        project::save(&self.state, path)?;
        self.path = Some(path.to_path_buf());
        if let Some(stem) = path.file_stem() {
            self.name = stem.to_string_lossy().into_owned();
        }
        self.dirty = false;
        Ok(())
    }

    // --- Lesen --------------------------------------------------------------

    pub fn state(&self) -> &StackState {
        &self.state
    }

    pub fn depth(&self) -> BitDepth {
        self.state.depth
    }

    pub fn size(&self) -> (u32, u32) {
        (self.state.width, self.state.height)
    }

    pub fn selected(&self) -> Option<LayerId> {
        self.selected
    }

    pub fn select(&mut self, id: LayerId) {
        if self.state.contains(id) {
            self.selected = Some(id);
        }
    }

    pub fn selection(&self) -> Option<&Arc<Raster>> {
        self.selection.as_ref()
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn history_bytes(&self) -> usize {
        self.history.bytes()
    }

    fn mark_changed(&mut self) {
        self.dirty = true;
        self.revision = self.revision.wrapping_add(1);
    }

    fn fix_selection(&mut self) {
        if !self.selected.is_some_and(|id| self.state.contains(id)) {
            self.selected = self.state.layers.last().map(|l| l.id);
        }
    }

    // --- Ändern -------------------------------------------------------------

    /// Eine Aktion auf den Stapel anwenden – ein Undo-Schritt, falls sich etwas ändert.
    pub fn apply<R>(&mut self, f: impl FnOnce(&mut StackState) -> R) -> R {
        self.apply_with_selection(|s, _| f(s))
    }

    /// Wie [`Document::apply`], darf aber auch die Auswahl ändern (z. B. Drehen).
    /// Passt die Auswahl danach nicht mehr zur Leinwand, wird sie aufgehoben.
    pub fn apply_with_selection<R>(
        &mut self,
        f: impl FnOnce(&mut StackState, &mut Option<Arc<Raster>>) -> R,
    ) -> R {
        self.finish_interaction();
        self.end_paint();
        let before = self.state.clone();
        let selection_before = self.selection.clone();
        let result = f(&mut self.state, &mut self.selection);
        let size = (self.state.width, self.state.height);
        if self
            .selection
            .as_ref()
            .is_some_and(|s| s.dimensions() != size)
        {
            self.selection = None;
        }
        let selection_changed = !same_selection(&selection_before, &self.selection);
        if !before.same(&self.state) || selection_changed {
            self.history.push(Step::State {
                stack: before,
                selection: selection_before,
            });
            self.mark_changed();
        }
        self.fix_selection();
        result
    }

    /// Stapel und Auswahl ändern, ohne Undo-Schritt – für Vorschauen (Transformieren).
    /// Vor dem Übernehmen den Ausgangsstand so wiederherstellen und dann
    /// [`Document::apply_with_selection`] aufrufen.
    pub fn preview(&mut self, f: impl FnOnce(&mut StackState, &mut Option<Arc<Raster>>)) {
        self.finish_interaction();
        self.end_paint();
        f(&mut self.state, &mut self.selection);
        self.mark_changed();
    }

    /// Auswahl setzen (`None`: aufheben) – ein Undo-Schritt.
    pub fn set_selection(&mut self, selection: Option<Raster>) {
        self.apply_with_selection(|_, sel| *sel = selection.map(Arc::new));
    }

    /// Direkter Zugriff für Bedienelemente. Danach mit [`Document::interact`] melden.
    pub fn state_mut(&mut self) -> &mut StackState {
        &mut self.state
    }

    /// Ein Bedienelement hat den Stapel geändert; `before` ist der Stand vor diesem Frame.
    /// Alles bis [`Document::finish_interaction`] wird zu einem Undo-Schritt.
    pub fn interact(&mut self, before: StackState) {
        self.end_paint();
        if self.pending_state.is_none() {
            self.pending_state = Some(before);
        }
        self.mark_changed();
    }

    /// Die laufende Bedienung (z. B. Slider-Zug) als Undo-Schritt abschließen.
    pub fn finish_interaction(&mut self) {
        if let Some(before) = self.pending_state.take() {
            if !before.same(&self.state) {
                self.history.push(Step::State {
                    stack: before,
                    selection: self.selection.clone(),
                });
            }
        }
    }

    /// Pinselstrich auf Ebene `id` beginnen: in ihre Pixel (nur Bildebenen) oder ihre Maske.
    /// `false`, wenn es das Ziel nicht gibt.
    pub fn begin_paint(&mut self, id: LayerId, target: Target) -> bool {
        self.finish_interaction();
        let Some(raster) = self.paint_raster(id, target) else {
            return false;
        };
        if self.pending_paint.is_none() {
            self.pending_paint = Some((id, target, (**raster).clone()));
        }
        true
    }

    fn paint_raster(&self, id: LayerId, target: Target) -> Option<&Arc<Raster>> {
        let layer = self.state.layer(id)?;
        match (target, &layer.kind) {
            (Target::Pixels, LayerKind::Image(r)) => Some(r),
            (Target::Mask, _) => layer.mask.as_ref().map(|m| &m.map),
            _ => None,
        }
    }

    /// Die Pixel zum Malen (Bild oder Maske). Danach [`Document::painted`] aufrufen.
    pub fn paint_target(&mut self, id: LayerId, target: Target) -> Option<&mut Raster> {
        let layer = self.state.layer_mut(id)?;
        match (target, &mut layer.kind) {
            (Target::Pixels, LayerKind::Image(raster)) => Some(Arc::make_mut(raster)),
            (Target::Mask, _) => layer.mask.as_mut().map(|m| Arc::make_mut(&mut m.map)),
            _ => None,
        }
    }

    pub fn painted(&mut self) {
        self.mark_changed();
    }

    /// Pinselstrich abschließen: nur die geänderten Kacheln kommen in die Historie.
    pub fn end_paint(&mut self) {
        let Some((id, target, before)) = self.pending_paint.take() else {
            return;
        };
        if let Some(raster) = self.paint_raster(id, target) {
            if let Some(change) = Change::diff(before, raster) {
                self.history.push(Step::Pixels {
                    layer: id,
                    target,
                    change,
                });
            }
        }
    }

    fn revert(&mut self, step: Step) -> Option<Step> {
        match step {
            Step::State { stack, selection } => Some(Step::State {
                stack: std::mem::replace(&mut self.state, stack),
                selection: std::mem::replace(&mut self.selection, selection),
            }),
            Step::Pixels {
                layer,
                target,
                change,
            } => {
                let raster = self.paint_target(layer, target)?;
                Some(Step::Pixels {
                    layer,
                    target,
                    change: change.apply(raster),
                })
            }
        }
    }

    pub fn undo(&mut self) -> bool {
        self.finish_interaction();
        self.end_paint();
        let Some(step) = self.history.pop_undo() else {
            return false;
        };
        if let Some(inverse) = self.revert(step) {
            self.history.push_redo(inverse);
        }
        self.mark_changed();
        self.fix_selection();
        true
    }

    pub fn redo(&mut self) -> bool {
        self.finish_interaction();
        self.end_paint();
        let Some(step) = self.history.pop_redo() else {
            return false;
        };
        if let Some(inverse) = self.revert(step) {
            self.history.push_undo(inverse);
        }
        self.mark_changed();
        self.fix_selection();
        true
    }

    pub fn can_undo(&self) -> bool {
        self.history.can_undo() || self.pending_state.is_some() || self.pending_paint.is_some()
    }

    pub fn can_redo(&self) -> bool {
        self.history.can_redo()
    }
}

fn same_selection(a: &Option<Arc<Raster>>, b: &Option<Arc<Raster>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::Blur;

    fn doc() -> Document {
        let state = StackState {
            width: 300,
            height: 300,
            depth: BitDepth::F32,
            layers: vec![Layer::image(
                "Hintergrund",
                Raster::filled(300, 300, BitDepth::F32, [1.0; 4]),
            )],
            passes: Vec::new(),
        };
        Document::new(state, "Test")
    }

    fn pixels(doc: &Document) -> Arc<Raster> {
        match &doc.state().layers[0].kind {
            LayerKind::Image(r) => r.clone(),
            _ => unreachable!(),
        }
    }

    #[test]
    fn stroke_is_one_undo_step_and_stores_tiles_only() {
        let mut d = doc();
        let id = d.state().layers[0].id;
        let original = pixels(&d);
        assert!(d.begin_paint(id, Target::Pixels));
        for i in 0..5 {
            let dot = Raster::filled(2, 2, BitDepth::F32, [0.0, 0.0, 0.0, 1.0]);
            d.paint_target(id, Target::Pixels)
                .unwrap()
                .paste(&dot, i * 50, i * 50);
            d.painted();
        }
        d.end_paint();
        // 2 Kacheln geändert (0..256 und 256..300 diagonal) – nicht das ganze Bild
        assert!(d.history_bytes() < original.byte_size());

        assert!(d.undo());
        assert!(!d.undo());
        assert!(pixels(&d).region_eq(&original, 0, 0, 300, 300));
        assert!(d.redo());
        assert!(!pixels(&d).region_eq(&original, 0, 0, 300, 300));
    }

    #[test]
    fn mask_stroke_is_undone_separately() {
        let mut d = doc();
        let id = d.state().layers[0].id;
        assert!(!d.begin_paint(id, Target::Mask), "no mask yet");
        d.apply(|s| s.layers[0].mask = Some(crate::mask::Mask::new(300, 300, 1.0)));
        assert!(d.begin_paint(id, Target::Mask));
        d.paint_target(id, Target::Mask).unwrap().paste(
            &crate::mask::gray_raster(3, 3, 0.0),
            10,
            10,
        );
        d.painted();
        d.end_paint();
        let value = |d: &Document| {
            d.state().layers[0]
                .mask
                .as_ref()
                .unwrap()
                .map
                .color_at(11, 11)[0]
        };
        assert_eq!(value(&d), 0.0);
        assert!(d.undo());
        assert_eq!(value(&d), 1.0, "stroke undone, mask still there");
        assert!(d.undo());
        assert!(d.state().layers[0].mask.is_none(), "then the mask itself");
    }

    #[test]
    fn selection_changes_are_undo_steps() {
        let mut d = doc();
        d.set_selection(Some(crate::selection::all(300, 300)));
        assert!(d.selection().is_some());
        d.set_selection(None);
        assert!(d.undo());
        assert!(d.selection().is_some(), "deselect undone");
        assert!(d.undo());
        assert!(d.selection().is_none());
        // Falsche Größe wird nicht übernommen
        d.set_selection(Some(crate::selection::all(3, 3)));
        assert!(d.selection().is_none());
    }

    #[test]
    fn slider_drag_is_one_step() {
        let mut d = doc();
        for v in 1..=10 {
            let before = d.state().clone();
            d.state_mut().layers[0].opacity = 1.0 - v as f32 * 0.05;
            d.interact(before);
        }
        d.finish_interaction();
        assert!(d.undo());
        assert_eq!(d.state().layers[0].opacity, 1.0);
        assert!(!d.undo());
    }

    #[test]
    fn apply_adds_layers_and_undo_removes_them() {
        let mut d = doc();
        let rev = d.revision();
        d.apply(|s| s.layers.push(Layer::effect(&Blur, false)));
        assert_eq!(d.state().layers.len(), 2);
        assert!(d.revision() > rev);
        assert!(d.undo());
        assert_eq!(d.state().layers.len(), 1);

        // nichts geändert → kein Schritt
        d.apply(|_| ());
        assert!(!d.undo());
    }

    #[test]
    fn settings_change_shares_pixels() {
        let mut d = doc();
        d.apply(|s| s.layers[0].opacity = 0.5);
        // Der Schritt teilt die Pixel mit dem aktuellen Stand → zählt einmal
        assert_eq!(d.history_bytes(), pixels(&d).byte_size());
    }
}
