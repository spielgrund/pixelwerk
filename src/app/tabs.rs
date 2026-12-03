//! Mehrere offene Dokumente als Tabs.
//!
//! Das aktive Dokument liegt wie bisher in `EditorApp::doc`; die anderen warten in `tabs`
//! (in Anzeigereihenfolge, ohne das aktive, das an Stelle `active_tab` stünde). Jeder Tab
//! merkt sich Zoom, Verschiebung und zugeklappte Container.

use std::collections::HashSet;

use eframe::egui;

use super::unsaved::Pending;
use super::EditorApp;
use crate::document::Document;
use crate::layers::LayerId;

pub(super) struct Tab {
    doc: Document,
    /// Kennung für Render-Aufträge (bleibt beim Wechseln gleich).
    serial: u64,
    view: (f32, egui::Vec2),
    collapsed: HashSet<LayerId>,
}

impl EditorApp {
    /// Anzahl offener Dokumente.
    pub(super) fn tab_count(&self) -> usize {
        self.tabs.len() + self.doc.is_some() as usize
    }

    /// Neues oder geöffnetes Dokument zeigen: in einem neuen Tab – außer das aktuelle ist
    /// das unberührte leere Startbild, dann ersetzt es dieses.
    pub(super) fn set_document(&mut self, doc: Document) {
        let pristine = self.startup_blank == Some(self.serial)
            && self
                .doc
                .as_ref()
                .is_some_and(|d| !d.is_dirty() && !d.can_undo());
        if !pristine {
            self.park_current();
            self.active_tab = self.tabs.len();
        }
        self.next_serial += 1;
        let serial = self.next_serial;
        self.show_document(Some(doc), serial);
        self.canvas.request_fit();
        self.collapsed.clear();
    }

    /// Aktives Dokument als Tab ablegen (an seiner Stelle).
    fn park_current(&mut self) {
        self.commit_transform();
        if let Some(doc) = self.doc.take() {
            let tab = Tab {
                doc,
                serial: self.serial,
                view: self.canvas.view(),
                collapsed: std::mem::take(&mut self.collapsed),
            };
            let at = self.active_tab.min(self.tabs.len());
            self.tabs.insert(at, tab);
        }
    }

    /// Alles zurücksetzen, was zum vorigen Dokument gehörte.
    fn show_document(&mut self, doc: Option<Document>, serial: u64) {
        self.transform = None;
        self.crop = Default::default();
        self.doc = doc;
        self.serial = serial;
        self.composite = None;
        self.submitted = None;
        self.painting = false;
        self.ants = None;
        self.vector_layer = None;
        self.mask_target = false;
        self.gradient_grab = None;
        self.bounds_cache = None;
        self.paste_dialog = None;
        self.rasterize_dialog = None;
        self.canvas_size_dialog = None;
        self.image_size_dialog = None;
    }

    /// Tab `index` (in Anzeigereihenfolge) nach vorne holen.
    pub(super) fn activate_tab(&mut self, index: usize) {
        if index == self.active_tab || index >= self.tab_count() {
            return;
        }
        self.park_current();
        let tab = self.tabs.remove(index);
        self.active_tab = index;
        self.show_document(Some(tab.doc), tab.serial);
        self.canvas.set_view(tab.view);
        self.collapsed = tab.collapsed;
    }

    /// Nächster (`step` = 1) oder vorheriger (−1) Tab, rundherum.
    pub(super) fn cycle_tab(&mut self, step: isize) {
        let n = self.tab_count();
        if n > 1 {
            let next = (self.active_tab as isize + step).rem_euclid(n as isize) as usize;
            self.activate_tab(next);
        }
    }

    /// Aktiven Tab schließen, ohne zu fragen; der Nachbar rückt nach.
    pub(super) fn close_active_tab_now(&mut self) {
        self.transform = None;
        if self.tabs.is_empty() {
            self.show_document(None, 0);
            self.active_tab = 0;
            return;
        }
        let index = self.active_tab.min(self.tabs.len() - 1);
        let tab = self.tabs.remove(index);
        self.active_tab = index;
        self.show_document(Some(tab.doc), tab.serial);
        self.canvas.set_view(tab.view);
        self.collapsed = tab.collapsed;
    }

    /// Strg+W: aktiven Tab schließen (bei ungespeicherten Änderungen erst fragen).
    pub(super) fn close_tab(&mut self) {
        if self.doc.is_some() {
            self.guard(Pending::CloseTab);
        }
    }

    /// Erster Tab (in Anzeigereihenfolge) mit ungespeicherten Änderungen, außer dem aktiven.
    pub(super) fn first_dirty_tab(&self) -> Option<usize> {
        let i = self.tabs.iter().position(|t| t.doc.is_dirty())?;
        Some(if i >= self.active_tab { i + 1 } else { i })
    }

    /// Tableiste über der Leinwand.
    pub(super) fn tab_bar(&mut self, ctx: &egui::Context) {
        if self.tab_count() == 0 {
            return;
        }
        let mut activate = None;
        let mut close = None;
        egui::TopBottomPanel::top("tabs").show(ctx, |ui| {
            egui::ScrollArea::horizontal().show(ui, |ui| {
                ui.horizontal(|ui| {
                    for i in 0..self.tab_count() {
                        let doc = if i == self.active_tab {
                            self.doc.as_ref()
                        } else {
                            let j = if i > self.active_tab { i - 1 } else { i };
                            self.tabs.get(j).map(|t| &t.doc)
                        };
                        let Some(doc) = doc else { continue };
                        let label = format!(
                            "{}{}",
                            super::short_name(doc.name()),
                            if doc.is_dirty() { " •" } else { "" }
                        );
                        let tip = doc.path().map_or_else(
                            || "Not saved yet".to_owned(),
                            |p| p.display().to_string(),
                        );
                        let r = ui
                            .selectable_label(i == self.active_tab, label)
                            .on_hover_text(tip);
                        if r.clicked() {
                            activate = Some(i);
                        }
                        if r.middle_clicked() {
                            close = Some(i);
                        }
                        if ui
                            .small_button("×")
                            .on_hover_text(format!(
                                "Close ({})",
                                self.keymap.text("file.close_tab")
                            ))
                            .clicked()
                        {
                            close = Some(i);
                        }
                        ui.add_space(6.0);
                    }
                });
            });
        });
        if let Some(i) = close {
            self.activate_tab(i);
            self.close_tab();
        } else if let Some(i) = activate {
            self.activate_tab(i);
        }
    }
}
