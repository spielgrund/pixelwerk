//! Nachfragen, bevor ungespeicherte Änderungen verloren gehen: beim Schließen eines Tabs und
//! des Fensters (dann für jedes geänderte Dokument nacheinander). Öffnen und „Neu“ legen
//! einen neuen Tab an und verlieren nichts.

use std::path::PathBuf;

use eframe::egui;

use super::EditorApp;

/// Was nach der Nachfrage passieren soll.
#[derive(Clone)]
pub(super) enum Pending {
    /// Fenster schließen (der aktive Tab ist der nächste mit Änderungen).
    Close,
    /// Aktiven Tab schließen.
    CloseTab,
}

impl Pending {
    fn verb(&self) -> &'static str {
        match self {
            Pending::Close => "quitting",
            Pending::CloseTab => "closing it",
        }
    }
}

impl EditorApp {
    fn has_unsaved_changes(&self) -> bool {
        self.doc.as_ref().is_some_and(|d| d.is_dirty())
    }

    /// Irgendein offenes Dokument mit ungespeicherten Änderungen?
    fn any_unsaved_changes(&self) -> bool {
        self.has_unsaved_changes() || self.first_dirty_tab().is_some()
    }

    /// Ausführen – oder erst nachfragen, wenn es ungespeicherte Änderungen gibt.
    pub(super) fn guard(&mut self, action: Pending) {
        if self.has_unsaved_changes() {
            self.unsaved_prompt = Some(action);
        } else {
            self.proceed(action);
        }
    }

    fn proceed(&mut self, action: Pending) {
        match action {
            Pending::CloseTab => self.close_active_tab_now(),
            Pending::Close => {
                // Dieses Dokument ist erledigt; weiter mit dem nächsten geänderten
                if self.first_dirty_tab().is_none() {
                    self.close_now = true;
                    return;
                }
                self.close_active_tab_now();
                if !self.has_unsaved_changes() {
                    if let Some(i) = self.first_dirty_tab() {
                        self.activate_tab(i);
                    }
                }
                self.unsaved_prompt = Some(Pending::Close);
            }
        }
    }

    /// Strg+O, File ▸ Open.
    pub(super) fn open_dialog(&mut self) {
        self.open_dialog_now();
    }

    /// Strg+N, File ▸ New.
    pub(super) fn open_new_dialog(&mut self) {
        self.open_new_dialog_now();
    }

    /// Eine Datei in einem neuen Tab öffnen (z. B. per Drag & Drop oder „Open recent“).
    pub(super) fn request_open(&mut self, path: PathBuf) {
        self.open_path(&path);
    }

    /// Fenster soll schließen: bei ungespeicherten Änderungen abfangen und nachfragen.
    pub(super) fn handle_close_request(&mut self, ctx: &egui::Context) {
        if self.close_now {
            self.close_now = false;
            self.allow_close = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if ctx.input(|i| i.viewport().close_requested())
            && !self.allow_close
            && self.any_unsaved_changes()
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            if !self.has_unsaved_changes() {
                if let Some(i) = self.first_dirty_tab() {
                    self.activate_tab(i);
                }
            }
            self.unsaved_prompt = Some(Pending::Close);
        }
    }

    pub(super) fn unsaved_window(&mut self, ctx: &egui::Context) {
        let Some(action) = self.unsaved_prompt.clone() else {
            return;
        };
        let name = self.doc.as_ref().map_or("", |d| d.name()).to_owned();
        let (mut save, mut discard, mut cancel) = (false, false, false);
        egui::Window::new("Unsaved changes")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(format!(
                    "“{name}” has unsaved changes. Save them before {}?",
                    action.verb()
                ));
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    save = ui.button("Save").clicked();
                    discard = ui.button("Don't save").clicked();
                    cancel = ui.button("Cancel").clicked();
                });
            });
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            cancel = true;
        }
        if save {
            self.save_project(false);
            // Speichern abgebrochen oder fehlgeschlagen: Dialog bleibt
            if self.has_unsaved_changes() {
                return;
            }
        }
        if save || discard {
            self.unsaved_prompt = None;
            self.proceed(action);
        } else if cancel {
            self.unsaved_prompt = None;
        }
    }
}
