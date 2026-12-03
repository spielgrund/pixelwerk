//! Nachfragen, bevor ungespeicherte Änderungen verloren gehen: beim Schließen des Fensters,
//! beim Öffnen eines anderen Bildes oder Projekts und bei „Neu“.

use std::path::PathBuf;

use eframe::egui;

use super::EditorApp;

/// Was nach der Nachfrage passieren soll.
#[derive(Clone)]
pub(super) enum Pending {
    /// Fenster schließen.
    Close,
    /// Datei öffnen; `None`: erst den Öffnen-Dialog zeigen.
    Open(Option<PathBuf>),
    /// Dialog „Neues Bild“ zeigen.
    New,
}

impl Pending {
    fn verb(&self) -> &'static str {
        match self {
            Pending::Close => "closing",
            Pending::Open(_) => "opening another file",
            Pending::New => "creating a new image",
        }
    }
}

impl EditorApp {
    fn has_unsaved_changes(&self) -> bool {
        self.doc.as_ref().is_some_and(|d| d.is_dirty())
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
            Pending::Close => self.close_now = true,
            Pending::Open(Some(path)) => self.open_path(&path),
            Pending::Open(None) => self.open_dialog_now(),
            Pending::New => self.open_new_dialog_now(),
        }
    }

    /// Strg+O, File ▸ Open.
    pub(super) fn open_dialog(&mut self) {
        self.guard(Pending::Open(None));
    }

    /// Strg+N, File ▸ New.
    pub(super) fn open_new_dialog(&mut self) {
        self.guard(Pending::New);
    }

    /// Eine Datei öffnen, die das aktuelle Dokument ersetzt (z. B. per Drag & Drop).
    pub(super) fn request_open(&mut self, path: PathBuf) {
        self.guard(Pending::Open(Some(path)));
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
            && self.has_unsaved_changes()
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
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
