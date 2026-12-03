//! Tastenkürzel für jeden Befehl der Schnellsuche – einstellbar im Programm
//! (Settings ▸ Keyboard shortcuts) oder in der Textdatei `shortcuts.txt` im
//! Einstellungsordner (eine Zeile pro Befehl: `id = Ctrl+Shift+S`).
//!
//! Die Ids entstehen aus Gruppe und Name des Befehls (`file.save`, `effect.blur`,
//! `tool.brush`) und bleiben gleich, solange der Name gleich bleibt.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui::{self, Key, KeyboardShortcut, Modifiers};

use super::search::{entries, Command, Entry};
use super::EditorApp;

/// Belegung aller Befehle.
#[derive(Clone, Default)]
pub(super) struct Keymap {
    bindings: HashMap<String, Vec<KeyboardShortcut>>,
    /// Zum Ausführen: genauere Kürzel (mehr Zusatztasten) zuerst, da egui Shift und Alt
    /// sonst ignoriert (Strg+S würde auch Strg+Shift+S auslösen).
    bound: Vec<(KeyboardShortcut, Command)>,
}

impl Keymap {
    /// Standardbelegung, darüber `overrides` (Id → Kürzel; leere Liste = keines).
    pub fn new(all: &[Entry], overrides: &HashMap<String, Vec<KeyboardShortcut>>) -> Self {
        let mut bindings = HashMap::new();
        let mut bound = Vec::new();
        for e in all {
            let keys = overrides
                .get(&e.id)
                .cloned()
                .unwrap_or_else(|| parse_list(&e.default_keys).unwrap_or_default());
            bound.extend(keys.iter().map(|&k| (k, e.command)));
            bindings.insert(e.id.clone(), keys);
        }
        bound.sort_by_key(|(k, _)| std::cmp::Reverse(modifier_count(k.modifiers)));
        Self { bindings, bound }
    }

    pub fn get(&self, id: &str) -> &[KeyboardShortcut] {
        self.bindings.get(id).map_or(&[], Vec::as_slice)
    }

    /// Für Menüs: „Ctrl+S“ (mehrere mit Komma), leer ohne Kürzel.
    pub fn text(&self, id: &str) -> String {
        self.get(id)
            .iter()
            .map(|&k| format_shortcut(k))
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub fn bound(&self) -> &[(KeyboardShortcut, Command)] {
        &self.bound
    }

    /// Die Datei: alle Befehle nach Gruppen, mit Namen als Kommentar.
    pub fn to_text(&self, all: &[Entry]) -> String {
        let mut out = String::from(HEADER);
        let mut group = "";
        for e in all {
            if e.group != group {
                group = e.group;
                out.push_str(&format!("\n# {group}\n"));
            }
            let line = format!("{} = {}", e.id, self.text(&e.id));
            out.push_str(&format!("{line:<52} # {}\n", e.label));
        }
        out
    }
}

const HEADER: &str = "\
# Pixelwerk keyboard shortcuts
#
# One command per line:  id = shortcut
# Several shortcuts are separated by commas; nothing after the = means no shortcut.
# Modifiers: Ctrl, Shift, Alt (Ctrl is Cmd on macOS).
# Keys: A-Z, 0-9, F1-F20, Enter, Escape, Backspace, Delete, Insert, Space, Tab,
#       Up, Down, Left, Right, Home, End, PageUp, PageDown,
#       Plus, Minus, Equals, Comma, Period, Slash, Backslash, Semicolon, Quote,
#       OpenBracket, CloseBracket, Backtick
# Lines for unknown commands are ignored, missing commands keep their default.
# Changes apply when Pixelwerk starts or via Settings > Keyboard shortcuts > Reload file.
";

fn modifier_count(m: Modifiers) -> u8 {
    (m.ctrl || m.command) as u8 + m.shift as u8 + m.alt as u8
}

pub(super) fn format_shortcut(k: KeyboardShortcut) -> String {
    let m = k.modifiers;
    let mut s = String::new();
    if m.ctrl || m.command || m.mac_cmd {
        s.push_str("Ctrl+");
    }
    if m.shift {
        s.push_str("Shift+");
    }
    if m.alt {
        s.push_str("Alt+");
    }
    s.push_str(k.logical_key.name());
    s
}

pub(super) fn parse_shortcut(text: &str) -> Option<KeyboardShortcut> {
    let text = text.trim();
    // „Ctrl++“: das letzte + ist die Taste
    let (mods, key) = match text.strip_suffix("++") {
        Some(rest) => (rest, "+"),
        None => match text.rsplit_once('+') {
            Some((mods, key)) => (mods, key),
            None => ("", text),
        },
    };
    let mut m = Modifiers::NONE;
    for part in mods.split('+').map(str::trim).filter(|p| !p.is_empty()) {
        match part.to_ascii_lowercase().as_str() {
            "ctrl" | "control" | "cmd" | "command" => m = m | Modifiers::COMMAND,
            "shift" => m = m | Modifiers::SHIFT,
            "alt" | "option" => m = m | Modifiers::ALT,
            _ => return None,
        }
    }
    let key = key.trim();
    let key = Key::from_name(key)
        .or_else(|| Key::from_name(&key.to_ascii_uppercase()))
        .or_else(|| match key.to_ascii_lowercase().as_str() {
            "del" => Some(Key::Delete),
            "esc" => Some(Key::Escape),
            "return" => Some(Key::Enter),
            "pgup" => Some(Key::PageUp),
            "pgdn" | "pgdown" => Some(Key::PageDown),
            "ins" => Some(Key::Insert),
            _ => None,
        })?;
    Some(KeyboardShortcut::new(m, key))
}

/// „Ctrl+Y, Ctrl+Shift+Z“ – `None`, wenn ein Teil nicht lesbar ist.
fn parse_list(text: &str) -> Option<Vec<KeyboardShortcut>> {
    text.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(parse_shortcut)
        .collect()
}

/// Liest die Datei: Belegungen und Warnungen (Zeile, Grund).
pub(super) fn parse_file(
    text: &str,
    all: &[Entry],
) -> (HashMap<String, Vec<KeyboardShortcut>>, Vec<String>) {
    let mut out = HashMap::new();
    let mut warnings = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((id, keys)) = line.split_once('=') else {
            warnings.push(format!("line {}: missing \"=\"", n + 1));
            continue;
        };
        let id = id.trim();
        if !all.iter().any(|e| e.id == id) {
            warnings.push(format!("line {}: unknown command \"{id}\"", n + 1));
            continue;
        }
        match parse_list(keys) {
            Some(list) => {
                out.insert(id.to_owned(), list);
            }
            None => warnings.push(format!("line {}: can't read \"{}\"", n + 1, keys.trim())),
        }
    }
    (out, warnings)
}

/// `shortcuts.txt` im Einstellungsordner von Pixelwerk.
pub(super) fn file_path() -> Option<PathBuf> {
    eframe::storage_dir("Pixelwerk").map(|d| d.join("shortcuts.txt"))
}

/// Zum Tippen in Textfeldern freigehaltene Tasten (Strg+C, Rücktaste …).
fn text_field_key(k: KeyboardShortcut) -> bool {
    let plain = !(k.modifiers.ctrl || k.modifiers.command || k.modifiers.alt);
    plain
        || matches!(
            k.logical_key,
            Key::A
                | Key::C
                | Key::V
                | Key::X
                | Key::Z
                | Key::Y
                | Key::Backspace
                | Key::Delete
                | Key::Enter
                | Key::ArrowLeft
                | Key::ArrowRight
                | Key::ArrowUp
                | Key::ArrowDown
                | Key::Home
                | Key::End
        )
}

/// Der Dialog „Keyboard shortcuts“.
#[derive(Default)]
pub(super) struct ShortcutEditor {
    filter: String,
    /// Wartet auf eine Taste für (Id, Platz in der Liste; `None` = neues Kürzel).
    recording: Option<(String, Option<usize>)>,
}

impl EditorApp {
    fn shortcut_entries(&self) -> Vec<Entry> {
        let tools: Vec<(String, char)> = self
            .tools
            .iter()
            .map(|t| (t.name().to_owned(), t.key()))
            .collect();
        entries(&tools)
    }

    /// Beim Start: Datei lesen, oder mit der Standardbelegung anlegen.
    pub(super) fn load_shortcuts(&mut self) {
        let all = self.shortcut_entries();
        let Some(path) = file_path() else {
            self.keymap = Arc::new(Keymap::new(&all, &HashMap::new()));
            return;
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                let (overrides, warnings) = parse_file(&text, &all);
                self.keymap = Arc::new(Keymap::new(&all, &overrides));
                if let Some(first) = warnings.first() {
                    self.status = format!(
                        "shortcuts.txt: {first}{}",
                        if warnings.len() > 1 {
                            format!(" (+{} more)", warnings.len() - 1)
                        } else {
                            String::new()
                        }
                    );
                }
            }
            Err(_) => {
                self.keymap = Arc::new(Keymap::new(&all, &HashMap::new()));
                self.write_shortcuts(&all);
            }
        }
    }

    fn write_shortcuts(&mut self, all: &[Entry]) {
        let Some(path) = file_path() else { return };
        let text = self.keymap.to_text(all);
        let result = path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&path, text));
        if let Err(e) = result {
            self.status = format!("Could not write {}: {e}", path.display());
        }
    }

    /// Belegung eines Befehls ändern und sofort speichern.
    fn set_binding(&mut self, all: &[Entry], id: &str, keys: Vec<KeyboardShortcut>) {
        let mut overrides: HashMap<String, Vec<KeyboardShortcut>> = all
            .iter()
            .map(|e| (e.id.clone(), self.keymap.get(&e.id).to_vec()))
            .collect();
        overrides.insert(id.to_owned(), keys);
        self.keymap = Arc::new(Keymap::new(all, &overrides));
        self.write_shortcuts(all);
    }

    /// Wartet der Dialog gerade auf eine Taste? Dann reagiert sonst nichts auf Tasten.
    pub(super) fn recording_shortcut(&self) -> bool {
        self.shortcut_editor
            .as_ref()
            .is_some_and(|e| e.recording.is_some())
    }

    /// Kürzel ausführen (nicht während der Aufnahme im Dialog).
    pub(super) fn run_shortcuts(&mut self, ctx: &egui::Context) {
        if self.recording_shortcut() {
            return;
        }
        let typing = ctx.wants_keyboard_input();
        let keymap = self.keymap.clone();
        let mut run = Vec::new();
        for &(k, command) in keymap.bound() {
            if typing && text_field_key(k) {
                continue;
            }
            if ctx.input_mut(|i| i.consume_shortcut(&k)) {
                run.push(command);
            }
        }
        for c in run {
            self.run_command(c);
        }
    }

    pub(super) fn open_shortcut_editor(&mut self) {
        self.shortcut_editor = Some(ShortcutEditor::default());
    }

    pub(super) fn shortcut_window(&mut self, ctx: &egui::Context) {
        if self.shortcut_editor.is_none() {
            return;
        }
        let all = self.shortcut_entries();
        let Some(ed) = &mut self.shortcut_editor else {
            return;
        };

        // Aufnahme: nächste Taste (mit Zusatztasten) übernehmen, Esc bricht ab
        let mut recorded = None;
        if let Some((id, slot)) = ed.recording.clone() {
            let key = ctx.input_mut(|i| {
                let found = i.events.iter().find_map(|ev| match ev {
                    egui::Event::Key {
                        key,
                        pressed: true,
                        modifiers,
                        ..
                    } => Some((*key, *modifiers)),
                    _ => None,
                });
                if found.is_some() {
                    i.events.retain(|ev| !matches!(ev, egui::Event::Key { .. }));
                }
                found
            });
            if let Some((key, mods)) = key {
                ed.recording = None;
                if !(key == Key::Escape && mods.is_none()) {
                    let mut m = Modifiers::NONE;
                    if mods.ctrl || mods.command {
                        m = m | Modifiers::COMMAND;
                    }
                    if mods.shift {
                        m = m | Modifiers::SHIFT;
                    }
                    if mods.alt {
                        m = m | Modifiers::ALT;
                    }
                    recorded = Some((id, slot, KeyboardShortcut::new(m, key)));
                }
            }
        }

        // Wer belegt welches Kürzel? (für Hinweise auf Doppelbelegungen)
        let mut users: HashMap<String, Vec<&str>> = HashMap::new();
        for e in &all {
            for &k in self.keymap.get(&e.id) {
                users.entry(format_shortcut(k)).or_default().push(&e.label);
            }
        }

        let mut open = true;
        let mut change: Option<(String, Vec<KeyboardShortcut>)> = None;
        let (mut reset_all, mut reload, mut open_file) = (false, false, false);
        let keymap = self.keymap.clone();
        egui::Window::new("Keyboard shortcuts")
            .open(&mut open)
            .collapsible(false)
            .default_size([560.0, 520.0])
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut ed.filter)
                            .hint_text("Filter commands or keys…")
                            .desired_width(240.0),
                    );
                    if ui.button("Reset all").clicked() {
                        reset_all = true;
                    }
                    if ui
                        .button("Open file")
                        .on_hover_text("Edit shortcuts.txt in a text editor")
                        .clicked()
                    {
                        open_file = true;
                    }
                    if ui
                        .button("Reload file")
                        .on_hover_text("Read shortcuts.txt again after editing it")
                        .clicked()
                    {
                        reload = true;
                    }
                });
                if let Some(p) = file_path() {
                    ui.weak(p.display().to_string());
                }
                ui.weak("Click a shortcut to change it, then press the new keys (Esc cancels).");
                ui.separator();
                let filter = ed.filter.to_lowercase();
                egui::ScrollArea::vertical().show(ui, |ui| {
                    egui::Grid::new("shortcut_grid")
                        .num_columns(3)
                        .striped(true)
                        .show(ui, |ui| {
                            for e in &all {
                                let keys = keymap.get(&e.id);
                                let text = keymap.text(&e.id).to_lowercase();
                                let hay =
                                    format!("{} {} {}", e.label, e.group, e.id).to_lowercase();
                                if !filter.is_empty()
                                    && !hay.contains(&filter)
                                    && !text.contains(&filter)
                                {
                                    continue;
                                }
                                ui.label(&e.label).on_hover_text(&e.id);
                                ui.horizontal(|ui| {
                                    for (n, &k) in keys.iter().enumerate() {
                                        let waiting =
                                            ed.recording.as_ref() == Some(&(e.id.clone(), Some(n)));
                                        let label = if waiting {
                                            "Press keys…".to_owned()
                                        } else {
                                            format_shortcut(k)
                                        };
                                        let shared =
                                            users.get(&format_shortcut(k)).filter(|u| u.len() > 1);
                                        let mut b = egui::Button::new(label).selected(waiting);
                                        if shared.is_some() {
                                            b = b.stroke(egui::Stroke::new(
                                                1.0_f32,
                                                ui.visuals().warn_fg_color,
                                            ));
                                        }
                                        let mut r = ui.add(b);
                                        if let Some(u) = shared {
                                            r = r.on_hover_text(format!(
                                                "Also used by: {}",
                                                u.iter()
                                                    .filter(|l| **l != e.label)
                                                    .copied()
                                                    .collect::<Vec<_>>()
                                                    .join(", ")
                                            ));
                                        }
                                        if r.clicked() {
                                            ed.recording = Some((e.id.clone(), Some(n)));
                                        }
                                        if ui.small_button("×").on_hover_text("Remove").clicked() {
                                            let mut v = keys.to_vec();
                                            v.remove(n);
                                            change = Some((e.id.clone(), v));
                                        }
                                    }
                                    let adding =
                                        ed.recording.as_ref() == Some(&(e.id.clone(), None));
                                    let add = ui
                                        .add(
                                            egui::Button::new(if adding {
                                                "Press keys…"
                                            } else {
                                                "+"
                                            })
                                            .selected(adding)
                                            .small(),
                                        )
                                        .on_hover_text("Add a shortcut");
                                    if add.clicked() {
                                        ed.recording = Some((e.id.clone(), None));
                                    }
                                });
                                let default = parse_list(&e.default_keys).unwrap_or_default();
                                if keys != default.as_slice() {
                                    if ui
                                        .small_button("Reset")
                                        .on_hover_text(if e.default_keys.is_empty() {
                                            "Default: none".to_owned()
                                        } else {
                                            format!("Default: {}", e.default_keys)
                                        })
                                        .clicked()
                                    {
                                        change = Some((e.id.clone(), default));
                                    }
                                } else {
                                    ui.label("");
                                }
                                ui.end_row();
                            }
                        });
                });
            });

        if let Some((id, slot, k)) = recorded {
            let mut v = keymap.get(&id).to_vec();
            match slot {
                Some(n) if n < v.len() => v[n] = k,
                _ if !v.contains(&k) => v.push(k),
                _ => {}
            }
            change = Some((id, v));
        }
        if !open {
            self.shortcut_editor = None;
        }
        if let Some((id, keys)) = change {
            self.set_binding(&all, &id, keys);
            self.status = "Shortcuts saved to shortcuts.txt".to_owned();
        }
        if reset_all {
            self.keymap = Arc::new(Keymap::new(&all, &HashMap::new()));
            self.write_shortcuts(&all);
            self.status = "All shortcuts reset to their defaults".to_owned();
        }
        if reload {
            self.load_shortcuts();
            if !self.status.starts_with("shortcuts.txt:") {
                self.status = "Shortcuts reloaded from shortcuts.txt".to_owned();
            }
        }
        if open_file {
            if let Some(p) = file_path() {
                if !p.exists() {
                    self.write_shortcuts(&all);
                }
                if let Err(e) = open_in_editor(&p) {
                    self.status = format!("Could not open {}: {e}", p.display());
                }
            }
        }
    }
}

/// Datei mit dem Standardprogramm des Systems öffnen.
fn open_in_editor(path: &std::path::Path) -> std::io::Result<()> {
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = std::process::Command::new("notepad.exe");
        c.arg(path);
        c
    };
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = std::process::Command::new("open");
        c.arg("-t").arg(path);
        c
    };
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let mut cmd = {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(path);
        c
    };
    cmd.spawn().map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> Vec<Entry> {
        entries(&[("Brush".to_owned(), 'B'), ("Move".to_owned(), 'V')])
    }

    #[test]
    fn shortcuts_parse_and_format_round_trip() {
        for text in [
            "Ctrl+S",
            "Ctrl+Shift+S",
            "Alt+Backspace",
            "B",
            "Ctrl+Plus",
            "Backslash",
            "F5",
        ] {
            let k = parse_shortcut(text).unwrap_or_else(|| panic!("{text}"));
            assert_eq!(format_shortcut(k), text);
        }
        assert_eq!(
            format_shortcut(parse_shortcut("ctrl + shift + s").unwrap()),
            "Ctrl+Shift+S"
        );
        assert_eq!(
            format_shortcut(parse_shortcut("Ctrl++").unwrap()),
            "Ctrl+Plus"
        );
        assert_eq!(format_shortcut(parse_shortcut("Del").unwrap()), "Delete");
        assert!(parse_shortcut("Hyper+S").is_none());
        assert!(parse_shortcut("Ctrl+").is_none());
    }

    #[test]
    fn every_command_has_a_unique_id_and_valid_default() {
        let all = all();
        let mut seen = std::collections::HashSet::new();
        for e in &all {
            assert!(!e.id.is_empty() && !e.id.contains(' '), "{}", e.id);
            assert!(seen.insert(e.id.clone()), "duplicate id {}", e.id);
            assert!(
                parse_list(&e.default_keys).is_some(),
                "{}: {}",
                e.id,
                e.default_keys
            );
        }
        let keymap = Keymap::new(&all, &HashMap::new());
        assert_eq!(keymap.text("file.save"), "Ctrl+S");
        assert_eq!(keymap.text("tool.brush"), "B");
        assert_eq!(keymap.text("layer.duplicate_layer"), "Ctrl+J");
        // Genauere Kürzel zuerst
        let first_plain = keymap
            .bound()
            .iter()
            .position(|(k, _)| k.modifiers.is_none());
        let last_shift = keymap.bound().iter().rposition(|(k, _)| k.modifiers.shift);
        assert!(last_shift < first_plain);
    }

    #[test]
    fn the_file_round_trips_and_overrides_defaults() {
        let all = all();
        let default = Keymap::new(&all, &HashMap::new());
        let text = default.to_text(&all);
        let (overrides, warnings) = parse_file(&text, &all);
        assert!(warnings.is_empty(), "{warnings:?}");
        let back = Keymap::new(&all, &overrides);
        for e in &all {
            assert_eq!(back.get(&e.id), default.get(&e.id), "{}", e.id);
        }

        let edited =
            "file.save = Ctrl+Alt+S   # comment\ntool.brush =\nnope = X\nfile.open = Ctrl+Hyper\n";
        let (overrides, warnings) = parse_file(edited, &all);
        let k = Keymap::new(&all, &overrides);
        assert_eq!(k.text("file.save"), "Ctrl+Alt+S");
        assert_eq!(k.text("tool.brush"), "", "empty = no shortcut");
        assert_eq!(
            k.text("file.open"),
            "Ctrl+O",
            "unreadable line keeps the default"
        );
        assert_eq!(warnings.len(), 2);
    }
}
