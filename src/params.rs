//! Deklarative Einstellungen für Effekte und Generatoren.
//!
//! Ein Effekt beschreibt nur, *welche* Einstellungen er hat ([`Param`]); die Oberfläche
//! ([`params_ui`]), das Speichern im Projekt und der Render-Cache (über [`Values::hash_into`])
//! ergeben sich daraus automatisch.

use std::collections::BTreeMap;
use std::hash::Hasher;

use eframe::egui;
use serde::{Deserialize, Serialize};

use crate::curves::{Curves, Gradient};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Value {
    Num(f32),
    Choice(usize),
    Bool(bool),
    /// sRGB 0..1
    Color([f32; 4]),
    /// Gradationskurven (RGB, Rot, Grün, Blau).
    Curves(Curves),
    /// Farbverlauf mit Stopps.
    Gradient(Gradient),
    /// Pfad einer Datei (z. B. eine LUT); leer = keine.
    Path(String),
}

impl Value {
    fn hash_into(&self, h: &mut impl Hasher) {
        let points = |h: &mut dyn Hasher, pts: &[[f32; 2]]| {
            h.write_usize(pts.len());
            pts.iter().flatten().for_each(|v| h.write_u32(v.to_bits()));
        };
        match self {
            Value::Curves(c) => {
                h.write_u8(4);
                for i in 0..4 {
                    points(h, &c.channel(i).0);
                }
            }
            Value::Gradient(g) => {
                h.write_u8(5);
                h.write_usize(g.0.len());
                for s in &g.0 {
                    h.write_u32(s.pos.to_bits());
                    s.color.iter().for_each(|v| h.write_u32(v.to_bits()));
                }
            }
            &Value::Num(v) => {
                h.write_u8(0);
                h.write_u32(v.to_bits());
            }
            &Value::Choice(i) => {
                h.write_u8(1);
                h.write_usize(i);
            }
            &Value::Bool(b) => {
                h.write_u8(2);
                h.write_u8(b as u8);
            }
            &Value::Color(c) => {
                h.write_u8(3);
                c.iter().for_each(|v| h.write_u32(v.to_bits()));
            }
            Value::Path(p) => {
                h.write_u8(6);
                h.write(p.as_bytes());
                // Geänderte Datei → neu rendern
                let modified = std::fs::metadata(p).and_then(|m| m.modified()).ok();
                std::hash::Hash::hash(&modified, h);
            }
        }
    }

    fn same_kind(&self, other: &Value) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other)
    }
}

pub enum Kind {
    Slider {
        min: f32,
        max: f32,
        decimals: usize,
        unit: &'static str,
        logarithmic: bool,
    },
    Choice(&'static [&'static str]),
    Toggle,
    Color,
    /// Kurveneditor.
    Curves,
    /// Verlaufseditor.
    Gradient,
    /// Datei wählen: Name im Dialog und Endungen.
    File {
        filter: &'static str,
        extensions: &'static [&'static str],
    },
}

pub struct Param {
    pub key: &'static str,
    pub label: &'static str,
    pub kind: Kind,
    pub default: Value,
    pub tip: Option<&'static str>,
    /// Nur sichtbar, wenn die Auswahl `.0` einen der Werte `.1` hat.
    pub shown: Option<(&'static str, &'static [usize])>,
}

impl Param {
    pub fn slider(
        key: &'static str,
        label: &'static str,
        min: f32,
        max: f32,
        default: f32,
    ) -> Self {
        Self {
            key,
            label,
            kind: Kind::Slider {
                min,
                max,
                decimals: 0,
                unit: "",
                logarithmic: false,
            },
            default: Value::Num(default),
            tip: None,
            shown: None,
        }
    }

    pub fn choice(
        key: &'static str,
        label: &'static str,
        options: &'static [&'static str],
        default: usize,
    ) -> Self {
        Self {
            key,
            label,
            kind: Kind::Choice(options),
            default: Value::Choice(default),
            tip: None,
            shown: None,
        }
    }

    pub fn toggle(key: &'static str, label: &'static str, default: bool) -> Self {
        Self {
            key,
            label,
            kind: Kind::Toggle,
            default: Value::Bool(default),
            tip: None,
            shown: None,
        }
    }

    pub fn color(key: &'static str, label: &'static str, default: [f32; 4]) -> Self {
        Self {
            key,
            label,
            kind: Kind::Color,
            default: Value::Color(default),
            tip: None,
            shown: None,
        }
    }

    pub fn curves(key: &'static str, label: &'static str) -> Self {
        Self {
            key,
            label,
            kind: Kind::Curves,
            default: Value::Curves(Curves::default()),
            tip: None,
            shown: None,
        }
    }

    pub fn gradient(key: &'static str, label: &'static str, default: Gradient) -> Self {
        Self {
            key,
            label,
            kind: Kind::Gradient,
            default: Value::Gradient(default),
            tip: None,
            shown: None,
        }
    }

    pub fn file(
        key: &'static str,
        label: &'static str,
        filter: &'static str,
        extensions: &'static [&'static str],
    ) -> Self {
        Self {
            key,
            label,
            kind: Kind::File { filter, extensions },
            default: Value::Path(String::new()),
            tip: None,
            shown: None,
        }
    }

    /// Nachkommastellen eines Schiebereglers.
    pub fn decimals(mut self, n: usize) -> Self {
        if let Kind::Slider { decimals, .. } = &mut self.kind {
            *decimals = n;
        }
        self
    }

    pub fn unit(mut self, u: &'static str) -> Self {
        if let Kind::Slider { unit, .. } = &mut self.kind {
            *unit = u;
        }
        self
    }

    pub fn logarithmic(mut self) -> Self {
        if let Kind::Slider { logarithmic, .. } = &mut self.kind {
            *logarithmic = true;
        }
        self
    }

    pub fn tip(mut self, t: &'static str) -> Self {
        self.tip = Some(t);
        self
    }

    /// Nur zeigen, solange die Auswahl `key` einen der Werte `options` hat.
    pub fn shown_when(mut self, key: &'static str, options: &'static [usize]) -> Self {
        self.shown = Some((key, options));
        self
    }

    /// Derselbe Regler unter einem anderen Schlüssel.
    pub fn rekey(mut self, key: &'static str) -> Self {
        self.key = key;
        self
    }
}

/// Die eingestellten Werte einer Ebene, nach Schlüssel.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Values(BTreeMap<String, Value>);

impl Values {
    pub fn defaults(params: &[Param]) -> Self {
        Self(
            params
                .iter()
                .map(|p| (p.key.to_owned(), p.default.clone()))
                .collect(),
        )
    }

    /// Nach dem Laden: fehlende Werte ergänzen, unbekannte und falsch typisierte verwerfen.
    pub fn normalized(mut self, params: &[Param]) -> Self {
        let mut out = Self::defaults(params);
        for (k, v) in out.0.iter_mut() {
            if let Some(loaded) = self.0.remove(k) {
                if loaded.same_kind(v) {
                    *v = loaded;
                }
            }
        }
        out
    }

    pub fn value(&self, key: &str) -> &Value {
        self.get(key)
    }

    fn get(&self, key: &str) -> &Value {
        self.0
            .get(key)
            .unwrap_or_else(|| panic!("Unknown setting {key}"))
    }

    pub fn curves(&self, key: &str) -> &Curves {
        match self.get(key) {
            Value::Curves(c) => c,
            other => panic!("{key} is not a curve: {other:?}"),
        }
    }

    pub fn gradient(&self, key: &str) -> &Gradient {
        match self.get(key) {
            Value::Gradient(g) => g,
            other => panic!("{key} is not a gradient: {other:?}"),
        }
    }

    pub fn num(&self, key: &str) -> f32 {
        match self.get(key) {
            Value::Num(v) => *v,
            other => panic!("{key} is not a number: {other:?}"),
        }
    }

    pub fn choice(&self, key: &str) -> usize {
        match self.get(key) {
            Value::Choice(v) => *v,
            other => panic!("{key} is not a choice: {other:?}"),
        }
    }

    pub fn bool(&self, key: &str) -> bool {
        match self.get(key) {
            Value::Bool(v) => *v,
            other => panic!("{key} is not a toggle: {other:?}"),
        }
    }

    pub fn color(&self, key: &str) -> [f32; 4] {
        match self.get(key) {
            Value::Color(v) => *v,
            other => panic!("{key} is not a color: {other:?}"),
        }
    }

    pub fn path(&self, key: &str) -> &str {
        match self.get(key) {
            Value::Path(p) => p,
            other => panic!("{key} is not a file: {other:?}"),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))] // für Code, der Werte setzt (Tests, Presets)
    pub fn set(&mut self, key: &str, value: Value) {
        self.0.insert(key.to_owned(), value);
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        for (k, v) in &self.0 {
            h.write(k.as_bytes());
            v.hash_into(h);
        }
    }
}

/// Zeichnet die Einstellungen als Tabelle. Rückgabe: wurde etwas geändert?
pub fn params_ui(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash,
    params: &[Param],
    values: &mut Values,
) -> bool {
    let mut changed = false;
    egui::Grid::new(("params", id))
        .num_columns(2)
        .spacing([8.0, 6.0])
        .show(ui, |ui| {
            for p in params {
                if let Some((key, options)) = p.shown {
                    if !options.contains(&values.choice(key)) {
                        continue;
                    }
                }
                let label = ui.label(p.label);
                if let Some(tip) = p.tip {
                    label.on_hover_text(tip);
                }
                let Some(value) = values.0.get_mut(p.key) else {
                    ui.end_row();
                    continue;
                };
                let response = match (&p.kind, value) {
                    (
                        Kind::Slider {
                            min,
                            max,
                            decimals,
                            unit,
                            logarithmic,
                        },
                        Value::Num(v),
                    ) => ui.add(
                        egui::Slider::new(v, *min..=*max)
                            .fixed_decimals(*decimals)
                            .suffix(*unit)
                            .logarithmic(*logarithmic),
                    ),
                    (Kind::Choice(options), Value::Choice(i)) => {
                        let mut r = egui::ComboBox::from_id_salt(p.key)
                            .selected_text(options.get(*i).copied().unwrap_or("?"))
                            .show_ui(ui, |ui| {
                                let mut picked = false;
                                for (n, name) in options.iter().enumerate() {
                                    picked |= ui.selectable_value(i, n, *name).changed();
                                }
                                picked
                            });
                        if r.inner == Some(true) {
                            r.response.mark_changed();
                        }
                        r.response
                    }
                    (Kind::Toggle, Value::Bool(b)) => ui.checkbox(b, ""),
                    (Kind::Color, Value::Color(c)) => color_button(ui, c),
                    (Kind::Curves, Value::Curves(c)) => {
                        crate::editors::curves_editor(ui, (p.key, ui.id()), c)
                    }
                    (Kind::Gradient, Value::Gradient(g)) => {
                        crate::editors::gradient_editor(ui, (p.key, ui.id()), g)
                    }
                    (Kind::File { filter, extensions }, Value::Path(path)) => {
                        file_picker(ui, path, filter, extensions)
                    }
                    _ => ui.label("(invalid)"),
                };
                changed |= response.changed();
                ui.end_row();
            }
        });
    changed
}

/// Datei wählen (Knopf mit dem Dateinamen) und wieder entfernen (×).
fn file_picker(
    ui: &mut egui::Ui,
    path: &mut String,
    filter: &str,
    extensions: &[&str],
) -> egui::Response {
    ui.horizontal(|ui| {
        let name = std::path::Path::new(path.as_str())
            .file_name()
            .map(|n| n.to_string_lossy().into_owned());
        let missing = !path.is_empty() && !std::path::Path::new(path.as_str()).exists();
        let text = match &name {
            Some(n) if missing => {
                egui::RichText::new(format!("{n} (missing)")).color(ui.visuals().warn_fg_color)
            }
            Some(n) => egui::RichText::new(n.as_str()),
            None => egui::RichText::new("Choose…"),
        };
        let tip = if path.is_empty() {
            "No file chosen".to_owned()
        } else {
            path.clone()
        };
        let mut r = ui.button(text).on_hover_text(tip);
        if r.clicked() {
            if let Some(file) = rfd::FileDialog::new()
                .add_filter(filter, extensions)
                .pick_file()
            {
                *path = file.display().to_string();
                r.mark_changed();
            }
        }
        if !path.is_empty() && ui.small_button("×").on_hover_text("Remove").clicked() {
            path.clear();
            r.mark_changed();
        }
        r
    })
    .inner
}

/// Farbwähler für eine sRGB-Farbe (0..1).
pub fn color_button(ui: &mut egui::Ui, c: &mut [f32; 4]) -> egui::Response {
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let [r, g, b, a] = c.map(to_u8);
    let mut color = egui::Color32::from_rgba_unmultiplied(r, g, b, a);
    let response = egui::color_picker::color_edit_button_srgba(
        ui,
        &mut color,
        egui::color_picker::Alpha::OnlyBlend,
    );
    if response.changed() {
        *c = color.to_srgba_unmultiplied().map(|v| v as f32 / 255.0);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::DefaultHasher;

    fn params() -> Vec<Param> {
        vec![
            Param::slider("a", "A", 0.0, 10.0, 5.0),
            Param::toggle("b", "B", true),
            Param::color("c", "C", [1.0; 4]),
        ]
    }

    #[test]
    fn normalize_fills_and_drops() {
        let mut loaded = Values::default();
        loaded.set("a", Value::Num(2.0));
        loaded.set("b", Value::Num(1.0)); // falscher Typ → Standard
        loaded.set("zzz", Value::Bool(false)); // unbekannt → weg
        let v = loaded.normalized(&params());
        assert_eq!(v.num("a"), 2.0);
        assert!(v.bool("b"));
        assert_eq!(v.color("c"), [1.0; 4]);
        assert_eq!(v.0.len(), 3);
    }

    #[test]
    fn hash_changes_with_values() {
        let hash = |v: &Values| {
            let mut h = DefaultHasher::new();
            v.hash_into(&mut h);
            h.finish()
        };
        let a = Values::defaults(&params());
        let mut b = a.clone();
        assert_eq!(hash(&a), hash(&b));
        b.set("a", Value::Num(5.5));
        assert_ne!(hash(&a), hash(&b));
    }
}
