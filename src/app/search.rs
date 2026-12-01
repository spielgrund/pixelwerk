//! Schnellsuche (Strg+F): Befehle, Werkzeuge, Effekte und Generatoren per Name finden und
//! mit Enter ausführen.

use eframe::egui::{self, Key};

use super::{EditorApp, LayerAction, MaskAction, CONTAINER_DEPTHS};
use crate::effects::{self, Transform};
use crate::generators;
use crate::raster::BitDepth;
use crate::selection::Modify;

/// Was ein Treffer tut.
#[derive(Clone, Copy)]
pub(super) enum Command {
    Layer(LayerAction),
    Tool(usize),
    New,
    Open,
    Save,
    SaveAs,
    Export,
    Undo,
    Redo,
    ImageSize,
    CanvasSize,
    CropToSelection,
    FreeTransform,
    CanvasTransform(&'static Transform),
    Mode(BitDepth),
    SelectAll,
    Deselect,
    InverseSelection,
    Modify(Modify),
    Copy,
    Paste,
    FitView,
    ActualSize,
    MaskOverlay,
    Performance,
}

pub(super) struct Entry {
    pub label: String,
    /// Gruppe, rechts angezeigt („Effect“, „Tool“ …).
    pub group: &'static str,
    /// Weitere Suchwörter.
    pub keywords: &'static str,
    pub shortcut: &'static str,
    pub command: Command,
}

#[derive(Default)]
pub(super) struct QuickSearch {
    pub query: String,
    pub selected: usize,
}

fn entry(group: &'static str, label: impl Into<String>, command: Command) -> Entry {
    Entry {
        label: label.into(),
        group,
        keywords: "",
        shortcut: "",
        command,
    }
}

impl Entry {
    fn keys(mut self, k: &'static str) -> Self {
        self.keywords = k;
        self
    }
    fn short(mut self, s: &'static str) -> Self {
        self.shortcut = s;
        self
    }
}

/// Alles, was sich suchen lässt.
pub(super) fn entries(tools: &[(String, char)]) -> Vec<Entry> {
    use Command as C;
    let mut v = vec![
        entry("File", "New image…", C::New).short("Ctrl+N"),
        entry("File", "Open…", C::Open).short("Ctrl+O"),
        entry("File", "Save", C::Save).short("Ctrl+S"),
        entry("File", "Save as…", C::SaveAs).short("Ctrl+Shift+S"),
        entry("File", "Export…", C::Export)
            .keys("png jpeg exr")
            .short("Ctrl+E"),
        entry("Edit", "Undo", C::Undo).short("Ctrl+Z"),
        entry("Edit", "Redo", C::Redo).short("Ctrl+Y"),
        entry("Edit", "Copy", C::Copy)
            .keys("clipboard")
            .short("Ctrl+C"),
        entry("Edit", "Paste", C::Paste)
            .keys("clipboard")
            .short("Ctrl+V"),
        entry("Edit", "Free transform", C::FreeTransform)
            .keys("move scale rotate resize layer")
            .short("Ctrl+T"),
        entry("Image", "Image size…", C::ImageSize).keys("resize scale resample"),
        entry("Image", "Canvas size…", C::CanvasSize).keys("resize expand border"),
        entry("Image", "Crop to selection", C::CropToSelection).keys("trim cut"),
        entry("Select", "Select all", C::SelectAll).short("Ctrl+A"),
        entry("Select", "Deselect", C::Deselect).short("Ctrl+D"),
        entry("Select", "Inverse selection", C::InverseSelection)
            .keys("invert")
            .short("Ctrl+Shift+I"),
        entry("View", "Fit on screen", C::FitView)
            .keys("zoom")
            .short("Ctrl+0"),
        entry("View", "Actual pixels (100 %)", C::ActualSize)
            .keys("zoom")
            .short("Ctrl+1"),
        entry("View", "Red mask overlay", C::MaskOverlay).short("\\"),
        entry("Settings", "Performance…", C::Performance).keys("threads cores priority"),
        entry(
            "Layer",
            "New pixel layer",
            C::Layer(LayerAction::AddPixelLayer),
        )
        .keys("add empty")
        .short("Ctrl+Shift+N"),
        entry(
            "Layer",
            "New vector layer",
            C::Layer(LayerAction::AddVectorLayer),
        )
        .keys("add path shape"),
        entry(
            "Layer",
            "Add image as layer…",
            C::Layer(LayerAction::AddImage),
        )
        .keys("import place")
        .short("Ctrl+I"),
        entry("Layer", "Duplicate layer", C::Layer(LayerAction::Duplicate)).short("Ctrl+J"),
        entry("Layer", "Delete layer", C::Layer(LayerAction::Delete)).keys("remove"),
        entry("Layer", "Flatten image", C::Layer(LayerAction::Flatten)).keys("merge reduce"),
        entry("Layer", "Ungroup container", C::Layer(LayerAction::Ungroup)).short("Ctrl+Shift+G"),
        entry("Layer", "Move to passes", C::Layer(LayerAction::ToPasses)),
        entry(
            "Layer",
            "Move back to layers",
            C::Layer(LayerAction::FromPasses),
        ),
        entry(
            "Layer",
            "Selection from vector paths",
            C::Layer(LayerAction::VectorToSelection),
        )
        .short("Ctrl+Enter"),
        entry(
            "Select",
            "Selection from layer transparency",
            C::Layer(LayerAction::AlphaToSelection),
        )
        .keys("alpha pixels opacity load"),
        entry(
            "Mask",
            "Add mask",
            C::Layer(LayerAction::Mask(MaskAction::Add { hide: false })),
        )
        .keys("layer mask reveal"),
        entry(
            "Mask",
            "Add hiding mask",
            C::Layer(LayerAction::Mask(MaskAction::Add { hide: true })),
        )
        .keys("layer mask hide black"),
        entry(
            "Mask",
            "Invert mask",
            C::Layer(LayerAction::Mask(MaskAction::Invert)),
        ),
        entry(
            "Mask",
            "Apply mask",
            C::Layer(LayerAction::Mask(MaskAction::Apply)),
        ),
        entry(
            "Mask",
            "Delete mask",
            C::Layer(LayerAction::Mask(MaskAction::Delete)),
        ),
        entry(
            "Mask",
            "Selection from mask",
            C::Layer(LayerAction::Mask(MaskAction::ToSelection)),
        )
        .keys("load"),
    ];
    for depth in CONTAINER_DEPTHS {
        let name = crate::layers::container_name(depth);
        v.push(
            entry(
                "Layer",
                format!("New {}", name.to_lowercase()),
                C::Layer(LayerAction::AddContainer(depth)),
            )
            .keys("group container"),
        );
        v.push(
            entry(
                "Layer",
                format!("Group into {}", name.to_lowercase()),
                C::Layer(LayerAction::GroupInto(depth)),
            )
            .keys("container"),
        );
    }
    for t in effects::TRANSFORMS {
        v.push(entry("Image", t.label, C::CanvasTransform(t)).keys("canvas"));
    }
    for depth in BitDepth::ALL {
        v.push(
            entry(
                "Image",
                format!("Mode: {} per channel", depth.label()),
                C::Mode(depth),
            )
            .keys("bit depth"),
        );
    }
    for m in Modify::ALL {
        v.push(entry(
            "Select",
            format!("Modify selection: {}", m.label()),
            C::Modify(m),
        ));
    }
    for &e in effects::EFFECTS {
        v.push(entry("Effect", e.name(), C::Layer(LayerAction::AddEffect(e))).keys("filter"));
        v.push(
            entry(
                "Adjustment",
                format!("{} (adjustment)", e.name()),
                C::Layer(LayerAction::AddAdjustment(e)),
            )
            .keys("adjustment layer"),
        );
    }
    for &g in generators::GENERATORS {
        v.push(
            entry(
                "Generator",
                g.name(),
                C::Layer(LayerAction::AddGenerator(g)),
            )
            .keys("fill create"),
        );
    }
    for (i, (name, _)) in tools.iter().enumerate() {
        v.push(entry("Tool", name.clone(), C::Tool(i)).keys("tool"));
    }
    v
}

/// Punkte für einen Treffer – `None`, wenn nicht jedes Suchwort vorkommt.
pub(super) fn score(e: &Entry, query: &str) -> Option<i32> {
    let label = e.label.to_lowercase();
    let hay = format!("{label} {} {}", e.keywords, e.group.to_lowercase());
    let mut score = 0;
    for word in query.to_lowercase().split_whitespace() {
        if !hay.contains(word) {
            return None;
        }
        score += if label.starts_with(word) {
            30
        } else if label
            .split(|c: char| !c.is_alphanumeric())
            .any(|w| w.starts_with(word))
        {
            20
        } else if label.contains(word) {
            10
        } else {
            3
        };
    }
    // Kürzere Namen zuerst, wenn sonst gleich
    Some(score * 100 - label.len() as i32)
}

impl EditorApp {
    pub(super) fn open_quick_search(&mut self) {
        self.quick_search = Some(QuickSearch::default());
    }

    pub(super) fn quick_search_window(&mut self, ctx: &egui::Context) {
        let Some(qs) = &mut self.quick_search else {
            return;
        };
        let tools: Vec<(String, char)> = self
            .tools
            .iter()
            .map(|t| (t.name().to_owned(), t.key()))
            .collect();
        let all = entries(&tools);
        let mut hits: Vec<(i32, &Entry)> = all
            .iter()
            .filter_map(|e| score(e, &qs.query).map(|s| (s, e)))
            .collect();
        if !qs.query.trim().is_empty() {
            hits.sort_by_key(|h| std::cmp::Reverse(h.0));
        }
        hits.truncate(14);

        let (down, up, enter, esc) = ctx.input_mut(|i| {
            (
                i.consume_key(egui::Modifiers::NONE, Key::ArrowDown),
                i.consume_key(egui::Modifiers::NONE, Key::ArrowUp),
                i.consume_key(egui::Modifiers::NONE, Key::Enter),
                i.consume_key(egui::Modifiers::NONE, Key::Escape),
            )
        });
        if down {
            qs.selected = (qs.selected + 1).min(hits.len().saturating_sub(1));
        }
        if up {
            qs.selected = qs.selected.saturating_sub(1);
        }
        let mut run = enter
            .then(|| hits.get(qs.selected).map(|(_, e)| e.command))
            .flatten();
        let mut close = esc;

        egui::Window::new("Quick search")
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .fixed_size([420.0, 0.0])
            .anchor(egui::Align2::CENTER_TOP, [0.0, 60.0])
            .show(ctx, |ui| {
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut qs.query)
                        .hint_text("Search commands, tools, effects…")
                        .desired_width(f32::INFINITY),
                );
                edit.request_focus();
                if edit.changed() {
                    qs.selected = 0;
                }
                ui.separator();
                if hits.is_empty() {
                    ui.weak("Nothing found");
                }
                for (i, (_, e)) in hits.iter().enumerate() {
                    let r = ui.add(
                        egui::Button::new(&e.label)
                            .selected(i == qs.selected)
                            .shortcut_text(if e.shortcut.is_empty() {
                                e.group.to_owned()
                            } else {
                                format!("{}   {}", e.shortcut, e.group)
                            })
                            .min_size(egui::vec2(ui.available_width(), 22.0)),
                    );
                    if r.hovered() {
                        qs.selected = i;
                    }
                    if r.clicked() {
                        run = Some(e.command);
                    }
                }
            });
        // Klick daneben schließt
        if ctx.input(|i| i.pointer.any_pressed()) && !ctx.is_pointer_over_area() {
            close = true;
        }
        if run.is_some() || close {
            self.quick_search = None;
        }
        if let Some(c) = run {
            self.run_command(c);
        }
    }

    pub(super) fn run_command(&mut self, c: Command) {
        use Command as C;
        match c {
            C::Layer(a) => self.run_action(a),
            C::Tool(i) => self.active_tool = i,
            C::New => self.open_new_dialog(),
            C::Open => self.open_dialog(),
            C::Save => self.save_project(false),
            C::SaveAs => self.save_project(true),
            C::Export => self.export(),
            C::Undo => self.undo(),
            C::Redo => self.redo(),
            C::ImageSize => self.open_image_size(),
            C::CanvasSize => self.open_canvas_size(),
            C::CropToSelection => self.crop_to_selection(),
            C::FreeTransform => self.start_free_transform(),
            C::CanvasTransform(t) => self.transform(t),
            C::Mode(d) => self.set_depth(d),
            C::SelectAll => self.select_all(),
            C::Deselect => self.deselect(),
            C::InverseSelection => self.inverse_selection(),
            C::Modify(m) => self.modify_selection(m),
            C::Copy => self.copy(),
            C::Paste => self.paste(),
            C::FitView => self.canvas.request_fit(),
            C::ActualSize => self.canvas.set_zoom(1.0),
            C::MaskOverlay => self.show_mask_overlay = !self.show_mask_overlay,
            C::Performance => self.performance_dialog = Some(self.performance),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_finds_by_words_and_keywords() {
        let all = entries(&[("Brush".to_owned(), 'B')]);
        let best = |q: &str| {
            all.iter()
                .filter_map(|e| score(e, q).map(|s| (s, e)))
                .max_by_key(|(s, _)| *s)
                .map(|(_, e)| e.label.clone())
        };
        assert_eq!(best("image si").as_deref(), Some("Image size…"));
        assert_eq!(best("blur").as_deref(), Some("Blur"));
        assert_eq!(best("resample").as_deref(), Some("Image size…"));
        assert_eq!(best("bru").as_deref(), Some("Brush"));
        assert!(best("xyzzy").is_none());
    }
}
