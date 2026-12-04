//! Hauptanwendung: Menüs, Werkzeuge, Ebenenpanel, Statusleiste, Dialoge.

mod ai;
mod clipboard;
mod frame;
mod search;
mod shortcuts;
mod svg;
mod tabs;
mod unsaved;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use eframe::egui::{self, Key, KeyboardShortcut, Modifiers};
use image::RgbaImage;

use crate::blend::BlendMode;
use crate::canvas::{Canvas, CanvasEvents, CanvasView, Overlay, VectorOverlay, ZOOM_STEPS};
use crate::document::{Document, Target};
use crate::effects::{self, Effect};
use crate::export::{self, ExportOptions};
use crate::generators::{self, Generator};
use crate::geometry;
use crate::layers::{self, DropAt, Layer, LayerId, LayerKind, StackState};
use crate::mask::{self, Channel, Mask, PassLink};
use crate::params::{self, params_ui};
use crate::project;
use crate::raster::{BitDepth, Raster, Region, ViewTransform};
use crate::render::{Delta, Performance, RenderWorker, Renderer};
use crate::selection::{self, gray_of, Combine, Edit, Modify};
use crate::text::{Align, TextLayer};
use crate::tools::{self, Opt, Point, Tool, ToolResult, ToolState, VectorKey};
use crate::vector::VectorShape;

use clipboard::{Clip, SystemClipboard};
use frame::{BoundsCache, CanvasSizeDialog, CropSession, ImageSizeDialog, TransformSession};
use search::QuickSearch;
use shortcuts::{Keymap, ShortcutEditor};
use svg::SvgDialog;
use unsaved::Pending;

/// Was mit dem Ebenenstapel passieren soll (aus Menüs, Panel oder Tastatur).
#[derive(Clone, Copy)]
enum LayerAction {
    AddImage,
    /// Neue leere (transparente) Bildebene zum Malen.
    AddPixelLayer,
    /// Neue leere Vektorebene (Pfade mit dem Zeichenstift).
    AddVectorLayer,
    /// Neue Textebene.
    AddTextLayer,
    /// Auswahl aus den Pfaden der gewählten Vektorebene.
    VectorToSelection,
    /// Neue Vektorebene mit dem Umriss der Auswahl als Pfad.
    SelectionToVector,
    /// Auswahl aus der Deckkraft (Transparenz) der gewählten Ebene.
    AlphaToSelection,
    /// Gewählte Bild- oder Vektorebene in die Passes.
    ToPasses,
    /// Gewählten Pass zurück zu den Ebenen.
    FromPasses,
    /// Generator- oder Vektorebene in Pixel umwandeln.
    Rasterize(LayerId),
    AddGenerator(&'static dyn Generator),
    AddEffect(&'static dyn Effect),
    AddAdjustment(&'static dyn Effect),
    /// Leerer Container; `None`: normale Gruppe (Bit-Tiefe wie darüber).
    AddContainer(Option<BitDepth>),
    /// Gewählte Ebene (samt Effekten) in einen Container packen.
    GroupInto(Option<BitDepth>),
    Ungroup,
    SetContainerDepth(LayerId, Option<BitDepth>),
    Mask(MaskAction),
    Duplicate,
    Delete,
    Move {
        up: bool,
    },
    Flatten,
}

/// Was mit der Maske der gewählten Ebene passieren soll.
#[derive(Clone, Copy)]
enum MaskAction {
    /// Neue Maske: weiß (bzw. aus der Auswahl) oder mit `hide` schwarz (Auswahl verborgen).
    Add {
        hide: bool,
    },
    Delete,
    /// Schwarz und Weiß tauschen.
    Invert,
    /// In die Transparenz der Bildebene übernehmen und die Maske entfernen.
    Apply,
    /// Auswahl aus der Maske laden (wie Strg+Klick in Photoshop).
    ToSelection,
    Copy,
    Paste,
}

/// Was mit den ausgewählten Pixeln der gewählten Ebene (oder ihrer Maske) passiert.
#[derive(Clone, Copy)]
enum SelectionEdit {
    /// Entf: transparent machen (auf einer Maske: Hintergrundfarbe).
    Clear,
    /// Alt+Rücktaste
    FillForeground,
    /// Strg+Rücktaste
    FillBackground,
}

/// Maskeneinstellungen, die zur App gehören (nicht zur Ebene).
struct MaskUi<'a> {
    /// Malen auf die Maske statt auf die Pixel.
    target: &'a mut bool,
    /// Rote Anzeige der Maske.
    overlay: &'a mut bool,
    has_clipboard: bool,
    has_selection: bool,
    /// Passes, auf die eine Maske verlinken kann: (Id, Name).
    passes: Vec<(LayerId, String)>,
}

/// Bit-Tiefen eines Containers zur Auswahl.
const CONTAINER_DEPTHS: [Option<BitDepth>; 4] = [
    None,
    Some(BitDepth::U8),
    Some(BitDepth::U16),
    Some(BitDepth::F32),
];

fn container_depth_label(depth: Option<BitDepth>) -> &'static str {
    match depth {
        None => "Group (same depth)",
        Some(d) => d.label(),
    }
}

/// Longest layer name shown in the layer list; longer names end in "…" (full name on hover).
const MAX_NAME_CHARS: usize = 28;

fn short_name(name: &str) -> String {
    if name.chars().count() <= MAX_NAME_CHARS {
        return name.to_owned();
    }
    let cut: String = name.chars().take(MAX_NAME_CHARS - 1).collect();
    format!("{}…", cut.trim_end())
}

/// Settings that survive a restart (stored by eframe).
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Settings {
    ui_brightness: f32,
    view: ViewTransform,
    performance: Performance,
    /// Zuletzt geöffnete oder gespeicherte Dateien, neueste zuerst.
    #[serde(default)]
    recent: Vec<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            ui_brightness: DEFAULT_UI_BRIGHTNESS,
            view: ViewTransform::default(),
            performance: Performance::default(),
            recent: Vec::new(),
        }
    }
}

/// So viele Einträge hat „Open recent“.
const MAX_RECENT: usize = 12;

/// Interface brightness in percent (0 = black, 100 = white). Default: dark grey.
const DEFAULT_UI_BRIGHTNESS: f32 = 20.0;

/// Export settings asked after picking the file.
struct ExportDialog {
    path: PathBuf,
    depths: &'static [BitDepth],
    depth: BitDepth,
    dither: bool,
    /// 32-bit → 8/16-bit: bake exposure and view transform in.
    bake_view: bool,
    /// JPEG/AVIF quality (`None`: the format has none).
    quality: Option<u8>,
}

/// Why the selected layer can't be painted on.
enum PaintBlock {
    NoLayer,
    Hidden,
    /// Generator or vector layer – can be converted to pixels.
    Convertible(LayerId),
    NotImage,
    Container,
}

struct NewImageDialog {
    width: u32,
    height: u32,
    depth: BitDepth,
    /// 0 = Weiß, 1 = Transparent, 2.. = Generator
    background: usize,
}

/// Die Bildschirm-Version (immer 8-Bit-sRGB) des gerenderten Bildes.
struct Display {
    source: Option<(usize, u32, ViewTransform)>,
    image: RgbaImage,
    revision: u64,
    /// Last update only touched this area; `u64` is the revision before it.
    partial: Option<(u64, Region)>,
}

/// Die rote Masken-Anzeige (8 Bit RGBA, Rot mit Deckkraft dort, wo die Maske verbirgt).
struct MaskDisplay {
    /// Ausgewertete Maske, aus der das Bild stammt.
    source: Option<usize>,
    image: RgbaImage,
    revision: u64,
    partial: Option<(u64, Region)>,
}

/// Ein fertig gerendertes Bild und welcher Stand es ist.
struct Composite {
    image: Arc<Raster>,
    /// Ausgewertete Maske der Ebene `mask_for` (rote Anzeige).
    mask: Option<(Arc<Raster>, Option<Delta>)>,
    mask_for: Option<LayerId>,
    /// Difference to the previous result (only a region was rendered).
    delta: Option<Delta>,
    serial: u64,
    revision: u64,
}

pub struct EditorApp {
    /// Das aktive Dokument (die anderen Tabs liegen in `tabs`).
    doc: Option<Document>,
    /// Kennung des aktiven Dokuments, damit Revisionen verschiedener Dokumente nicht
    /// verwechselt werden.
    serial: u64,
    /// Zuletzt vergebene Kennung.
    next_serial: u64,
    /// Die nicht aktiven Dokumente in Anzeigereihenfolge.
    tabs: Vec<tabs::Tab>,
    /// Stelle des aktiven Dokuments in der Tableiste.
    active_tab: usize,
    /// Kennung des leeren Startbilds: Solange es unberührt ist, ersetzt es das nächste
    /// geöffnete Dokument, statt einen Tab zu belegen.
    startup_blank: Option<u64>,
    canvas: Canvas,

    worker: RenderWorker,
    /// Auftrags-Id → (Dokument, Revision)
    /// Auftrags-Id → (Dokument, Revision, Ebene mit Masken-Anzeige)
    jobs: HashMap<u64, (u64, u64, Option<LayerId>)>,
    /// Zuletzt beauftragt: (Dokument, Revision, Masken-Anzeige, allein gezeigter Pass).
    submitted: Option<(u64, u64, Option<LayerId>, Option<LayerId>)>,
    composite: Option<Composite>,
    render_ms: f32,
    performance: Performance,
    performance_dialog: Option<Performance>,

    display: Display,
    /// Belichtung der Anzeige in Blendenstufen (nur 32 Bit).
    exposure: f32,
    /// Wie 32-Bit-Werte angezeigt werden (nur Anzeige).
    view: ViewTransform,
    /// Helligkeit der Oberfläche in Prozent.
    ui_brightness: f32,
    applied_brightness: Option<f32>,

    tools: Vec<Box<dyn Tool>>,
    active_tool: usize,
    tool_state: ToolState,
    painting: bool,
    /// Malen auf die Maske der gewählten Ebene (Klick auf ◑).
    mask_target: bool,
    /// Rote Anzeige der Maske beim Malen darauf (\).
    show_mask_overlay: bool,
    mask_display: MaskDisplay,
    /// Pixel für „Select ▸ Modify“ (Erweitern, Verkleinern, Glätten, Weiche Kante).
    modify_amount: f32,
    /// Kopierte Pixel (Strg+C) – eine Ebene, ein Ausschnitt oder eine Masken-Map.
    clipboard: Option<Clip>,
    system_clipboard: SystemClipboard,
    /// Farbige Pixel in eine Maske einfügen: welcher Kanal? (Ebene, Pixel)
    paste_dialog: Option<(LayerId, Arc<Raster>)>,
    /// Ebene, für die Vektorwerkzeuge zuletzt galten (Wechsel → zurücksetzen).
    vector_layer: Option<LayerId>,
    /// Ameisenlinie der Auswahl (Zeiger der Auswahl, aus der sie stammt).
    ants: Option<(usize, Vec<[Point; 2]>)>,
    /// Gedrückte Tasten (Shift, Alt) für Auswahlwerkzeuge.
    modifiers: Modifiers,
    /// Laufende Transformation (Verschieben-Werkzeug, Strg+T).
    transform: Option<TransformSession>,
    /// Rechteck des Freistellwerkzeugs.
    crop: CropSession,
    bounds_cache: BoundsCache,
    /// Verschieben-Werkzeug auf einer Verlaufsebene: gezogener Punkt (true = Endpunkt).
    gradient_grab: Option<bool>,
    /// Text-Werkzeug: gezogene Textebene und letzter Mauspunkt.
    text_drag: Option<(LayerId, Point)>,
    canvas_size_dialog: Option<CanvasSizeDialog>,
    image_size_dialog: Option<ImageSizeDialog>,
    quick_search: Option<QuickSearch>,
    /// Tastenkürzel aller Befehle (`shortcuts.txt`).
    keymap: Arc<Keymap>,
    shortcut_editor: Option<ShortcutEditor>,
    /// Ungespeicherte Änderungen: nachfragen, bevor diese Aktion sie verwirft.
    unsaved_prompt: Option<Pending>,
    /// SVG: erst die Pixelgröße wählen.
    svg_dialog: Option<SvgDialog>,
    /// Lokale KI-Werkzeuge (Menü „AI“).
    ai: ai::AiUi,
    /// Fenster nach der Nachfrage wirklich schließen.
    close_now: bool,
    allow_close: bool,

    new_dialog: Option<NewImageDialog>,
    export_dialog: Option<ExportDialog>,
    /// Asks whether to convert this generator layer into a pixel layer.
    rasterize_dialog: Option<LayerId>,
    /// Zugeklappte Container im Ebenenpanel.
    collapsed: HashSet<LayerId>,
    status: String,
    cursor: Option<Point>,
    window_title: String,
    /// Zuletzt geöffnete oder gespeicherte Dateien, neueste zuerst.
    recent: Vec<PathBuf>,
}

impl EditorApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_file: Option<PathBuf>) -> Self {
        // Systemschriften im Hintergrund laden: der erste Text soll nicht warten
        std::thread::spawn(|| {
            crate::text::families();
        });
        let settings: Settings = cc
            .storage
            .and_then(|s| eframe::get_value(s, eframe::APP_KEY))
            .unwrap_or_default();
        let mut performance = settings.performance;
        performance.threads = performance.threads.clamp(1, Performance::available_cores());
        let mut app = Self {
            doc: None,
            serial: 0,
            next_serial: 0,
            tabs: Vec::new(),
            active_tab: 0,
            startup_blank: None,
            canvas: Canvas::default(),
            worker: RenderWorker::spawn(cc.egui_ctx.clone(), performance),
            jobs: HashMap::new(),
            submitted: None,
            composite: None,
            render_ms: 0.0,
            performance,
            performance_dialog: None,
            display: Display {
                source: None,
                image: RgbaImage::new(1, 1),
                revision: 0,
                partial: None,
            },
            exposure: 0.0,
            view: settings.view,
            ui_brightness: settings.ui_brightness.clamp(0.0, 100.0),
            applied_brightness: None,
            tools: tools::default_tools(),
            active_tool: 0,
            tool_state: ToolState::default(),
            painting: false,
            mask_target: false,
            show_mask_overlay: true,
            mask_display: MaskDisplay {
                source: None,
                image: RgbaImage::new(1, 1),
                revision: 0,
                partial: None,
            },
            modify_amount: 4.0,
            clipboard: None,
            system_clipboard: SystemClipboard::default(),
            paste_dialog: None,
            vector_layer: None,
            ants: None,
            modifiers: Modifiers::NONE,
            transform: None,
            crop: CropSession::default(),
            bounds_cache: None,
            gradient_grab: None,
            text_drag: None,
            canvas_size_dialog: None,
            image_size_dialog: None,
            quick_search: None,
            keymap: Arc::default(),
            shortcut_editor: None,
            unsaved_prompt: None,
            svg_dialog: None,
            ai: ai::AiUi::load(),
            close_now: false,
            allow_close: false,
            new_dialog: None,
            export_dialog: None,
            rasterize_dialog: None,
            collapsed: HashSet::new(),
            status: "Ready".to_owned(),
            cursor: None,
            window_title: String::new(),
            recent: settings.recent,
        };
        app.load_shortcuts();
        match initial_file {
            Some(path) => app.open_path(&path),
            None => {
                app.set_document(blank_document(800, 600, BitDepth::U8, 0));
                app.startup_blank = Some(app.serial);
            }
        }
        app
    }

    // --- Dokument -----------------------------------------------------------

    fn open_path(&mut self, path: &Path) {
        if crate::formats::is_svg(path) {
            self.request_svg(path, false);
            return;
        }
        match Document::open(path) {
            Ok((doc, warnings)) => {
                self.status = format!("Opened: {} ({})", path.display(), doc.depth().label());
                self.remember(path);
                if !warnings.is_empty() {
                    self.status = format!("{} – {}", self.status, warnings.join("; "));
                }
                self.set_document(doc);
            }
            Err(err) => self.status = format!("Error: {err:#}"),
        }
    }

    fn open_dialog_now(&mut self) {
        let mut all: Vec<&str> = export::IMAGE_EXTENSIONS.to_vec();
        all.push(project::EXTENSION);
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Images and projects", &all)
            .add_filter("Pixelwerk project", &[project::EXTENSION])
            .add_filter("Images", export::IMAGE_EXTENSIONS)
            .pick_file()
        {
            self.open_path(&path);
        }
    }

    fn save_project(&mut self, save_as: bool) {
        self.commit_transform();
        let Some(doc) = &mut self.doc else { return };
        let target = match (save_as, doc.path()) {
            (false, Some(p)) => Some(p.to_path_buf()),
            _ => rfd::FileDialog::new()
                .add_filter("Pixelwerk project", &[project::EXTENSION])
                .set_file_name(format!("{}.{}", doc.name(), project::EXTENSION))
                .save_file(),
        };
        let Some(mut path) = target else { return };
        if path.extension().is_none() {
            path.set_extension(project::EXTENSION);
        }
        self.status = match doc.save_project(&path) {
            Ok(()) => {
                self.remember(&path);
                format!("Project saved: {}", path.display())
            }
            Err(err) => format!("Error: {err:#}"),
        };
    }

    /// Ganz oben in „Open recent“ eintragen.
    fn remember(&mut self, path: &Path) {
        let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let path = dunce_path(path);
        self.recent.retain(|p| *p != path);
        self.recent.insert(0, path);
        self.recent.truncate(MAX_RECENT);
    }

    /// Menü „Open recent“: Klick öffnet (mit Nachfrage bei ungespeicherten Änderungen).
    fn recent_menu(&mut self, ui: &mut egui::Ui) {
        let mut open = None;
        for path in &self.recent {
            let name = path.file_name().map_or_else(
                || path.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            );
            if ui
                .button(name)
                .on_hover_text(path.display().to_string())
                .clicked()
            {
                open = Some(path.clone());
                ui.close_menu();
            }
        }
        ui.separator();
        if ui.button("Clear list").clicked() {
            self.recent.clear();
            ui.close_menu();
        }
        if let Some(path) = open {
            if path.exists() {
                self.request_open(path);
            } else {
                self.status = format!("File not found: {}", path.display());
                self.recent.retain(|p| *p != path);
            }
        }
    }

    /// Das fertige Bild: das zuletzt gerenderte, wenn es aktuell ist, sonst jetzt rendern.
    fn current_composite(&self) -> Option<Arc<Raster>> {
        let doc = self.doc.as_ref()?;
        match &self.composite {
            Some(c) if c.serial == self.serial && c.revision == doc.revision() => {
                Some(c.image.clone())
            }
            _ => Some(Renderer::default().render(doc.state())),
        }
    }

    fn export(&mut self) {
        let Some(doc) = &self.doc else { return };
        let depth = doc.depth();
        let Some(mut path) = save_dialog(depth).set_file_name(doc.name()).save_file() else {
            return;
        };
        if path.extension().is_none() {
            path.set_extension(if depth == BitDepth::F32 { "exr" } else { "png" });
        }
        let depths = export::depths_for_path(&path);
        if depths.is_empty() {
            self.status = format!("Unknown file format: {}", path.display());
            return;
        }
        let quality = export::has_quality(&path).then_some(90);
        if depths.len() > 1
            || quality.is_some()
            || (depth == BitDepth::F32 && !depths.contains(&BitDepth::F32))
        {
            // Choose bit depth (and how to bring 32-bit down) before writing
            let best = depths
                .iter()
                .copied()
                .find(|d| d.bytes_per_channel() <= depth.bytes_per_channel())
                .or(depths.first().copied())
                .unwrap_or(BitDepth::U8);
            self.export_dialog = Some(ExportDialog {
                path,
                depths,
                depth: best,
                dither: true,
                bake_view: true,
                quality,
            });
            return;
        }
        self.write_export(&path, ExportOptions::default());
    }

    fn write_export(&mut self, path: &Path, options: ExportOptions) {
        if crate::formats::is_psd(path) {
            let Some(doc) = &self.doc else { return };
            self.status = match crate::psd_write::save(doc.state(), path, options) {
                Ok(None) => format!("Exported with layers: {}", path.display()),
                Ok(Some(note)) => format!("Exported with layers: {} – {note}", path.display()),
                Err(err) => format!("Error: {err:#}"),
            };
            return;
        }
        let Some(image) = self.current_composite() else {
            return;
        };
        self.status = match export::export(&image, path, options) {
            Ok(None) => format!("Exported: {}", path.display()),
            Ok(Some(note)) => format!("Exported: {} – note: {note}", path.display()),
            Err(err) => format!("Error: {err:#}"),
        };
    }

    fn undo(&mut self) {
        if self.transform.is_some() {
            self.cancel_transform();
            return;
        }
        self.crop = CropSession::default();
        if let Some(doc) = &mut self.doc {
            doc.undo();
        }
    }

    fn redo(&mut self) {
        self.commit_transform();
        if let Some(doc) = &mut self.doc {
            doc.redo();
        }
    }

    fn set_depth(&mut self, depth: BitDepth) {
        self.commit_transform();
        let Some(doc) = &mut self.doc else { return };
        if doc.depth() == depth {
            return;
        }
        doc.apply(|s| s.set_depth(depth));
        self.status = format!(
            "Mode: {} (containers with their own depth keep it)",
            depth.label()
        );
    }

    fn transform(&mut self, t: &'static effects::Transform) {
        self.commit_transform();
        let Some(doc) = &mut self.doc else { return };
        doc.apply_with_selection(|s, selection| {
            let (s_w, s_h) = (s.width, s.height);
            s.for_each_mut(|layer| {
                if let LayerKind::Image(r) = &mut layer.kind {
                    *r = Arc::new((t.apply)(r));
                }
                if let Some(m) = &mut layer.mask {
                    m.map = Arc::new((t.apply)(&m.map));
                }
                if let LayerKind::Vector(shape) = &mut layer.kind {
                    let (fw, fh) = (s_w as f32, s_h as f32);
                    let (nw, nh) = if t.swaps_size { (fh, fw) } else { (fw, fh) };
                    shape.map_points(|p| {
                        let [u, v] = (t.point)([p[0] / fw, p[1] / fh]);
                        [u * nw, v * nh]
                    });
                }
            });
            if let Some(sel) = selection {
                *sel = Arc::new((t.apply)(sel));
            }
            if t.swaps_size {
                std::mem::swap(&mut s.width, &mut s.height);
            }
        });
        self.status = t.label.to_owned();
    }

    fn add_image_dialog(&mut self) {
        let Some(paths) = rfd::FileDialog::new()
            .add_filter("Images", export::IMAGE_EXTENSIONS)
            .pick_files()
        else {
            return;
        };
        for path in paths {
            self.add_image_layer(&path);
        }
    }

    /// Bild als neue Ebene einfügen (zentriert, in die Bit-Tiefe seiner Liste umgerechnet).
    fn add_image_layer(&mut self, path: &Path) {
        if self.doc.is_some() && crate::formats::is_svg(path) {
            self.request_svg(path, true);
            return;
        }
        let Some(doc) = &mut self.doc else {
            self.open_path(path);
            return;
        };
        let raster = match export::load_image(path) {
            Ok(r) => r,
            Err(err) => {
                self.status = format!("Error: {err:#}");
                return;
            }
        };
        let (w, h) = doc.size();
        let depth = doc.state().depth_for_new_group(doc.selected());
        let fitted = project::fit_to_canvas(raster, w, h, depth);
        let name = path
            .file_stem()
            .map_or_else(|| "Image".into(), |s| s.to_string_lossy().into_owned());
        let layer = Layer::image(name, fitted);
        let id = layer.id;
        let selected = doc.selected();
        doc.apply(|s| s.insert_group(selected, layer));
        doc.select(id);
        self.status = format!("Layer added: {}", path.display());
    }

    fn run_action(&mut self, action: LayerAction) {
        self.commit_transform();
        if let LayerAction::AddImage = action {
            self.add_image_dialog();
            return;
        }
        if let LayerAction::Flatten = action {
            let Some(image) = self.current_composite() else {
                return;
            };
            if let Some(doc) = &mut self.doc {
                let layer = Layer::image("Flattened", (*image).clone());
                let id = layer.id;
                doc.apply(|s| s.layers = vec![layer]);
                doc.select(id);
            }
            return;
        }

        let Some(doc) = &mut self.doc else { return };
        let selected = doc.selected();
        let in_passes = selected.is_some_and(|id| doc.state().is_pass(id));
        match action {
            LayerAction::AddVectorLayer => {
                let id = add_vector_layer(doc, self.tool_state.color);
                doc.select(id);
                self.mask_target = false;
                self.status = "New vector layer – draw paths with the Pen (P)".to_owned();
                return;
            }
            LayerAction::AddTextLayer => {
                let (w, h) = doc.size();
                let at = [w as f32 * 0.1, h as f32 * 0.1];
                let id = add_text_layer(doc, at, self.tool_state.color);
                doc.select(id);
                self.mask_target = false;
                self.status = "New text layer – type in the Properties panel".to_owned();
                return;
            }
            LayerAction::VectorToSelection => {
                self.vector_to_selection();
                return;
            }
            LayerAction::SelectionToVector => {
                let Some(sel) = doc.selection().cloned() else {
                    self.status =
                        "Select something first – its outline becomes the path".to_owned();
                    return;
                };
                let (w, h) = doc.size();
                let coverage: Vec<f32> = selection::raw(&sel)
                    .chunks_exact(4)
                    .map(|p| p[0] as f32 / 255.0)
                    .collect();
                let paths = crate::vector::trace(&coverage, w, h);
                let id = add_vector_layer(doc, self.tool_state.color);
                let points: usize = paths.iter().map(|p| p.anchors.len()).sum();
                doc.apply(|s| {
                    if let Some(l) = s.layer_mut(id) {
                        l.name = "Path from selection".to_owned();
                        if let LayerKind::Vector(shape) = &mut l.kind {
                            shape.paths = paths;
                        }
                    }
                });
                doc.select(id);
                self.mask_target = false;
                self.status = format!(
                    "Vector layer from the selection ({points} points) – edit with Path select (A)"
                );
                return;
            }
            LayerAction::AlphaToSelection => {
                self.alpha_to_selection();
                return;
            }
            LayerAction::Rasterize(id) => {
                self.rasterize(id);
                return;
            }
            LayerAction::ToPasses => {
                if let Some(id) = selected {
                    if doc.apply(|s| s.move_to_passes(id)) {
                        self.mask_target = false;
                        self.status =
                            "Moved to the passes – not shown, masks can link to it".to_owned();
                    } else {
                        self.status =
                            "Only image, vector and generator layers can become passes".to_owned();
                    }
                }
                return;
            }
            LayerAction::FromPasses => {
                if let Some(id) = selected {
                    doc.apply(|s| s.move_from_passes(id, None));
                    self.status = "Moved back to the layers".to_owned();
                }
                return;
            }
            _ => {}
        }
        // Generatoren, Effekte und Container gehören nicht in die Passes
        let selected = if in_passes
            && matches!(
                action,
                LayerAction::AddGenerator(_)
                    | LayerAction::AddEffect(_)
                    | LayerAction::AddAdjustment(_)
                    | LayerAction::AddContainer(_)
            ) {
            None
        } else {
            selected
        };
        if in_passes && matches!(action, LayerAction::GroupInto(_) | LayerAction::Ungroup) {
            self.status = "Passes can't be grouped".to_owned();
            return;
        }
        if let LayerAction::AddPixelLayer = action {
            let (w, h) = doc.size();
            let depth = doc.state().depth_for_new_group(selected);
            let mut images = 0;
            doc.state().for_each(|l| {
                if matches!(l.kind, LayerKind::Image(_)) {
                    images += 1;
                }
            });
            let layer = Layer::image(
                format!("Layer {}", images + 1),
                Raster::filled(w, h, depth, [0.0; 4]),
            );
            let id = layer.id;
            doc.apply(|s| s.insert_group(selected, layer));
            doc.select(id);
            self.mask_target = false;
            self.status = "New pixel layer – paint on it with brush or fill".to_owned();
            return;
        }
        let new_group = match action {
            LayerAction::AddGenerator(g) => Some(Layer::generator(g)),
            LayerAction::AddAdjustment(e) => Some(Layer::effect(e, true)),
            LayerAction::AddContainer(depth) => Some(Layer::container(
                layers::container_name(depth),
                depth,
                Vec::new(),
            )),
            _ => None,
        };
        // Generatoren und Effekte bekommen eine aktive Auswahl als Maske (wie Einstellungsebenen
        // in Photoshop); die Auswahl ist danach aufgehoben.
        let masked = |mut layer: Layer, sel: &mut Option<Arc<Raster>>| {
            if layer.as_container().is_none() {
                if let Some(map) = sel.take() {
                    layer.mask = Some(Mask::from_map(map));
                }
            }
            layer
        };
        if let Some(layer) = new_group {
            let id = layer.id;
            doc.apply_with_selection(|s, sel| s.insert_group(selected, masked(layer, sel)));
            doc.select(id);
            return;
        }
        if let LayerAction::AddEffect(e) = action {
            let layer = Layer::effect(e, false);
            let id = layer.id;
            doc.apply_with_selection(|s, sel| s.insert_effect(selected, masked(layer, sel)));
            doc.select(id);
            return;
        }
        if let LayerAction::Mask(a) = action {
            self.mask_action(a);
            return;
        }
        if let LayerAction::SetContainerDepth(id, depth) = action {
            doc.apply(|s| s.set_container_depth(id, depth));
            return;
        }

        let Some(id) = selected else { return };
        match action {
            LayerAction::GroupInto(depth) => {
                if let Some(c) =
                    doc.apply(|s| s.group_into_container(id, depth, layers::container_name(depth)))
                {
                    doc.select(c);
                }
            }
            LayerAction::Ungroup => {
                let top = doc
                    .state()
                    .layer(id)
                    .and_then(Layer::as_container)
                    .and_then(|c| c.children.last().map(|l| l.id));
                if doc.apply(|s| s.ungroup(id)) {
                    if let Some(top) = top {
                        doc.select(top);
                    }
                } else {
                    self.status = "Select a container to ungroup it".to_owned();
                }
            }
            LayerAction::Duplicate if doc.selection().is_some() => {
                // Mit Auswahl: nur der ausgewählte Teil als neue Pixelebene
                match duplicate_selected_part(doc, id) {
                    Some(copy) => {
                        doc.select(copy);
                        self.status = "Selected part copied to a new layer".to_owned();
                    }
                    None => {
                        self.status =
                            "Effects and containers have no pixels to copy – deselect (Ctrl+D) to duplicate the whole layer"
                                .to_owned()
                    }
                }
            }
            LayerAction::Duplicate => {
                if let Some(copy) = doc.apply(|s| s.duplicate_layer(id)) {
                    doc.select(copy);
                }
            }
            LayerAction::Delete => {
                if let Some(next) = doc.apply(|s| s.remove_layer(id)) {
                    doc.select(next);
                }
            }
            LayerAction::Move { up } => {
                doc.apply(|s| s.move_layer(id, up));
                // In einen zugeklappten Container gewandert → aufklappen, damit man sie sieht
                for container in doc.state().ancestors(id) {
                    self.collapsed.remove(&container);
                }
            }
            _ => {}
        }
    }

    // --- Rendern --------------------------------------------------------------

    fn sync_render(&mut self) {
        if let Some(done) = self.worker.poll() {
            self.render_ms = done.millis;
            if let Some((serial, revision, mask_for)) = self.jobs.remove(&done.id) {
                if serial == self.serial {
                    self.composite = Some(Composite {
                        image: done.image,
                        mask: done.mask,
                        mask_for,
                        delta: done.delta,
                        serial,
                        revision,
                    });
                }
            }
            self.jobs.retain(|id, _| *id > done.id);
        }
        let overlay = self.overlay_layer();
        let Some(doc) = &self.doc else { return };
        let solo = doc.selected().filter(|&id| doc.state().is_pass(id));
        let wanted = (self.serial, doc.revision(), overlay, solo);
        if self.submitted != Some(wanted) && !self.worker.busy() {
            let state = match solo.and_then(|id| doc.state().pass(id)) {
                // Ist ein Pass gewählt, zeigt die Leinwand nur ihn
                Some(pass) => {
                    let mut solo = doc.state().clone();
                    let mut layer = pass.clone();
                    layer.visible = true;
                    layer.opacity = 1.0;
                    layer.blend = crate::blend::BlendMode::Normal;
                    layer.mask = None;
                    solo.layers = vec![layer];
                    solo
                }
                None => doc.state().clone(),
            };
            let id = self.worker.submit(state, overlay);
            self.jobs.insert(id, (wanted.0, wanted.1, wanted.2));
            self.submitted = Some(wanted);
        }
    }

    /// Ebene, deren Maske rot angezeigt wird: beim Malen auf eine aktive Maske.
    fn overlay_layer(&self) -> Option<LayerId> {
        if !(self.mask_target && self.show_mask_overlay) {
            return None;
        }
        let doc = self.doc.as_ref()?;
        let id = doc.selected()?;
        let layer = doc.state().layer(id)?;
        layer.mask.as_ref().filter(|m| m.enabled)?;
        doc.state().is_shown(id).then_some(id)
    }

    /// Rote Anzeige aus der ausgewerteten Maske bauen (bei Teil-Änderungen nur dort).
    fn refresh_mask_display(&mut self) -> bool {
        let wanted = self.overlay_layer();
        let Some(c) = &self.composite else {
            return false;
        };
        let Some((mask, delta)) = c
            .mask
            .as_ref()
            .filter(|_| wanted.is_some() && c.mask_for == wanted)
        else {
            return false;
        };
        let key = Arc::as_ptr(mask) as usize;
        if self.mask_display.source == Some(key) {
            return true;
        }
        let region = match (delta, self.mask_display.source) {
            (Some(d), Some(old))
                if d.old == old && self.mask_display.image.dimensions() == mask.dimensions() =>
            {
                Some(d.region)
            }
            _ => None,
        };
        let previous = self.mask_display.revision;
        match region {
            Some(None) => {}
            Some(Some(r)) => {
                let part = mask_overlay(&mask.crop_region(r));
                image::imageops::replace(
                    &mut self.mask_display.image,
                    &part,
                    r.x as i64,
                    r.y as i64,
                );
                self.mask_display.revision = previous.wrapping_add(1);
                self.mask_display.partial = Some((previous, r));
            }
            None => {
                self.mask_display.image = mask_overlay(mask);
                self.mask_display.revision = previous.wrapping_add(1);
                self.mask_display.partial = None;
            }
        }
        self.mask_display.source = Some(key);
        true
    }

    fn rendering(&self) -> bool {
        let Some(doc) = &self.doc else { return false };
        let solo = doc.selected().filter(|&id| doc.state().is_pass(id));
        let current = self.submitted.is_some_and(|s| s.3 == solo);
        !current
            || !matches!(&self.composite, Some(c) if c.serial == self.serial && c.revision == doc.revision())
    }

    fn refresh_display(&mut self) {
        let Some(c) = &self.composite else { return };
        let key = Some((
            Arc::as_ptr(&c.image) as usize,
            self.exposure.to_bits(),
            self.view,
        ));
        if self.display.source == key {
            return;
        }
        // Only part of the image was re-rendered → only convert that part.
        let region = match (c.delta, self.display.source) {
            (Some(d), Some((old, exposure, view)))
                if d.old == old
                    && exposure == self.exposure.to_bits()
                    && view == self.view
                    && self.display.image.dimensions() == c.image.dimensions() =>
            {
                Some(d.region)
            }
            _ => None,
        };
        let previous = self.display.revision;
        match region {
            Some(None) => {} // same pixels
            Some(Some(r)) => {
                let r = r.align(4); // keep the dither pattern in place
                let part = c.image.crop_region(r).to_display(self.exposure, self.view);
                image::imageops::replace(&mut self.display.image, &part, r.x as i64, r.y as i64);
                self.display.revision = previous.wrapping_add(1);
                self.display.partial = Some((previous, r));
            }
            None => {
                self.display.image = c.image.to_display(self.exposure, self.view);
                self.display.revision = previous.wrapping_add(1);
                self.display.partial = None;
            }
        }
        self.display.source = key;
    }

    // --- Eingaben -----------------------------------------------------------

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if self.recording_shortcut() {
            return;
        }
        let pressed = |m, k| ctx.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(m, k)));
        // Nur, wenn kein Textfeld aktiv ist
        if !ctx.wants_keyboard_input() {
            // Transformieren / Freistellen: Enter übernimmt, Esc verwirft
            for (key, enter) in [(Key::Enter, true), (Key::Escape, false)] {
                let down = ctx.input(|i| i.key_pressed(key) && i.modifiers.is_none());
                if down && self.frame_key(enter) {
                    ctx.input_mut(|i| i.consume_key(Modifiers::NONE, key));
                }
            }
            // Vektorwerkzeuge auf einer Vektorebene bekommen Enter, Esc, Rücktaste und Entf
            if self.vector_tool_active() {
                for (key, vk) in [
                    (Key::Enter, VectorKey::Finish),
                    (Key::Escape, VectorKey::Finish),
                    (Key::Backspace, VectorKey::Backspace),
                ] {
                    if pressed(Modifiers::NONE, key) {
                        self.vector_key(vk);
                    }
                }
                let delete = ctx.input(|i| i.key_pressed(Key::Delete) && i.modifiers.is_none());
                if delete && self.vector_key(VectorKey::Delete) {
                    ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Delete));
                }
            }
        }
        // Alles andere ist frei belegbar (Settings ▸ Keyboard shortcuts, shortcuts.txt)
        self.run_shortcuts(ctx);
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        for path in dropped {
            // Ohne Dokument oder bei einem Projekt: öffnen; sonst als Ebene einfügen
            if !project::is_project(&path) && !export::is_image(&path) {
                self.status = format!("Not a supported image or project: {}", path.display());
            } else if self.doc.is_none() {
                self.open_path(&path);
            } else if project::is_project(&path) {
                self.request_open(path);
            } else {
                self.add_image_layer(&path);
            }
        }
    }

    fn handle_canvas_events(&mut self, ev: CanvasEvents) {
        self.cursor = ev.hover;
        if self.frame_events(&ev) {
            return;
        }
        if self.tools[self.active_tool].edits_vector() {
            self.vector_events(ev);
            return;
        }
        let block = self.paint_block();
        let Some(doc) = &mut self.doc else { return };
        let tool = &mut self.tools[self.active_tool];
        self.tool_state.on_mask = self.mask_target;
        self.tool_state.selection = doc.selection().cloned();

        if !tool.modifies_image() {
            if let (Some(p), Some(c)) = (ev.press.or(ev.drag), &self.composite) {
                tool.pick(&c.image, p, &mut self.tool_state, ev.press.is_some());
            }
            if ev.release {
                tool.release();
                if let Some(result) = tool.take_result() {
                    self.apply_tool_result(result);
                }
            }
            return;
        }

        let paint_on = if self.mask_target {
            Target::Mask
        } else {
            Target::Pixels
        };
        if let Some(p) = ev.press {
            let target = doc.selected().filter(|_| block.is_none());
            // Auf die Maske malen, aber es gibt noch keine: weiße anlegen
            if let (Some(id), Target::Mask) = (target, paint_on) {
                if doc.state().layer(id).is_some_and(|l| l.mask.is_none()) {
                    let (w, h) = doc.size();
                    doc.apply(|s| {
                        if let Some(l) = s.layer_mut(id) {
                            l.mask = Some(Mask::new(w, h, 1.0));
                        }
                    });
                }
            }
            match target {
                Some(id) if doc.begin_paint(id, paint_on) => {
                    self.painting = true;
                    if let Some(raster) = doc.paint_target(id, paint_on) {
                        if tool.press(raster, p, &mut self.tool_state) {
                            doc.painted();
                        }
                    }
                }
                _ => {
                    let name = tool.name();
                    self.status = match block {
                        Some(PaintBlock::Convertible(id)) => {
                            self.rasterize_dialog = Some(id);
                            format!("{name} can't paint on a generator or vector layer")
                        }
                        Some(PaintBlock::Hidden) => {
                            format!("{name}: the selected layer is hidden")
                        }
                        Some(PaintBlock::Container) => format!(
                            "{name} can't paint on a container – select an image layer inside it"
                        ),
                        Some(PaintBlock::NotImage) => {
                            format!("{name} can't paint on an effect layer – select an image layer")
                        }
                        _ => format!("{name} needs an image layer – please select one"),
                    };
                }
            }
        }
        if let (Some(p), true) = (ev.drag, self.painting) {
            if let Some(id) = doc.selected() {
                if let Some(raster) = doc.paint_target(id, paint_on) {
                    if tool.drag(raster, p, &mut self.tool_state) {
                        doc.painted();
                    }
                }
            }
        }
        if ev.release {
            tool.release();
            if self.painting {
                doc.end_paint();
                self.painting = false;
            }
        }
    }

    /// Can the active tool paint on the selected layer?
    fn paint_block(&self) -> Option<PaintBlock> {
        let doc = self.doc.as_ref()?;
        let Some(layer) = doc.selected().and_then(|id| doc.state().layer(id)) else {
            return Some(PaintBlock::NoLayer);
        };
        if self.mask_target {
            // Masken hat jede Ebenenart
            return (!doc.state().is_shown(layer.id)).then_some(PaintBlock::Hidden);
        }
        match layer.kind {
            LayerKind::Generator { .. } | LayerKind::Vector(_) | LayerKind::Text(_) => {
                Some(PaintBlock::Convertible(layer.id))
            }
            LayerKind::Effect { .. } => Some(PaintBlock::NotImage),
            LayerKind::Container(_) => Some(PaintBlock::Container),
            LayerKind::Image(_) if !doc.state().is_shown(layer.id) => Some(PaintBlock::Hidden),
            LayerKind::Image(_) => None,
        }
    }

    /// Generator layer → pixel layer with the generator's current image (one undo step).
    fn rasterize(&mut self, id: LayerId) {
        let Some(doc) = &mut self.doc else { return };
        let (w, h) = doc.size();
        let depth = doc.state().depth_of(id);
        doc.apply(|s| {
            if let Some(layer) = s.layer_mut(id) {
                if let LayerKind::Generator { generator, values } = &layer.kind {
                    let image = generator.generate(w, h, depth, values);
                    layer.kind = LayerKind::Image(Arc::new(image));
                } else if let LayerKind::Vector(shape) = &layer.kind {
                    let image = shape.render(w, h, depth);
                    layer.kind = LayerKind::Image(Arc::new(image));
                } else if let LayerKind::Text(text) = &layer.kind {
                    let image = text.render(w, h, depth);
                    layer.kind = LayerKind::Image(Arc::new(image));
                }
            }
        });
        self.status = "Converted to pixel layer – you can paint on it now".to_owned();
    }

    /// Ist ein Vektorwerkzeug aktiv und eine Vektorebene gewählt?
    fn vector_tool_active(&self) -> bool {
        self.tools[self.active_tool].edits_vector() && self.selected_vector().is_some()
    }

    fn selected_vector(&self) -> Option<LayerId> {
        let doc = self.doc.as_ref()?;
        let id = doc.selected()?;
        matches!(doc.state().layer(id)?.kind, LayerKind::Vector(_)).then_some(id)
    }

    /// Zeichenstift und Pfadauswahl auf der gewählten Vektorebene.
    fn vector_events(&mut self, ev: CanvasEvents) {
        self.tool_state.pick_radius = 6.0 / self.canvas.zoom();
        self.tool_state.alt = self.modifiers.alt;
        let mut target = self.selected_vector();
        let creates = self.tools[self.active_tool].creates_vector_layer();
        let Some(doc) = &mut self.doc else { return };
        if ev.press.is_some() && target.is_none() {
            if !creates {
                self.status = "Select a vector layer to edit its paths".to_owned();
                return;
            }
            let id = add_vector_layer(doc, self.tool_state.color);
            doc.select(id);
            self.mask_target = false;
            for t in &mut self.tools {
                t.vector_reset();
            }
            self.vector_layer = Some(id);
            target = Some(id);
            self.status = "New vector layer".to_owned();
        }
        let Some(id) = target else { return };
        let tool = &mut self.tools[self.active_tool];
        let state = &self.tool_state;
        if let Some(p) = ev.press {
            edit_vector(doc, id, |shape| tool.vector_press(shape, p, state));
        }
        if let Some(p) = ev.drag {
            edit_vector(doc, id, |shape| tool.vector_drag(shape, p, state));
        }
        if ev.release {
            tool.release();
            doc.finish_interaction();
        }
    }

    /// Taste an das Vektorwerkzeug. Rückgabe: hat es etwas damit gemacht?
    fn vector_key(&mut self, key: VectorKey) -> bool {
        let Some(id) = self.selected_vector() else {
            return false;
        };
        let Some(doc) = &mut self.doc else {
            return false;
        };
        let tool = &mut self.tools[self.active_tool];
        let mut used = false;
        edit_vector(doc, id, |shape| {
            used = tool.vector_key(shape, key);
            used
        });
        doc.finish_interaction();
        used || key == VectorKey::Finish
    }

    /// Andere Ebene gewählt → Vektorwerkzeuge vergessen den laufenden Pfad.
    fn sync_vector_tools(&mut self) {
        let selected = self.doc.as_ref().and_then(|d| d.selected());
        if selected != self.vector_layer {
            for t in &mut self.tools {
                t.vector_reset();
            }
            self.vector_layer = selected;
        }
    }

    /// Pfade der gewählten Vektorebene für die Anzeige.
    fn vector_overlay(&self) -> Option<VectorOverlay> {
        let id = self.selected_vector()?;
        let LayerKind::Vector(shape) = &self.doc.as_ref()?.state().layer(id)?.kind else {
            return None;
        };
        let mut v = VectorOverlay {
            paths: shape
                .paths
                .iter()
                .map(|p| (p.flatten(), p.closed))
                .collect(),
            ..VectorOverlay::default()
        };
        let tool = &self.tools[self.active_tool];
        if !tool.edits_vector() {
            return Some(v);
        }
        v.anchors = shape
            .paths
            .iter()
            .flat_map(|p| p.anchors.iter().map(|a| a.pos))
            .collect();
        if let Some((sp, i)) = tool.vector_focus() {
            if let Some(path) = shape.paths.get(sp) {
                let i = if i == usize::MAX {
                    path.anchors.len().wrapping_sub(1)
                } else {
                    i
                };
                if let Some(a) = path.anchors.get(i) {
                    v.focus = Some(a.pos);
                    for h in [a.in_h, a.out_h] {
                        if h != a.pos {
                            v.handles.push([a.pos, h]);
                        }
                    }
                }
            }
        }
        Some(v)
    }

    /// Auswahl aus den Pfaden der gewählten Vektorebene (Shift: hinzufügen, Alt: abziehen).
    /// Auswahl aus der Deckkraft der gewählten Ebene (wie Strg+Klick auf die Miniatur in
    /// Photoshop). Shift: hinzufügen, Alt: abziehen, beides: Schnittmenge.
    fn alpha_to_selection(&mut self) {
        let op =
            Combine::from_modifiers(self.modifiers.shift, self.modifiers.alt, Combine::Replace);
        let Some(doc) = &mut self.doc else { return };
        let Some(id) = doc.selected() else {
            self.status = "Select a layer to load its transparency as selection".to_owned();
            return;
        };
        let (w, h) = doc.size();
        let Some(pixels) = own_pixels(doc, id) else {
            self.status = "Effects and containers have no pixels of their own".to_owned();
            return;
        };
        let coverage = mask::channel_values(&pixels, Channel::Alpha);
        let new = selection::combine(doc.selection().map(|s| &**s), &coverage, op, w, h);
        self.status = if new.is_some() {
            "Selection from the layer's transparency".to_owned()
        } else {
            "The layer is fully transparent – nothing selected".to_owned()
        };
        doc.set_selection(new);
    }

    fn vector_to_selection(&mut self) {
        let Some(id) = self.selected_vector() else {
            self.status = "Select a vector layer to make a selection from its paths".to_owned();
            return;
        };
        let op =
            Combine::from_modifiers(self.modifiers.shift, self.modifiers.alt, Combine::Replace);
        let Some(doc) = &mut self.doc else { return };
        let (w, h) = doc.size();
        let Some(LayerKind::Vector(shape)) = doc.state().layer(id).map(|l| &l.kind) else {
            return;
        };
        let coverage = shape.coverage(w, h);
        let new = selection::combine(doc.selection().map(|s| &**s), &coverage, op, w, h);
        self.status = if new.is_some() {
            "Selection from the paths".to_owned()
        } else {
            "The paths enclose nothing – draw a closed shape first".to_owned()
        };
        doc.set_selection(new);
    }

    /// Strg+C: Masken-Map (beim Malen auf die Maske) oder Pixel der gewählten Ebene, mit
    /// Auswahl nur der ausgewählte Teil.
    fn copy(&mut self) {
        let on_mask = self.mask_target;
        let Some(doc) = &self.doc else { return };
        let Some(id) = doc.selected() else { return };
        let Some(layer) = doc.state().layer(id) else {
            return;
        };
        let (w, h) = doc.size();
        let pixels = match &layer.mask {
            Some(m) if on_mask => Some((*m.map).clone()),
            _ => own_pixels(doc, id),
        };
        let Some(mut pixels) = pixels else {
            self.status = "Effects and containers have no pixels to copy".to_owned();
            return;
        };
        let mut offset = [0, 0];
        if let Some(sel) = doc.selection() {
            if let Some(outside) = selection::inverse(Some(sel), w, h) {
                let edit = if on_mask {
                    Edit::Gray(0.0)
                } else {
                    Edit::Clear
                };
                selection::edit(&mut pixels, &outside, edit);
            }
            // Nur das Rechteck um die Auswahl
            if let Some([x, y, cw, ch]) = geometry::selection_bounds(sel) {
                pixels = pixels.crop(x, y, cw, ch);
                offset = [x as i64, y as i64];
            }
        }
        let what = if on_mask {
            "Mask copied"
        } else {
            "Pixels copied"
        };
        self.set_clipboard(pixels, offset, what);
    }

    /// Intern merken und in die Zwischenablage des Systems legen.
    fn set_clipboard(&mut self, pixels: Raster, offset: [i64; 2], what: &str) {
        let system = self.system_clipboard.write(&pixels);
        self.clipboard = Some(Clip {
            pixels: Arc::new(pixels),
            offset: Some(offset),
        });
        self.status = match system {
            Ok(()) => what.to_owned(),
            Err(e) => format!("{what} (not to the system clipboard: {e})"),
        };
    }

    /// Was eingefügt wird: ein Bild aus einem anderen Programm, sonst die eigene Kopie.
    fn clip_to_paste(&mut self) -> Option<Clip> {
        if let Some(r) = self.system_clipboard.read_foreign() {
            return Some(Clip {
                pixels: Arc::new(r),
                offset: None,
            });
        }
        self.clipboard.clone()
    }

    /// Strg+V: beim Malen auf eine Maske in die Maske (farbige Pixel: Kanal wählen),
    /// sonst als neue Pixelebene.
    fn paste(&mut self) {
        let Some(clip) = self.clip_to_paste() else {
            self.status = "Nothing to paste – copy something first (Ctrl+C)".to_owned();
            return;
        };
        let Some(doc) = &mut self.doc else { return };
        let (w, h) = doc.size();
        if self.mask_target {
            if let Some(id) = doc.selected() {
                let placed = Arc::new(clip.place(w, h, BitDepth::U8));
                self.paste_into_mask(id, placed);
                return;
            }
        }
        let selected = doc.selected();
        let depth = doc.state().depth_for_new_group(selected);
        let layer = Layer::image("Pasted", clip.place(w, h, depth));
        let id = layer.id;
        doc.apply(|s| s.insert_group(selected, layer));
        doc.select(id);
        self.status = "Pasted as a new layer".to_owned();
    }

    /// Pixel in die Maske von Ebene `id`: graue direkt, farbige nach Wahl des Kanals.
    fn paste_into_mask(&mut self, id: LayerId, pixels: Arc<Raster>) {
        if mask::is_gray(&pixels) {
            self.apply_mask_paste(id, &pixels, Channel::Red);
        } else {
            self.paste_dialog = Some((id, pixels));
        }
    }

    fn apply_mask_paste(&mut self, id: LayerId, pixels: &Raster, channel: Channel) {
        let Some(doc) = &mut self.doc else { return };
        let (w, h) = doc.size();
        let (pw, ph) = pixels.dimensions();
        let map = mask::gray8(&mask::channel_values(pixels, channel), pw, ph);
        let map = Arc::new(mask::fit_map(&map, w, h));
        doc.apply(|s| {
            if let Some(l) = s.layer_mut(id) {
                let m = l.mask.get_or_insert_with(|| Mask::new(w, h, 1.0));
                m.map = map;
                m.link = None;
                m.enabled = true;
            }
        });
        self.mask_target = true;
        self.status = format!("Pasted into the mask ({})", channel.label());
    }

    fn toggle_mask_target(&mut self) {
        self.mask_target = !self.mask_target;
        self.status = if self.mask_target {
            "Painting on the mask – black hides, white reveals (X swaps colors)".to_owned()
        } else {
            "Painting on the layer's pixels".to_owned()
        };
    }

    /// Ergebnis eines Auswahlwerkzeugs mit der Auswahl des Dokuments verrechnen.
    fn apply_tool_result(&mut self, result: ToolResult) {
        self.commit_transform();
        let feather = self.tool_state.feather;
        let op = Combine::from_modifiers(
            self.modifiers.shift,
            self.modifiers.alt,
            self.tool_state.combine,
        );
        let Some(doc) = &mut self.doc else { return };
        let (w, h) = doc.size();
        let coverage = match result {
            ToolResult::Polygon(points) => selection::rasterize_polygon(&points, w, h),
            ToolResult::Coverage(c) => c,
            ToolResult::Deselect => {
                if op == Combine::Replace && doc.selection().is_some() {
                    doc.set_selection(None);
                    self.status = "Deselected".to_owned();
                }
                return;
            }
        };
        let coverage = selection::feather(coverage, w, h, feather);
        let new = selection::combine(doc.selection().map(|s| &**s), &coverage, op, w, h);
        let empty = new.is_none();
        doc.set_selection(new);
        self.status = match (op, empty) {
            (_, true) => "Nothing selected".to_owned(),
            (Combine::Replace, _) => "Selection".to_owned(),
            (op, _) => format!("Selection: {}", op.label().to_lowercase()),
        };
    }

    fn select_all(&mut self) {
        self.commit_transform();
        let Some(doc) = &mut self.doc else { return };
        let (w, h) = doc.size();
        doc.set_selection(Some(selection::all(w, h)));
        self.status = "Selected all".to_owned();
    }

    fn deselect(&mut self) {
        self.commit_transform();
        let Some(doc) = &mut self.doc else { return };
        if doc.selection().is_some() {
            doc.set_selection(None);
            self.status = "Deselected".to_owned();
        }
    }

    fn inverse_selection(&mut self) {
        self.commit_transform();
        let Some(doc) = &mut self.doc else { return };
        let (w, h) = doc.size();
        let inv = selection::inverse(doc.selection().map(|s| &**s), w, h);
        doc.set_selection(inv);
        self.status = "Selection inverted".to_owned();
    }

    fn modify_selection(&mut self, op: Modify) {
        self.commit_transform();
        let amount = self.modify_amount;
        let Some(doc) = &mut self.doc else { return };
        let Some(sel) = doc.selection().cloned() else {
            self.status = "Nothing selected".to_owned();
            return;
        };
        doc.set_selection(selection::modify(&sel, op, amount));
        self.status = format!("Selection: {} {amount:.0} px", op.label().to_lowercase());
    }

    /// Ausgewählte Pixel der gewählten Ebene (oder ihrer Maske) löschen oder füllen.
    fn edit_selection(&mut self, what: SelectionEdit) {
        self.commit_transform();
        let block = self.paint_block();
        let (fg, bg) = (self.tool_state.color, self.tool_state.background);
        let on_mask = self.mask_target;
        let Some(doc) = &mut self.doc else { return };
        let Some(sel) = doc.selection().cloned() else {
            self.status = "Nothing selected – select an area first (or Ctrl+A)".to_owned();
            return;
        };
        let Some(id) = doc.selected().filter(|_| block.is_none()) else {
            self.status = if on_mask {
                "Select a visible layer with a mask".to_owned()
            } else {
                "Select a visible image layer – effects and generators have no pixels".to_owned()
            };
            return;
        };
        let target = if on_mask {
            Target::Mask
        } else {
            Target::Pixels
        };
        let edit = match (what, on_mask) {
            (SelectionEdit::Clear, false) => Edit::Clear,
            (SelectionEdit::Clear | SelectionEdit::FillBackground, true) => Edit::Gray(gray_of(bg)),
            (SelectionEdit::FillForeground, true) => Edit::Gray(gray_of(fg)),
            (SelectionEdit::FillForeground, false) => Edit::Fill(fg),
            (SelectionEdit::FillBackground, false) => Edit::Fill(bg),
        };
        if !doc.begin_paint(id, target) {
            self.status = "The selected layer has no mask".to_owned();
            return;
        }
        if let Some(raster) = doc.paint_target(id, target) {
            if selection::edit(raster, &sel, edit) {
                doc.painted();
            }
        }
        doc.end_paint();
        self.status = match what {
            SelectionEdit::Clear => "Cleared the selected area",
            SelectionEdit::FillForeground => "Filled with the foreground color",
            SelectionEdit::FillBackground => "Filled with the background color",
        }
        .to_owned();
    }

    fn mask_action(&mut self, action: MaskAction) {
        self.commit_transform();
        let Some(doc) = &mut self.doc else { return };
        let Some(id) = doc.selected() else { return };
        let (w, h) = doc.size();
        let map = doc
            .state()
            .layer(id)
            .and_then(|l| l.mask.as_ref())
            .map(|m| m.map.clone());
        match action {
            MaskAction::Copy => {
                if let Some(map) = map {
                    self.set_clipboard((*map).clone(), [0, 0], "Mask copied");
                }
                return;
            }
            MaskAction::Paste => {
                if let Some(clip) = self.clip_to_paste() {
                    let placed = Arc::new(clip.place(w, h, BitDepth::U8));
                    self.paste_into_mask(id, placed);
                }
                return;
            }
            MaskAction::ToSelection => {
                if let Some(map) = map {
                    let sel = selection::from_map(&map);
                    self.status = if sel.is_some() {
                        "Selection loaded from the mask".to_owned()
                    } else {
                        "The mask is black everywhere – nothing selected".to_owned()
                    };
                    doc.set_selection(sel);
                }
                return;
            }
            _ => {}
        }
        doc.apply_with_selection(|s, sel| {
            let Some(l) = s.layer_mut(id) else { return };
            match action {
                MaskAction::Add { hide } => {
                    if l.mask.is_some() {
                        return;
                    }
                    // Mit Auswahl: die Auswahl wird die Maske (und ist danach aufgehoben)
                    let map = match sel.take() {
                        Some(sel) if hide => Arc::new(mask::invert(&sel)),
                        Some(sel) => sel,
                        None => Arc::new(mask::gray_raster(w, h, if hide { 0.0 } else { 1.0 })),
                    };
                    l.mask = Some(Mask::from_map(map));
                }
                MaskAction::Delete => l.mask = None,
                MaskAction::Invert => {
                    if let Some(m) = &mut l.mask {
                        m.map = Arc::new(mask::invert(&m.map));
                    }
                }
                MaskAction::Apply => {
                    if let (Some(m), LayerKind::Image(r)) = (l.mask.take(), &mut l.kind) {
                        // Was die Maske verbirgt, wird transparent
                        let shown = mask::gray_values(&m.evaluate(&m.map));
                        let hidden: Vec<f32> = shown.into_iter().map(|v| 1.0 - v).collect();
                        selection::edit(Arc::make_mut(r), &mask::gray8(&hidden, w, h), Edit::Clear);
                    }
                }
                MaskAction::Copy | MaskAction::Paste | MaskAction::ToSelection => {}
            }
        });
        match action {
            MaskAction::Add { .. } => self.mask_target = true,
            MaskAction::Delete | MaskAction::Apply => self.mask_target = false,
            _ => {}
        }
    }

    fn open_new_dialog_now(&mut self) {
        let depth = self.doc.as_ref().map_or(BitDepth::U8, Document::depth);
        self.new_dialog = Some(NewImageDialog {
            width: 800,
            height: 600,
            depth,
            background: 0,
        });
    }

    // --- UI-Teile -----------------------------------------------------------

    fn menu_bar(&mut self, ctx: &egui::Context) {
        let mut action = None;
        let keys = self.keymap.clone();
        egui::TopBottomPanel::top("menu").show(ctx, |ui| {
            egui::menu::bar(ui, |ui| {
                let has_doc = self.doc.is_some();
                ui.menu_button("File", |ui| {
                    if ui
                        .add(egui::Button::new("New…").shortcut_text(keys.text("file.new_image")))
                        .clicked()
                    {
                        self.open_new_dialog();
                        ui.close_menu();
                    }
                    if ui
                        .add(egui::Button::new("Open…").shortcut_text(keys.text("file.open")))
                        .clicked()
                    {
                        ui.close_menu();
                        self.open_dialog();
                    }
                    ui.add_enabled_ui(!self.recent.is_empty(), |ui| {
                        ui.menu_button("Open recent", |ui| self.recent_menu(ui));
                    });
                    if ui
                        .add_enabled(
                            has_doc,
                            egui::Button::new("Add image as layer…")
                                .shortcut_text(keys.text("layer.add_image_as_layer")),
                        )
                        .clicked()
                    {
                        ui.close_menu();
                        action = Some(LayerAction::AddImage);
                    }
                    ui.separator();
                    if ui
                        .add_enabled(
                            has_doc,
                            egui::Button::new("Save project").shortcut_text(keys.text("file.save")),
                        )
                        .clicked()
                    {
                        ui.close_menu();
                        self.save_project(false);
                    }
                    if ui
                        .add_enabled(
                            has_doc,
                            egui::Button::new("Save project as…")
                                .shortcut_text(keys.text("file.save_as")),
                        )
                        .clicked()
                    {
                        ui.close_menu();
                        self.save_project(true);
                    }
                    if ui
                        .add_enabled(
                            has_doc,
                            egui::Button::new("Export image…")
                                .shortcut_text(keys.text("file.export")),
                        )
                        .clicked()
                    {
                        ui.close_menu();
                        self.export();
                    }
                    ui.separator();
                    if ui
                        .add_enabled(
                            has_doc,
                            egui::Button::new("Close tab")
                                .shortcut_text(keys.text("file.close_tab")),
                        )
                        .clicked()
                    {
                        ui.close_menu();
                        self.close_tab();
                    }
                    if ui.button("Quit").clicked() {
                        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                });

                ui.menu_button("Edit", |ui| {
                    let (can_undo, can_redo) = self
                        .doc
                        .as_ref()
                        .map_or((false, false), |d| (d.can_undo(), d.can_redo()));
                    if ui
                        .add_enabled(
                            can_undo,
                            egui::Button::new("Undo").shortcut_text(keys.text("edit.undo")),
                        )
                        .clicked()
                    {
                        self.undo();
                        ui.close_menu();
                    }
                    if ui
                        .add_enabled(
                            can_redo,
                            egui::Button::new("Redo").shortcut_text(keys.text("edit.redo")),
                        )
                        .clicked()
                    {
                        self.redo();
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui
                        .add_enabled(
                            has_doc,
                            egui::Button::new("Free transform")
                                .shortcut_text(keys.text("edit.free_transform")),
                        )
                        .on_hover_text("Move, scale and rotate the selected layer (or its mask)")
                        .clicked()
                    {
                        ui.close_menu();
                        self.start_free_transform();
                    }
                    if ui
                        .add(
                            egui::Button::new("Quick search…")
                                .shortcut_text(keys.text("edit.quick_search")),
                        )
                        .on_hover_text("Find commands, tools, effects and generators by name")
                        .clicked()
                    {
                        ui.close_menu();
                        self.open_quick_search();
                    }
                    ui.separator();
                    if ui
                        .add_enabled(
                            has_doc,
                            egui::Button::new("Copy").shortcut_text(keys.text("edit.copy")),
                        )
                        .on_hover_text(
                            "Pixels of the selected layer (or its mask) – within the selection",
                        )
                        .clicked()
                    {
                        ui.close_menu();
                        self.copy();
                    }
                    if ui
                        .add_enabled(
                            has_doc,
                            egui::Button::new("Paste").shortcut_text(keys.text("edit.paste")),
                        )
                        .on_hover_text("As a new layer – or into the mask while painting on it")
                        .clicked()
                    {
                        ui.close_menu();
                        self.paste();
                    }
                    ui.separator();
                    let has_selection = self.doc.as_ref().is_some_and(|d| d.selection().is_some());
                    for (label, id, what) in [
                        (
                            "Fill with foreground color",
                            "edit.fill_with_foreground_color",
                            SelectionEdit::FillForeground,
                        ),
                        (
                            "Fill with background color",
                            "edit.fill_with_background_color",
                            SelectionEdit::FillBackground,
                        ),
                        (
                            "Clear",
                            "edit.clear_selection_or_delete_layer",
                            SelectionEdit::Clear,
                        ),
                    ] {
                        if ui
                            .add_enabled(
                                has_selection,
                                egui::Button::new(label).shortcut_text(keys.text(id)),
                            )
                            .on_disabled_hover_text("Needs a selection")
                            .clicked()
                        {
                            ui.close_menu();
                            self.edit_selection(what);
                        }
                    }
                });

                ui.menu_button("Select", |ui| {
                    let has_selection = self.doc.as_ref().is_some_and(|d| d.selection().is_some());
                    if ui
                        .add_enabled(
                            has_doc,
                            egui::Button::new("All").shortcut_text(keys.text("select.select_all")),
                        )
                        .clicked()
                    {
                        ui.close_menu();
                        self.select_all();
                    }
                    if ui
                        .add_enabled(
                            has_selection,
                            egui::Button::new("Deselect")
                                .shortcut_text(keys.text("select.deselect")),
                        )
                        .clicked()
                    {
                        ui.close_menu();
                        self.deselect();
                    }
                    if ui
                        .add_enabled(
                            has_doc,
                            egui::Button::new("Inverse")
                                .shortcut_text(keys.text("select.inverse_selection")),
                        )
                        .clicked()
                    {
                        ui.close_menu();
                        self.inverse_selection();
                    }
                    ui.separator();
                    ui.menu_button("Modify", |ui| {
                        ui.horizontal(|ui| {
                            ui.label("By");
                            ui.add(
                                egui::Slider::new(&mut self.modify_amount, 1.0..=100.0)
                                    .logarithmic(true)
                                    .suffix(" px")
                                    .fixed_decimals(0),
                            );
                        });
                        for op in Modify::ALL {
                            let tip = match op {
                                Modify::Expand => "Grow the selection outwards",
                                Modify::Contract => "Shrink the selection inwards",
                                Modify::Smooth => "Round off corners and jaggies",
                                Modify::Feather => "Soften the edge of the selection",
                            };
                            if ui
                                .add_enabled(has_selection, egui::Button::new(op.label()))
                                .on_hover_text(tip)
                                .clicked()
                            {
                                ui.close_menu();
                                self.modify_selection(op);
                            }
                        }
                    });
                    if ui
                        .add_enabled(
                            self.selected_vector().is_some(),
                            egui::Button::new("From vector paths")
                                .shortcut_text(keys.text("layer.selection_from_vector_paths")),
                        )
                        .clicked()
                    {
                        ui.close_menu();
                        self.vector_to_selection();
                    }
                    if ui
                        .add_enabled(
                            has_selection,
                            egui::Button::new("To vector layer")
                                .shortcut_text(keys.text("select.selection_to_vector_layer")),
                        )
                        .on_hover_text("New vector layer with the outline of the selection as path")
                        .clicked()
                    {
                        ui.close_menu();
                        action = Some(LayerAction::SelectionToVector);
                    }
                    if ui
                        .add_enabled(
                            has_doc,
                            egui::Button::new("From layer transparency").shortcut_text(
                                keys.text("select.selection_from_layer_transparency"),
                            ),
                        )
                        .on_hover_text(
                            "Select the visible pixels of the selected layer
                             (Ctrl+click the layer name; Shift: add, Alt: subtract)",
                        )
                        .clicked()
                    {
                        ui.close_menu();
                        self.alpha_to_selection();
                    }
                    ui.separator();
                    let has_mask = self
                        .doc
                        .as_ref()
                        .and_then(|d| d.selected().and_then(|id| d.state().layer(id)))
                        .is_some_and(|l| l.mask.is_some());
                    if ui
                        .add_enabled(has_mask, egui::Button::new("Load from layer mask"))
                        .on_hover_text("Ctrl+click the ◑ of a layer")
                        .clicked()
                    {
                        ui.close_menu();
                        action = Some(LayerAction::Mask(MaskAction::ToSelection));
                    }
                });

                ui.menu_button("Image", |ui| {
                    ui.menu_button("Mode", |ui| {
                        let current = self.doc.as_ref().map(Document::depth);
                        for depth in BitDepth::ALL {
                            let label = format!("{} per channel", depth.label());
                            if ui.radio(current == Some(depth), label).clicked() {
                                ui.close_menu();
                                self.set_depth(depth);
                            }
                        }
                        ui.separator();
                        ui.weak("Layers keep their precision – switching back restores it");
                    });
                    ui.separator();
                    if ui
                        .add_enabled(has_doc, egui::Button::new("Image size…"))
                        .clicked()
                    {
                        ui.close_menu();
                        self.open_image_size();
                    }
                    if ui
                        .add_enabled(has_doc, egui::Button::new("Canvas size…"))
                        .clicked()
                    {
                        ui.close_menu();
                        self.open_canvas_size();
                    }
                    let has_sel = self.doc.as_ref().is_some_and(|d| d.selection().is_some());
                    if ui
                        .add_enabled(has_sel, egui::Button::new("Crop to selection"))
                        .clicked()
                    {
                        ui.close_menu();
                        self.crop_to_selection();
                    }
                    ui.separator();
                    for t in effects::TRANSFORMS {
                        if ui
                            .add_enabled(has_doc, egui::Button::new(t.label))
                            .clicked()
                        {
                            ui.close_menu();
                            self.transform(t);
                        }
                    }
                });

                ui.menu_button("Layer", |ui| {
                    layer_add_menus(ui, &mut action);
                    ui.separator();
                    for (label, id, a) in [
                        ("Duplicate", "layer.duplicate_layer", LayerAction::Duplicate),
                        ("Delete", "layer.delete_layer", LayerAction::Delete),
                        (
                            "Move up",
                            "layer.move_layer_up",
                            LayerAction::Move { up: true },
                        ),
                        (
                            "Move down",
                            "layer.move_layer_down",
                            LayerAction::Move { up: false },
                        ),
                    ] {
                        let button = egui::Button::new(label).shortcut_text(keys.text(id));
                        if ui.add_enabled(has_doc, button).clicked() {
                            action = Some(a);
                            ui.close_menu();
                        }
                    }
                    let can_mask = self
                        .doc
                        .as_ref()
                        .and_then(|d| d.selected().and_then(|id| d.state().layer(id)))
                        .is_some_and(|l| l.mask.is_none());
                    if ui
                        .add_enabled(can_mask, egui::Button::new("Add mask"))
                        .on_hover_text("With a selection, the selection becomes the mask")
                        .clicked()
                    {
                        action = Some(LayerAction::Mask(MaskAction::Add { hide: false }));
                        ui.close_menu();
                    }
                    ui.menu_button("Group into container", |ui| {
                        for depth in CONTAINER_DEPTHS {
                            let label = container_depth_label(depth);
                            let id = format!(
                                "layer.group_into_{}",
                                search::slug(&layers::container_name(depth))
                            );
                            let button = egui::Button::new(label).shortcut_text(keys.text(&id));
                            if ui.add_enabled(has_doc, button).clicked() {
                                action = Some(LayerAction::GroupInto(depth));
                                ui.close_menu();
                            }
                        }
                    });
                    let is_container = self
                        .doc
                        .as_ref()
                        .and_then(|d| d.selected().and_then(|id| d.state().layer(id)))
                        .is_some_and(|l| l.as_container().is_some());
                    if ui
                        .add_enabled(
                            is_container,
                            egui::Button::new("Ungroup container")
                                .shortcut_text(keys.text("layer.ungroup_container")),
                        )
                        .clicked()
                    {
                        action = Some(LayerAction::Ungroup);
                        ui.close_menu();
                    }
                    ui.separator();
                    let generator = match self.paint_block() {
                        Some(PaintBlock::Convertible(id)) => Some(id),
                        _ => None,
                    };
                    if ui
                        .add_enabled(
                            generator.is_some(),
                            egui::Button::new("Convert to pixel layer"),
                        )
                        .on_hover_text("Turns the selected generator layer into a paintable image")
                        .clicked()
                    {
                        ui.close_menu();
                        if let Some(id) = generator {
                            self.rasterize(id);
                        }
                    }
                    ui.separator();
                    if ui
                        .add_enabled(has_doc, egui::Button::new("Flatten image"))
                        .clicked()
                    {
                        action = Some(LayerAction::Flatten);
                        ui.close_menu();
                    }
                });

                ui.menu_button("AI", |ui| self.ai_menu(ui));

                ui.menu_button("View", |ui| {
                    if ui
                        .add(
                            egui::Button::new("Fit to window")
                                .shortcut_text(keys.text("view.fit_on_screen")),
                        )
                        .clicked()
                    {
                        self.canvas.request_fit();
                        ui.close_menu();
                    }
                    if ui
                        .add(
                            egui::Button::new("100 %")
                                .shortcut_text(keys.text("view.actual_pixels")),
                        )
                        .clicked()
                    {
                        self.canvas.set_zoom(1.0);
                        ui.close_menu();
                    }
                    if ui
                        .add(egui::Button::new("Zoom in").shortcut_text(keys.text("view.zoom_in")))
                        .clicked()
                    {
                        self.canvas.step_zoom(true);
                        ui.close_menu();
                    }
                    if ui
                        .add(
                            egui::Button::new("Zoom out").shortcut_text(keys.text("view.zoom_out")),
                        )
                        .clicked()
                    {
                        self.canvas.step_zoom(false);
                        ui.close_menu();
                    }
                    ui.separator();
                    ui.menu_button("View transform (32-bit)", |ui| {
                        for view in ViewTransform::ALL {
                            if ui
                                .radio(self.view == view, view.label())
                                .on_hover_text(view.tip())
                                .clicked()
                            {
                                self.view = view;
                                ui.close_menu();
                            }
                        }
                    });
                    if ui.button("Reset exposure").clicked() {
                        self.exposure = 0.0;
                        ui.close_menu();
                    }
                });

                ui.menu_button("Settings", |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Interface brightness");
                        ui.add(
                            egui::Slider::new(&mut self.ui_brightness, 0.0..=100.0)
                                .suffix(" %")
                                .fixed_decimals(0),
                        );
                        if ui
                            .small_button("Reset")
                            .on_hover_text("Dark grey (default)")
                            .clicked()
                        {
                            self.ui_brightness = DEFAULT_UI_BRIGHTNESS;
                        }
                    });
                    ui.separator();
                    if ui.button("Performance…").clicked() {
                        self.performance_dialog = Some(self.performance);
                        ui.close_menu();
                    }
                    if ui
                        .button("Keyboard shortcuts…")
                        .on_hover_text("Assign keys to any command – or edit shortcuts.txt")
                        .clicked()
                    {
                        self.open_shortcut_editor();
                        ui.close_menu();
                    }
                });
            });
        });
        if let Some(a) = action {
            self.run_action(a);
        }
    }

    fn tool_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("tools")
            .resizable(false)
            .exact_width(170.0)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.heading("Tools");
                ui.add_space(4.0);
                for (i, tool) in self.tools.iter().enumerate() {
                    let id = format!("tool.{}", search::slug(tool.name()));
                    let button = egui::Button::new(tool.name())
                        .selected(self.active_tool == i)
                        .shortcut_text(self.keymap.text(&id))
                        .min_size(egui::vec2(150.0, 24.0));
                    if ui.add(button).clicked() {
                        self.active_tool = i;
                    }
                }

                ui.add_space(8.0);
                ui.separator();
                ui.label("Paint on");
                ui.horizontal(|ui| {
                    let mut target = self.mask_target;
                    ui.selectable_value(&mut target, false, "Pixels");
                    ui.selectable_value(&mut target, true, "Mask")
                        .on_hover_text(
                            "Paint on the layer's mask – black hides, white reveals.\n\
                             Or click the ◑ next to the layer.",
                        );
                    if target != self.mask_target {
                        self.toggle_mask_target();
                    }
                });

                let tool = &self.tools[self.active_tool];
                let (options, hint) = (tool.options(), tool.hint());
                if !options.is_empty() || !hint.is_empty() {
                    ui.add_space(6.0);
                    ui.separator();
                    ui.strong(tool.name());
                }
                let s = &mut self.tool_state;
                let percent = |ui: &mut egui::Ui, label: &str, v: &mut f32| {
                    ui.label(label);
                    let mut pct = *v * 100.0;
                    if ui
                        .add(
                            egui::Slider::new(&mut pct, 0.0..=100.0)
                                .suffix(" %")
                                .fixed_decimals(0),
                        )
                        .changed()
                    {
                        *v = pct / 100.0;
                    }
                };
                for opt in options {
                    match opt {
                        Opt::Color => {
                            ui.label("Colors");
                            ui.horizontal(|ui| {
                                params::color_button(ui, &mut s.color);
                                params::color_button(ui, &mut s.background);
                                if ui
                                    .small_button("↔")
                                    .on_hover_text("Swap foreground and background (X)")
                                    .clicked()
                                {
                                    s.swap_colors();
                                }
                                if ui
                                    .small_button("⟲")
                                    .on_hover_text("Black and white (D)")
                                    .clicked()
                                {
                                    s.default_colors();
                                }
                            })
                            .response
                            .on_hover_text("Foreground and background color");
                        }
                        Opt::Size => {
                            ui.label("Size");
                            ui.add(
                                egui::Slider::new(&mut s.size, 1.0..=500.0)
                                    .logarithmic(true)
                                    .suffix(" px")
                                    .fixed_decimals(0),
                            );
                        }
                        Opt::Hardness => percent(ui, "Hardness", &mut s.hardness),
                        Opt::Strength => percent(ui, "Strength", &mut s.strength),
                        Opt::Feather => {
                            ui.label("Soft edge");
                            ui.add(
                                egui::Slider::new(&mut s.feather, 0.0..=200.0)
                                    .logarithmic(true)
                                    .smallest_positive(0.1)
                                    .suffix(" px")
                                    .fixed_decimals(1),
                            );
                        }
                        Opt::Tolerance => percent(ui, "Tolerance", &mut s.tolerance),
                        Opt::FillTolerance => percent(ui, "Tolerance", &mut s.fill_tolerance),
                        Opt::Contiguous => {
                            ui.checkbox(&mut s.contiguous, "Contiguous");
                        }
                        Opt::Combine => {
                            egui::Grid::new("combine").num_columns(2).show(ui, |ui| {
                                for (i, op) in Combine::ALL.into_iter().enumerate() {
                                    let button = egui::Button::new(op.label())
                                        .selected(s.combine == op)
                                        .min_size(egui::vec2(70.0, 0.0));
                                    if ui.add(button).on_hover_text(op.tip()).clicked() {
                                        s.combine = op;
                                    }
                                    if i % 2 == 1 {
                                        ui.end_row();
                                    }
                                }
                            });
                        }
                    }
                }
                self.frame_panel(ui);
                if !hint.is_empty() {
                    ui.add_space(4.0);
                    ui.weak(hint);
                }
            });
    }

    fn layer_panel(&mut self, ctx: &egui::Context) {
        let mut action = None;
        let keymap = self.keymap.clone();
        egui::SidePanel::right("layers")
            .resizable(true)
            .default_width(290.0)
            .min_width(240.0)
            .show(ctx, |ui| {
                let Some(doc) = &mut self.doc else { return };
                ui.add_space(6.0);
                ui.heading("Layers");
                ui.horizontal_wrapped(|ui| layer_add_menus(ui, &mut action));
                ui.horizontal_wrapped(|ui| {
                    let has = doc.selected().is_some();
                    let can_mask = doc
                        .selected()
                        .and_then(|id| doc.state().layer(id))
                        .is_some_and(|l| l.mask.is_none());
                    let mask_tip = if doc.selection().is_some() {
                        "Add a mask from the selection – selected areas stay visible"
                    } else {
                        "Add a white mask – paint black to hide parts of the layer"
                    };
                    if ui
                        .add_enabled(can_mask, egui::Button::new("◑ Mask"))
                        .on_hover_text(mask_tip)
                        .on_disabled_hover_text("Select a layer without a mask")
                        .clicked()
                    {
                        action = Some(LayerAction::Mask(MaskAction::Add { hide: false }));
                    }
                    let with_keys = |what: &str, id: &str| {
                        let k = keymap.text(id);
                        if k.is_empty() {
                            what.to_owned()
                        } else {
                            format!("{what} ({k})")
                        }
                    };
                    for (label, tip, a) in [
                        (
                            "⏶",
                            with_keys("Move up – into or out of containers", "layer.move_layer_up"),
                            LayerAction::Move { up: true },
                        ),
                        (
                            "⏷",
                            with_keys(
                                "Move down – into or out of containers",
                                "layer.move_layer_down",
                            ),
                            LayerAction::Move { up: false },
                        ),
                        (
                            "Duplicate",
                            with_keys(
                                "Duplicate – with a selection only the selected part",
                                "layer.duplicate_layer",
                            ),
                            LayerAction::Duplicate,
                        ),
                        (
                            "Delete",
                            with_keys("Delete", "layer.delete_layer"),
                            LayerAction::Delete,
                        ),
                    ] {
                        if ui
                            .add_enabled(has, egui::Button::new(label))
                            .on_hover_text(tip)
                            .clicked()
                        {
                            action = Some(a);
                        }
                    }
                });
                ui.separator();

                ui.horizontal(|ui| {
                    let sel = doc.selected();
                    let is_pass = sel.is_some_and(|id| doc.state().is_pass(id));
                    let can_pass = sel
                        .and_then(|id| doc.state().layer(id))
                        .is_some_and(Layer::can_be_pass);
                    if is_pass {
                        if ui
                            .button("⏶ To layers")
                            .on_hover_text("Show this layer in the image again")
                            .clicked()
                        {
                            action = Some(LayerAction::FromPasses);
                        }
                    } else if ui
                        .add_enabled(can_pass, egui::Button::new("⏷ To passes"))
                        .on_hover_text("Hide the layer from the image – masks can still link to it")
                        .on_disabled_hover_text(
                            "Only image, vector and generator layers can become passes",
                        )
                        .clicked()
                    {
                        action = Some(LayerAction::ToPasses);
                    }
                });
                ui.separator();

                let before = doc.state().clone();
                let mut changed = false;
                egui::ScrollArea::vertical()
                    .id_salt("layer_list")
                    .max_height(ui.available_height() * 0.45)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        let selected = doc.selected();
                        let mut select = None;
                        let mut select_mask = None;
                        let mut load_mask = None;
                        let mut load_alpha = false;
                        let (ctrl, shift) = (self.modifiers.command, self.modifiers.shift);
                        let mut dropped: Option<(LayerId, DropAt)> = None;
                        for row in doc.state().rows(&self.collapsed) {
                            let Some(layer) = doc.state_mut().layer_mut(row.id) else {
                                continue;
                            };
                            let is_container = layer.as_container().is_some();
                            let row_response = ui
                                .horizontal(|ui| {
                                    ui.add_space(row.level as f32 * 14.0);
                                    if row.member {
                                        ui.add_space(16.0);
                                    }
                                    if layer.as_container().is_some() {
                                        let open = !self.collapsed.contains(&layer.id);
                                        if ui
                                            .small_button(if open { "⏷" } else { "⏵" })
                                            .on_hover_text(if open { "Collapse" } else { "Expand" })
                                            .clicked()
                                        {
                                            if open {
                                                self.collapsed.insert(layer.id);
                                            } else {
                                                self.collapsed.remove(&layer.id);
                                            }
                                        }
                                    }
                                    changed |= ui
                                        .checkbox(&mut layer.visible, "")
                                        .on_hover_text("Visible")
                                        .changed();
                                    let short = short_name(&layer.name);
                                    let long = short != layer.name;
                                    let mut text = egui::RichText::new(short);
                                    if row.hidden || row.orphan {
                                        text = text.weak();
                                    }
                                    if layer.as_container().is_some() {
                                        text = text.strong();
                                    }
                                    let here = selected == Some(layer.id);
                                    let hover = if long {
                                        format!("{}\n{LAYER_NAME_TIP}", layer.name)
                                    } else {
                                        LAYER_NAME_TIP.to_owned()
                                    };
                                    let name = ui
                                        .selectable_label(here && !self.mask_target, text)
                                        .interact(egui::Sense::drag())
                                        .on_hover_text(hover);
                                    if name.drag_started() {
                                        name.dnd_set_drag_payload(layer.id);
                                    }
                                    if name.clicked() {
                                        select = Some(layer.id);
                                        if ctrl {
                                            load_alpha = true;
                                        }
                                    }
                                    if let Some(m) = &mut layer.mask {
                                        let mut icon = egui::RichText::new("◑");
                                        if !m.enabled {
                                            icon = icon.weak().strikethrough();
                                        }
                                        if ui
                                            .selectable_label(here && self.mask_target, icon)
                                            .on_hover_text(
                                                "Mask – click to paint on it\n\
                                             Ctrl+click: load as selection\n\
                                             Shift+click: turn on/off",
                                            )
                                            .clicked()
                                        {
                                            if ctrl {
                                                load_mask = Some(layer.id);
                                            } else if shift {
                                                m.enabled = !m.enabled;
                                                changed = true;
                                            } else {
                                                select_mask = Some(layer.id);
                                            }
                                        }
                                    }
                                    let kind = if row.orphan {
                                        "no image below"
                                    } else {
                                        layer.kind_label()
                                    };
                                    ui.weak(kind);
                                })
                                .response;
                            dropped =
                                dropped.or(drop_zone(ui, &row_response, row.id, is_container));
                        }
                        if let Some(id) = select {
                            doc.select(id);
                            self.mask_target = false;
                            if load_alpha {
                                action = Some(LayerAction::AlphaToSelection);
                            }
                        }
                        if let Some(id) = select_mask {
                            doc.select(id);
                            self.mask_target = true;
                        }
                        if let Some(id) = load_mask {
                            doc.select(id);
                            action = Some(LayerAction::Mask(MaskAction::ToSelection));
                        }

                        // Passes: nicht angezeigt, Masken können darauf verlinken
                        ui.add_space(6.0);
                        ui.separator();
                        let header = ui
                            .horizontal(|ui| {
                                ui.strong("Passes");
                                ui.weak("not shown – masks link to them");
                            })
                            .response;
                        // Auf die Überschrift ziehen: in die Passes
                        let mut to_passes = None;
                        if header.dnd_hover_payload::<LayerId>().is_some() {
                            ui.painter().rect_stroke(
                                header.rect,
                                2.0,
                                ui.visuals().selection.stroke,
                            );
                        }
                        if let Some(id) = header.dnd_release_payload::<LayerId>() {
                            to_passes = Some(*id);
                        }
                        let rows = doc.state().pass_rows();
                        if rows.is_empty() {
                            ui.weak(
                                "Move image, vector or generator layers here with ⏷ To passes.",
                            );
                        }
                        let mut select_pass = None;
                        for row in rows {
                            let Some(layer) = doc.state().pass(row.id) else {
                                continue;
                            };
                            let row_response = ui
                                .horizontal(|ui| {
                                    ui.add_space(20.0);
                                    let here = selected == Some(layer.id);
                                    let name = ui
                                        .selectable_label(here, short_name(&layer.name))
                                        .interact(egui::Sense::drag())
                                        .on_hover_text(format!(
                                            "{}\nSelected passes are shown alone on the canvas\n\
                                             Drag to move it",
                                            layer.name
                                        ));
                                    if name.drag_started() {
                                        name.dnd_set_drag_payload(layer.id);
                                    }
                                    if name.clicked() {
                                        select_pass = Some(layer.id);
                                    }
                                    ui.weak(layer.kind_label());
                                })
                                .response;
                            dropped = dropped.or(drop_zone(ui, &row_response, row.id, false));
                        }
                        if let Some(id) = select_pass {
                            doc.select(id);
                            self.mask_target = false;
                        }
                        // Gezogene Ebene ablegen – ein Undo-Schritt
                        if let Some(id) = to_passes {
                            if doc.apply(|s| s.move_to_passes(id)) {
                                doc.select(id);
                            } else {
                                self.status =
                                    "Only image, vector and generator layers can be passes"
                                        .to_owned();
                            }
                        }
                        if let Some((id, drop)) = dropped {
                            if doc.apply(|s| s.move_to(id, drop)) {
                                doc.select(id);
                            } else {
                                self.status = "The layer can't go there".to_owned();
                            }
                        }
                    });

                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt("properties")
                    .show(ui, |ui| {
                        let has_selection = doc.selection().is_some();
                        let passes = doc
                            .state()
                            .passes
                            .iter()
                            .map(|l| (l.id, l.name.clone()))
                            .collect();
                        let mut mask_ui = MaskUi {
                            passes,
                            target: &mut self.mask_target,
                            overlay: &mut self.show_mask_overlay,
                            has_selection,
                            // Die Zwischenablage des Systems kann auch etwas haben
                            has_clipboard: true,
                        };
                        changed |= properties_ui(ui, doc, &mut action, &mut mask_ui);
                    });

                if changed {
                    doc.interact(before);
                }
            });
        if let Some(a) = action {
            self.run_action(a);
        }
    }

    fn status_bar(&mut self, ctx: &egui::Context) {
        let rendering = self.rendering();
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if let Some(doc) = &self.doc {
                    let (w, h) = doc.size();
                    ui.label(format!("{w} × {h} px"));
                    ui.separator();
                    ui.label(doc.depth().label());
                    if let Some(id) = doc.selected() {
                        let depth = doc.state().inner_depth(id);
                        if depth != doc.depth() {
                            ui.label(format!("(layer: {})", depth.label()))
                                .on_hover_text(
                                    "The selected layer is in a container with its own bit depth",
                                );
                        }
                    }
                    ui.separator();
                    if doc.depth() == BitDepth::F32 {
                        ui.add(
                            egui::Slider::new(&mut self.exposure, -8.0..=8.0)
                                .text("Exposure")
                                .suffix(" EV")
                                .fixed_decimals(1),
                        )
                        .on_hover_text("Display only – the image itself is unchanged");
                        egui::ComboBox::from_id_salt("view_transform")
                            .selected_text(self.view.label())
                            .show_ui(ui, |ui| {
                                for view in ViewTransform::ALL {
                                    ui.selectable_value(&mut self.view, view, view.label())
                                        .on_hover_text(view.tip());
                                }
                            })
                            .response
                            .on_hover_text("View transform – display only, the image is unchanged");
                        ui.separator();
                    }
                    if self.mask_target {
                        ui.colored_label(egui::Color32::from_rgb(230, 90, 90), "◑ Mask")
                            .on_hover_text(
                                "Painting on the mask – click the layer name for its pixels",
                            );
                        ui.separator();
                    }
                    let mb = doc.history_bytes() as f64 / (1024.0 * 1024.0);
                    ui.label(format!("Undo {mb:.0} MB"));
                    ui.separator();
                }
                ui.menu_button(format!("{:.0} %", self.canvas.zoom() * 100.0), |ui| {
                    if ui
                        .add(
                            egui::Button::new("Fit to window")
                                .shortcut_text(self.keymap.text("view.fit_on_screen")),
                        )
                        .clicked()
                    {
                        self.canvas.request_fit();
                        ui.close_menu();
                    }
                    for z in ZOOM_STEPS {
                        if ui.button(format!("{:.0} %", z * 100.0)).clicked() {
                            self.canvas.set_zoom(z);
                            ui.close_menu();
                        }
                    }
                })
                .response
                .on_hover_text(
                    "Zoom (mouse wheel, Ctrl+Plus / Ctrl+Minus, Ctrl+0 fit, Ctrl+1 100 %)",
                );
                if let Some([x, y]) = self.cursor {
                    ui.separator();
                    ui.label(format!("x {:.0}, y {:.0}", x.floor(), y.floor()));
                }
                ui.separator();
                if rendering {
                    ui.spinner();
                    ui.label("Rendering…");
                } else {
                    ui.weak(format!("{:.0} ms", self.render_ms));
                }
                ui.separator();
                ui.label(&self.status);
            });
        });
    }

    /// Ameisenlinie neu berechnen, wenn sich die Auswahl geändert hat.
    fn refresh_ants(&mut self) {
        let sel = self.doc.as_ref().and_then(|d| d.selection());
        match sel {
            None => self.ants = None,
            Some(sel) => {
                let key = Arc::as_ptr(sel) as usize;
                if self.ants.as_ref().map(|(k, _)| *k) != Some(key) {
                    self.ants = Some((key, selection::outline(sel)));
                }
            }
        }
    }

    fn central(&mut self, ctx: &egui::Context) {
        self.sync_vector_tools();
        self.refresh_display();
        self.refresh_ants();
        let overlay = self.refresh_mask_display();
        let frame = self.frame_overlay();
        let frame_cursor = self.cursor.and_then(|p| self.frame_cursor(p));
        egui::CentralPanel::default()
            .frame(egui::Frame::none())
            .show(ctx, |ui| {
                if self.doc.is_none() {
                    ui.centered_and_justified(|ui| {
                        ui.label("Open an image (Ctrl+O) or drop it here")
                    });
                    return;
                }
                if self.composite.is_none() {
                    ui.centered_and_justified(|ui| ui.spinner());
                    return;
                }
                let tool = &self.tools[self.active_tool];
                let blocked = tool.modifies_image() && self.paint_block().is_some();
                let brush = tool
                    .uses_size()
                    .then_some(self.tool_state.size)
                    .filter(|_| !blocked);
                let view = CanvasView {
                    image: &self.display.image,
                    key: self.display.revision,
                    partial: self.display.partial,
                    overlay: overlay.then_some(Overlay {
                        image: &self.mask_display.image,
                        key: self.mask_display.revision,
                        partial: self.mask_display.partial,
                    }),
                    outline: tool.outline(),
                    ants: self.ants.as_ref().map(|(_, segs)| segs.as_slice()),
                    vector: self.vector_overlay(),
                    frame,
                    brush,
                };
                let events = self.canvas.show(ui, view);
                if events.hover.is_some() {
                    if let Some(icon) = frame_cursor {
                        ui.ctx().set_cursor_icon(icon);
                    } else if blocked {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::NotAllowed);
                    } else if self.tools[self.active_tool].selects()
                        || self.tools[self.active_tool].edits_vector()
                    {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                    }
                }
                self.handle_canvas_events(events);
            });
    }

    fn new_image_dialog(&mut self, ctx: &egui::Context) {
        let Some(dialog) = &mut self.new_dialog else {
            return;
        };
        let mut open = true;
        let mut create = false;
        egui::Window::new("New image")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                egui::Grid::new("new_grid").num_columns(2).show(ui, |ui| {
                    ui.label("Width");
                    ui.add(
                        egui::DragValue::new(&mut dialog.width)
                            .range(1..=16384)
                            .suffix(" px"),
                    );
                    ui.end_row();
                    ui.label("Height");
                    ui.add(
                        egui::DragValue::new(&mut dialog.height)
                            .range(1..=16384)
                            .suffix(" px"),
                    );
                    ui.end_row();
                    ui.label("Bit depth");
                    ui.horizontal(|ui| {
                        for depth in BitDepth::ALL {
                            ui.radio_value(&mut dialog.depth, depth, depth.label());
                        }
                    });
                    ui.end_row();
                    ui.label("Content");
                    let names: Vec<String> = ["White", "Transparent"]
                        .into_iter()
                        .map(String::from)
                        .chain(
                            generators::GENERATORS
                                .iter()
                                .map(|g| format!("Generator: {}", g.name())),
                        )
                        .collect();
                    egui::ComboBox::from_id_salt("new_background")
                        .selected_text(&names[dialog.background])
                        .show_ui(ui, |ui| {
                            for (i, n) in names.iter().enumerate() {
                                ui.selectable_value(&mut dialog.background, i, n);
                            }
                        });
                    ui.end_row();
                });
                create = ui.button("Create").clicked();
            });

        if create {
            let (w, h, depth, bg) = (dialog.width, dialog.height, dialog.depth, dialog.background);
            self.new_dialog = None;
            self.set_document(blank_document(w, h, depth, bg));
            self.status = format!("New image {w} × {h}, {}", depth.label());
        } else if !open {
            self.new_dialog = None;
        }
    }

    fn export_window(&mut self, ctx: &egui::Context) {
        let Some(d) = &mut self.export_dialog else {
            return;
        };
        let source = self.doc.as_ref().map_or(BitDepth::U8, Document::depth);
        let mut open = true;
        let mut go = false;
        egui::Window::new("Export")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(
                    d.path
                        .file_name()
                        .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
                );
                ui.add_space(4.0);
                egui::Grid::new("export_grid").num_columns(2).show(ui, |ui| {
                    ui.label("Bit depth");
                    ui.horizontal(|ui| {
                        for &depth in d.depths {
                            ui.radio_value(&mut d.depth, depth, depth.label());
                        }
                    });
                    ui.end_row();
                    let reduces = d.depth.bytes_per_channel() < source.bytes_per_channel();
                    ui.label("");
                    ui.add_enabled(reduces, egui::Checkbox::new(&mut d.dither, "Dither"))
                        .on_hover_text("Avoids banding when reducing the bit depth");
                    ui.end_row();
                    if source == BitDepth::F32 {
                        ui.label("");
                        ui.checkbox(&mut d.bake_view, "Apply view transform and exposure")
                            .on_hover_text(
                                "Saves what you see on screen. Off: plain sRGB, values above 1.0 clip.",
                            );
                        ui.end_row();
                    }
                    if let Some(q) = &mut d.quality {
                        ui.label("Quality");
                        ui.add(egui::Slider::new(q, 1..=100));
                        ui.end_row();
                    }
                });
                ui.add_space(6.0);
                go = ui.button("Export").clicked();
            });
        if go {
            let d = self.export_dialog.take().expect("dialog is open");
            let options = ExportOptions {
                depth: Some(d.depth),
                dither: d.dither,
                view: d.bake_view.then_some((self.exposure, self.view)),
                quality: d.quality.unwrap_or(90),
            };
            self.write_export(&d.path, options);
        } else if !open {
            self.export_dialog = None;
        }
    }

    fn rasterize_window(&mut self, ctx: &egui::Context) {
        let Some(id) = self.rasterize_dialog else {
            return;
        };
        let Some(name) = self
            .doc
            .as_ref()
            .and_then(|d| d.state().layer(id))
            .map(|l| l.name.clone())
        else {
            self.rasterize_dialog = None;
            return;
        };
        let mut open = true;
        let mut convert = false;
        let mut cancel = false;
        egui::Window::new("Convert to pixels")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(format!("\"{name}\" is a generator or vector layer and can't be painted on."));
                ui.label("Convert it to a pixel layer? Its settings or paths are replaced by the current image.");
                ui.weak("Effects on the layer stay. Undo (Ctrl+Z) brings it back.");
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    convert = ui.button("Convert to pixel layer").clicked();
                    cancel = ui.button("Cancel").clicked();
                });
            });
        if convert {
            self.rasterize_dialog = None;
            self.rasterize(id);
        } else if cancel || !open {
            self.rasterize_dialog = None;
        }
    }

    /// Farbige Pixel in eine Maske: welcher Kanal?
    fn paste_window(&mut self, ctx: &egui::Context) {
        let Some((id, pixels)) = self.paste_dialog.clone() else {
            return;
        };
        let mut open = true;
        let mut chosen = None;
        egui::Window::new("Paste into mask")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label("The copied pixels have color. Which channel becomes the mask?");
                ui.weak(
                    "White shows the layer, black hides it. Transparent pixels count as black.",
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    for ch in Channel::COLOR {
                        if ui.button(ch.label()).clicked() {
                            chosen = Some(ch);
                        }
                    }
                });
            });
        if let Some(ch) = chosen {
            self.paste_dialog = None;
            self.apply_mask_paste(id, &pixels, ch);
        } else if !open {
            self.paste_dialog = None;
        }
    }

    fn performance_window(&mut self, ctx: &egui::Context) {
        let Some(p) = &mut self.performance_dialog else {
            return;
        };
        let mut open = true;
        let mut apply = false;
        egui::Window::new("Performance")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .show(ctx, |ui| {
                let cores = Performance::available_cores();
                ui.add(
                    egui::Slider::new(&mut p.threads, 1..=cores).text("CPU cores for rendering"),
                )
                .on_hover_text("The rest stays free for other programs");
                ui.checkbox(&mut p.low_priority, "Render with low priority")
                    .on_hover_text(
                        "Music, videos and the browser take precedence and don't stutter",
                    );
                ui.checkbox(&mut p.partial, "Render only changed areas while painting")
                    .on_hover_text(
                        "Much faster with many layers. Turn off to compare against full renders.",
                    );
                ui.add_space(6.0);
                apply = ui.button("Apply").clicked();
            });
        if apply {
            self.performance = *p;
            self.worker.set_performance(*p);
            self.performance_dialog = None;
            self.status = format!("Rendering with {} cores", self.performance.threads);
        } else if !open {
            self.performance_dialog = None;
        }
    }

    fn update_window_title(&mut self, ctx: &egui::Context) {
        let title = match &self.doc {
            Some(doc) => format!(
                "{}{} ({}) – Pixelwerk",
                doc.name(),
                if doc.is_dirty() { " •" } else { "" },
                doc.depth().label(),
            ),
            None => "Pixelwerk".to_owned(),
        };
        if title != self.window_title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.window_title = title;
        }
    }
}

/// Untermenüs zum Hinzufügen von Generatoren, Effekten und Einstellungsebenen.
fn layer_add_menus(ui: &mut egui::Ui, action: &mut Option<LayerAction>) {
    if ui
        .button("+ Pixel layer")
        .on_hover_text("Empty transparent layer to paint on")
        .clicked()
    {
        *action = Some(LayerAction::AddPixelLayer);
        ui.close_menu();
    }
    if ui
        .button("+ Vector layer")
        .on_hover_text("Empty layer for paths – draw with the Pen (P)")
        .clicked()
    {
        *action = Some(LayerAction::AddVectorLayer);
        ui.close_menu();
    }
    if ui
        .button("+ Text layer")
        .on_hover_text("Editable text – or click on the canvas with the Text tool (T)")
        .clicked()
    {
        *action = Some(LayerAction::AddTextLayer);
        ui.close_menu();
    }
    if ui
        .button("+ Image…")
        .on_hover_text("Add an image file as a new layer")
        .clicked()
    {
        *action = Some(LayerAction::AddImage);
        ui.close_menu();
    }
    ui.menu_button("+ Generator", |ui| {
        for &g in generators::GENERATORS {
            if ui.button(g.name()).clicked() {
                *action = Some(LayerAction::AddGenerator(g));
                ui.close_menu();
            }
        }
    });
    ui.menu_button("+ Container", |ui| {
        for depth in CONTAINER_DEPTHS {
            if ui.button(container_depth_label(depth)).clicked() {
                *action = Some(LayerAction::AddContainer(depth));
                ui.close_menu();
            }
        }
    })
    .response
    .on_hover_text("Holds layers rendered in their own bit depth. Select it to add layers inside.");
    ui.menu_button("+ Effect", |ui| {
        for &e in effects::EFFECTS {
            if ui.button(e.name()).clicked() {
                *action = Some(LayerAction::AddEffect(e));
                ui.close_menu();
            }
        }
    })
    .response
    .on_hover_text("Applies to the selected image or generator layer");
    ui.menu_button("+ Adjustment", |ui| {
        for &e in effects::EFFECTS {
            if ui.button(e.name()).clicked() {
                *action = Some(LayerAction::AddAdjustment(e));
                ui.close_menu();
            }
        }
    })
    .response
    .on_hover_text("Adjustment layer: applies to everything below");
}

/// Eigenschaften der gewählten Ebene. Rückgabe: wurde etwas geändert?
/// Änderungen, die Pixel umrechnen (Bit-Tiefe eines Containers), kommen als `action`.
fn properties_ui(
    ui: &mut egui::Ui,
    doc: &mut Document,
    action: &mut Option<LayerAction>,
    mask_ui: &mut MaskUi,
) -> bool {
    let Some(id) = doc.selected() else {
        ui.weak("No layer selected");
        return false;
    };
    let (w, h) = doc.size();
    let (outer, inner) = (doc.state().depth_of(id), doc.state().inner_depth(id));
    let is_pass = doc.state().is_pass(id);
    let Some(layer) = doc.state_mut().layer_mut(id) else {
        return false;
    };
    let mut changed = false;

    egui::Grid::new(("layer_props", id))
        .num_columns(2)
        .spacing([8.0, 6.0])
        .show(ui, |ui| {
            ui.label("Name");
            changed |= ui.text_edit_singleline(&mut layer.name).changed();
            ui.end_row();

            ui.label("Opacity");
            let mut pct = layer.opacity * 100.0;
            if ui
                .add(
                    egui::Slider::new(&mut pct, 0.0..=100.0)
                        .suffix(" %")
                        .fixed_decimals(0),
                )
                .changed()
            {
                layer.opacity = pct / 100.0;
                changed = true;
            }
            ui.end_row();

            ui.label("Blend mode");
            egui::ComboBox::from_id_salt(("blend", id))
                .selected_text(layer.blend.label())
                .show_ui(ui, |ui| {
                    for mode in BlendMode::ALL {
                        changed |= ui
                            .selectable_value(&mut layer.blend, mode, mode.label())
                            .changed();
                    }
                });
            ui.end_row();
        });
    ui.separator();

    match &mut layer.kind {
        LayerKind::Container(c) => {
            ui.strong("Container");
            egui::Grid::new(("container", id))
                .num_columns(2)
                .spacing([8.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Bit depth");
                    egui::ComboBox::from_id_salt(("container_depth", id))
                        .selected_text(container_depth_label(c.depth))
                        .show_ui(ui, |ui| {
                            for depth in CONTAINER_DEPTHS {
                                if ui
                                    .selectable_label(
                                        c.depth == depth,
                                        container_depth_label(depth),
                                    )
                                    .clicked()
                                    && c.depth != depth
                                {
                                    *action = Some(LayerAction::SetContainerDepth(id, depth));
                                }
                            }
                        });
                    ui.end_row();
                    if inner == BitDepth::F32 && outer != BitDepth::F32 {
                        changed |= tone_ui(ui, id, &mut layer.tone);
                    }
                });
            if inner == outer {
                ui.weak(format!("Group – rendered in {}", inner.label()));
            } else {
                ui.weak(format!(
                    "Rendered in {}, converted to {} at the output",
                    inner.label(),
                    outer.label()
                ));
            }
            ui.weak("Select the container to add layers inside it.");
        }
        LayerKind::Image(r) => {
            ui.weak(format!("Image layer, {w} × {h} px, {}", r.depth().label()));
            if r.depth() > outer {
                if r.depth() == BitDepth::F32 {
                    egui::Grid::new(("image_tone", id))
                        .num_columns(2)
                        .spacing([8.0, 6.0])
                        .show(ui, |ui| {
                            changed |= tone_ui(ui, id, &mut layer.tone);
                        });
                }
                ui.weak(format!(
                    "Converted to {} for this list – the layer keeps its {} values",
                    outer.label(),
                    r.depth().label()
                ));
            }
            if ui
                .button("Select pixels")
                .on_hover_text(
                    "Selection from the layer's transparency (Ctrl+click the name)
                     Shift: add, Alt: subtract",
                )
                .clicked()
            {
                *action = Some(LayerAction::AlphaToSelection);
            }
            ui.weak("Brush, eraser and fill paint into this layer.");
        }
        LayerKind::Vector(shape) => {
            let points: usize = shape.paths.iter().map(|p| p.anchors.len()).sum();
            ui.weak(format!(
                "Vector layer, {} path(s), {points} point(s)",
                shape.paths.len()
            ));
            ui.horizontal(|ui| {
                changed |= ui.checkbox(&mut shape.fill, "Fill").changed();
                let before = shape.color;
                params::color_button(ui, &mut shape.color);
                changed |= before != shape.color;
            });
            ui.horizontal(|ui| {
                ui.label("Stroke");
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut shape.stroke)
                            .range(0.0..=500.0)
                            .speed(0.25)
                            .max_decimals(1)
                            .suffix(" px"),
                    )
                    .on_hover_text("Width of the outline (0: none) – open paths become lines")
                    .changed();
                let before = shape.stroke_color;
                params::color_button(ui, &mut shape.stroke_color);
                changed |= before != shape.stroke_color;
            });
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button("Make selection")
                    .on_hover_text("Shift: add, Alt: subtract")
                    .clicked()
                {
                    *action = Some(LayerAction::VectorToSelection);
                }
                if ui
                    .button("Convert to pixel layer")
                    .on_hover_text("Replace the paths by their pixels")
                    .clicked()
                {
                    *action = Some(LayerAction::Rasterize(id));
                }
            });
            ui.weak("Draw with the Pen (P), edit with Path select (A).");
        }
        LayerKind::Text(text) => {
            changed |= text_ui(ui, id, text);
            if ui
                .button("Convert to pixel layer")
                .on_hover_text("Replace the text by its pixels – it can't be edited as text then")
                .clicked()
            {
                *action = Some(LayerAction::Rasterize(id));
            }
            ui.weak("Click on the canvas with the Text tool (T) for new text, drag text to move it. Scale and rotate with Move / Transform (V).");
        }
        LayerKind::Generator { generator, values } => {
            ui.strong(generator.name());
            changed |= params_ui(ui, ("gen", id), generator.params(), values);
            if ui
                .button("Select pixels")
                .on_hover_text(
                    "Selection from the layer's transparency – Shift: add, Alt: subtract",
                )
                .clicked()
            {
                *action = Some(LayerAction::AlphaToSelection);
            }
        }
        LayerKind::Effect {
            effect,
            values,
            adjustment,
            link,
        } => {
            ui.strong(effect.name());
            if effect.uses_pass() {
                ui.horizontal(|ui| {
                    ui.label("Source");
                    changed |= pass_link_ui(ui, ("fx_source", id), link, &mask_ui.passes, "None")
                        .on_hover_text("The pass that drives this effect")
                        .changed();
                });
                if mask_ui.passes.is_empty() {
                    ui.weak(
                        "Move an image, vector or generator layer to the passes (⏷ To passes) to use it here.",
                    );
                } else if link.is_none() {
                    ui.weak("Choose a pass as source.");
                }
            }
            changed |= ui
                .checkbox(adjustment, "Adjustment layer")
                .on_hover_text("Applies to everything below instead of only the layer below")
                .changed();
            changed |= params_ui(ui, ("fx", id), effect.params(), values);
        }
    }
    ui.separator();
    if is_pass {
        ui.weak("Pass – not shown in the image. Masks can link to it (Mask ▸ Source).");
        return changed;
    }
    let is_image = matches!(layer.kind, LayerKind::Image(_));
    changed |= mask_section(ui, id, is_image, &mut layer.mask, action, mask_ui);
    changed
}

const LAYER_NAME_TIP: &str =
    "Click: edit the layer's pixels\nCtrl+click: select its pixels\nDrag: move it";

/// Gezogene Ebene über einer Zeile: zeigt, wo sie landet (Linie darüber/darunter, Rahmen =
/// in den Container), und meldet beim Loslassen (Ebene, Ziel).
fn drop_zone(
    ui: &egui::Ui,
    row: &egui::Response,
    target: LayerId,
    container: bool,
) -> Option<(LayerId, DropAt)> {
    let dragged = row.dnd_hover_payload::<LayerId>()?;
    if *dragged == target {
        return None;
    }
    let pos = ui.ctx().pointer_interact_pos()?;
    let r = row.rect;
    let t = (pos.y - r.top()) / r.height().max(1.0);
    let drop = if container && (0.3..0.7).contains(&t) {
        DropAt::Into(target)
    } else if t < 0.5 {
        DropAt::Above(target)
    } else {
        DropAt::Below(target)
    };
    let stroke = egui::Stroke::new(2.0_f32, ui.visuals().selection.bg_fill);
    let painter = ui.painter();
    match drop {
        DropAt::Above(_) => {
            painter.hline(r.x_range(), r.top(), stroke);
        }
        DropAt::Below(_) => {
            painter.hline(r.x_range(), r.bottom(), stroke);
        }
        DropAt::Into(_) => {
            painter.rect_stroke(r, 2.0, stroke);
        }
    }
    row.dnd_release_payload::<LayerId>().map(|d| (*d, drop))
}

/// Auswahl eines Passes samt Kanal (Masken, Effekte mit Pass-Eingabe). `none`: Beschriftung
/// ohne Link. Die Antwort ist „geändert“, wenn sich der Link geändert hat.
fn pass_link_ui(
    ui: &mut egui::Ui,
    salt: impl std::hash::Hash + Copy,
    link: &mut Option<PassLink>,
    passes: &[(LayerId, String)],
    none: &str,
) -> egui::Response {
    let mut changed = false;
    let current = match *link {
        None => none.to_owned(),
        Some(l) => passes
            .iter()
            .find(|(id, _)| *id == l.pass)
            .map_or_else(|| "Missing pass".to_owned(), |(_, n)| short_name(n)),
    };
    let mut response = egui::ComboBox::from_id_salt((salt, "pass"))
        .selected_text(current)
        .show_ui(ui, |ui| {
            if ui.selectable_label(link.is_none(), none).clicked() && link.is_some() {
                *link = None;
                changed = true;
            }
            for (pass, name) in passes {
                let on = link.is_some_and(|l| l.pass == *pass);
                if ui.selectable_label(on, name.as_str()).clicked() && !on {
                    *link = Some(PassLink {
                        pass: *pass,
                        channel: link.map_or(Channel::Luma, |l| l.channel),
                    });
                    changed = true;
                }
            }
        })
        .response;
    if let Some(l) = link {
        egui::ComboBox::from_id_salt((salt, "channel"))
            .selected_text(l.channel.label())
            .show_ui(ui, |ui| {
                for ch in Channel::ALL {
                    changed |= ui
                        .selectable_value(&mut l.channel, ch, ch.label())
                        .changed();
                }
            });
    }
    if changed {
        response.mark_changed();
    }
    response
}

/// Die Maske der gewählten Ebene. Rückgabe: wurde eine Einstellung geändert?
/// Änderungen an den Pixeln der Map kommen als `action` (eigener Undo-Schritt).
fn mask_section(
    ui: &mut egui::Ui,
    id: LayerId,
    is_image: bool,
    mask: &mut Option<Mask>,
    action: &mut Option<LayerAction>,
    mui: &mut MaskUi,
) -> bool {
    let mut act = |a| *action = Some(LayerAction::Mask(a));
    let Some(m) = mask else {
        ui.horizontal_wrapped(|ui| {
            ui.strong("Mask");
            let (reveal, hide) = if mui.has_selection {
                ("Reveal selection", "Hide selection")
            } else {
                ("Reveal all", "Hide all")
            };
            if ui
                .button(reveal)
                .on_hover_text(if mui.has_selection {
                    "New mask: the selection is white (shown), the rest black"
                } else {
                    "New white mask – paint black to hide parts of the layer"
                })
                .clicked()
            {
                act(MaskAction::Add { hide: false });
            }
            if ui
                .button(hide)
                .on_hover_text(if mui.has_selection {
                    "New mask: the selection is black (hidden), the rest white"
                } else {
                    "New black mask – paint white to show parts of the layer"
                })
                .clicked()
            {
                act(MaskAction::Add { hide: true });
            }
            if mui.has_clipboard && ui.button("Paste").clicked() {
                act(MaskAction::Paste);
            }
        });
        return false;
    };
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.strong("Mask");
        changed |= ui
            .checkbox(&mut m.enabled, "On")
            .on_hover_text("Off: the layer shows everywhere (the mask is kept). Shift+click ◑")
            .changed();
        ui.checkbox(mui.target, "Paint on mask")
            .on_hover_text("Brush, eraser, fill and gradient paint gray into the mask");
    });
    ui.horizontal(|ui| {
        ui.label("Source");
        changed |= pass_link_ui(ui, ("mask_source", id), &mut m.link, &mui.passes, "Own map")
            .on_hover_text("Use a pass instead of the painted map – changes to it apply at once")
            .changed();
    });
    if m.link.is_some() {
        ui.weak("Linked – painting changes the own map, which shows again when unlinked.");
    }
    ui.checkbox(mui.overlay, "Red overlay")
        .on_hover_text("\\ – shows hidden areas in red while painting on the mask");
    egui::Grid::new(("mask", id))
        .num_columns(2)
        .spacing([8.0, 6.0])
        .show(ui, |ui| {
            ui.label("Density");
            let mut pct = m.density * 100.0;
            if ui
                .add(
                    egui::Slider::new(&mut pct, 0.0..=100.0)
                        .suffix(" %")
                        .fixed_decimals(0),
                )
                .on_hover_text("How strongly black hides the layer")
                .changed()
            {
                m.density = pct / 100.0;
                changed = true;
            }
            ui.end_row();
            ui.label("Feather");
            changed |= ui
                .add(
                    egui::Slider::new(&mut m.feather, 0.0..=250.0)
                        .logarithmic(true)
                        .smallest_positive(0.1)
                        .suffix(" px")
                        .fixed_decimals(1),
                )
                .on_hover_text("Soft edge – the map itself stays unchanged")
                .changed();
            ui.end_row();
        });
    ui.horizontal_wrapped(|ui| {
        if ui
            .button("Invert")
            .on_hover_text("Swap black and white")
            .clicked()
        {
            act(MaskAction::Invert);
        }
        if ui
            .button("Select")
            .on_hover_text("Load the mask as selection (Ctrl+click ◑)")
            .clicked()
        {
            act(MaskAction::ToSelection);
        }
        if is_image
            && ui
                .button("Apply")
                .on_hover_text("Make hidden pixels transparent and remove the mask")
                .clicked()
        {
            act(MaskAction::Apply);
        }
    });
    ui.horizontal(|ui| {
        if ui.button("Copy").clicked() {
            act(MaskAction::Copy);
        }
        if ui
            .add_enabled(mui.has_clipboard, egui::Button::new("Paste"))
            .clicked()
        {
            act(MaskAction::Paste);
        }
        if ui.button("Delete mask").clicked() {
            act(MaskAction::Delete);
        }
    });
    changed
}

/// Rote Anzeige: Rot mit Deckkraft dort, wo die Maske die Ebene verbirgt.
fn mask_overlay(evaluated: &Raster) -> RgbaImage {
    let (w, h) = evaluated.dimensions();
    let data: Vec<u8> = mask::factors(evaluated)
        .chunks_exact(4)
        .flat_map(|p| {
            let hidden = 1.0 - p[0] as f32 / 65535.0;
            [235, 40, 40, (hidden * 0.55 * 255.0).round() as u8]
        })
        .collect();
    RgbaImage::from_raw(w, h, data).expect("Größe passt")
}

/// Profil und Belichtung für 32 Bit → 8/16 Bit (zwei Zeilen in einem Grid).
fn tone_ui(ui: &mut egui::Ui, id: LayerId, tone: &mut crate::layers::Tone) -> bool {
    let mut changed = false;
    ui.label("Output");
    egui::ComboBox::from_id_salt(("tone_output", id))
        .selected_text(tone.output.label())
        .show_ui(ui, |ui| {
            for view in ViewTransform::ALL {
                changed |= ui
                    .selectable_value(&mut tone.output, view, view.label())
                    .on_hover_text(view.tip())
                    .changed();
            }
        })
        .response
        .on_hover_text("How 32-bit values are brought into the lower bit depth");
    ui.end_row();
    ui.label("Exposure");
    changed |= ui
        .add(
            egui::Slider::new(&mut tone.exposure, -8.0..=8.0)
                .suffix(" EV")
                .fixed_decimals(1),
        )
        .changed();
    ui.end_row();
    changed
}

/// Neues Dokument; `background`: 0 = Weiß, 1 = Transparent, 2.. = Generator.
fn blank_document(width: u32, height: u32, depth: BitDepth, background: usize) -> Document {
    let layer = match background {
        0 => Layer::image("Background", Raster::filled(width, height, depth, [1.0; 4])),
        1 => Layer::image("Layer 1", Raster::filled(width, height, depth, [0.0; 4])),
        n => {
            Layer::generator(generators::GENERATORS[(n - 2).min(generators::GENERATORS.len() - 1)])
        }
    };
    let state = StackState::new(width, height, depth, vec![layer]);
    Document::new(state, "Untitled")
}

/// Neue leere Vektorebene über der gewählten (in den Passes: dort). Gibt ihre Id zurück.
/// Die eigenen Pixel einer Bild-, Vektor- oder Generatorebene (Effekte und Container haben
/// keine).
fn own_pixels(doc: &Document, id: LayerId) -> Option<Raster> {
    let (w, h) = doc.size();
    let depth = doc.state().depth_of(id);
    match &doc.state().layer(id)?.kind {
        LayerKind::Image(r) => Some((**r).clone()),
        LayerKind::Vector(shape) => Some(shape.render(w, h, depth)),
        LayerKind::Text(text) => Some(text.render(w, h, depth)),
        LayerKind::Generator { generator, values } => Some(generator.generate(w, h, depth, values)),
        _ => None,
    }
}

/// Strg+J mit Auswahl: der ausgewählte Teil der Ebene als neue Pixelebene darüber, mit
/// Deckkraft und Blendmodus des Originals. `None`, wenn die Ebene keine eigenen Pixel hat.
fn duplicate_selected_part(doc: &mut Document, id: LayerId) -> Option<LayerId> {
    let (w, h) = doc.size();
    let mut pixels = own_pixels(doc, id)?;
    if let Some(outside) = selection::inverse(doc.selection().map(|s| &**s), w, h) {
        selection::edit(&mut pixels, &outside, Edit::Clear);
    }
    let original = doc.state().layer(id)?;
    let mut layer = Layer::image(format!("{} copy", original.name), pixels);
    layer.opacity = original.opacity;
    layer.blend = original.blend;
    let copy = layer.id;
    doc.apply(|s| s.insert_group(Some(id), layer));
    Some(copy)
}

fn add_vector_layer(doc: &mut Document, color: [f32; 4]) -> LayerId {
    let mut count = 0;
    doc.state().for_each(|l| {
        if matches!(l.kind, LayerKind::Vector(_)) {
            count += 1;
        }
    });
    let layer = Layer::vector(format!("Vector {}", count + 1), VectorShape::new(color));
    let id = layer.id;
    let selected = doc.selected();
    doc.apply(|s| s.insert_group(selected, layer));
    id
}

/// Neue Textebene über der gewählten mit dem Ausrichtungspunkt bei `at`; das Textfeld im
/// Eigenschaftenpanel bekommt den Fokus.
pub(crate) fn add_text_layer(doc: &mut Document, at: tools::Point, color: [f32; 4]) -> LayerId {
    let (_, h) = doc.size();
    // eine Größe, die zur Leinwand passt: etwa ein Zwölftel ihrer Höhe
    let size = (h as f32 / 12.0).clamp(12.0, 400.0).round();
    let layer = Layer::text("Text", TextLayer::at(at, color, size));
    let id = layer.id;
    let selected = doc.selected();
    doc.apply(|s| s.insert_group(selected, layer));
    FOCUS_TEXT.store(true, std::sync::atomic::Ordering::Relaxed);
    id
}

/// Das Textfeld der Textebene soll beim nächsten Zeichnen den Fokus bekommen.
static FOCUS_TEXT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Einstellungen einer Textebene. Rückgabe: wurde etwas geändert?
fn text_ui(ui: &mut egui::Ui, id: LayerId, text: &mut TextLayer) -> bool {
    let mut changed = false;
    let edit = ui.add(
        egui::TextEdit::multiline(&mut text.text)
            .id(egui::Id::new(("text_layer", id)))
            .desired_rows(3)
            .desired_width(f32::INFINITY)
            .hint_text("Type your text here"),
    );
    if FOCUS_TEXT.swap(false, std::sync::atomic::Ordering::Relaxed) {
        edit.request_focus();
    }
    changed |= edit.changed();
    egui::Grid::new(("text_props", id))
        .num_columns(2)
        .spacing([8.0, 6.0])
        .show(ui, |ui| {
            ui.label("Font");
            const DEFAULT: &str = "Default (sans-serif)";
            let shown = if text.font.is_empty() {
                DEFAULT.to_owned()
            } else {
                text.font.clone()
            };
            egui::ComboBox::from_id_salt(("font", id))
                .selected_text(shown)
                .width(170.0)
                .height(360.0)
                .show_ui(ui, |ui| {
                    if ui.selectable_label(text.font.is_empty(), DEFAULT).clicked() {
                        text.font.clear();
                        changed = true;
                    }
                    for f in crate::text::families() {
                        if ui.selectable_label(&text.font == f, f).clicked() {
                            text.font = f.clone();
                            changed = true;
                        }
                    }
                });
            ui.end_row();

            ui.label("Size");
            ui.horizontal(|ui| {
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut text.size)
                            .range(1.0..=2000.0)
                            .speed(0.5)
                            .max_decimals(1)
                            .suffix(" px"),
                    )
                    .changed();
                let before = text.color;
                params::color_button(ui, &mut text.color);
                changed |= before != text.color;
            });
            ui.end_row();

            ui.label("Style");
            ui.horizontal(|ui| {
                let bold = egui::RichText::new("B").strong();
                if ui
                    .selectable_label(text.bold, bold)
                    .on_hover_text("Bold")
                    .clicked()
                {
                    text.bold = !text.bold;
                    changed = true;
                }
                let italic = egui::RichText::new("I").italics();
                if ui
                    .selectable_label(text.italic, italic)
                    .on_hover_text("Italic")
                    .clicked()
                {
                    text.italic = !text.italic;
                    changed = true;
                }
                ui.separator();
                for (align, label, tip) in [
                    (Align::Left, "⬅", "Align left"),
                    (Align::Center, "↔", "Center"),
                    (Align::Right, "➡", "Align right"),
                ] {
                    if ui
                        .selectable_label(text.align == align, label)
                        .on_hover_text(tip)
                        .clicked()
                        && text.align != align
                    {
                        text.align = align;
                        changed = true;
                    }
                }
            });
            ui.end_row();

            ui.label("Line spacing");
            changed |= ui
                .add(
                    egui::DragValue::new(&mut text.line_height)
                        .range(0.5..=5.0)
                        .speed(0.01)
                        .fixed_decimals(2)
                        .suffix(" ×"),
                )
                .changed();
            ui.end_row();

            ui.label("Letter spacing");
            changed |= ui
                .add(
                    egui::DragValue::new(&mut text.letter_spacing)
                        .range(-100.0..=500.0)
                        .speed(0.1)
                        .max_decimals(1)
                        .suffix(" px"),
                )
                .changed();
            ui.end_row();
        });
    changed
}

/// Pfade von Vektorebene `id` bearbeiten; Änderungen bis zum Loslassen sind ein Undo-Schritt.
fn edit_vector(doc: &mut Document, id: LayerId, f: impl FnOnce(&mut VectorShape) -> bool) {
    let before = doc.state().clone();
    let changed = match doc.state_mut().layer_mut(id).map(|l| &mut l.kind) {
        Some(LayerKind::Vector(shape)) => f(shape),
        _ => false,
    };
    if changed {
        doc.interact(before);
    }
}

/// Windows: `canonicalize` liefert `\\?\C:\…` – für die Anzeige ohne das Präfix.
fn dunce_path(path: PathBuf) -> PathBuf {
    match path.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => PathBuf::from(rest),
        _ => path,
    }
}

/// Interface colors for a brightness in percent (0 = black, 100 = white).
fn ui_visuals(brightness: f32) -> egui::Visuals {
    use egui::Color32;
    let base = (brightness.clamp(0.0, 100.0) / 100.0 * 255.0).round() as i16;
    let dark = base < 128;
    let mut v = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    // Shades step away from the base: lighter on dark backgrounds, darker on light ones.
    let shade = |d: i16| {
        let g = if dark { base + d } else { base - d };
        Color32::from_gray(g.clamp(0, 255) as u8)
    };
    v.panel_fill = shade(0);
    v.window_fill = shade(4);
    v.faint_bg_color = shade(6);
    v.extreme_bg_color = shade(-12);
    v.code_bg_color = shade(10);
    v.window_stroke.color = shade(24);
    let w = &mut v.widgets;
    for (state, d) in [
        (&mut w.noninteractive, 0),
        (&mut w.inactive, 18),
        (&mut w.hovered, 32),
        (&mut w.active, 44),
        (&mut w.open, 24),
    ] {
        state.bg_fill = shade(d);
        state.weak_bg_fill = shade(d);
    }
    w.noninteractive.bg_stroke.color = shade(24);
    if dark {
        // Keep text readable on lighter greys
        let text = |g: i16| Color32::from_gray((base + g).clamp(170, 255) as u8);
        w.noninteractive.fg_stroke.color = text(130);
        w.inactive.fg_stroke.color = text(150);
        w.hovered.fg_stroke.color = text(190);
        w.active.fg_stroke.color = Color32::WHITE;
    }
    v
}

/// Export-Dialog; das Format, das die aktuelle Bit-Tiefe verlustfrei speichert, steht vorn.
fn save_dialog(depth: BitDepth) -> rfd::FileDialog {
    // Was die Bit-Tiefe des Bildes verlustfrei speichert, steht vorn
    let first = if depth == BitDepth::F32 { "exr" } else { "png" };
    let (lead, rest): (Vec<_>, Vec<_>) = export::SAVE_FORMATS
        .iter()
        .partition(|(_, ext)| ext[0] == first);
    lead.into_iter()
        .chain(rest)
        .fold(rfd::FileDialog::new(), |d, (name, ext)| {
            d.add_filter(name.to_string(), ext)
        })
}

impl eframe::App for EditorApp {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        let settings = Settings {
            ui_brightness: self.ui_brightness,
            view: self.view,
            performance: self.performance,
            recent: self.recent.clone(),
        };
        eframe::set_value(storage, eframe::APP_KEY, &settings);
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.modifiers = ctx.input(|i| i.modifiers);
        if self.applied_brightness != Some(self.ui_brightness) {
            // Always use the dark slot so the system theme cannot override our colors.
            ctx.set_theme(egui::ThemePreference::Dark);
            ctx.set_visuals_of(egui::Theme::Dark, ui_visuals(self.ui_brightness));
            self.applied_brightness = Some(self.ui_brightness);
        }
        self.handle_close_request(ctx);
        self.handle_dropped_files(ctx);
        self.handle_shortcuts(ctx);
        self.sync_render();

        self.settle_frames();
        self.menu_bar(ctx);
        self.tab_bar(ctx);
        self.tool_panel(ctx);
        self.layer_panel(ctx);
        self.status_bar(ctx);
        self.central(ctx);

        self.new_image_dialog(ctx);
        self.performance_window(ctx);
        self.export_window(ctx);
        self.rasterize_window(ctx);
        self.paste_window(ctx);
        self.canvas_size_window(ctx);
        self.image_size_window(ctx);
        self.quick_search_window(ctx);
        self.shortcut_window(ctx);
        self.unsaved_window(ctx);
        self.svg_window(ctx);
        self.ai_windows(ctx);

        // Bedienung abgeschlossen (Maus losgelassen) → ein Undo-Schritt
        if !ctx.input(|i| i.pointer.any_down()) {
            if let Some(doc) = &mut self.doc {
                doc.finish_interaction();
            }
        }
        self.sync_render();
        self.update_window_title(ctx);
    }
}

#[cfg(test)]
mod name_tests {
    use super::*;

    #[test]
    fn ctrl_j_with_selection_copies_only_the_selected_part() {
        let red = Raster::filled(8, 4, BitDepth::U8, [1.0, 0.0, 0.0, 1.0]);
        let mut layer = Layer::image("Red", red);
        layer.opacity = 0.5;
        let id = layer.id;
        let mut doc = Document::new(StackState::new(8, 4, BitDepth::U8, vec![layer]), "t");
        // Linke Hälfte ausgewählt
        let sel = Raster::from_fn(8, 4, BitDepth::U8, |x, _| {
            let v = if x < 4 { 1.0 } else { 0.0 };
            [v, v, v, 1.0]
        });
        doc.set_selection(Some(sel));
        let copy = duplicate_selected_part(&mut doc, id).expect("image layers have pixels");
        let s = doc.state();
        assert_eq!(s.layers.len(), 2);
        assert_eq!(s.layers[1].id, copy, "copy lies above the original");
        assert_eq!(s.layers[1].name, "Red copy");
        assert_eq!(s.layers[1].opacity, 0.5);
        let LayerKind::Image(px) = &s.layers[1].kind else {
            panic!("pixel layer expected")
        };
        assert_eq!(px.color_at(1, 1)[3], 1.0);
        assert_eq!(
            px.color_at(6, 1)[3],
            0.0,
            "outside the selection stays empty"
        );
        // Effekte haben keine eigenen Pixel
        let fx = Layer::effect(crate::effects::EFFECTS[0], false);
        let fx_id = fx.id;
        doc.apply(|s| s.layers.push(fx));
        assert!(duplicate_selected_part(&mut doc, fx_id).is_none());
    }

    #[test]
    fn long_names_are_shortened() {
        assert_eq!(short_name("Background"), "Background");
        let long = "csm_leopard-massai-mara-kenia-WW22416-c-naturepl";
        let short = short_name(long);
        assert_eq!(short.chars().count(), MAX_NAME_CHARS);
        assert!(short.ends_with('…'));
    }
}
