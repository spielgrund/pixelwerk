//! Photoshop-Dateien mit Ebenen schreiben.
//!
//! Gruppen und Container werden Ebenengruppen, Bild-, Vektor- und Generatorebenen werden
//! Pixelebenen (mit Name, Sichtbarkeit, Deckkraft, Mischmodus und Maske). Effekte kennt
//! Photoshop nicht: ein Effekt wird eine Pixelebene mit seinem Ergebnis, die Ebenen
//! darunter in derselben Liste bleiben erhalten, aber ausgeblendet – so sieht die Datei aus
//! wie das Bild in Pixelwerk. Passes landen in einer ausgeblendeten Gruppe „Passes“.
//!
//! 8 Bit wird RLE-komprimiert (wie Photoshop), 16 Bit unkomprimiert.

use std::io::Write;
use std::path::Path;

use anyhow::Context;

use crate::blend::BlendMode;
use crate::export::ExportOptions;
use crate::layers::{Layer, LayerKind, StackState};
use crate::raster::{BitDepth, Raster};
use crate::render::Renderer;

/// Eine Ebene der Datei.
struct Node {
    name: String,
    visible: bool,
    opacity: f32,
    blend: BlendMode,
    /// Maske (Werte 0..1 in Leinwandgröße) und ob sie abgeschaltet ist.
    mask: Option<(Vec<f32>, bool)>,
    content: Content,
}

enum Content {
    /// Pixel in Leinwandgröße und Zieltiefe.
    Pixels(Raster),
    /// Unten zuerst.
    Group(Vec<Node>),
}

/// Was beim Schreiben anders wird als in Pixelwerk.
#[derive(Default)]
struct Notes {
    baked_effects: bool,
    converted: bool,
}

struct Builder<'a> {
    state: &'a StackState,
    /// Hat den ganzen Stapel gerendert: liefert die ausgewerteten Masken.
    main: Renderer,
    /// Für die Ergebnisse der Effekte.
    stamps: Renderer,
    target: BitDepth,
    options: ExportOptions,
    notes: Notes,
}

impl Builder<'_> {
    /// In die Zieltiefe bringen (32 Bit wie beim Export des Gesamtbilds).
    fn convert(&self, r: Raster) -> Raster {
        if r.depth() == self.target {
            return r;
        }
        let r = match self.options.view {
            Some((exposure, view)) if r.depth() == BitDepth::F32 => {
                r.with_view_transform(exposure, view)
            }
            _ => r,
        };
        r.to_depth(self.target, self.options.dither)
    }

    fn mask_of(&self, layer: &Layer) -> Option<(Vec<f32>, bool)> {
        let mask = layer.mask.as_ref()?;
        let evaluated = match self.main.mask_output(layer.id) {
            Some((r, _)) => (*r).clone(),
            None if mask.link.is_none() => mask.evaluate(&mask.map),
            None => return None, // verlinkter Pass einer ausgeblendeten Ebene: nicht ausgewertet
        };
        let values = crate::mask::factors(&evaluated)
            .chunks_exact(4)
            .map(|p| p[0] as f32 / 65535.0)
            .collect();
        Some((values, !mask.enabled))
    }

    fn node(&self, layer: &Layer, content: Content) -> Node {
        Node {
            name: layer.name.clone(),
            visible: layer.visible,
            opacity: layer.opacity,
            blend: layer.blend,
            mask: self.mask_of(layer),
            content,
        }
    }

    /// Eine Liste (unten zuerst) in Bit-Tiefe `depth`.
    fn list(&mut self, list: &[Layer], depth: BitDepth) -> Vec<Node> {
        let (w, h) = (self.state.width, self.state.height);
        let mut out: Vec<Node> = Vec::new();
        for (i, layer) in list.iter().enumerate() {
            let pixels = match &layer.kind {
                LayerKind::Image(r) => Some((**r).clone()),
                LayerKind::Vector(shape) => {
                    self.notes.converted = true;
                    Some(shape.render(w, h, depth))
                }
                LayerKind::Text(text) => {
                    self.notes.converted = true;
                    Some(text.render(w, h, depth))
                }
                LayerKind::Generator { generator, values } => {
                    self.notes.converted = true;
                    Some(generator.generate(w, h, depth, values))
                }
                LayerKind::Container(c) => {
                    let children = self.list(&c.children, c.depth.unwrap_or(depth));
                    out.push(self.node(layer, Content::Group(children)));
                    None
                }
                LayerKind::Effect { .. } => {
                    if layer.visible {
                        // Ergebnis der Liste bis hierher – samt Deckkraft und Maske des Effekts
                        let mut s = self.state.clone();
                        s.layers = list[..=i].to_vec();
                        s.depth = depth;
                        let result = (*self.stamps.render(&s)).clone();
                        for below in &mut out {
                            below.visible = false;
                        }
                        out.push(Node {
                            name: format!("{} (applied)", layer.name),
                            visible: true,
                            opacity: 1.0,
                            blend: BlendMode::Normal,
                            mask: None,
                            content: Content::Pixels(self.convert(result)),
                        });
                        self.notes.baked_effects = true;
                    }
                    None
                }
            };
            if let Some(p) = pixels {
                let content = Content::Pixels(self.convert(p));
                out.push(self.node(layer, content));
            }
        }
        out
    }
}

/// Den Stapel als Photoshop-Datei mit Ebenen speichern (8 oder 16 Bit). Gibt einen Hinweis
/// zurück, was sich dabei ändert (Effekte angewendet, Vektoren in Pixel).
pub fn save(
    state: &StackState,
    path: &Path,
    options: ExportOptions,
) -> anyhow::Result<Option<String>> {
    let target =
        options
            .depth
            .filter(|d| *d != BitDepth::F32)
            .unwrap_or(if state.depth == BitDepth::U8 {
                BitDepth::U8
            } else {
                BitDepth::U16
            });
    let mut main = Renderer::default();
    let composite = main.render(state);
    let mut b = Builder {
        state,
        main,
        stamps: Renderer::default(),
        target,
        options,
        notes: Notes::default(),
    };
    let composite = b.convert((*composite).clone());
    let mut nodes = b.list(&state.layers, state.depth);
    if !state.passes.is_empty() {
        let passes = b.list(&state.passes, state.depth);
        nodes.insert(
            0,
            Node {
                name: "Passes".to_owned(),
                visible: false,
                opacity: 1.0,
                blend: BlendMode::Normal,
                mask: None,
                content: Content::Group(passes),
            },
        );
    }
    let bytes = encode(state.width, state.height, &composite, &nodes);
    std::fs::File::create(path)
        .and_then(|mut f| f.write_all(&bytes))
        .with_context(|| format!("Could not save {}", path.display()))?;

    let mut notes = Vec::new();
    if b.notes.baked_effects {
        notes.push(
            "effects became pixel layers with their result, the layers below them are hidden",
        );
    }
    if b.notes.converted {
        notes.push("vector and generator layers became pixel layers");
    }
    Ok((!notes.is_empty()).then(|| notes.join("; ")))
}

// --- Datei ---------------------------------------------------------------------------

fn be16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_be_bytes());
}

fn be32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_be_bytes());
}

fn blend_key(mode: BlendMode) -> &'static [u8; 4] {
    match mode {
        BlendMode::Normal => b"norm",
        BlendMode::Multiply => b"mul ",
        BlendMode::Screen => b"scrn",
        BlendMode::Overlay => b"over",
        BlendMode::Darken => b"dark",
        BlendMode::Lighten => b"lite",
        BlendMode::Add => b"lddg",
        BlendMode::Difference => b"diff",
    }
}

/// Ein Kanal als Bytes pro Zeile (8 Bit: ein Byte pro Wert, 16 Bit: zwei, groß-endian).
struct Plane {
    width: u32,
    height: u32,
    sixteen: bool,
    data: Vec<u8>,
}

impl Plane {
    fn row(&self, y: u32) -> &[u8] {
        let n = self.width as usize * if self.sixteen { 2 } else { 1 };
        &self.data[y as usize * n..(y as usize + 1) * n]
    }

    /// Kanaldaten einer Ebene: Kompression + Daten.
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        if self.sixteen || self.width == 0 || self.height == 0 {
            be16(&mut out, 0);
            out.extend_from_slice(&self.data);
            return out;
        }
        be16(&mut out, 1);
        let rows: Vec<Vec<u8>> = (0..self.height).map(|y| packbits(self.row(y))).collect();
        for r in &rows {
            be16(&mut out, r.len() as u16);
        }
        for r in rows {
            out.extend_from_slice(&r);
        }
        out
    }
}

/// RLE nach PackBits (wie in TIFF und PSD).
fn packbits(row: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < row.len() {
        // Wiederholung?
        let mut run = 1;
        while i + run < row.len() && run < 128 && row[i + run] == row[i] {
            run += 1;
        }
        if run >= 2 {
            out.push((1i16 - run as i16) as u8);
            out.push(row[i]);
            i += run;
            continue;
        }
        // Wörtliche Folge bis zur nächsten Wiederholung
        let start = i;
        while i < row.len() && i - start < 128 {
            if i + 1 < row.len() && row[i + 1] == row[i] {
                break;
            }
            i += 1;
        }
        if i == start {
            i += 1;
        }
        out.push((i - start - 1) as u8);
        out.extend_from_slice(&row[start..i]);
    }
    out
}

/// Kanäle R, G, B, A eines Ausschnitts.
fn planes(r: &Raster, rect: [u32; 4]) -> Vec<Plane> {
    let [x0, y0, x1, y1] = rect;
    let (w, h) = (x1 - x0, y1 - y0);
    let width = r.dimensions().0 as usize;
    (0..4)
        .map(|c| {
            let mut data = Vec::new();
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = (y as usize * width + x as usize) * 4 + c;
                    match r {
                        Raster::U16(img) => data.extend_from_slice(&img.as_raw()[i].to_be_bytes()),
                        Raster::U8(img) => data.push(img.as_raw()[i]),
                        Raster::F32(_) => unreachable!("vorher umgerechnet"),
                    }
                }
            }
            Plane {
                width: w,
                height: h,
                sixteen: matches!(r, Raster::U16(_)),
                data,
            }
        })
        .collect()
}

/// Rechteck der nicht ganz transparenten Pixel (x0, y0, x1, y1); leer: alles 0.
fn opaque_bounds(r: &Raster) -> [u32; 4] {
    let (w, h) = r.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4 + 3) as usize;
            let a = match r {
                Raster::U8(img) => img.as_raw()[i] as u32,
                Raster::U16(img) => img.as_raw()[i] as u32,
                Raster::F32(_) => unreachable!("vorher umgerechnet"),
            };
            if a > 0 {
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
            }
        }
    }
    if x1 == 0 {
        [0; 4]
    } else {
        [x0, y0, x1, y1]
    }
}

/// Ein Datensatz im Ebenenverzeichnis samt seinen Kanaldaten.
struct Record {
    head: Vec<u8>,
    channels: Vec<u8>,
}

/// Zusatzinfo „8BIM key“ mit Länge.
fn block(out: &mut Vec<u8>, key: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(b"8BIM");
    out.extend_from_slice(key);
    let mut data = data.to_vec();
    while data.len() % 2 != 0 {
        data.push(0);
    }
    be32(out, data.len() as u32);
    out.extend_from_slice(&data);
}

struct RecordSpec<'a> {
    name: &'a str,
    rect: [u32; 4],
    /// (Kanal-Id, kodierte Daten)
    channels: Vec<(i16, Vec<u8>)>,
    blend: BlendMode,
    opacity: f32,
    visible: bool,
    /// Maskenrechteck, Standardfarbe, abgeschaltet?
    mask: Option<([u32; 4], bool)>,
    /// Gruppen-Marke (1 offen, 3 Ende) mit Mischmodus.
    section: Option<u32>,
}

fn record(spec: RecordSpec) -> Record {
    let mut head = Vec::new();
    let [x0, y0, x1, y1] = spec.rect;
    for v in [y0, x0, y1, x1] {
        be32(&mut head, v);
    }
    be16(&mut head, spec.channels.len() as u16);
    for (id, data) in &spec.channels {
        head.extend_from_slice(&id.to_be_bytes());
        be32(&mut head, data.len() as u32);
    }
    head.extend_from_slice(b"8BIM");
    head.extend_from_slice(blend_key(spec.blend));
    head.push((spec.opacity.clamp(0.0, 1.0) * 255.0).round() as u8);
    head.push(0); // Clipping
    let mut flags = if spec.visible { 0 } else { 2 };
    if spec.section.is_some() {
        flags |= 0x18; // Pixel egal (Gruppe)
    }
    head.push(flags);
    head.push(0);

    let mut extra = Vec::new();
    match spec.mask {
        Some(([mx0, my0, mx1, my1], disabled)) => {
            be32(&mut extra, 20);
            for v in [my0, mx0, my1, mx1] {
                be32(&mut extra, v);
            }
            extra.push(255); // außerhalb: sichtbar
            extra.push(if disabled { 2 } else { 0 });
            extra.extend_from_slice(&[0, 0]);
        }
        None => be32(&mut extra, 0),
    }
    be32(&mut extra, 0); // Mischbereiche
                         // Name als Pascal-String (ASCII), auf 4 Bytes aufgefüllt
    let ascii: Vec<u8> = spec
        .name
        .chars()
        .map(|c| if c.is_ascii() { c as u8 } else { b'?' })
        .take(255)
        .collect();
    extra.push(ascii.len() as u8);
    extra.extend_from_slice(&ascii);
    while extra.len() % 4 != 0 {
        extra.push(0);
    }
    // Name in Unicode (Umlaute)
    let utf16: Vec<u16> = spec.name.encode_utf16().collect();
    let mut luni = Vec::new();
    be32(&mut luni, utf16.len() as u32);
    for u in utf16 {
        be16(&mut luni, u);
    }
    block(&mut extra, b"luni", &luni);
    if let Some(kind) = spec.section {
        let mut lsct = Vec::new();
        be32(&mut lsct, kind);
        lsct.extend_from_slice(b"8BIM");
        lsct.extend_from_slice(blend_key(spec.blend));
        block(&mut extra, b"lsct", &lsct);
    }
    be32(&mut head, extra.len() as u32);
    head.extend_from_slice(&extra);

    let channels = spec.channels.into_iter().flat_map(|(_, d)| d).collect();
    Record { head, channels }
}

/// Leere Kanäle (nur Kompression) für Gruppen-Datensätze.
fn empty_channels() -> Vec<(i16, Vec<u8>)> {
    [-1i16, 0, 1, 2].map(|id| (id, vec![0, 0])).to_vec()
}

/// Datensätze unten zuerst (wie in der Datei).
fn records(nodes: &[Node], width: u32, height: u32, out: &mut Vec<Record>) {
    for n in nodes {
        match &n.content {
            Content::Pixels(r) => {
                let rect = opaque_bounds(r);
                let p = planes(r, rect);
                let mut channels: Vec<(i16, Vec<u8>)> = vec![
                    (-1, p[3].encode()),
                    (0, p[0].encode()),
                    (1, p[1].encode()),
                    (2, p[2].encode()),
                ];
                let mask = n.mask.as_ref().map(|(values, disabled)| {
                    channels.push((-2, mask_plane(values, width, height, r.depth()).encode()));
                    ([0, 0, width, height], *disabled)
                });
                out.push(record(RecordSpec {
                    name: &n.name,
                    rect,
                    channels,
                    blend: n.blend,
                    opacity: n.opacity,
                    visible: n.visible,
                    mask,
                    section: None,
                }));
            }
            Content::Group(children) => {
                out.push(record(RecordSpec {
                    name: "</Layer group>",
                    rect: [0; 4],
                    channels: empty_channels(),
                    blend: BlendMode::Normal,
                    opacity: 1.0,
                    visible: n.visible, // manche Programme lesen es hier
                    mask: None,
                    section: Some(3),
                }));
                records(children, width, height, out);
                let mut channels = empty_channels();
                let mask = n.mask.as_ref().map(|(values, disabled)| {
                    let depth = if matches!(
                        children.first(),
                        Some(Node {
                            content: Content::Pixels(Raster::U16(_)),
                            ..
                        })
                    ) {
                        BitDepth::U16
                    } else {
                        BitDepth::U8
                    };
                    channels.push((-2, mask_plane(values, width, height, depth).encode()));
                    ([0, 0, width, height], *disabled)
                });
                out.push(record(RecordSpec {
                    name: &n.name,
                    rect: [0; 4],
                    channels,
                    blend: n.blend,
                    opacity: n.opacity,
                    visible: n.visible,
                    mask,
                    section: Some(1),
                }));
            }
        }
    }
}

fn mask_plane(values: &[f32], width: u32, height: u32, depth: BitDepth) -> Plane {
    let sixteen = depth == BitDepth::U16;
    let mut data = Vec::with_capacity(values.len() * if sixteen { 2 } else { 1 });
    for v in values {
        let v = v.clamp(0.0, 1.0);
        if sixteen {
            data.extend_from_slice(&((v * 65535.0).round() as u16).to_be_bytes());
        } else {
            data.push((v * 255.0).round() as u8);
        }
    }
    Plane {
        width,
        height,
        sixteen,
        data,
    }
}

fn encode(width: u32, height: u32, composite: &Raster, nodes: &[Node]) -> Vec<u8> {
    let sixteen = matches!(composite, Raster::U16(_));
    let mut out = Vec::new();
    // Kopf
    out.extend_from_slice(b"8BPS");
    be16(&mut out, 1);
    out.extend_from_slice(&[0; 6]);
    be16(&mut out, 4);
    be32(&mut out, height);
    be32(&mut out, width);
    be16(&mut out, if sixteen { 16 } else { 8 });
    be16(&mut out, 3); // RGB
    be32(&mut out, 0); // Farbmodus-Daten
    be32(&mut out, 0); // Bildressourcen

    // Ebenen
    let mut list = Vec::new();
    records(nodes, width, height, &mut list);
    let mut info = Vec::new();
    // Negativ: der erste Alpha-Kanal des Gesamtbilds ist dessen Transparenz
    info.extend_from_slice(&(-(list.len() as i16)).to_be_bytes());
    for r in &list {
        info.extend_from_slice(&r.head);
    }
    for r in &list {
        info.extend_from_slice(&r.channels);
    }
    if info.len() % 2 != 0 {
        info.push(0);
    }
    be32(&mut out, info.len() as u32 + 8);
    be32(&mut out, info.len() as u32);
    out.extend_from_slice(&info);
    be32(&mut out, 0); // globale Maske

    // Gesamtbild: R, G, B, A
    let p = planes(composite, [0, 0, width, height]);
    if sixteen {
        be16(&mut out, 0);
        for plane in &p {
            out.extend_from_slice(&plane.data);
        }
    } else {
        be16(&mut out, 1);
        let rows: Vec<Vec<u8>> = p
            .iter()
            .flat_map(|plane| (0..height).map(|y| packbits(plane.row(y))))
            .collect();
        for r in &rows {
            be16(&mut out, r.len() as u16);
        }
        for r in rows {
            out.extend_from_slice(&r);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::temp;
    use crate::vector::{Anchor, SubPath, VectorShape};

    fn unpack(data: &[u8], len: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let mut i = 0;
        while out.len() < len {
            let n = data[i] as i8;
            i += 1;
            if n >= 0 {
                out.extend_from_slice(&data[i..i + n as usize + 1]);
                i += n as usize + 1;
            } else {
                out.extend(std::iter::repeat_n(data[i], (1 - n as i16) as usize));
                i += 1;
            }
        }
        out
    }

    #[test]
    fn packbits_roundtrip() {
        let rows: [Vec<u8>; 4] = [
            vec![1, 1, 1, 1, 2, 3, 4, 4, 5],
            vec![7; 300],
            (0..=255).collect(),
            vec![9],
        ];
        for row in rows {
            assert_eq!(unpack(&packbits(&row), row.len()), row);
        }
    }

    fn stack() -> StackState {
        let (w, h) = (24, 16);
        let bg = Layer::image(
            "Hintergrund",
            Raster::from_fn(w, h, BitDepth::U8, |x, _| [x as f32 / 24.0, 0.5, 0.2, 1.0]),
        );
        let mut dot = Layer::image(
            "Dot",
            Raster::from_fn(w, h, BitDepth::U8, |x, y| {
                let inside = (4..10).contains(&x) && (4..10).contains(&y);
                [1.0, 0.0, 0.0, if inside { 1.0 } else { 0.0 }]
            }),
        );
        dot.blend = BlendMode::Multiply;
        dot.opacity = 0.5;
        let mut shape = VectorShape::new([0.0, 0.0, 1.0, 1.0]);
        shape.paths.push(SubPath {
            anchors: [[12.0, 2.0], [20.0, 2.0], [20.0, 12.0]]
                .map(Anchor::corner)
                .to_vec(),
            closed: true,
        });
        let mut hidden = Layer::vector("Versteckt", shape);
        hidden.visible = false;
        let group = Layer::container("Gruppe", None, vec![dot, hidden]);
        StackState::new(w, h, BitDepth::U8, vec![bg, group])
    }

    #[test]
    fn layers_and_groups_survive_a_roundtrip() {
        let state = stack();
        let path = temp("layers.psd");
        let note = save(&state, &path, ExportOptions::default()).unwrap();
        assert!(note.unwrap().contains("vector"));
        let back = crate::formats::load_psd(&path).unwrap();
        assert_eq!((back.width, back.height), (24, 16));
        let names: Vec<&str> = back.layers.iter().map(|l| l.name.as_str()).collect();
        assert_eq!(names, ["Hintergrund", "Gruppe"]);
        let LayerKind::Container(g) = &back.layers[1].kind else {
            panic!("group expected")
        };
        let (dot, hidden) = (&g.children[0], &g.children[1]);
        assert_eq!((dot.name.as_str(), dot.blend), ("Dot", BlendMode::Multiply));
        assert!((dot.opacity - 0.5).abs() < 0.01);
        assert_eq!(hidden.name, "Versteckt");
        assert!(dot.visible && !hidden.visible);
        let LayerKind::Image(r) = &dot.kind else {
            panic!()
        };
        assert_eq!(
            r.dimensions(),
            (24, 16),
            "cropped layer placed back on the canvas"
        );
        assert_eq!(r.color_at(5, 5), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(r.color_at(12, 5)[3], 0.0);
        // Gesamtbild wie in Pixelwerk
        let expected = Renderer::default().render(&state);
        for (x, y) in [(0, 0), (6, 6), (15, 4), (23, 15)] {
            let (a, b) = (back.composite.color_at(x, y), expected.color_at(x, y));
            assert!(
                (0..4).all(|c| (a[c] - b[c]).abs() < 0.01),
                "{x},{y} {a:?} {b:?}"
            );
        }
    }

    #[test]
    fn effects_become_their_result_and_hide_what_is_below() {
        let mut state = stack();
        let threshold = crate::effects::by_id("threshold").expect("threshold effect");
        state.layers.push(Layer::effect(threshold, false));
        let path = temp("effect.psd");
        let note = save(&state, &path, ExportOptions::default()).unwrap();
        assert!(note.unwrap().contains("effects"));
        let back = crate::formats::load_psd(&path).unwrap();
        assert_eq!(back.layers.len(), 3);
        assert!(!back.layers[0].visible && !back.layers[1].visible);
        let top = &back.layers[2];
        assert!(
            top.visible && top.name.ends_with("(applied)"),
            "{}",
            top.name
        );
        let LayerKind::Image(r) = &top.kind else {
            panic!()
        };
        let expected = Renderer::default().render(&state);
        let (a, b) = (r.color_at(3, 3), expected.color_at(3, 3));
        assert!((0..4).all(|c| (a[c] - b[c]).abs() < 0.01), "{a:?} {b:?}");
    }

    #[test]
    fn sixteen_bit_keeps_its_composite() {
        let mut state = stack();
        state.set_depth(BitDepth::U16);
        let path = temp("layers16.psd");
        let options = ExportOptions {
            depth: Some(BitDepth::U16),
            ..ExportOptions::default()
        };
        save(&state, &path, options).unwrap();
        let back = crate::formats::load_psd(&path).unwrap();
        assert_eq!(back.composite.depth(), BitDepth::U16);
        let expected = Renderer::default().render(&state);
        let (a, b) = (back.composite.color_at(6, 6), expected.color_at(6, 6));
        assert!((0..4).all(|c| (a[c] - b[c]).abs() < 0.001), "{a:?} {b:?}");
    }
}
