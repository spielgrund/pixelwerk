//! Der Ebenenstapel – ein Baum.
//!
//! Jede Liste (die Leinwand und jeder Container, unten zuerst) besteht aus **Gruppen**:
//! Eine Bild-, Generator- oder Container-Ebene beginnt eine Gruppe, die Effekt-Ebenen
//! darüber wirken auf sie. Das Ergebnis wird mit Deckkraft und Blendmodus der Gruppenebene
//! auf das Bild darunter gelegt. Eine **Einstellungsebene** (Effekt mit `adjustment`) beginnt
//! ebenfalls eine Gruppe: Sie wirkt auf alles darunter (innerhalb ihrer Liste).
//!
//! Ein **Container** enthält eine eigene Liste mit eigener Bit-Tiefe (oder der des
//! Elternteils – dann ist er eine normale Ebenengruppe). Er wird für sich gerendert und am
//! Ausgang in die Bit-Tiefe darüber umgerechnet; von 32 Bit nach 8/16 Bit mit Belichtung und
//! Tone Mapping.
//!
//! **Passes** liegen in einer eigenen Liste unter den Ebenen: Bild-, Vektor- und
//! Generatorebenen, die nicht im Bild erscheinen, auf die aber Masken verlinken können (siehe
//! [`crate::mask::PassLink`]). Pfade in diese Liste beginnen mit [`PASSES`].
//!
//! **Bildebenen verlieren nie Genauigkeit:** Sie behalten ihre Pixel mindestens in der
//! Bit-Tiefe ihrer Liste ([`StackState::conform`] rechnet nur verlustfrei hoch). Liegt eine
//! 32-Bit-Ebene in einer 16-Bit-Liste, rechnet erst der Renderer sie herunter – stellt man die
//! Liste zurück auf 32 Bit, sind alle Werte über 1.0 noch da.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::blend::BlendMode;
use crate::effects::Effect;
use crate::generators::Generator;
use crate::mask::Mask;
use crate::params::Values;
use crate::raster::{BitDepth, Raster, ViewTransform};
use crate::text::TextLayer;
use crate::vector::VectorShape;

pub type LayerId = u64;

pub fn new_id() -> LayerId {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Wie 32-Bit-Werte einer Ebene in eine Liste mit 8/16 Bit kommen: Belichtung und Profil.
/// Gilt für Container (ihr Ergebnis) und Bildebenen mit mehr Genauigkeit als ihre Liste.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tone {
    pub output: ViewTransform,
    /// Blendenstufen
    pub exposure: f32,
}

impl Default for Tone {
    fn default() -> Self {
        Self {
            output: ViewTransform::Standard,
            exposure: 0.0,
        }
    }
}

impl Tone {
    /// `raster` in Bit-Tiefe `to` umrechnen; von 32 Bit nach 8/16 Bit mit diesem Profil.
    pub fn convert(self, raster: &Raster, to: BitDepth) -> Raster {
        if raster.depth() == BitDepth::F32 && to != BitDepth::F32 {
            raster
                .with_view_transform(self.exposure, self.output)
                .to_depth(to, true)
        } else {
            raster.to_depth(to, true)
        }
    }

    pub fn hash_into(self, h: &mut impl std::hash::Hasher) {
        h.write_u32(self.exposure.to_bits());
        std::hash::Hash::hash(&self.output, h);
    }
}

#[derive(Clone)]
pub struct Container {
    /// `None`: Bit-Tiefe der Liste darüber (normale Ebenengruppe).
    pub depth: Option<BitDepth>,
    /// Unten zuerst.
    pub children: Vec<Layer>,
}

impl Container {
    fn same(&self, other: &Container) -> bool {
        self.depth == other.depth && same_list(&self.children, &other.children)
    }
}

#[derive(Clone)]
pub enum LayerKind {
    /// Pixel in Leinwandgröße. `Arc`: Kopien des Stapels (Undo, Rendern) teilen sich die Pixel.
    Image(Arc<Raster>),
    Generator {
        generator: &'static dyn Generator,
        values: Values,
    },
    Effect {
        effect: &'static dyn Effect,
        values: Values,
        adjustment: bool,
        /// Pass als zusätzliche Eingabe (nur Effekte mit `uses_pass`, z. B. Displace).
        link: Option<crate::mask::PassLink>,
    },
    Container(Container),
    /// Bezier-Pfade, gefüllt mit einer Farbe.
    Vector(VectorShape),
    /// Bearbeitbarer Text.
    Text(TextLayer),
}

#[derive(Clone)]
pub struct Layer {
    pub id: LayerId,
    pub name: String,
    pub visible: bool,
    /// 0..1
    pub opacity: f32,
    pub blend: BlendMode,
    /// Umrechnung von 32 Bit in die Liste (Container, Bildebenen mit mehr Genauigkeit).
    pub tone: Tone,
    /// Wo die Ebene wirkt (1) und wo nicht (0).
    pub mask: Option<Mask>,
    pub kind: LayerKind,
}

/// Automatischer Name eines Containers: „Group“ oder z. B. „16-bit container“.
pub fn container_name(depth: Option<BitDepth>) -> String {
    match depth {
        None => "Group".to_owned(),
        Some(d) => format!("{} container", d.label()),
    }
}

/// Ob `name` ein automatischer Containername ist (dann folgt er der Bit-Tiefe).
fn is_auto_container_name(name: &str) -> bool {
    container_name(None) == name
        || BitDepth::ALL
            .iter()
            .any(|&d| container_name(Some(d)) == name)
}

impl Layer {
    fn with_kind(name: impl Into<String>, kind: LayerKind) -> Self {
        Self {
            id: new_id(),
            name: name.into(),
            visible: true,
            opacity: 1.0,
            blend: BlendMode::Normal,
            tone: Tone::default(),
            mask: None,
            kind,
        }
    }

    pub fn image(name: impl Into<String>, raster: Raster) -> Self {
        Self::with_kind(name, LayerKind::Image(Arc::new(raster)))
    }

    pub fn generator(generator: &'static dyn Generator) -> Self {
        Self::with_kind(
            generator.name(),
            LayerKind::Generator {
                generator,
                values: Values::defaults(generator.params()),
            },
        )
    }

    pub fn effect(effect: &'static dyn Effect, adjustment: bool) -> Self {
        Self::with_kind(
            effect.name(),
            LayerKind::Effect {
                effect,
                values: Values::defaults(effect.params()),
                adjustment,
                link: None,
            },
        )
    }

    pub fn vector(name: impl Into<String>, shape: VectorShape) -> Self {
        Self::with_kind(name, LayerKind::Vector(shape))
    }

    pub fn text(name: impl Into<String>, text: TextLayer) -> Self {
        Self::with_kind(name, LayerKind::Text(text))
    }

    /// Darf in die Passes (Bild-, Vektor- und Generatorebenen)?
    pub fn can_be_pass(&self) -> bool {
        matches!(
            self.kind,
            LayerKind::Image(_)
                | LayerKind::Vector(_)
                | LayerKind::Text(_)
                | LayerKind::Generator { .. }
        )
    }

    pub fn container(
        name: impl Into<String>,
        depth: Option<BitDepth>,
        children: Vec<Layer>,
    ) -> Self {
        Self::with_kind(name, LayerKind::Container(Container { depth, children }))
    }

    /// Beginnt diese Ebene eine Gruppe?
    pub fn is_group_head(&self) -> bool {
        !matches!(
            self.kind,
            LayerKind::Effect {
                adjustment: false,
                ..
            }
        )
    }

    pub fn as_container(&self) -> Option<&Container> {
        match &self.kind {
            LayerKind::Container(c) => Some(c),
            _ => None,
        }
    }

    /// Kurzbezeichnung der Art, für die Ebenenliste.
    pub fn kind_label(&self) -> &'static str {
        match &self.kind {
            LayerKind::Image(_) => "Image",
            LayerKind::Generator { .. } => "Generator",
            LayerKind::Effect {
                adjustment: true, ..
            } => "Adjustment",
            LayerKind::Effect { .. } => "Effect",
            LayerKind::Container(c) => match c.depth {
                None => "Group",
                Some(d) => d.label(),
            },
            LayerKind::Vector(_) => "Vector",
            LayerKind::Text(_) => "Text",
        }
    }

    /// Gleicher Inhalt? Pixel werden über die Identität verglichen.
    pub fn same(&self, other: &Layer) -> bool {
        let kind = match (&self.kind, &other.kind) {
            (LayerKind::Image(a), LayerKind::Image(b)) => Arc::ptr_eq(a, b),
            (
                LayerKind::Generator {
                    generator: g1,
                    values: v1,
                },
                LayerKind::Generator {
                    generator: g2,
                    values: v2,
                },
            ) => g1.id() == g2.id() && v1 == v2,
            (
                LayerKind::Effect {
                    effect: e1,
                    values: v1,
                    adjustment: a1,
                    link: l1,
                },
                LayerKind::Effect {
                    effect: e2,
                    values: v2,
                    adjustment: a2,
                    link: l2,
                },
            ) => e1.id() == e2.id() && v1 == v2 && a1 == a2 && l1 == l2,
            (LayerKind::Container(a), LayerKind::Container(b)) => a.same(b),
            (LayerKind::Vector(a), LayerKind::Vector(b)) => a == b,
            (LayerKind::Text(a), LayerKind::Text(b)) => a == b,
            _ => false,
        };
        kind && self.id == other.id
            && self.name == other.name
            && self.visible == other.visible
            && self.opacity == other.opacity
            && self.blend == other.blend
            && self.tone == other.tone
            && match (&self.mask, &other.mask) {
                (None, None) => true,
                (Some(a), Some(b)) => a.same(b),
                _ => false,
            }
    }

    /// Kopie mit neuen Ids, auch für alles im Container (für „Duplizieren“).
    pub fn duplicate(&self) -> Layer {
        let mut copy = self.clone();
        copy.name = format!("{} copy", self.name);
        renew_ids(&mut copy);
        copy
    }
}

fn renew_ids(layer: &mut Layer) {
    layer.id = new_id();
    if let LayerKind::Container(c) = &mut layer.kind {
        c.children.iter_mut().for_each(renew_ids);
    }
}

fn same_list(a: &[Layer], b: &[Layer]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same(y))
}

// --- Gruppen innerhalb einer Liste ------------------------------------------------

/// Die Gruppen als Index-Bereiche, unten zuerst. Effekte unterhalb der ersten
/// Gruppenebene haben nichts zum Bearbeiten und gehören zu keiner Gruppe.
pub fn groups(list: &[Layer]) -> Vec<Range<usize>> {
    let mut groups: Vec<Range<usize>> = Vec::new();
    for (i, layer) in list.iter().enumerate() {
        if layer.is_group_head() {
            groups.push(i..i + 1);
        } else if let Some(last) = groups.last_mut() {
            if last.end == i {
                last.end = i + 1;
            }
        }
    }
    groups
}

/// Die Gruppe, zu der Ebene `index` gehört.
pub fn group_of(list: &[Layer], index: usize) -> Option<Range<usize>> {
    groups(list).into_iter().find(|g| g.contains(&index))
}

/// Die Ebene samt Effekten, wenn sie eine Gruppe anführt; sonst nur sie selbst.
fn unit_of(list: &[Layer], index: usize) -> Range<usize> {
    match group_of(list, index) {
        Some(g) if g.start == index => g,
        _ => index..index + 1,
    }
}

/// Ebene verschieben. Gruppenebenen nehmen ihre Effekte mit und springen über die
/// Nachbargruppe; Effekte bewegen sich innerhalb ihrer Gruppe.
fn move_in(list: &mut [Layer], index: usize, up: bool) -> bool {
    let groups = groups(list);
    let Some(gi) = groups.iter().position(|g| g.contains(&index)) else {
        return false;
    };
    let group = groups[gi].clone();
    if index == group.start {
        let neighbour = if up {
            groups.get(gi + 1)
        } else {
            gi.checked_sub(1).map(|n| &groups[n])
        };
        let Some(neighbour) = neighbour.cloned() else {
            return false;
        };
        let (lower, upper) = if up {
            (group, neighbour)
        } else {
            (neighbour, group)
        };
        // Zwei aufeinanderfolgende Bereiche tauschen
        list[lower.start..upper.end].rotate_left(lower.len());
        true
    } else {
        let target = if up { index + 1 } else { index - 1 };
        if target <= group.start || target >= group.end {
            return false;
        }
        list.swap(index, target);
        true
    }
}

// --- Der ganze Stapel -------------------------------------------------------------

/// Position einer Ebene: Indizes von der Leinwand bis zur Ebene.
pub type Path = Vec<usize>;

/// Erstes Element eines Pfads in die Passes: `[PASSES, index]`.
pub const PASSES: usize = usize::MAX;

fn locate(list: &[Layer], id: LayerId, path: &mut Path) -> bool {
    for (i, layer) in list.iter().enumerate() {
        path.push(i);
        if layer.id == id {
            return true;
        }
        if let LayerKind::Container(c) = &layer.kind {
            if locate(&c.children, id, path) {
                return true;
            }
        }
        path.pop();
    }
    false
}

/// Ein Eintrag der Ebenenliste, wie sie angezeigt wird (oben zuerst).
pub struct Row {
    pub id: LayerId,
    /// Verschachtelungstiefe (0 = Leinwand).
    pub level: usize,
    /// Effekt einer Gruppe (wird eingerückt).
    pub member: bool,
    /// Effekt ohne Bild darunter.
    pub orphan: bool,
    /// Ebene oder ein Container darüber ist ausgeblendet.
    pub hidden: bool,
}

/// Wo eine gezogene Ebene landet (Ebenenpanel, Drag & Drop).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropAt {
    /// Über diese Ebene (in der Liste oben = darüber angezeigt).
    Above(LayerId),
    Below(LayerId),
    /// In diesen Container, ganz oben hinein.
    Into(LayerId),
}

/// Alles, was das Bild ausmacht – und was Undo wiederherstellt.
#[derive(Clone)]
pub struct StackState {
    pub width: u32,
    pub height: u32,
    /// Bit-Tiefe der Leinwand (der obersten Liste).
    pub depth: BitDepth,
    /// Unten zuerst.
    pub layers: Vec<Layer>,
    /// Nicht angezeigte Bild-, Vektor- und Generatorebenen, auf die Masken verlinken (unten
    /// zuerst).
    pub passes: Vec<Layer>,
}

impl StackState {
    pub fn new(width: u32, height: u32, depth: BitDepth, layers: Vec<Layer>) -> Self {
        Self {
            width,
            height,
            depth,
            layers,
            passes: Vec::new(),
        }
    }

    pub fn same(&self, other: &StackState) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.depth == other.depth
            && same_list(&self.layers, &other.layers)
            && same_list(&self.passes, &other.passes)
    }

    pub fn path_of(&self, id: LayerId) -> Option<Path> {
        let mut path = Vec::new();
        if locate(&self.layers, id, &mut path) {
            return Some(path);
        }
        let i = self.passes.iter().position(|l| l.id == id)?;
        Some(vec![PASSES, i])
    }

    /// Liegt Ebene `id` in den Passes?
    pub fn is_pass(&self, id: LayerId) -> bool {
        self.passes.iter().any(|l| l.id == id)
    }

    pub fn pass(&self, id: LayerId) -> Option<&Layer> {
        self.passes.iter().find(|l| l.id == id)
    }

    pub fn contains(&self, id: LayerId) -> bool {
        self.path_of(id).is_some()
    }

    fn list(&self, parent: &[usize]) -> &Vec<Layer> {
        if parent.first() == Some(&PASSES) {
            return &self.passes;
        }
        let mut list = &self.layers;
        for &i in parent {
            list = match &list[i].kind {
                LayerKind::Container(c) => &c.children,
                _ => unreachable!("Pfad führt nur durch Container"),
            };
        }
        list
    }

    fn list_mut(&mut self, parent: &[usize]) -> &mut Vec<Layer> {
        if parent.first() == Some(&PASSES) {
            return &mut self.passes;
        }
        let mut list = &mut self.layers;
        for &i in parent {
            list = match &mut list[i].kind {
                LayerKind::Container(c) => &mut c.children,
                _ => unreachable!("Pfad führt nur durch Container"),
            };
        }
        list
    }

    /// Bit-Tiefe der Liste unter `parent`.
    fn list_depth(&self, parent: &[usize]) -> BitDepth {
        let mut depth = self.depth;
        if parent.first() == Some(&PASSES) {
            return depth;
        }
        let mut list = &self.layers;
        for &i in parent {
            if let LayerKind::Container(c) = &list[i].kind {
                depth = c.depth.unwrap_or(depth);
                list = &c.children;
            }
        }
        depth
    }

    pub fn layer(&self, id: LayerId) -> Option<&Layer> {
        let path = self.path_of(id)?;
        let (last, parent) = path.split_last()?;
        self.list(parent).get(*last)
    }

    pub fn layer_mut(&mut self, id: LayerId) -> Option<&mut Layer> {
        let path = self.path_of(id)?;
        let (last, parent) = path.split_last()?;
        self.list_mut(parent).get_mut(*last)
    }

    /// Bit-Tiefe, in der Ebene `id` gerendert wird (die ihrer Liste).
    pub fn depth_of(&self, id: LayerId) -> BitDepth {
        self.path_of(id)
            .map_or(self.depth, |p| self.list_depth(&p[..p.len() - 1]))
    }

    /// Bit-Tiefe innerhalb von Container `id` (sonst die seiner Liste).
    pub fn inner_depth(&self, id: LayerId) -> BitDepth {
        let outer = self.depth_of(id);
        match self.layer(id).and_then(Layer::as_container) {
            Some(c) => c.depth.unwrap_or(outer),
            None => outer,
        }
    }

    /// Sichtbar, auch alle Container darüber?
    pub fn is_shown(&self, id: LayerId) -> bool {
        let Some(path) = self.path_of(id) else {
            return false;
        };
        if path[0] == PASSES {
            return self.passes[path[1]].visible;
        }
        (1..=path.len()).all(|n| {
            let (last, parent) = path[..n].split_last().expect("n ≥ 1");
            self.list(parent)[*last].visible
        })
    }

    /// Alle Ids im Baum.
    pub fn ids(&self) -> HashSet<LayerId> {
        let mut ids = HashSet::new();
        self.for_each(|l| {
            ids.insert(l.id);
        });
        ids
    }

    /// Jede Ebene im Baum (Container vor ihrem Inhalt).
    pub fn for_each(&self, mut f: impl FnMut(&Layer)) {
        fn walk(list: &[Layer], f: &mut impl FnMut(&Layer)) {
            for l in list {
                f(l);
                if let LayerKind::Container(c) = &l.kind {
                    walk(&c.children, f);
                }
            }
        }
        walk(&self.layers, &mut f);
        walk(&self.passes, &mut f);
    }

    /// Jede Ebene im Baum, veränderbar.
    pub fn for_each_mut(&mut self, mut f: impl FnMut(&mut Layer)) {
        fn walk(list: &mut [Layer], f: &mut impl FnMut(&mut Layer)) {
            for l in list {
                f(l);
                if let LayerKind::Container(c) = &mut l.kind {
                    walk(&mut c.children, f);
                }
            }
        }
        walk(&mut self.layers, &mut f);
        walk(&mut self.passes, &mut f);
    }

    /// Die Ebenenliste zum Anzeigen (oben zuerst); Inhalt von `collapsed` Containern fehlt.
    pub fn rows(&self, collapsed: &HashSet<LayerId>) -> Vec<Row> {
        fn walk(
            list: &[Layer],
            level: usize,
            hidden: bool,
            collapsed: &HashSet<LayerId>,
            out: &mut Vec<Row>,
        ) {
            let groups = groups(list);
            for (i, l) in list.iter().enumerate().rev() {
                let group = groups.iter().find(|g| g.contains(&i));
                out.push(Row {
                    id: l.id,
                    level,
                    member: group.is_some_and(|g| g.start != i),
                    orphan: group.is_none(),
                    hidden: hidden || !l.visible,
                });
                if let LayerKind::Container(c) = &l.kind {
                    if !collapsed.contains(&l.id) {
                        walk(&c.children, level + 1, hidden || !l.visible, collapsed, out);
                    }
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.layers, 0, false, collapsed, &mut out);
        out
    }

    /// Die Passes zum Anzeigen (oben zuerst).
    pub fn pass_rows(&self) -> Vec<Row> {
        self.passes
            .iter()
            .rev()
            .map(|l| Row {
                id: l.id,
                level: 0,
                member: false,
                orphan: false,
                hidden: !l.visible,
            })
            .collect()
    }

    /// Bild- oder Vektorebene `id` in die Passes verschieben (oben hinein).
    pub fn move_to_passes(&mut self, id: LayerId) -> bool {
        let Some(path) = self.path_of(id) else {
            return false;
        };
        if path[0] == PASSES || !self.layer(id).is_some_and(Layer::can_be_pass) {
            return false;
        }
        let (last, parent) = path.split_last().expect("Pfad nicht leer");
        let layer = self.list_mut(parent).remove(*last);
        self.passes.push(layer);
        true
    }

    /// Pass `id` zurück in die Ebenen (über die gewählte Ebene bzw. ganz oben).
    pub fn move_from_passes(&mut self, id: LayerId, selected: Option<LayerId>) -> bool {
        let Some(i) = self.passes.iter().position(|l| l.id == id) else {
            return false;
        };
        let layer = self.passes.remove(i);
        let selected = selected.filter(|s| !self.is_pass(*s));
        self.insert_group(selected, layer);
        true
    }

    /// Wo eine neue Gruppe (Bild, Generator, Container, Einstellung) hinkommt:
    /// Container gewählt → oben hinein, sonst über die Gruppe der gewählten Ebene.
    /// Ergebnis: (Pfad der Liste, Index).
    fn place_for_group(&self, selected: Option<LayerId>) -> (Path, usize) {
        let Some(path) = selected.and_then(|id| self.path_of(id)) else {
            return (Vec::new(), self.layers.len());
        };
        let (last, parent) = path.split_last().expect("Pfad nicht leer");
        if let LayerKind::Container(c) = &self.list(parent)[*last].kind {
            return (path.clone(), c.children.len());
        }
        let list = self.list(parent);
        let at = group_of(list, *last).map_or(last + 1, |g| g.end);
        (parent.to_vec(), at)
    }

    /// Bit-Tiefe, die eine neue Gruppe an dieser Stelle hätte (für eingefügte Bilder).
    pub fn depth_for_new_group(&self, selected: Option<LayerId>) -> BitDepth {
        let (parent, _) = self.place_for_group(selected);
        self.list_depth(&parent)
    }

    /// Neue Gruppenebene einfügen (siehe [`StackState::depth_for_new_group`]).
    pub fn insert_group(&mut self, selected: Option<LayerId>, layer: Layer) {
        let (parent, at) = self.place_for_group(selected);
        self.list_mut(&parent).insert(at, layer);
        self.conform();
    }

    /// Neuen Effekt direkt über der gewählten Ebene einfügen (in deren Gruppe).
    pub fn insert_effect(&mut self, selected: Option<LayerId>, layer: Layer) {
        match selected.and_then(|id| self.path_of(id)) {
            Some(path) => {
                let (last, parent) = path.split_last().expect("Pfad nicht leer");
                self.list_mut(parent).insert(last + 1, layer);
            }
            None => self.layers.push(layer),
        }
    }

    /// Ebene verschieben. Gibt zurück, ob sich etwas geändert hat.
    ///
    /// Gruppenebenen (samt Effekten) springen über die Nachbargruppe; ist die Nachbargruppe
    /// ein Container, wandern sie hinein (nach oben: ganz unten hinein, nach unten: ganz oben
    /// hinein). Am Rand eines Containers wandern sie heraus, direkt über bzw. unter ihn.
    /// Effekte bewegen sich nur innerhalb ihrer Gruppe.
    pub fn move_layer(&mut self, id: LayerId, up: bool) -> bool {
        let Some(path) = self.path_of(id) else {
            return false;
        };
        if path[0] == PASSES {
            let i = path[1];
            let j = if up { i + 1 } else { i.wrapping_sub(1) };
            if j >= self.passes.len() {
                return false;
            }
            self.passes.swap(i, j);
            return true;
        }
        let (&index, parent) = path.split_last().expect("Pfad nicht leer");
        let list = self.list(parent);
        let groups = groups(list);
        let Some(gi) = groups.iter().position(|g| g.contains(&index)) else {
            return false;
        };
        let group = groups[gi].clone();
        if index != group.start {
            return move_in(self.list_mut(parent), index, up);
        }
        let neighbour = if up {
            groups.get(gi + 1)
        } else {
            gi.checked_sub(1).map(|n| &groups[n])
        };
        match neighbour {
            // In den Container daneben
            Some(n) if list[n.start].as_container().is_some() => {
                let container = if up { n.start - group.len() } else { n.start };
                let list = self.list_mut(parent);
                let unit: Vec<Layer> = list.drain(group).collect();
                let LayerKind::Container(c) = &mut list[container].kind else {
                    unreachable!("geprüft")
                };
                if up {
                    c.children.splice(0..0, unit);
                } else {
                    c.children.extend(unit);
                }
            }
            Some(_) => return move_in(self.list_mut(parent), index, up),
            // Am Rand: aus dem Container heraus
            None => {
                let Some((&container, grand)) = parent.split_last() else {
                    return false;
                };
                let unit: Vec<Layer> = self.list_mut(parent).drain(group).collect();
                let outer = self.list_mut(grand);
                let at = if up {
                    group_of(outer, container).map_or(container + 1, |g| g.end)
                } else {
                    container
                };
                outer.splice(at..at, unit);
            }
        }
        self.conform();
        true
    }

    /// Ebene `id` an eine andere Stelle ziehen. Eine Gruppenebene nimmt ihre Effekte mit und
    /// landet nie mitten in einer anderen Gruppe; ein Effekt landet genau dort (und gehört dann
    /// zur Gruppe darunter). In die Passes dürfen nur Bild-, Vektor-
    /// und Generatorebenen.
    /// Gibt zurück, ob sich etwas geändert hat.
    pub fn move_to(&mut self, id: LayerId, drop: DropAt) -> bool {
        let target = match drop {
            DropAt::Above(t) | DropAt::Below(t) | DropAt::Into(t) => t,
        };
        // Nicht auf sich selbst und nicht in sich hinein
        if target == id || self.ancestors(target).contains(&id) {
            return false;
        }
        let (Some(path), Some(tpath)) = (self.path_of(id), self.path_of(target)) else {
            return false;
        };
        let (&last, parent) = path.split_last().expect("Pfad nicht leer");
        let range = unit_of(self.list(parent), last);
        let into_passes = tpath[0] == PASSES;
        if into_passes && (range.len() != 1 || !self.layer(id).is_some_and(Layer::can_be_pass)) {
            return false;
        }
        if let DropAt::Into(_) = drop {
            if self.layer(target).and_then(Layer::as_container).is_none() {
                return false;
            }
        }
        let is_head = self.layer(id).is_some_and(Layer::is_group_head);
        let unit: Vec<Layer> = self.list_mut(parent).drain(range).collect();
        // Ziel nach dem Herausnehmen neu suchen (Indizes können sich verschoben haben)
        let tpath = self.path_of(target).expect("Ziel ist noch da");
        let (&tlast, tparent) = tpath.split_last().expect("Pfad nicht leer");
        match drop {
            DropAt::Into(_) => {
                if let LayerKind::Container(c) = &mut self.list_mut(tparent)[tlast].kind {
                    c.children.extend(unit);
                }
            }
            DropAt::Above(_) | DropAt::Below(_) => {
                let above = matches!(drop, DropAt::Above(_));
                let list = self.list(tparent);
                let group = if is_head && !into_passes {
                    group_of(list, tlast)
                } else {
                    None
                };
                let at = match (group, above) {
                    (Some(g), true) => g.end,
                    (Some(g), false) => g.start,
                    (None, true) => tlast + 1,
                    (None, false) => tlast,
                };
                self.list_mut(tparent).splice(at..at, unit);
            }
        }
        self.conform();
        true
    }

    /// Die Container, in denen Ebene `id` liegt (außen zuerst).
    pub fn ancestors(&self, id: LayerId) -> Vec<LayerId> {
        let Some(path) = self.path_of(id).filter(|p| p[0] != PASSES) else {
            return Vec::new();
        };
        (1..path.len())
            .map(|n| {
                let (last, parent) = path[..n].split_last().expect("n ≥ 1");
                self.list(parent)[*last].id
            })
            .collect()
    }

    /// Ebene löschen; eine Gruppenebene nimmt ihre Effekte mit.
    /// Gibt die Id der Ebene darunter (in derselben Liste) zurück, falls es eine gibt.
    pub fn remove_layer(&mut self, id: LayerId) -> Option<LayerId> {
        let path = self.path_of(id)?;
        let (last, parent) = path.split_last().expect("Pfad nicht leer");
        let list = self.list_mut(parent);
        let range = unit_of(list, *last);
        list.drain(range.clone());
        // Die Ebene darunter, sonst die nächste darüber, sonst der Container selbst
        let neighbour =
            (!list.is_empty()).then(|| list[range.start.saturating_sub(1).min(list.len() - 1)].id);
        neighbour.or_else(|| {
            let (container, grand) = parent.split_last()?;
            if *container == PASSES {
                return self.layers.last().map(|l| l.id);
            }
            Some(self.list(grand)[*container].id)
        })
    }

    /// Ebene duplizieren (Gruppenebene samt Effekten). Gibt die Id der Kopie zurück.
    pub fn duplicate_layer(&mut self, id: LayerId) -> Option<LayerId> {
        let path = self.path_of(id)?;
        let (last, parent) = path.split_last().expect("Pfad nicht leer");
        let list = self.list_mut(parent);
        let range = unit_of(list, *last);
        let copies: Vec<Layer> = list[range.clone()]
            .iter()
            .enumerate()
            .map(|(n, l)| {
                if n == 0 {
                    l.duplicate()
                } else {
                    let mut c = l.clone();
                    renew_ids(&mut c);
                    c
                }
            })
            .collect();
        let copy = copies[0].id;
        let at = range.end;
        list.splice(at..at, copies);
        Some(copy)
    }

    /// Ebene `id` (samt Effekten) in einen neuen Container packen. Gibt dessen Id zurück.
    pub fn group_into_container(
        &mut self,
        id: LayerId,
        depth: Option<BitDepth>,
        name: impl Into<String>,
    ) -> Option<LayerId> {
        let path = self.path_of(id)?;
        let (last, parent) = path.split_last().expect("Pfad nicht leer");
        let list = self.list_mut(parent);
        let range = unit_of(list, *last);
        let children: Vec<Layer> = list.drain(range.clone()).collect();
        let container = Layer::container(name, depth, children);
        let cid = container.id;
        list.insert(range.start, container);
        self.conform();
        Some(cid)
    }

    /// Container auflösen: sein Inhalt kommt an seine Stelle (in die Bit-Tiefe darüber umgerechnet).
    pub fn ungroup(&mut self, id: LayerId) -> bool {
        let Some(path) = self.path_of(id) else {
            return false;
        };
        let (last, parent) = path.split_last().expect("Pfad nicht leer");
        let list = self.list_mut(parent);
        if !matches!(list[*last].kind, LayerKind::Container(_)) {
            return false;
        }
        let LayerKind::Container(c) = list.remove(*last).kind else {
            unreachable!()
        };
        list.splice(*last..*last, c.children);
        self.conform();
        true
    }

    /// Bit-Tiefe von Container `id` setzen. Bildebenen behalten ihre Genauigkeit.
    /// Trägt der Container noch seinen automatischen Namen, wird er mit umbenannt.
    pub fn set_container_depth(&mut self, id: LayerId, depth: Option<BitDepth>) {
        if let Some(layer) = self.layer_mut(id) {
            if let LayerKind::Container(c) = &mut layer.kind {
                c.depth = depth;
                if is_auto_container_name(&layer.name) {
                    layer.name = container_name(depth);
                }
            }
        }
        self.conform();
    }

    /// Bit-Tiefe der Leinwand setzen; Container mit eigener Tiefe bleiben, wie sie sind.
    /// Bildebenen behalten ihre Genauigkeit.
    pub fn set_depth(&mut self, depth: BitDepth) {
        self.depth = depth;
        self.conform();
    }

    /// Bildebenen mit weniger Genauigkeit als ihre Liste verlustfrei hochrechnen (damit Malen
    /// in voller Genauigkeit geht). Heruntergerechnet wird nie – das macht der Renderer.
    pub fn conform(&mut self) {
        fn walk(list: &mut [Layer], depth: BitDepth) {
            for l in list {
                match &mut l.kind {
                    LayerKind::Image(r) if r.depth() < depth => {
                        *r = Arc::new(r.to_depth(depth, false));
                    }
                    LayerKind::Container(c) => {
                        walk(&mut c.children, c.depth.unwrap_or(depth));
                    }
                    _ => {}
                }
            }
        }
        let depth = self.depth;
        walk(&mut self.layers, depth);
        walk(&mut self.passes, depth);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::{Blur, Invert};
    use crate::generators::SolidColor;

    fn img() -> Layer {
        Layer::image("Bild", Raster::filled(2, 2, BitDepth::U8, [1.0; 4]))
    }

    fn stack(layers: Vec<Layer>) -> StackState {
        StackState {
            width: 2,
            height: 2,
            depth: BitDepth::U8,
            layers,
            passes: Vec::new(),
        }
    }

    fn ids(list: &[Layer]) -> Vec<LayerId> {
        list.iter().map(|l| l.id).collect()
    }

    #[test]
    fn groups_follow_heads() {
        // 0 Effekt (verwaist), 1 Bild, 2 Effekt, 3 Generator, 4 Einstellung, 5 Effekt
        let s = stack(vec![
            Layer::effect(&Blur, false),
            img(),
            Layer::effect(&Invert, false),
            Layer::generator(&SolidColor),
            Layer::effect(&Invert, true),
            Layer::effect(&Blur, false),
        ]);
        assert_eq!(groups(&s.layers), vec![1..3, 3..4, 4..6]);
        let rows = s.rows(&HashSet::new());
        assert_eq!(rows.len(), 6);
        assert!(rows[5].orphan && !rows[4].member && rows[3].member); // oben zuerst
    }

    #[test]
    fn moving_a_group_takes_its_effects() {
        let mut s = stack(vec![
            img(),
            Layer::effect(&Invert, false),
            Layer::generator(&SolidColor),
        ]);
        let before = ids(&s.layers);
        assert!(s.move_layer(before[0], true));
        assert_eq!(ids(&s.layers), vec![before[2], before[0], before[1]]);
        assert!(
            !s.move_layer(before[0], true),
            "oberste Gruppe kann nicht weiter hoch"
        );
        assert!(
            !s.move_layer(before[1], true),
            "Effekt bleibt in seiner Gruppe"
        );
    }

    #[test]
    fn remove_and_duplicate_whole_groups() {
        let mut s = stack(vec![
            img(),
            Layer::effect(&Invert, false),
            Layer::generator(&SolidColor),
        ]);
        let first = s.layers[0].id;
        let copy = s.duplicate_layer(first).unwrap();
        assert_eq!(s.layers.len(), 5);
        assert_eq!(s.layers[2].id, copy);
        assert_eq!(groups(&s.layers).len(), 3);
        s.remove_layer(first);
        assert_eq!(s.layers.len(), 3);
        assert_eq!(s.ids().len(), 3);
    }

    #[test]
    fn containers_nest_and_convert() {
        let mut s = stack(vec![img(), Layer::effect(&Invert, false), img()]);
        let (a, top) = (s.layers[0].id, s.layers[2].id);
        let c = s
            .group_into_container(a, Some(BitDepth::F32), "HDR")
            .unwrap();
        // Bild samt Effekt im Container, in 32 Bit umgerechnet
        assert_eq!(ids(&s.layers), vec![c, top]);
        assert_eq!(s.path_of(a), Some(vec![0, 0]));
        assert_eq!(s.depth_of(a), BitDepth::F32);
        assert_eq!(s.inner_depth(c), BitDepth::F32);
        assert_eq!(s.depth_of(c), BitDepth::U8);
        let LayerKind::Image(r) = &s.layer(a).unwrap().kind else {
            unreachable!()
        };
        assert_eq!(r.depth(), BitDepth::F32);

        // Neues Bild bei gewähltem Container: hinein, in dessen Tiefe
        assert_eq!(s.depth_for_new_group(Some(c)), BitDepth::F32);
        let fresh = img();
        let fresh_id = fresh.id;
        s.insert_group(Some(c), fresh);
        assert_eq!(s.path_of(fresh_id), Some(vec![0, 2]));
        assert_eq!(s.depth_of(fresh_id), BitDepth::F32);

        // Duplizieren gibt allem neue Ids
        let dup = s.duplicate_layer(c).unwrap();
        assert_eq!(s.ids().len(), 2 * 4 + 1);
        assert!(s.layer(dup).unwrap().as_container().is_some());

        // Ausblenden vererbt sich
        s.layer_mut(c).unwrap().visible = false;
        assert!(!s.is_shown(a));
        assert!(s.is_shown(top));
        let collapsed: HashSet<_> = [dup].into();
        // Container + 3 Kinder, zugeklappte Kopie, oberste Ebene
        assert_eq!(s.rows(&collapsed).len(), 1 + 3 + 1 + 1);

        // Auflösen: Liste ist wieder 8 Bit, das Bild behält seine 32 Bit
        assert!(s.ungroup(c));
        assert_eq!(s.depth_of(a), BitDepth::U8);
        let LayerKind::Image(r) = &s.layer(a).unwrap().kind else {
            unreachable!()
        };
        assert_eq!(r.depth(), BitDepth::F32);
    }

    #[test]
    fn passes_hold_image_vector_and_generator_layers() {
        let (a, b) = (img(), Layer::effect(&Invert, false));
        let (a_id, b_id) = (a.id, b.id);
        let v = Layer::vector("v", crate::vector::VectorShape::new([1.0; 4]));
        let v_id = v.id;
        let g = Layer::generator(crate::generators::GENERATORS[1]);
        let g_id = g.id;
        let mut s = stack(vec![a, b, v, g]);
        assert!(!s.move_to_passes(b_id), "effects can't be passes");
        assert!(s.move_to_passes(g_id), "generators can be passes");
        assert!(s.move_from_passes(g_id, None));
        assert!(s.move_to_passes(a_id));
        assert!(s.move_to_passes(v_id));
        assert_eq!(s.layers.len(), 2);
        assert_eq!(s.path_of(v_id), Some(vec![PASSES, 1]));
        assert!(s.is_pass(a_id) && s.layer(a_id).is_some() && s.is_shown(a_id));
        assert_eq!(s.depth_of(a_id), s.depth);
        assert!(s.ids().contains(&v_id), "passes count as part of the stack");
        // Reihenfolge in den Passes ändern
        assert!(s.move_layer(a_id, true));
        assert_eq!(s.passes[1].id, a_id);
        assert!(!s.move_layer(a_id, true), "already on top");
        // Neue Ebene bei gewähltem Pass landet in den Passes
        s.insert_group(Some(a_id), img());
        assert_eq!(s.passes.len(), 3);
        // Zurück zu den Ebenen
        assert!(s.move_from_passes(v_id, None));
        assert_eq!(s.layers.last().map(|l| l.id), Some(v_id));
        assert!(s.remove_layer(a_id).is_some());
    }

    #[test]
    fn dragging_layers_keeps_groups_together() {
        let (a, fx, b) = (img(), Layer::effect(&Invert, false), img());
        let (a_id, fx_id, b_id) = (a.id, fx.id, b.id);
        let c = Layer::container("c", None, Vec::new());
        let c_id = c.id;
        // Unten zuerst: a (+ fx), b, c
        let mut s = stack(vec![a, fx, b, c]);
        // a samt Effekt über b ziehen
        assert!(s.move_to(a_id, DropAt::Above(b_id)));
        let order: Vec<_> = s.layers.iter().map(|l| l.id).collect();
        assert_eq!(order, vec![b_id, a_id, fx_id, c_id]);
        // Gruppe landet nicht zwischen a und seinem Effekt
        assert!(s.move_to(b_id, DropAt::Below(fx_id)));
        let order: Vec<_> = s.layers.iter().map(|l| l.id).collect();
        assert_eq!(
            order,
            vec![b_id, a_id, fx_id, c_id],
            "b stays below a's group"
        );
        // Ein Effekt wandert allein zu einer anderen Gruppe
        assert!(s.move_to(fx_id, DropAt::Above(b_id)));
        assert_eq!(s.layers[1].id, fx_id);
        // In einen Container hinein, nicht in sich selbst
        assert!(s.move_to(a_id, DropAt::Into(c_id)));
        assert_eq!(s.path_of(a_id), Some(vec![2, 0]));
        assert!(!s.move_to(c_id, DropAt::Into(c_id)));
        assert!(!s.move_to(b_id, DropAt::Into(a_id)), "not a container");
        // Aus dem Container heraus
        assert!(s.move_to(a_id, DropAt::Above(c_id)));
        assert_eq!(s.layers.last().map(|l| l.id), Some(a_id));
        // Passes: nur Bild-, Vektor- und Generatorebenen
        assert!(s.move_to_passes(b_id));
        assert!(
            !s.move_to(fx_id, DropAt::Above(b_id)),
            "effects can't be passes"
        );
        assert!(s.move_to(a_id, DropAt::Below(b_id)));
        assert!(s.is_pass(a_id));
        assert!(s.move_to(a_id, DropAt::Above(c_id)), "back to the layers");
        assert!(!s.is_pass(a_id));
    }

    #[test]
    fn moving_enters_and_leaves_containers() {
        // unten: Bild a (+ Effekt), Container (32 Bit) mit Bild b, oben Bild c
        let (a, fx, b, c) = (img(), Layer::effect(&Invert, false), img(), img());
        let (a_id, fx_id, b_id, c_id) = (a.id, fx.id, b.id, c.id);
        let boxed = Layer::container("HDR", Some(BitDepth::F32), vec![b]);
        let box_id = boxed.id;
        let mut s = stack(vec![a, fx, boxed, c]);
        s.conform();

        // a nach oben: samt Effekt ganz unten in den Container, in 32 Bit
        assert!(s.move_layer(a_id, true));
        assert_eq!(s.path_of(a_id), Some(vec![0, 0]));
        assert_eq!(s.path_of(fx_id), Some(vec![0, 1]));
        assert_eq!(s.path_of(b_id), Some(vec![0, 2]));
        assert_eq!(s.depth_of(a_id), BitDepth::F32);
        assert_eq!(s.ancestors(a_id), vec![box_id]);

        // a nach unten: am unteren Rand heraus, unter den Container; behält seine 32 Bit
        assert!(s.move_layer(a_id, false));
        assert_eq!(ids(&s.layers), vec![a_id, fx_id, box_id, c_id]);
        assert_eq!(s.depth_of(a_id), BitDepth::U8);
        let LayerKind::Image(r) = &s.layer(a_id).unwrap().kind else {
            unreachable!()
        };
        assert_eq!(r.depth(), BitDepth::F32);

        // c nach unten: ganz oben in den Container
        assert!(s.move_layer(c_id, false));
        assert_eq!(s.path_of(c_id), Some(vec![2, 1]));
        // b (jetzt unten im Container) nach oben: über c, dann oben heraus über den Container
        assert!(s.move_layer(b_id, true));
        assert_eq!(s.path_of(b_id), Some(vec![2, 1]));
        assert!(s.move_layer(b_id, true));
        assert_eq!(s.path_of(b_id), Some(vec![3]));
        assert!(s.ancestors(b_id).is_empty());
        assert!(!s.move_layer(b_id, true), "ganz oben auf der Leinwand");

        // Effekte bleiben in ihrer Gruppe
        assert!(!s.move_layer(fx_id, true));
    }

    #[test]
    fn group_container_follows_canvas_depth() {
        let mut s = stack(vec![img()]);
        let a = s.layers[0].id;
        let c = s
            .group_into_container(a, None, container_name(None))
            .unwrap();
        s.set_depth(BitDepth::U16);
        assert_eq!(s.depth_of(a), BitDepth::U16);
        s.set_container_depth(c, Some(BitDepth::F32));
        assert_eq!(s.layer(c).unwrap().name, "32-bit float container");
        s.set_depth(BitDepth::U8);
        assert_eq!(s.depth_of(a), BitDepth::F32, "eigene Tiefe bleibt");

        // Container auf 16 Bit und zurück: das 32-Bit-Bild ist unverändert
        let LayerKind::Image(before) = &s.layer(a).unwrap().kind else {
            unreachable!()
        };
        let before = before.clone();
        s.set_container_depth(c, Some(BitDepth::U16));
        s.set_container_depth(c, Some(BitDepth::F32));
        let LayerKind::Image(after) = &s.layer(a).unwrap().kind else {
            unreachable!()
        };
        assert!(Arc::ptr_eq(&before, after), "nichts umgerechnet");
    }
}
