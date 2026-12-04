//! Rendert den Ebenenstapel zu einem Bild – mit Cache und in einem Hintergrund-Thread.
//!
//! **Cache:** Jeder Schritt (Generator erzeugen, Effekt anwenden, Ergebnis überblenden,
//! Gruppe auflegen) merkt sich seine Eingaben und Einstellungen und wird nur neu berechnet,
//! wenn sich davon etwas geändert hat. Eingaben werden über ihre Identität (`Arc`)
//! verglichen; das klappt, weil unveränderte Ergebnisse als dasselbe Objekt weitergereicht
//! werden. Wer also nur die Deckkraft einer Ebene ändert, löst keinen (womöglich langsamen)
//! Effekt neu aus, und Änderungen oben im Stapel lassen die Gruppen darunter in Ruhe.
//!
//! **Teilbereiche:** Ändern sich nur einige Pixel einer Bildebene (Pinselstrich), findet der
//! Renderer das geänderte Rechteck und rechnet alle Schritte darüber nur dort neu
//! (Effekte mit Rand, z. B. Weichzeichnen, entsprechend größer). Das Ergebnis meldet das
//! Rechteck weiter, damit auch Anzeige und Textur nur dort aktualisiert werden.
//!
//! **Container** werden für sich in ihrer Bit-Tiefe gerendert; der Schritt `Convert` rechnet das
//! Ergebnis in die Bit-Tiefe darüber um (von 32 Bit nach 8/16 Bit mit Belichtung und Tone
//! Mapping). Ändert sich im Container nichts, bleibt auch die Umrechnung im Cache.
//!
//! **Thread:** [`RenderWorker`] rendert in einem eigenen Thread mit eigenem Rayon-Pool,
//! begrenzt auf die eingestellte Zahl Kerne und auf Wunsch mit niedriger Priorität.
//! Kommen mehrere Aufträge schneller als gerendert werden kann, zählt nur der neueste.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

use eframe::egui;

use crate::blend::BlendMode;
use crate::layers::{Container, Layer, LayerId, LayerKind, StackState, Tone};
use crate::raster::{BitDepth, Raster, Region};
use crate::text::TextLayer;
use crate::vector::VectorShape;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Stage {
    Source,
    Effect,
    Mix,
    Composite,
    /// Container-Ergebnis in die Bit-Tiefe darüber umrechnen.
    Convert,
    /// Maske auswerten (16-Bit-Grau).
    Mask,
}

struct Entry {
    inputs: Vec<Arc<Raster>>,
    key: u64,
    output: Arc<Raster>,
}

/// How a new image differs from an older one (only valid during one render).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Delta {
    /// Identity (`Arc` pointer) of the older image.
    pub old: usize,
    /// Changed area; `None`: same pixels.
    pub region: Option<Region>,
}

#[derive(Default)]
pub struct Renderer {
    cache: HashMap<(LayerId, Stage), Entry>,
    /// Leere Leinwand je Bit-Tiefe (gleiche Identität → Cache greift).
    empty: HashMap<BitDepth, Arc<Raster>>,
    /// Gemalte Pixel (Bild: `false`, Maske: `true`) vom letzten Rendern, um zu finden,
    /// was seitdem gemalt wurde.
    last_images: HashMap<(LayerId, bool), Arc<Raster>>,
    /// Neues Bild (Pointer) → wie es sich vom alten unterscheidet.
    deltas: HashMap<usize, Delta>,
    /// Wie viele Schritte tatsächlich gerechnet wurden (für Tests und Statistik).
    pub computed: usize,
    /// Davon nur in einem Teilbereich.
    pub partial: usize,
    /// Immer alles neu rechnen (Teilbereiche aus).
    pub full_only: bool,
    /// Die Passes des Stapels, der gerade gerendert wird (für verlinkte Masken).
    passes: Vec<Layer>,
    /// Bit-Tiefe der Leinwand – in ihr werden Passes gerendert.
    canvas_depth: BitDepth,
}

fn hash_of(f: impl FnOnce(&mut DefaultHasher)) -> u64 {
    let mut h = DefaultHasher::new();
    f(&mut h);
    h.finish()
}

fn hash_blend(h: &mut DefaultHasher, opacity: f32, blend: BlendMode) {
    h.write_u32(opacity.to_bits());
    blend.hash(h);
}

fn ptr(r: &Arc<Raster>) -> usize {
    Arc::as_ptr(r) as usize
}

enum Reuse {
    /// Nothing relevant changed.
    Same,
    /// Only these pixels of the inputs changed.
    Region(Region),
    /// Pixels changed, but none in the area that matters.
    Unchanged,
    Full,
}

impl Renderer {
    /// Ein Schritt mit Cache. `compute(inputs, origin)` bekommt die ganzen Eingaben (Origin 0,0)
    /// oder Ausschnitte daraus und muss ein Bild derselben Größe liefern; `margin`: wie weit
    /// ein Pixel des Ergebnisses um sich herum in die Eingaben schaut.
    fn cached(
        &mut self,
        id: LayerId,
        stage: Stage,
        inputs: Vec<Arc<Raster>>,
        key: u64,
        margin: u32,
        compute: impl Fn(&[&Raster], [u32; 2]) -> Raster,
    ) -> Arc<Raster> {
        let reuse = match self.cache.get(&(id, stage)) {
            Some(e) if e.key == key && e.inputs.len() == inputs.len() => {
                let mut reuse = Reuse::Same;
                for (old, new) in e.inputs.iter().zip(&inputs) {
                    let delta = self.deltas.get(&ptr(new));
                    if Arc::ptr_eq(old, new) && delta.is_none() {
                        continue;
                    }
                    match delta {
                        Some(d) if d.old == ptr(old) => {
                            reuse = match (reuse, d.region) {
                                (r, None) => match r {
                                    Reuse::Same => Reuse::Unchanged,
                                    r => r,
                                },
                                (Reuse::Region(a), Some(b)) => Reuse::Region(a.union(b)),
                                (Reuse::Full, _) => Reuse::Full,
                                (_, Some(b)) => Reuse::Region(b),
                            }
                        }
                        _ => reuse = Reuse::Full,
                    }
                }
                reuse
            }
            _ => Reuse::Full,
        };

        let reuse = match reuse {
            Reuse::Region(_) if self.full_only => Reuse::Full,
            r => r,
        };
        match reuse {
            Reuse::Same => self.cache[&(id, stage)].output.clone(),
            Reuse::Unchanged => {
                let e = self.cache.get_mut(&(id, stage)).expect("checked above");
                e.inputs = inputs;
                e.output.clone()
            }
            Reuse::Region(region) => {
                self.computed += 1;
                self.partial += 1;
                let mut entry = self.cache.remove(&(id, stage)).expect("checked above");
                let old = ptr(&entry.output);
                let (w, h) = entry.output.dimensions();
                // Changed inputs affect the output up to `margin` px away, and computing
                // that area reads another `margin` px of input.
                // Auf 4 Pixel ausgerichtet, damit Dithering-Muster an ihrem Platz bleiben.
                let region = region.expand(margin, w, h).align(4);
                let outer = region.expand(margin, w, h);
                let cut: Vec<Raster> = inputs.iter().map(|i| i.crop_region(outer)).collect();
                let refs: Vec<&Raster> = cut.iter().collect();
                let part = compute(&refs, [outer.x, outer.y]);
                let inner = part.crop(region.x - outer.x, region.y - outer.y, region.w, region.h);
                // Neues Objekt, damit spätere Schritte die Änderung bemerken
                let mut output = (*entry.output).clone();
                output.paste(&inner, region.x, region.y);
                let output = Arc::new(output);
                self.deltas.insert(
                    ptr(&output),
                    Delta {
                        old,
                        region: Some(region),
                    },
                );
                entry.inputs = inputs;
                entry.output = output.clone();
                self.cache.insert((id, stage), entry);
                output
            }
            Reuse::Full => {
                self.computed += 1;
                let refs: Vec<&Raster> = inputs.iter().map(|i| &**i).collect();
                let output = Arc::new(compute(&refs, [0, 0]));
                self.cache.insert(
                    (id, stage),
                    Entry {
                        inputs,
                        key,
                        output: output.clone(),
                    },
                );
                output
            }
        }
    }

    fn empty(&mut self, w: u32, h: u32, depth: BitDepth) -> Arc<Raster> {
        match self.empty.get(&depth) {
            Some(e) if e.dimensions() == (w, h) => e.clone(),
            _ => {
                let e = Arc::new(Raster::filled(w, h, depth, [0.0; 4]));
                self.empty.insert(depth, e.clone());
                e
            }
        }
    }

    /// Container rendern und in `outer` (Bit-Tiefe darüber) umrechnen.
    fn container(
        &mut self,
        id: LayerId,
        c: &Container,
        tone: Tone,
        w: u32,
        h: u32,
        outer: BitDepth,
    ) -> Arc<Raster> {
        let inner = c.depth.unwrap_or(outer);
        let picture = self.render_list(&c.children, w, h, inner);
        if inner == outer {
            return picture;
        }
        let key = hash_of(|hs| {
            outer.hash(hs);
            tone.hash_into(hs);
        });
        self.cached(id, Stage::Convert, vec![picture], key, 0, |i, _| {
            tone.convert(i[0], outer)
        })
    }

    /// Wendet eine Effektebene auf `input` an (Effekt + Überblenden mit Deckkraft/Modus).
    fn effect_layer(&mut self, layer: &Layer, input: Arc<Raster>, own_blend: bool) -> Arc<Raster> {
        let LayerKind::Effect {
            effect,
            values,
            link,
            ..
        } = &layer.kind
        else {
            return input;
        };
        let effect = *effect;
        let (w, h) = input.dimensions();
        // Verlinkter Pass als zweite Eingabe (der Cache schneidet ihn wie das Bild zu)
        let link = link.filter(|_| effect.uses_pass());
        let pass = link.and_then(|l| self.pass_source(l.pass, w, h));
        let channel = link.map(|l| l.channel);
        let key = hash_of(|h| {
            h.write(effect.id().as_bytes());
            values.hash_into(h);
            channel.hash(h);
            pass.is_some().hash(h);
        });
        let margin = effect.margin(values);
        let mut inputs = vec![input.clone()];
        inputs.extend(pass);
        let raw = self.cached(layer.id, Stage::Effect, inputs, key, margin, |i, origin| {
            let at = crate::effects::At {
                origin,
                canvas: [w, h],
            };
            match (i.get(1), channel) {
                (Some(p), Some(ch)) => {
                    let values_of_pass = crate::mask::channel_values(p, ch);
                    effect.apply_with_pass(i[0], Some(&values_of_pass), values, at)
                }
                _ if effect.uses_pass() => effect.apply_with_pass(i[0], None, values, at),
                _ => effect.apply(i[0], values, at),
            }
        });
        if !own_blend {
            return raw;
        }
        let mask = self.layer_mask(layer, w, h);
        if layer.opacity >= 1.0 && layer.blend == BlendMode::Normal && mask.is_none() {
            return raw;
        }
        let (opacity, blend) = (layer.opacity, layer.blend);
        let key = hash_of(|h| hash_blend(h, opacity, blend));
        let mut inputs = vec![input, raw];
        inputs.extend(mask);
        self.cached(layer.id, Stage::Mix, inputs, key, 0, |i, _| {
            i[0].apply_layer_result_masked(i[1], opacity, blend, i.get(2).copied())
        })
    }

    /// Merkt sich gemalte Pixel (`mask`: die gemalte Maske) und meldet, was seit dem
    /// letzten Rendern gemalt wurde – dann rechnen die Schritte danach nur dort neu.
    fn track(&mut self, id: LayerId, mask: bool, raster: &Arc<Raster>) {
        if let Some(prev) = self.last_images.get(&(id, mask)) {
            if !Arc::ptr_eq(prev, raster) && prev.depth() == raster.depth() {
                self.deltas.insert(
                    ptr(raster),
                    Delta {
                        old: ptr(prev),
                        region: raster.changed_region(prev),
                    },
                );
            }
        }
        self.last_images.insert((id, mask), raster.clone());
    }

    /// Ausgewertete Maske der Ebene (16-Bit-Grau), falls sie eine aktive hat.
    /// Verlinkt sie auf einen Pass, der fehlt, wirkt sie nicht.
    fn layer_mask(&mut self, layer: &Layer, w: u32, h: u32) -> Option<Arc<Raster>> {
        let mask = layer.mask.as_ref().filter(|m| m.enabled)?;
        let source = match mask.link {
            Some(link) => self.pass_source(link.pass, w, h)?,
            None => {
                self.track(layer.id, true, &mask.map);
                mask.map.clone()
            }
        };
        let key = hash_of(|hs| {
            mask.hash_settings(hs);
            (w, h).hash(hs);
        });
        Some(self.cached(
            layer.id,
            Stage::Mask,
            vec![source],
            key,
            mask.margin(),
            |i, _| mask.evaluate(i[0]),
        ))
    }

    /// Bild eines Passes in der Bit-Tiefe der Leinwand.
    fn pass_source(&mut self, id: LayerId, w: u32, h: u32) -> Option<Arc<Raster>> {
        let pass = self.passes.iter().find(|l| l.id == id)?.clone();
        let depth = self.canvas_depth;
        match &pass.kind {
            LayerKind::Image(raster) => Some(self.image_source(id, raster, depth, pass.tone)),
            LayerKind::Vector(shape) => Some(self.vector_source(id, shape, w, h, depth)),
            LayerKind::Text(text) => Some(self.text_source(id, text, w, h, depth)),
            LayerKind::Generator { generator, values } => {
                Some(self.generator_source(id, *generator, values, w, h, depth))
            }
            _ => None,
        }
    }

    /// Bild einer Generatorebene (live gerendert, gecacht wie alles andere).
    fn generator_source(
        &mut self,
        id: LayerId,
        generator: &'static dyn crate::generators::Generator,
        values: &crate::params::Values,
        w: u32,
        h: u32,
        depth: BitDepth,
    ) -> Arc<Raster> {
        let key = hash_of(|hs| {
            hs.write(generator.id().as_bytes());
            (w, h, depth).hash(hs);
            values.hash_into(hs);
        });
        self.cached(id, Stage::Source, vec![], key, 0, |_, _| {
            generator.generate(w, h, depth, values)
        })
    }

    /// Gefüllte Pfade einer Vektorebene.
    fn vector_source(
        &mut self,
        id: LayerId,
        shape: &VectorShape,
        w: u32,
        h: u32,
        depth: BitDepth,
    ) -> Arc<Raster> {
        let key = hash_of(|hs| {
            (w, h, depth).hash(hs);
            shape.hash_into(hs);
        });
        self.cached(id, Stage::Source, vec![], key, 0, |_, _| {
            shape.render(w, h, depth)
        })
    }

    /// Gesetzter Text einer Textebene.
    fn text_source(
        &mut self,
        id: LayerId,
        text: &TextLayer,
        w: u32,
        h: u32,
        depth: BitDepth,
    ) -> Arc<Raster> {
        let key = hash_of(|hs| {
            hs.write_u8(b'T');
            (w, h, depth).hash(hs);
            text.hash_into(hs);
        });
        self.cached(id, Stage::Source, vec![], key, 0, |_, _| {
            text.render(w, h, depth)
        })
    }

    /// Die zuletzt ausgewertete Maske von Ebene `id` und wie sie sich beim letzten Rendern
    /// geändert hat (für die rote Masken-Anzeige).
    pub fn mask_output(&self, id: LayerId) -> Option<(Arc<Raster>, Option<Delta>)> {
        let e = self.cache.get(&(id, Stage::Mask))?;
        Some((e.output.clone(), self.deltas.get(&ptr(&e.output)).copied()))
    }

    /// Bild einer Bildebene in Bit-Tiefe `depth`; merkt sich, was seit dem letzten Rendern
    /// gemalt wurde. Hat die Ebene mehr Genauigkeit als ihre Liste, wird hier (gecacht)
    /// heruntergerechnet – die Ebene selbst behält ihre Werte.
    fn image_source(
        &mut self,
        id: LayerId,
        raster: &Arc<Raster>,
        depth: BitDepth,
        tone: Tone,
    ) -> Arc<Raster> {
        self.track(id, false, raster);
        if raster.depth() == depth {
            return raster.clone();
        }
        let key = hash_of(|h| {
            depth.hash(h);
            tone.hash_into(h);
        });
        self.cached(id, Stage::Source, vec![raster.clone()], key, 0, |i, _| {
            tone.convert(i[0], depth)
        })
    }

    pub fn render(&mut self, state: &StackState) -> Arc<Raster> {
        self.render_with_delta(state).0
    }

    /// Wie [`Renderer::render`]; zusätzlich, wie sich das Ergebnis vom vorigen unterscheidet
    /// (falls nur ein Teil neu berechnet wurde).
    pub fn render_with_delta(&mut self, state: &StackState) -> (Arc<Raster>, Option<Delta>) {
        self.deltas.clear();
        self.passes = state.passes.clone();
        self.canvas_depth = state.depth;
        let canvas = self.render_list(&state.layers, state.width, state.height, state.depth);

        // Einträge gelöschter Ebenen vergessen
        let ids = state.ids();
        self.cache.retain(|(id, _), _| ids.contains(id));
        self.last_images.retain(|(id, _), _| ids.contains(id));
        // `deltas` bleibt bis zum nächsten Rendern, für `mask_output`
        let delta = self.deltas.get(&ptr(&canvas)).copied();
        (canvas, delta)
    }

    /// Eine Ebenenliste (Leinwand oder Container-Inhalt) in Bit-Tiefe `depth` rendern.
    fn render_list(&mut self, layers: &[Layer], w: u32, h: u32, depth: BitDepth) -> Arc<Raster> {
        let mut canvas = self.empty(w, h, depth);

        for group in crate::layers::groups(layers) {
            let head = &layers[group.start];
            if !head.visible {
                continue;
            }
            let adjustment = matches!(head.kind, LayerKind::Effect { .. });

            // Das Bild der Gruppe
            let mut picture = match &head.kind {
                LayerKind::Image(raster) => self.image_source(head.id, raster, depth, head.tone),
                LayerKind::Generator { generator, values } => {
                    self.generator_source(head.id, *generator, values, w, h, depth)
                }
                LayerKind::Container(c) => self.container(head.id, c, head.tone, w, h, depth),
                LayerKind::Vector(shape) => self.vector_source(head.id, shape, w, h, depth),
                LayerKind::Text(text) => self.text_source(head.id, text, w, h, depth),
                // Einstellungsebene: arbeitet auf allem darunter; Deckkraft/Modus erst beim Auflegen
                LayerKind::Effect { .. } => self.effect_layer(head, canvas.clone(), false),
            };

            // Maske der Gruppenebene
            let mask = self.layer_mask(head, w, h);

            // Effekte der Gruppe
            for layer in &layers[group.start + 1..group.end] {
                if layer.visible {
                    picture = self.effect_layer(layer, picture, true);
                }
            }

            // Auf das Bild darunter legen
            let (opacity, blend) = (head.opacity, head.blend);
            let key = hash_of(|hs| {
                hash_blend(hs, opacity, blend);
                adjustment.hash(hs);
            });
            let mut inputs = vec![canvas, picture];
            inputs.extend(mask);
            canvas = self.cached(head.id, Stage::Composite, inputs, key, 0, |i, _| {
                let mask = i.get(2).copied();
                if adjustment {
                    i[0].apply_layer_result_masked(i[1], opacity, blend, mask)
                } else {
                    let mut out = i[0].clone();
                    out.composite_masked(i[1], opacity, blend, mask);
                    out
                }
            });
        }
        canvas
    }
}

// --- Hintergrund-Thread --------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Performance {
    /// Höchstens so viele Kerne rendern gleichzeitig.
    pub threads: usize,
    /// Andere Programme haben Vorrang.
    pub low_priority: bool,
    /// Beim Malen nur geänderte Bereiche neu rechnen.
    pub partial: bool,
}

impl Performance {
    pub fn available_cores() -> usize {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    }
}

impl Default for Performance {
    fn default() -> Self {
        Self {
            threads: (Self::available_cores() * 3 / 4).max(1),
            low_priority: true,
            partial: true,
        }
    }
}

pub struct Done {
    pub id: u64,
    pub image: Arc<Raster>,
    /// Ausgewertete Maske der angefragten Ebene (für die rote Anzeige) und ihr Unterschied.
    pub mask: Option<(Arc<Raster>, Option<Delta>)>,
    /// Unterschied zum vorigen Ergebnis, falls nur ein Teil neu gerechnet wurde.
    pub delta: Option<Delta>,
    pub millis: f32,
}

enum Msg {
    /// Auftrag, Stapel, Ebene, deren Maske angezeigt wird.
    Render(u64, StackState, Option<LayerId>),
    Performance(Performance),
}

pub struct RenderWorker {
    tx: Sender<Msg>,
    rx: Receiver<Done>,
    next_id: u64,
    in_flight: Option<u64>,
}

fn build_pool(p: Performance) -> rayon::ThreadPool {
    let low = p.low_priority;
    rayon::ThreadPoolBuilder::new()
        .num_threads(p.threads.max(1))
        .thread_name(|i| format!("pixelwerk-render-{i}"))
        .start_handler(move |_| {
            if low {
                // Klappt nicht überall (z. B. ohne Rechte) – dann eben normale Priorität.
                let _ = thread_priority::set_current_thread_priority(
                    thread_priority::ThreadPriority::Min,
                );
            }
        })
        .build()
        .expect("failed to start render threads")
}

impl RenderWorker {
    pub fn spawn(ctx: egui::Context, performance: Performance) -> Self {
        let (tx, worker_rx) = mpsc::channel::<Msg>();
        let (worker_tx, rx) = mpsc::channel::<Done>();

        std::thread::Builder::new()
            .name("pixelwerk-render".into())
            .spawn(move || {
                let mut pool = build_pool(performance);
                let mut renderer = Renderer {
                    full_only: !performance.partial,
                    ..Renderer::default()
                };
                while let Ok(first) = worker_rx.recv() {
                    // Alles Wartende einsammeln, nur der neueste Auftrag zählt
                    let mut job = None;
                    for msg in std::iter::once(first).chain(worker_rx.try_iter()) {
                        match msg {
                            Msg::Render(id, state, overlay) => job = Some((id, state, overlay)),
                            Msg::Performance(p) => {
                                pool = build_pool(p);
                                renderer.full_only = !p.partial;
                            }
                        }
                    }
                    let Some((id, state, overlay)) = job else {
                        continue;
                    };
                    let start = Instant::now();
                    let (image, delta) = pool.install(|| renderer.render_with_delta(&state));
                    let millis = start.elapsed().as_secs_f32() * 1000.0;
                    let mask = overlay.and_then(|l| renderer.mask_output(l));
                    let done = Done {
                        id,
                        image,
                        mask,
                        delta,
                        millis,
                    };
                    if worker_tx.send(done).is_err() {
                        break;
                    }
                    ctx.request_repaint();
                }
            })
            .expect("failed to start render thread");

        Self {
            tx,
            rx,
            next_id: 1,
            in_flight: None,
        }
    }

    /// Rendert gerade?
    pub fn busy(&self) -> bool {
        self.in_flight.is_some()
    }

    /// Rendern; `overlay`: Ebene, deren ausgewertete Maske mitgeliefert wird.
    pub fn submit(&mut self, state: StackState, overlay: Option<LayerId>) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.in_flight = Some(id);
        let _ = self.tx.send(Msg::Render(id, state, overlay));
        id
    }

    /// Neuestes fertiges Ergebnis, falls eins da ist.
    pub fn poll(&mut self) -> Option<Done> {
        let done = self.rx.try_iter().last()?;
        if self.in_flight.is_some_and(|id| id <= done.id) {
            self.in_flight = None;
        }
        Some(done)
    }

    pub fn set_performance(&self, p: Performance) {
        let _ = self.tx.send(Msg::Performance(p));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::{Blur, Grain, Invert};
    use crate::generators::SolidColor;

    fn white() -> Raster {
        Raster::filled(8, 8, BitDepth::U16, [1.0; 4])
    }

    fn stack_sized(width: u32, height: u32, layers: Vec<Layer>) -> StackState {
        StackState {
            width,
            height,
            depth: BitDepth::U8,
            layers,
            passes: Vec::new(),
        }
    }

    fn stack(layers: Vec<Layer>) -> StackState {
        StackState {
            width: 8,
            height: 8,
            depth: BitDepth::U16,
            layers,
            passes: Vec::new(),
        }
    }

    #[test]
    fn painting_recomputes_only_the_changed_area() {
        let size = 64;
        let base = Raster::from_fn(size, size, BitDepth::U8, |x, y| {
            [x as f32 / 64.0, y as f32 / 64.0, 0.5, 1.0]
        });
        let photo = Layer::image("photo", base.clone());
        let mut layers = vec![
            photo,
            Layer::effect(&Grain, false),
            Layer::effect(&Blur, false),
            Layer::image(
                "top",
                Raster::filled(size, size, BitDepth::U8, [0.2, 0.9, 0.1, 0.5]),
            ),
            Layer::effect(&Invert, true),
        ];
        layers[3].blend = BlendMode::Multiply;
        layers[2].opacity = 0.6;
        let state = StackState {
            width: size,
            height: size,
            depth: BitDepth::U8,
            layers,
            passes: Vec::new(),
        };
        let mut r = Renderer::default();
        let first = r.render(&state);

        // Pinselstrich in der untersten Ebene
        let mut painted = state.clone();
        let LayerKind::Image(img) = &mut painted.layers[0].kind else {
            unreachable!()
        };
        Arc::make_mut(img).paste(&Raster::filled(3, 2, BitDepth::U8, [1.0; 4]), 30, 20);
        let before = r.computed;
        let (out, delta) = r.render_with_delta(&painted);
        assert!(r.computed > before);
        assert_eq!(r.partial, r.computed - before, "all steps partial");
        let delta = delta.expect("only a region changed");
        assert_eq!(delta.old, Arc::as_ptr(&first) as usize);
        let region = delta.region.unwrap();
        assert!(region.w < size && region.h < size, "{region:?}");

        // Gleiches Ergebnis wie komplett neu gerechnet
        let fresh = Renderer::default().render(&painted);
        assert!(out.region_eq(&fresh, 0, 0, size, size));

        // Nichts gemalt (neues Arc, gleiche Pixel) → nichts gerechnet
        let mut again = painted.clone();
        let LayerKind::Image(img) = &mut again.layers[0].kind else {
            unreachable!()
        };
        *img = Arc::new((**img).clone());
        let before = r.computed;
        let out2 = r.render(&again);
        assert_eq!(r.computed, before);
        assert!(Arc::ptr_eq(&out, &out2));
    }

    #[test]
    fn container_depth_roundtrip_keeps_hdr_values() {
        let size = 8;
        let hdr = Raster::filled(size, size, BitDepth::F32, [4.0, 0.5, 0.1, 1.0]);
        let mut state = StackState {
            width: size,
            height: size,
            depth: BitDepth::U16,
            layers: vec![Layer::container(
                "HDR",
                Some(BitDepth::F32),
                vec![Layer::image("render", hdr)],
            )],
            passes: Vec::new(),
        };
        // Tone Mapping am Ausgang macht Werte über 1.0 sichtbar
        let id = state.layers[0].id;
        state.layers[0].tone.output = crate::raster::ViewTransform::Aces;
        let mut r = Renderer::default();
        let original = r.render(&state);

        // 16 Bit: Werte über 1.0 werden beim Rendern abgeschnitten …
        state.set_container_depth(id, Some(BitDepth::U16));
        let clipped = r.render(&state);
        assert!(!clipped.region_eq(&original, 0, 0, size, size));
        // … sind aber noch da, sobald der Container wieder 32 Bit hat
        state.set_container_depth(id, Some(BitDepth::F32));
        let back = r.render(&state);
        assert!(back.region_eq(&original, 0, 0, size, size));
    }

    #[test]
    fn hdr_image_in_16_bit_list_uses_its_profile() {
        let size = 4;
        // Lineare Werte direkt (Raster::filled nimmt sRGB-Farben wie der Farbwähler)
        let pixels =
            crate::raster::Buffer::from_pixel(size, size, image::Rgba([4.0f32, 0.2, 0.1, 1.0]));
        let mut layer = Layer::image("hdr", Raster::F32(pixels));
        let state = |layer: &Layer| StackState {
            width: size,
            height: size,
            depth: BitDepth::U16,
            layers: vec![layer.clone()],
            passes: Vec::new(),
        };
        let mut r = Renderer::default();
        let standard = r.render(&state(&layer)).color_at(0, 0);
        assert_eq!(standard[0], 1.0, "sRGB clips");
        layer.tone.output = crate::raster::ViewTransform::Agx;
        let agx = r.render(&state(&layer)).color_at(0, 0);
        assert!(
            agx[1] > standard[1] + 0.1,
            "AgX fades bright red towards white: {agx:?} vs {standard:?}"
        );
        layer.tone = Tone {
            output: crate::raster::ViewTransform::Raw,
            exposure: -3.0,
        };
        // Linear: 4.0 · 2⁻³ = 0.5 und 0.2 · 2⁻³ = 0.025 landen unverändert im 16-Bit-Bild
        let linear = r.render(&state(&layer)).color_at(0, 0);
        assert!((linear[0] - 0.5).abs() < 0.001, "{linear:?}");
        assert!((linear[1] - 0.025).abs() < 0.001, "{linear:?}");
    }

    #[test]
    fn mixed_depth_image_paints_partially() {
        // 32-Bit-Bild in einer 8-Bit-Leinwand: Umrechnung beim Rendern, auch im Teilbereich
        let (w, h) = (40, 30);
        let mut state = StackState {
            width: w,
            height: h,
            depth: BitDepth::U8,
            layers: vec![
                Layer::image(
                    "hdr",
                    Raster::filled(w, h, BitDepth::F32, [0.3, 2.0, 0.5, 1.0]),
                ),
                Layer::effect(&Blur, false),
            ],
            passes: Vec::new(),
        };
        let mut r = Renderer::default();
        r.render(&state);
        let LayerKind::Image(img) = &mut state.layers[0].kind else {
            unreachable!()
        };
        Arc::make_mut(img).paste(&Raster::filled(2, 2, BitDepth::F32, [0.0; 4]), 20, 10);
        let partial = r.partial;
        let out = r.render(&state);
        assert!(r.partial > partial);
        assert_eq!(out.depth(), BitDepth::U8);
        assert!(out.region_eq(&Renderer::default().render(&state), 0, 0, w, h));
    }

    #[test]
    fn container_converts_and_stays_cached() {
        let size = 32;
        let hdr = Raster::from_fn(size, size, BitDepth::F32, |x, _| {
            [x as f32 / 4.0, 0.3, 0.1, 1.0]
        });
        let mut box_ = Layer::container(
            "HDR",
            Some(BitDepth::F32),
            vec![
                Layer::image("render", hdr.clone()),
                Layer::effect(&Grain, false),
            ],
        );
        box_.tone = Tone {
            output: crate::raster::ViewTransform::Aces,
            exposure: -1.0,
        };
        let top = Layer::image("top", Raster::filled(size, size, BitDepth::U16, [0.0; 4]));
        let state = StackState {
            width: size,
            height: size,
            depth: BitDepth::U16,
            layers: vec![box_.clone(), top],
            passes: Vec::new(),
        };
        let mut r = Renderer::default();
        let out = r.render(&state);
        assert_eq!(out.depth(), BitDepth::U16);

        // Gleich wie: dieselben Ebenen in 32 Bit, dann Tone Mapping und 16 Bit
        let inner = StackState {
            width: size,
            height: size,
            depth: BitDepth::F32,
            layers: box_.as_container().unwrap().children.clone(),
            passes: Vec::new(),
        };
        let expected = Renderer::default()
            .render(&inner)
            .with_view_transform(-1.0, crate::raster::ViewTransform::Aces)
            .to_depth(BitDepth::U16, true);
        assert!(out.region_eq(&expected, 0, 0, size, size));

        // Malen über dem Container: der Container wird nicht neu gerechnet
        let mut painted = state.clone();
        let LayerKind::Image(img) = &mut painted.layers[1].kind else {
            unreachable!()
        };
        Arc::make_mut(img).paste(&Raster::filled(2, 2, BitDepth::U16, [1.0; 4]), 3, 3);
        let before = r.computed;
        r.render(&painted);
        assert_eq!(
            r.computed - before,
            1,
            "nur das Auflegen der obersten Ebene"
        );

        // Malen im Container: nur ein Teilbereich, gleiches Ergebnis wie neu
        let mut inside = painted.clone();
        let LayerKind::Container(c) = &mut inside.layers[0].kind else {
            unreachable!()
        };
        let LayerKind::Image(img) = &mut c.children[0].kind else {
            unreachable!()
        };
        Arc::make_mut(img).paste(&Raster::filled(3, 3, BitDepth::F32, [5.0; 4]), 20, 9);
        let (before, partial) = (r.computed, r.partial);
        let out = r.render(&inside);
        assert!(r.computed > before);
        assert_eq!(
            r.computed - before,
            r.partial - partial,
            "alles nur im Teilbereich"
        );
        let fresh = Renderer::default().render(&inside);
        assert!(out.region_eq(&fresh, 0, 0, size, size));
    }

    #[test]
    fn many_strokes_match_full_render() {
        use crate::effects::{Grayscale, Tint};
        use crate::params::Value;
        let (w, h) = (120, 90);
        let mut blur = Layer::effect(&Blur, false);
        if let LayerKind::Effect { values, .. } = &mut blur.kind {
            values.set("radius", Value::Num(5.0));
        }
        let mut grain = Layer::effect(&Grain, false);
        grain.visible = false;
        let mut state = StackState {
            width: w,
            height: h,
            depth: BitDepth::U8,
            layers: vec![
                Layer::image("bg", Raster::filled(w, h, BitDepth::U8, [1.0; 4])),
                Layer::effect(&Tint, false),
                Layer::effect(&Grayscale, false),
                grain,
                blur,
            ],
            passes: Vec::new(),
        };
        let mut r = Renderer::default();
        r.render(&state);
        for i in 0..40u32 {
            let LayerKind::Image(img) = &mut state.layers[0].kind else {
                unreachable!()
            };
            let (x, y) = ((i * 37) % (w - 4), (i * 23) % (h - 4));
            Arc::make_mut(img).paste(
                &Raster::filled(3, 3, BitDepth::U8, [0.0, 0.0, 0.0, 1.0]),
                x,
                y,
            );
            let out = r.render(&state);
            let fresh = Renderer::default().render(&state);
            assert!(out.region_eq(&fresh, 0, 0, w, h), "stroke {i} at {x},{y}");
        }
    }

    #[test]
    fn masks_hide_layers_and_effects() {
        use crate::mask::Mask;
        let (w, h) = (10, 4);
        let black = Layer::image(
            "bg",
            Raster::filled(w, h, BitDepth::U8, [0.0, 0.0, 0.0, 1.0]),
        );
        let mut white = Layer::image("top", Raster::filled(w, h, BitDepth::U8, [1.0; 4]));
        // linke Hälfte weiß (sichtbar), rechte schwarz (verborgen)
        let left: Vec<f32> = (0..w * h)
            .map(|i| if i % w < 5 { 1.0 } else { 0.0 })
            .collect();
        let m = Mask::from_map(Arc::new(crate::mask::gray8(&left, w, h)));
        white.mask = Some(m.clone());
        let mut state = stack_sized(w, h, vec![black, white]);
        let out = Renderer::default().render(&state);
        assert_eq!(out.color_at(1, 1)[0], 1.0);
        assert_eq!(out.color_at(8, 1)[0], 0.0);

        // Effekt mit Maske: Invert nur rechts (umgekehrte Map)
        let mut fx = Layer::effect(&Invert, false);
        fx.mask = Some(Mask::from_map(Arc::new(crate::mask::invert(&m.map))));
        state.layers.push(fx);
        let out = Renderer::default().render(&state);
        assert_eq!(out.color_at(1, 1)[0], 1.0, "left: white, not inverted");
        assert_eq!(out.color_at(8, 1)[0], 0.0, "right: top layer hidden anyway");

        // Maske aus: Ebene überall
        state.layers[1].mask.as_mut().unwrap().enabled = false;
        let out = Renderer::default().render(&state);
        assert_eq!(out.color_at(8, 1)[0], 0.0, "inverted white on the right");
        assert_eq!(out.color_at(1, 1)[0], 1.0);

        // Dichte 50 %: Schwarz verbirgt nur zur Hälfte
        let mask = state.layers[1].mask.as_mut().unwrap();
        mask.enabled = true;
        mask.density = 0.5;
        state.layers.pop();
        let out = Renderer::default().render(&state);
        assert!((out.color_at(8, 1)[0] - 0.5).abs() < 0.3);
        assert!(out.color_at(8, 1)[0] > 0.1);
    }

    #[test]
    fn passes_are_hidden_but_masks_link_to_them() {
        use crate::mask::{Channel, Mask, PassLink};
        use crate::vector::{Anchor, SubPath, VectorShape};
        let (w, h) = (10, 4);
        let black = Layer::image(
            "bg",
            Raster::filled(w, h, BitDepth::U8, [0.0, 0.0, 0.0, 1.0]),
        );
        let mut white = Layer::image("top", Raster::filled(w, h, BitDepth::U8, [1.0; 4]));
        // Pass: Vektorform über der linken Hälfte
        let mut shape = VectorShape::new([1.0; 4]);
        shape.paths.push(SubPath {
            anchors: [[0.0, 0.0], [5.0, 0.0], [5.0, 4.0], [0.0, 4.0]]
                .map(Anchor::corner)
                .to_vec(),
            closed: true,
        });
        let pass = Layer::vector("shape", shape);
        let mut m = Mask::new(w, h, 1.0);
        m.link = Some(PassLink {
            pass: pass.id,
            channel: Channel::Alpha,
        });
        white.mask = Some(m);
        let mut state = stack_sized(w, h, vec![black, white]);
        state.passes.push(pass.clone());
        let mut r = Renderer::default();
        let out = r.render(&state);
        assert_eq!(out.color_at(2, 1)[0], 1.0, "inside the pass shape: shown");
        assert_eq!(out.color_at(8, 1)[0], 0.0, "outside: hidden");

        // Der Pass selbst erscheint nicht: als Ebene oben drauf würde er weiß färben
        let mut plain = stack_sized(
            w,
            h,
            vec![Layer::image(
                "bg",
                Raster::filled(w, h, BitDepth::U8, [0.0, 0.0, 0.0, 1.0]),
            )],
        );
        plain.passes.push(pass);
        assert_eq!(Renderer::default().render(&plain).color_at(2, 1)[0], 0.0);

        // Pass weg → Maske wirkt nicht
        state.passes.clear();
        assert_eq!(r.render(&state).color_at(8, 1)[0], 1.0);
    }

    #[test]
    fn effects_read_their_linked_pass() {
        use crate::mask::{Channel, PassLink};
        use crate::params::Value;
        let (w, h) = (20, 4);
        let stripes = Raster::from_fn(w, h, BitDepth::U8, |x, _| {
            let v = if x < 10 { 0.0 } else { 1.0 };
            [v, v, v, 1.0]
        });
        let pass = Layer::image("pass", Raster::filled(w, h, BitDepth::U8, [1.0; 4]));
        let mut fx = Layer::effect(crate::effects::by_id("displace").unwrap(), false);
        if let LayerKind::Effect { values, link, .. } = &mut fx.kind {
            values.set("amount", Value::Num(4.0));
            *link = Some(PassLink {
                pass: pass.id,
                channel: Channel::Luma,
            });
        }
        let mut state = stack_sized(w, h, vec![Layer::image("img", stripes), fx]);
        let mut r = Renderer::default();
        // Ohne Pass wirkt Displace nicht
        assert_eq!(r.render(&state).color_at(8, 1)[0], 0.0);
        // Mit weißem Pass liest jedes Pixel 4 px weiter rechts
        state.passes.push(pass);
        assert!(r.render(&state).color_at(8, 1)[0] > 0.9);
    }

    #[test]
    fn painting_on_a_mask_renders_partially() {
        use crate::mask::Mask;
        let (w, h) = (60, 40);
        let bg = Layer::image(
            "bg",
            Raster::filled(w, h, BitDepth::U8, [0.2, 0.3, 0.4, 1.0]),
        );
        let mut top = Layer::image(
            "top",
            Raster::filled(w, h, BitDepth::U8, [0.9, 0.1, 0.1, 1.0]),
        );
        let mut m = Mask::new(w, h, 1.0);
        m.feather = 3.0;
        top.mask = Some(m);
        let mut state = stack_sized(w, h, vec![bg, top, Layer::effect(&Blur, false)]);
        let mut r = Renderer::default();
        r.render(&state);
        let painted = &mut state.layers[1].mask.as_mut().unwrap().map;
        Arc::make_mut(painted).paste(&crate::mask::gray_raster(4, 3, 0.0), 30, 20);
        let partial = r.partial;
        let (out, delta) = r.render_with_delta(&state);
        assert!(r.partial > partial, "mask change rendered partially");
        assert!(delta.and_then(|d| d.region).is_some());
        assert!(out.region_eq(&Renderer::default().render(&state), 0, 0, w, h));
        let (overlay, _) = r.mask_output(state.layers[1].id).expect("mask evaluated");
        assert_eq!(overlay.dimensions(), (w, h));
    }

    #[test]
    fn effect_only_changes_its_own_group() {
        // unten: weißes Bild + Invertieren (→ schwarz), darüber halbtransparent nichts
        let mut s = stack(vec![
            Layer::image("a", white()),
            Layer::effect(&Invert, false),
        ]);
        let mut r = Renderer::default();
        assert!(r.render(&s).color_at(0, 0)[0] < 0.01);

        // Zweite Gruppe (rote Fläche) mit 0 % Deckkraft: das Invertieren wirkt nicht auf sie
        let mut red = Layer::generator(&SolidColor);
        red.opacity = 0.0;
        s.layers.push(red);
        assert!(r.render(&s).color_at(0, 0)[0] < 0.01);
    }

    #[test]
    fn adjustment_works_on_everything_below() {
        let s = stack(vec![
            Layer::image(
                "a",
                Raster::filled(8, 8, BitDepth::U16, [0.0, 0.0, 0.0, 1.0]),
            ),
            Layer::image(
                "b",
                Raster::filled(8, 8, BitDepth::U16, [0.2, 0.2, 0.2, 1.0]),
            ),
            Layer::effect(&Invert, true),
        ]);
        let c = Renderer::default().render(&s).color_at(0, 0);
        assert!((c[0] - 0.8).abs() < 0.01, "{c:?}");
    }

    #[test]
    fn changing_opacity_does_not_rerun_the_effect() {
        let mut s = stack(vec![
            Layer::image("a", white()),
            Layer::effect(&Blur, false),
        ]);
        let mut r = Renderer::default();
        r.render(&s);
        let after_first = r.computed;

        r.render(&s);
        assert_eq!(r.computed, after_first, "unverändert → nichts neu");

        s.layers[1].opacity = 0.5;
        r.render(&s);
        // nur Überblenden + Auflegen neu, nicht der Effekt
        assert_eq!(r.computed, after_first + 2);
    }

    #[test]
    fn hidden_and_removed_layers() {
        let mut s = stack(vec![
            Layer::image("a", white()),
            Layer::effect(&Invert, false),
        ]);
        s.layers[1].visible = false;
        let mut r = Renderer::default();
        assert!(r.render(&s).color_at(0, 0)[0] > 0.99);
        s.layers.pop();
        r.render(&s);
        assert!(r.cache.keys().all(|(id, _)| *id == s.layers[0].id));
    }

    #[test]
    fn worker_renders_in_background() {
        let ctx = egui::Context::default();
        let mut w = RenderWorker::spawn(
            ctx,
            Performance {
                threads: 2,
                ..Performance::default()
            },
        );
        let id = w.submit(stack(vec![Layer::image("a", white())]), None);
        assert!(w.busy());
        let start = Instant::now();
        let done = loop {
            if let Some(d) = w.poll() {
                break d;
            }
            assert!(start.elapsed().as_secs() < 10, "Zeitüberschreitung");
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert_eq!(done.id, id);
        assert!(!w.busy());
        assert!(done.image.color_at(0, 0)[0] > 0.99);
    }
}
