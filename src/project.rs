//! Projektdatei `.pixelwerk`: ein ZIP mit
//! - `project.json` – Leinwand, alle Ebenen, Einstellungen und Seeds
//! - `images/…` – die Pixel der Bildebenen (8/16 Bit als PNG, 32 Bit als OpenEXR),
//!   jedes Bild nur einmal, auch wenn mehrere Ebenen es benutzen.
//!
//! So ist das Projekt vollständig, auch wenn die Originalbilder verschoben werden.
//! Vektorebenen stehen als Pfade direkt im JSON. Masken verlinken Passes über deren Index.
//!
//! Es wird nur die aktuelle Version gelesen (ältere Dateien werden abgelehnt).

use std::collections::HashMap;
use std::io::{Cursor, Read, Write};
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context};
use image::ImageFormat;
use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;

use crate::blend::BlendMode;
use crate::effects;
use crate::generators;
use crate::layers::{new_id, Container, Layer, LayerId, LayerKind, StackState, Tone};
use crate::mask::{Channel, Mask, PassLink};
use crate::params::Values;
use crate::raster::{BitDepth, Raster, ViewTransform};
use crate::text::TextLayer;
use crate::vector::VectorShape;

pub const EXTENSION: &str = "pixelwerk";
const VERSION: u32 = 4;

#[derive(Serialize, Deserialize)]
struct ProjectFile {
    version: u32,
    width: u32,
    height: u32,
    depth: BitDepth,
    /// Unten zuerst.
    layers: Vec<LayerFile>,
    /// Nicht angezeigte Ebenen, unten zuerst.
    passes: Vec<LayerFile>,
}

#[derive(Serialize, Deserialize)]
struct LayerFile {
    name: String,
    visible: bool,
    opacity: f32,
    blend: BlendMode,
    /// Profil von 32 Bit nach 8/16 Bit.
    output: ViewTransform,
    exposure: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    mask: Option<MaskFile>,
    #[serde(flatten)]
    kind: KindFile,
}

#[derive(Serialize, Deserialize)]
struct MaskFile {
    enabled: bool,
    /// Graustufen-Map als PNG unter `images/`.
    map: String,
    density: f32,
    feather: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    link: Option<LinkFile>,
}

/// Verweis auf einen Pass: Index in `passes`.
#[derive(Serialize, Deserialize)]
struct LinkFile {
    pass: usize,
    channel: Channel,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum KindFile {
    Image {
        file: String,
    },
    Generator {
        id: String,
        values: Values,
    },
    Effect {
        id: String,
        values: Values,
        adjustment: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        link: Option<LinkFile>,
    },
    Container {
        /// `null`: Bit-Tiefe darüber (Gruppe).
        depth: Option<BitDepth>,
        children: Vec<LayerFile>,
    },
    Vector {
        shape: VectorShape,
    },
    Text {
        text: TextLayer,
    },
}

pub fn is_project(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(EXTENSION))
}

/// Bilder, die schon im Projekt liegen (Pointer → Dateiname), und ihre Bytes.
#[derive(Default)]
struct ImageFiles {
    names: HashMap<usize, String>,
    files: Vec<(String, Vec<u8>)>,
}

impl ImageFiles {
    fn add(&mut self, raster: &Arc<Raster>) -> anyhow::Result<String> {
        let key = Arc::as_ptr(raster) as usize;
        if let Some(name) = self.names.get(&key) {
            return Ok(name.clone());
        }
        let (ext, format) = match raster.depth() {
            BitDepth::F32 => ("exr", ImageFormat::OpenExr),
            _ => ("png", ImageFormat::Png),
        };
        let name = format!("images/{}.{ext}", self.names.len() + 1);
        let mut bytes = Cursor::new(Vec::new());
        (**raster)
            .clone()
            .into_dynamic()
            .write_to(&mut bytes, format)?;
        self.files.push((name.clone(), bytes.into_inner()));
        self.names.insert(key, name.clone());
        Ok(name)
    }
}

/// Pass-Id → Index (für Masken-Links).
type PassIndex = HashMap<LayerId, usize>;

fn layer_files(
    list: &[Layer],
    images: &mut ImageFiles,
    passes: &PassIndex,
) -> anyhow::Result<Vec<LayerFile>> {
    list.iter()
        .map(|layer| {
            let kind = match &layer.kind {
                LayerKind::Image(raster) => KindFile::Image {
                    file: images.add(raster)?,
                },
                LayerKind::Generator { generator, values } => KindFile::Generator {
                    id: generator.id().to_owned(),
                    values: values.clone(),
                },
                LayerKind::Effect {
                    effect,
                    values,
                    adjustment,
                    link,
                } => KindFile::Effect {
                    id: effect.id().to_owned(),
                    values: values.clone(),
                    adjustment: *adjustment,
                    link: link.and_then(|l| {
                        Some(LinkFile {
                            pass: *passes.get(&l.pass)?,
                            channel: l.channel,
                        })
                    }),
                },
                LayerKind::Container(c) => KindFile::Container {
                    depth: c.depth,
                    children: layer_files(&c.children, images, passes)?,
                },
                LayerKind::Vector(shape) => KindFile::Vector {
                    shape: shape.clone(),
                },
                LayerKind::Text(text) => KindFile::Text { text: text.clone() },
            };
            let mask = match &layer.mask {
                Some(m) => Some(MaskFile {
                    enabled: m.enabled,
                    map: images.add(&m.map)?,
                    density: m.density,
                    feather: m.feather,
                    // Ein Link auf einen gelöschten Pass geht verloren
                    link: m.link.and_then(|l| {
                        Some(LinkFile {
                            pass: *passes.get(&l.pass)?,
                            channel: l.channel,
                        })
                    }),
                }),
                None => None,
            };
            Ok(LayerFile {
                mask,
                name: layer.name.clone(),
                visible: layer.visible,
                opacity: layer.opacity,
                blend: layer.blend,
                output: layer.tone.output,
                exposure: layer.tone.exposure,
                kind,
            })
        })
        .collect()
}

pub fn save(state: &StackState, path: &Path) -> anyhow::Result<()> {
    let mut images = ImageFiles::default();
    let index: PassIndex = state
        .passes
        .iter()
        .enumerate()
        .map(|(i, l)| (l.id, i))
        .collect();
    let layers = layer_files(&state.layers, &mut images, &index)?;
    let passes = layer_files(&state.passes, &mut images, &index)?;
    let files = images.files;

    let project = ProjectFile {
        version: VERSION,
        width: state.width,
        height: state.height,
        depth: state.depth,
        layers,
        passes,
    };

    // Erst in eine temporäre Datei, dann umbenennen: ein Absturz beim Speichern
    // lässt das alte Projekt unbeschädigt.
    let tmp = path.with_extension(format!("{EXTENSION}.tmp"));
    {
        let file = std::fs::File::create(&tmp)
            .with_context(|| format!("Could not create {}", tmp.display()))?;
        let mut zip = zip::ZipWriter::new(file);
        let deflate =
            SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        let stored =
            SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        zip.start_file("project.json", deflate)?;
        zip.write_all(&serde_json::to_vec_pretty(&project)?)?;
        for (name, bytes) in files {
            // PNG/EXR sind schon komprimiert
            zip.start_file(name, stored)?;
            zip.write_all(&bytes)?;
        }
        zip.finish()?;
    }
    std::fs::rename(&tmp, path).with_context(|| format!("Could not save {}", path.display()))?;
    Ok(())
}

/// Lädt ein Projekt. Die Hinweise nennen Ebenen, die übersprungen werden mussten
/// (z. B. Effekte, die es in dieser Version nicht gibt).
pub fn load(path: &Path) -> anyhow::Result<(StackState, Vec<String>)> {
    let file =
        std::fs::File::open(path).with_context(|| format!("Could not open {}", path.display()))?;
    let mut zip = zip::ZipArchive::new(file).context("Not a valid project file")?;

    let mut json = String::new();
    zip.by_name("project.json")
        .context("project.json is missing")?
        .read_to_string(&mut json)?;
    #[derive(Deserialize)]
    struct Version {
        version: u32,
    }
    let version: Version = serde_json::from_str(&json).context("project.json is corrupt")?;
    if version.version != VERSION {
        bail!(
            "Project format {} is not supported (this version reads format {VERSION})",
            version.version
        );
    }
    let project: ProjectFile = serde_json::from_str(&json).context("project.json is corrupt")?;

    let (w, h, depth) = (project.width, project.height, project.depth);
    let mut loader = Loader {
        zip,
        width: w,
        height: h,
        images: HashMap::new(),
        warnings: Vec::new(),
        pass_ids: Vec::new(),
    };
    // Erst die Passes, damit Masken-Links ihre neuen Ids finden
    loader.pass_ids = (0..project.passes.len()).map(|_| new_id()).collect();
    let mut passes = loader.list(project.passes, depth)?;
    for (layer, id) in passes.iter_mut().zip(&loader.pass_ids) {
        layer.id = *id;
    }
    let layers = loader.list(project.layers, depth)?;
    Ok((
        StackState {
            width: w,
            height: h,
            depth,
            layers,
            passes,
        },
        loader.warnings,
    ))
}

struct Loader {
    zip: zip::ZipArchive<std::fs::File>,
    width: u32,
    height: u32,
    /// (Datei, Bit-Tiefe) → Bild, damit geteilte Bilder geteilt bleiben.
    images: HashMap<(String, BitDepth), Arc<Raster>>,
    warnings: Vec<String>,
    /// Neue Ids der Passes, nach Index.
    pass_ids: Vec<LayerId>,
}

impl Loader {
    fn image(&mut self, file: String, depth: BitDepth) -> anyhow::Result<Arc<Raster>> {
        if let Some(r) = self.images.get(&(file.clone(), depth)) {
            return Ok(r.clone());
        }
        let mut bytes = Vec::new();
        self.zip
            .by_name(&file)
            .with_context(|| format!("{file} is missing from the project"))?
            .read_to_end(&mut bytes)?;
        let format = ImageFormat::from_path(&file)?;
        let img = image::load_from_memory_with_format(&bytes, format)
            .with_context(|| format!("{file} is corrupt"))?;
        let raster = Arc::new(fit_to_canvas(
            Raster::from_dynamic(img),
            self.width,
            self.height,
            depth,
        ));
        self.images.insert((file, depth), raster.clone());
        Ok(raster)
    }

    /// Eine Ebenenliste in Bit-Tiefe `depth` laden.
    fn list(&mut self, files: Vec<LayerFile>, depth: BitDepth) -> anyhow::Result<Vec<Layer>> {
        let mut layers = Vec::new();
        for lf in files {
            let mut tone = Tone {
                output: lf.output,
                exposure: lf.exposure,
            };
            let kind = match lf.kind {
                KindFile::Image { file } => LayerKind::Image(self.image(file, depth)?),
                KindFile::Generator { id, values } => match generators::by_id(&id) {
                    Some(generator) => LayerKind::Generator {
                        generator,
                        values: values.normalized(generator.params()),
                    },
                    None => {
                        self.warnings.push(format!(
                            "Unknown generator \"{id}\" – skipped layer \"{}\"",
                            lf.name
                        ));
                        continue;
                    }
                },
                KindFile::Effect {
                    id,
                    values,
                    adjustment,
                    link,
                } => match effects::by_id(&id) {
                    Some(effect) => LayerKind::Effect {
                        effect,
                        values: values.normalized(effect.params()),
                        adjustment,
                        link: link.and_then(|l| {
                            Some(PassLink {
                                pass: *self.pass_ids.get(l.pass)?,
                                channel: l.channel,
                            })
                        }),
                    },
                    None => {
                        self.warnings.push(format!(
                            "Unknown effect \"{id}\" – skipped layer \"{}\"",
                            lf.name
                        ));
                        continue;
                    }
                },
                KindFile::Container {
                    depth: own,
                    children,
                } => LayerKind::Container(Container {
                    depth: own,
                    children: self.list(children, own.unwrap_or(depth))?,
                }),
                KindFile::Vector { shape } => LayerKind::Vector(shape),
                KindFile::Text { text } => LayerKind::Text(text),
            };
            if !tone.exposure.is_finite() {
                tone.exposure = 0.0;
            }
            let mask = match lf.mask {
                Some(m) => {
                    let loaded = self.image(m.map, BitDepth::U8)?;
                    let map = if loaded.depth() == BitDepth::U8 {
                        loaded
                    } else {
                        Arc::new(loaded.to_depth(BitDepth::U8, false))
                    };
                    let finite = |v: f32, d: f32| if v.is_finite() { v } else { d };
                    let link = m.link.and_then(|l| {
                        Some(PassLink {
                            pass: *self.pass_ids.get(l.pass)?,
                            channel: l.channel,
                        })
                    });
                    Some(Mask {
                        enabled: m.enabled,
                        map,
                        density: finite(m.density, 1.0).clamp(0.0, 1.0),
                        feather: finite(m.feather, 0.0).max(0.0),
                        link,
                    })
                }
                None => None,
            };
            layers.push(Layer {
                id: new_id(),
                name: lf.name,
                visible: lf.visible,
                opacity: lf.opacity.clamp(0.0, 1.0),
                blend: lf.blend,
                tone,
                mask,
                kind,
            });
        }
        Ok(layers)
    }
}

/// Bild auf die Größe der Leinwand bringen (zentriert, ohne Skalieren) und – falls es weniger
/// Genauigkeit hat – verlustfrei auf mindestens `depth` hochrechnen. Mehr Genauigkeit bleibt.
pub fn fit_to_canvas(raster: Raster, width: u32, height: u32, depth: BitDepth) -> Raster {
    let raster = if raster.depth() >= depth {
        raster
    } else {
        raster.to_depth(depth, false)
    };
    let depth = raster.depth();
    let (rw, rh) = raster.dimensions();
    if (rw, rh) == (width, height) {
        return raster;
    }
    let mut canvas = Raster::filled(width, height, depth, [0.0; 4]);
    let x = (width as i64 - rw as i64) / 2;
    let y = (height as i64 - rh as i64) / 2;
    canvas.paste_at(&raster, x, y);
    canvas
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::Grain;
    use crate::export::temp;
    use crate::generators::by_id;
    use crate::params::Value;

    #[test]
    fn roundtrip_keeps_everything() {
        let image = Raster::from_fn(6, 4, BitDepth::F32, |x, y| {
            [x as f32 / 6.0, y as f32 / 4.0, 2.0, 1.0]
        });
        let mut photo = Layer::image("Foto", image);
        photo.opacity = 0.75;
        photo.blend = BlendMode::Screen;
        let shared = photo.clone(); // gleiches Bild, soll nur einmal gespeichert werden
        let mut grain = Layer::effect(&Grain, true);
        if let LayerKind::Effect { values, .. } = &mut grain.kind {
            values.set("amount", Value::Num(80.0));
        }
        let mut noise = Layer::generator(by_id("noise").unwrap());
        noise.visible = false;

        let state = StackState {
            width: 6,
            height: 4,
            depth: BitDepth::F32,
            layers: vec![photo, shared, noise, grain],
            passes: Vec::new(),
        };
        let path = temp("roundtrip.pixelwerk");
        save(&state, &path).unwrap();

        let (back, warnings) = load(&path).unwrap();
        assert!(warnings.is_empty());
        assert_eq!((back.width, back.height, back.depth), (6, 4, BitDepth::F32));
        assert_eq!(back.layers.len(), 4);

        let (LayerKind::Image(a), LayerKind::Image(b)) =
            (&back.layers[0].kind, &back.layers[1].kind)
        else {
            panic!("Bildebenen erwartet")
        };
        assert!(Arc::ptr_eq(a, b), "geteiltes Bild nur einmal");
        let LayerKind::Image(orig) = &state.layers[0].kind else {
            unreachable!()
        };
        assert!(a.region_eq(orig, 0, 0, 6, 4), "32-Bit-Pixel verlustfrei");
        assert_eq!(back.layers[0].opacity, 0.75);
        assert_eq!(back.layers[0].blend, BlendMode::Screen);
        assert!(!back.layers[2].visible);

        let LayerKind::Effect {
            values, adjustment, ..
        } = &back.layers[3].kind
        else {
            panic!("Effekt erwartet")
        };
        assert_eq!(values.num("amount"), 80.0);
        assert!(adjustment);
    }

    #[test]
    fn containers_roundtrip() {
        let hdr = Raster::filled(4, 4, BitDepth::F32, [3.0, 0.5, 0.25, 1.0]);
        let mut c = Layer::container(
            "HDR",
            Some(BitDepth::F32),
            vec![Layer::image("render", hdr), Layer::effect(&Grain, false)],
        );
        c.tone = Tone {
            output: ViewTransform::Agx,
            exposure: -1.5,
        };
        let group = Layer::container(
            "Group",
            None,
            vec![Layer::generator(by_id("noise").unwrap())],
        );
        let state = StackState {
            width: 4,
            height: 4,
            depth: BitDepth::U16,
            layers: vec![c, group],
            passes: Vec::new(),
        };
        let path = temp("containers.pixelwerk");
        save(&state, &path).unwrap();
        let (back, warnings) = load(&path).unwrap();
        assert!(warnings.is_empty());
        assert_eq!(
            back.layers[0].tone,
            Tone {
                output: ViewTransform::Agx,
                exposure: -1.5
            }
        );
        let LayerKind::Container(c) = &back.layers[0].kind else {
            panic!("Container erwartet")
        };
        assert_eq!(c.depth, Some(BitDepth::F32));
        let LayerKind::Image(r) = &c.children[0].kind else {
            panic!("Bild erwartet")
        };
        assert_eq!(r.depth(), BitDepth::F32);
        assert_eq!(
            r.color_at(0, 0),
            Raster::filled(1, 1, BitDepth::F32, [3.0, 0.5, 0.25, 1.0]).color_at(0, 0)
        );
        let LayerKind::Container(g) = &back.layers[1].kind else {
            panic!("Gruppe erwartet")
        };
        assert_eq!(g.depth, None);
        assert_eq!(g.children.len(), 1);
    }

    #[test]
    fn masks_roundtrip() {
        let mut layer = Layer::image("a", Raster::filled(5, 4, BitDepth::U16, [1.0; 4]));
        let mut mask = Mask::from_map(Arc::new(crate::mask::gray8(
            &(0..20).map(|i| i as f32 / 19.0).collect::<Vec<_>>(),
            5,
            4,
        )));
        mask.density = 0.7;
        mask.feather = 2.5;
        mask.enabled = false;
        layer.mask = Some(mask.clone());
        let state = StackState {
            width: 5,
            height: 4,
            depth: BitDepth::U16,
            layers: vec![layer],
            passes: Vec::new(),
        };
        let path = temp("masks.pixelwerk");
        save(&state, &path).unwrap();
        let (back, _) = load(&path).unwrap();
        let m = back.layers[0].mask.as_ref().expect("mask kept");
        assert_eq!((m.enabled, m.density, m.feather), (false, 0.7, 2.5));
        assert!(m.map.region_eq(&mask.map, 0, 0, 5, 4));
    }

    #[test]
    fn vectors_passes_and_links_roundtrip() {
        use crate::vector::{Anchor, SubPath};
        let mut shape = VectorShape::new([0.0, 1.0, 0.0, 1.0]);
        shape.paths.push(SubPath {
            anchors: vec![
                Anchor::corner([1.0, 1.0]),
                Anchor {
                    pos: [4.0, 1.0],
                    in_h: [3.0, 0.0],
                    out_h: [5.0, 2.0],
                },
                Anchor::corner([2.0, 3.0]),
            ],
            closed: true,
        });
        let pass_a = Layer::image("pass a", Raster::filled(5, 4, BitDepth::U8, [1.0; 4]));
        let pass_b = Layer::vector("pass b", shape.clone());
        let mut top = Layer::image("top", Raster::filled(5, 4, BitDepth::U8, [1.0; 4]));
        let mut mask = Mask::new(5, 4, 1.0);
        mask.link = Some(PassLink {
            pass: pass_b.id,
            channel: Channel::Alpha,
        });
        top.mask = Some(mask);
        let mut displace = Layer::effect(crate::effects::by_id("displace").unwrap(), false);
        if let LayerKind::Effect { link, .. } = &mut displace.kind {
            *link = Some(PassLink {
                pass: pass_a.id,
                channel: Channel::Red,
            });
        }
        let mut state = StackState::new(
            5,
            4,
            BitDepth::U8,
            vec![top, Layer::vector("v", shape), displace],
        );
        state.passes = vec![pass_a, pass_b];
        let path = temp("passes.pixelwerk");
        save(&state, &path).unwrap();
        let (back, warnings) = load(&path).unwrap();
        assert!(warnings.is_empty());
        assert_eq!(back.passes.len(), 2);
        let LayerKind::Vector(v) = &back.layers[1].kind else {
            panic!("vector layer expected")
        };
        assert_eq!(
            v,
            &state
                .layers
                .get(1)
                .map(|l| match &l.kind {
                    LayerKind::Vector(s) => s.clone(),
                    _ => unreachable!(),
                })
                .unwrap()
        );
        let link = back.layers[0].mask.as_ref().unwrap().link.unwrap();
        assert_eq!(link.pass, back.passes[1].id, "link follows the pass");
        assert_eq!(link.channel, Channel::Alpha);
        let LayerKind::Effect { link, .. } = &back.layers[2].kind else {
            panic!("effect layer expected")
        };
        let link = link.expect("effect keeps its pass link");
        assert_eq!((link.pass, link.channel), (back.passes[0].id, Channel::Red));
    }

    #[test]
    fn text_layers_roundtrip() {
        let mut text = TextLayer::at([3.0, 4.0], [0.2, 0.4, 0.6, 1.0], 20.0);
        text.text = "Zwei\nZeilen".to_owned();
        text.bold = true;
        text.align = crate::text::Align::Center;
        text.then([2.0, 0.0, 1.0, 0.0, 2.0, -1.0]);
        let state = StackState::new(8, 8, BitDepth::U8, vec![Layer::text("T", text.clone())]);
        let path = temp("text.pixelwerk");
        save(&state, &path).unwrap();
        let (back, warnings) = load(&path).unwrap();
        assert!(warnings.is_empty());
        let LayerKind::Text(t) = &back.layers[0].kind else {
            panic!("text layer expected")
        };
        assert_eq!(t, &text);
    }

    #[test]
    fn fit_centers_and_converts() {
        let small = Raster::filled(2, 2, BitDepth::U8, [1.0; 4]);
        let fitted = fit_to_canvas(small, 6, 6, BitDepth::U16);
        assert_eq!(
            (fitted.dimensions(), fitted.depth()),
            ((6, 6), BitDepth::U16)
        );
        assert_eq!(fitted.color_at(0, 0)[3], 0.0);
        assert_eq!(fitted.color_at(2, 2)[3], 1.0);
    }
}
