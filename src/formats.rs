//! Dateiformate, die die `image`-Bibliothek nicht selbst kann: Photoshop (PSD, lesen mit
//! Ebenen und Gruppen, schreiben als ein Bild), SVG/SVGZ (in wählbarer Größe gerendert),
//! macOS-Icons (ICNS), PCX und JPEG XL (nur lesen).

use std::io::Write;
use std::path::Path;

use anyhow::{bail, Context};
use image::{Rgba, RgbaImage};

use crate::blend::BlendMode;
use crate::layers::Layer;
use crate::raster::{Buffer, Raster};

fn ext(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

pub fn is_psd(path: &Path) -> bool {
    ext(path) == "psd"
}

pub fn is_svg(path: &Path) -> bool {
    matches!(ext(path).as_str(), "svg" | "svgz")
}

/// Bild aus einem der Sonderformate (SVG braucht eine Größe: [`load_svg`]).
/// `None`: kein Sonderformat – die `image`-Bibliothek ist zuständig.
pub fn load(path: &Path) -> Option<anyhow::Result<Raster>> {
    Some(match ext(path).as_str() {
        "psd" => load_psd(path).map(|p| p.composite),
        "icns" => load_icns(path),
        "pcx" => load_pcx(path),
        "jxl" => load_jxl(path),
        "svg" | "svgz" => load_svg(path, None),
        _ => return None,
    })
}

// --- Photoshop ----------------------------------------------------------------------------

/// Eine PSD-Datei: Gesamtbild und Ebenen (unten zuerst, Gruppen als Container).
pub struct PsdFile {
    pub width: u32,
    pub height: u32,
    pub composite: Raster,
    pub layers: Vec<Layer>,
}

fn rgba_raster(w: u32, h: u32, data: Vec<u8>) -> anyhow::Result<Raster> {
    let img = RgbaImage::from_raw(w, h, data).context("unexpected pixel data size")?;
    Ok(Raster::U8(img))
}

/// Photoshop-Mischmodus (die Bibliothek gibt nur seinen Namen preis) → unserer.
fn psd_blend(name: &str) -> BlendMode {
    match name {
        "Multiply" => BlendMode::Multiply,
        "Screen" => BlendMode::Screen,
        "Overlay" => BlendMode::Overlay,
        "Darken" => BlendMode::Darken,
        "Lighten" => BlendMode::Lighten,
        "LinearDodge" => BlendMode::Add,
        "Difference" => BlendMode::Difference,
        _ => BlendMode::Normal,
    }
}

/// Gesamtbild einer PSD-Datei selbst lesen: 8 oder 16 Bit, RGB oder Grau, roh oder RLE.
/// (Die `psd`-Bibliothek kann nur 8 Bit.)
fn psd_composite(bytes: &[u8]) -> anyhow::Result<Raster> {
    let mut pos = 0usize;
    let mut take = |n: usize| -> anyhow::Result<&[u8]> {
        let s = bytes
            .get(pos..pos + n)
            .context("the Photoshop file is cut off")?;
        pos += n;
        Ok(s)
    };
    let be16 = |b: &[u8]| u16::from_be_bytes([b[0], b[1]]) as usize;
    let be32 = |b: &[u8]| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize;
    if take(4)? != b"8BPS" {
        bail!("not a Photoshop file");
    }
    let version = be16(take(2)?);
    if version != 1 {
        bail!("large documents (PSB) are not supported");
    }
    take(6)?;
    let channels = be16(take(2)?);
    let h = be32(take(4)?);
    let w = be32(take(4)?);
    let depth = be16(take(2)?);
    let mode = be16(take(2)?);
    if !matches!(depth, 8 | 16) || !matches!(mode, 1 | 3) {
        bail!("only 8/16-bit RGB or grayscale Photoshop files are supported");
    }
    for _ in 0..3 {
        // Farbmodus-Daten, Bildressourcen, Ebenen und Masken überspringen
        let len = be32(take(4)?);
        take(len)?;
    }
    let compression = be16(take(2)?);
    let bpc = depth / 8;
    let plane = w * h * bpc;
    let mut planes: Vec<Vec<u8>> = Vec::new();
    match compression {
        0 => {
            for _ in 0..channels {
                planes.push(take(plane)?.to_vec());
            }
        }
        1 => {
            // PackBits: erst die Byte-Zahl jeder Zeile aller Kanäle, dann die Zeilen
            let counts: Vec<usize> = take(channels * h * 2)?.chunks(2).map(be16).collect();
            for c in 0..channels {
                let mut out = Vec::with_capacity(plane);
                for row in 0..h {
                    let mut src = take(counts[c * h + row])?;
                    while let Some((&n, rest)) = src.split_first() {
                        let n = n as i8;
                        if n >= 0 {
                            let len = n as usize + 1;
                            out.extend_from_slice(rest.get(..len).context("broken RLE data")?);
                            src = &rest[len..];
                        } else if n != -128 {
                            let v = *rest.first().context("broken RLE data")?;
                            out.extend(std::iter::repeat_n(v, (1 - n as isize) as usize));
                            src = &rest[1..];
                        } else {
                            src = rest;
                        }
                    }
                }
                out.resize(plane, 0);
                planes.push(out);
            }
        }
        _ => bail!("compressed (ZIP) Photoshop image data is not supported"),
    }
    let color = if mode == 3 { 3 } else { 1 };
    let alpha = planes.get(color);
    let value = |p: &Vec<u8>, i: usize| -> u16 {
        if bpc == 2 {
            u16::from_be_bytes([p[i * 2], p[i * 2 + 1]])
        } else {
            p[i] as u16 * 257
        }
    };
    let img = Buffer::<u16>::from_fn(w as u32, h as u32, |x, y| {
        let i = y as usize * w + x as usize;
        let c = |k: usize| value(&planes[if color == 3 { k } else { 0 }], i);
        Rgba([c(0), c(1), c(2), alpha.map_or(65535, |a| value(a, i))])
    });
    Ok(if bpc == 2 {
        Raster::U16(img)
    } else {
        Raster::U16(img).to_depth(crate::raster::BitDepth::U8, false)
    })
}

pub fn load_psd(path: &Path) -> anyhow::Result<PsdFile> {
    let bytes =
        std::fs::read(path).with_context(|| format!("Could not read {}", path.display()))?;
    // Ebenen nur bei 8 Bit (Byte 22–23 = Bit-Tiefe); die Bibliothek darf nicht abstürzen
    let eight_bit = bytes.get(22..24) == Some(&[0, 8]);
    let parsed = eight_bit
        .then(|| std::panic::catch_unwind(|| psd::Psd::from_bytes(&bytes)).ok())
        .flatten()
        .and_then(Result::ok);
    let Some(psd) = parsed else {
        let composite = psd_composite(&bytes)?;
        let (width, height) = composite.dimensions();
        return Ok(PsdFile {
            width,
            height,
            composite,
            layers: Vec::new(),
        });
    };
    let (w, h) = (psd.width(), psd.height());
    // Das gespeicherte Gesamtbild; nur wenn es fehlt, aus den Ebenen zusammensetzen
    let composite = match psd_composite(&bytes) {
        Ok(c) => c,
        Err(_) => match std::panic::catch_unwind(|| psd.rgba()) {
            Ok(rgba) => rgba_raster(w, h, rgba)?,
            Err(_) => bail!("Could not read the image of {}", path.display()),
        },
    };
    // Die Bibliothek liest das Sichtbarkeits-Bit verkehrt herum: gesetzt heißt ausgeblendet

    // Gruppe → ihre übergeordnete Gruppe
    let parent_of = |id: u32| psd.groups().get(&id).and_then(|g| g.parent_id());
    let chain = |mut id: Option<u32>| {
        let mut out = Vec::new();
        while let Some(g) = id {
            out.push(g);
            id = parent_of(g);
        }
        out.reverse(); // außen zuerst
        out
    };
    // Offene Gruppen (außen zuerst) mit ihren bisherigen Ebenen
    let mut root: Vec<Layer> = Vec::new();
    let mut open: Vec<(u32, Vec<Layer>)> = Vec::new();
    let close = |open: &mut Vec<(u32, Vec<Layer>)>, root: &mut Vec<Layer>| {
        let (id, children) = open.pop().expect("eine offene Gruppe");
        let mut c = Layer::container(
            psd.groups().get(&id).map_or("Group", |g| g.name()),
            None,
            children,
        );
        if let Some(g) = psd.groups().get(&id) {
            c.visible = !g.visible();
            c.opacity = g.opacity() as f32 / 255.0;
        }
        match open.last_mut() {
            Some((_, list)) => list.push(c),
            None => root.push(c),
        }
    };
    // Die Bibliothek liefert die oberste Ebene zuerst, wir brauchen unten zuerst
    for layer in psd.layers().iter().rev() {
        let wanted = chain(layer.parent_id());
        // Gruppen schließen, die diese Ebene nicht mehr enthalten
        while !open.is_empty()
            && !wanted.starts_with(&open.iter().map(|(g, _)| *g).collect::<Vec<_>>())
        {
            close(&mut open, &mut root);
        }
        for &g in &wanted[open.len()..] {
            open.push((g, Vec::new()));
        }
        let Ok(rgba) = std::panic::catch_unwind(|| layer.rgba()) else {
            continue; // unlesbare Ebene überspringen
        };
        let mut l = Layer::image(layer.name(), rgba_raster(w, h, rgba)?);
        l.visible = !layer.visible();
        l.opacity = layer.opacity() as f32 / 255.0;
        l.blend = psd_blend(&format!("{:?}", layer.blend_mode()));
        match open.last_mut() {
            Some((_, list)) => list.push(l),
            None => root.push(l),
        }
    }
    while !open.is_empty() {
        close(&mut open, &mut root);
    }
    Ok(PsdFile {
        width: w,
        height: h,
        composite,
        layers: root,
    })
}

/// Bild als Photoshop-Datei: eine Ebene mit Transparenz plus Gesamtbild, 8 oder 16 Bit.
pub fn save_psd(raster: &Raster, path: &Path, name: &str) -> anyhow::Result<()> {
    let (w, h) = raster.dimensions();
    let sixteen = matches!(raster, Raster::U16(_));
    // Kanäle getrennt (R, G, B, A), Werte groß-endian
    let plane = |c: usize| -> Vec<u8> {
        match raster {
            Raster::U16(img) => img
                .as_raw()
                .chunks_exact(4)
                .flat_map(|p| p[c].to_be_bytes())
                .collect(),
            other => {
                let u8 = other.to_depth(crate::raster::BitDepth::U8, true);
                let Raster::U8(img) = u8 else { unreachable!() };
                img.as_raw().chunks_exact(4).map(|p| p[c]).collect()
            }
        }
    };
    let planes: Vec<Vec<u8>> = (0..4).map(plane).collect();
    let mut out: Vec<u8> = Vec::new();
    let be16 = |v: &mut Vec<u8>, x: u16| v.extend_from_slice(&x.to_be_bytes());
    let be32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_be_bytes());

    // Kopf
    out.extend_from_slice(b"8BPS");
    be16(&mut out, 1);
    out.extend_from_slice(&[0; 6]);
    be16(&mut out, 4);
    be32(&mut out, h);
    be32(&mut out, w);
    be16(&mut out, if sixteen { 16 } else { 8 });
    be16(&mut out, 3); // RGB
    be32(&mut out, 0); // Farbmodus-Daten
    be32(&mut out, 0); // Bildressourcen

    // Ebenen: eine Ebene mit dem ganzen Bild
    let mut info: Vec<u8> = Vec::new();
    info.extend_from_slice(&(-1i16).to_be_bytes()); // 1 Ebene, Alpha = Transparenz
    for v in [0i32, 0, h as i32, w as i32] {
        info.extend_from_slice(&v.to_be_bytes());
    }
    be16(&mut info, 4);
    for (id, p) in [(0i16, 0usize), (1, 1), (2, 2), (-1, 3)] {
        info.extend_from_slice(&id.to_be_bytes());
        be32(&mut info, planes[p].len() as u32 + 2);
    }
    info.extend_from_slice(b"8BIMnorm");
    info.extend_from_slice(&[255, 0, 0, 0]); // Deckkraft, Clipping, Flags, Füllbyte
    let mut extra: Vec<u8> = Vec::new();
    be32(&mut extra, 0); // Ebenenmaske
    be32(&mut extra, 0); // Mischbereiche
    let name: Vec<u8> = name.bytes().filter(u8::is_ascii).take(255).collect();
    extra.push(name.len() as u8);
    extra.extend_from_slice(&name);
    while extra.len() % 4 != 0 {
        extra.push(0);
    }
    be32(&mut info, extra.len() as u32);
    info.extend_from_slice(&extra);
    for p in [0, 1, 2, 3] {
        be16(&mut info, 0); // unkomprimiert
        info.extend_from_slice(&planes[p]);
    }
    if info.len() % 2 != 0 {
        info.push(0);
    }
    be32(&mut out, info.len() as u32 + 4 + 4);
    be32(&mut out, info.len() as u32);
    out.extend_from_slice(&info);
    be32(&mut out, 0); // globale Maske

    // Gesamtbild
    be16(&mut out, 0);
    for p in &planes {
        out.extend_from_slice(p);
    }
    std::fs::File::create(path)
        .and_then(|mut f| f.write_all(&out))
        .with_context(|| format!("Could not save {}", path.display()))
}

// --- SVG ----------------------------------------------------------------------------------

fn svg_tree(path: &Path) -> anyhow::Result<resvg::usvg::Tree> {
    let data = std::fs::read(path).with_context(|| format!("Could not read {}", path.display()))?;
    // Systemschriften nur einmal laden (dauert ein paar Sekunden)
    static FONTS: std::sync::LazyLock<std::sync::Arc<resvg::usvg::fontdb::Database>> =
        std::sync::LazyLock::new(|| {
            let mut db = resvg::usvg::fontdb::Database::new();
            db.load_system_fonts();
            std::sync::Arc::new(db)
        });
    let options = resvg::usvg::Options {
        fontdb: FONTS.clone(),
        ..Default::default()
    };
    resvg::usvg::Tree::from_data(&data, &options)
        .map_err(|e| anyhow::anyhow!("Could not read the SVG: {e}"))
}

/// Größe, in der die SVG-Datei gezeichnet ist (kleine Icons auf mindestens 1024 px vergrößert).
pub fn svg_size(path: &Path) -> anyhow::Result<(u32, u32)> {
    let size = svg_tree(path)?.size();
    let (w, h) = (size.width(), size.height());
    let k = (1024.0 / w.max(h)).max(1.0);
    Ok((
        (w * k).round().max(1.0) as u32,
        (h * k).round().max(1.0) as u32,
    ))
}

/// SVG in `size` Pixeln rendern (`None`: [`svg_size`]).
pub fn load_svg(path: &Path, size: Option<(u32, u32)>) -> anyhow::Result<Raster> {
    let tree = svg_tree(path)?;
    let (w, h) = match size {
        Some(s) => s,
        None => svg_size(path)?,
    };
    let mut pixmap = resvg::tiny_skia::Pixmap::new(w, h).context("SVG size too large or zero")?;
    let s = tree.size();
    let transform =
        resvg::tiny_skia::Transform::from_scale(w as f32 / s.width(), h as f32 / s.height());
    resvg::render(&tree, transform, &mut pixmap.as_mut());
    let data: Vec<u8> = pixmap
        .pixels()
        .iter()
        .flat_map(|p| {
            let c = p.demultiply();
            [c.red(), c.green(), c.blue(), c.alpha()]
        })
        .collect();
    rgba_raster(w, h, data)
}

// --- ICNS, PCX, JPEG XL -------------------------------------------------------------------

fn load_icns(path: &Path) -> anyhow::Result<Raster> {
    let file = std::fs::File::open(path)?;
    let family = icns::IconFamily::read(std::io::BufReader::new(file))?;
    // Das größte enthaltene Bild
    let best = family
        .available_icons()
        .into_iter()
        .max_by_key(|t| t.pixel_width())
        .context("the icon file contains no images")?;
    let image = family
        .get_icon_with_type(best)?
        .convert_to(icns::PixelFormat::RGBA);
    rgba_raster(image.width(), image.height(), image.into_data().into_vec())
}

/// Als macOS-Icon: quadratisch eingepasst, in den Größen 16 bis 1024 px.
pub fn save_icns(raster: &Raster, path: &Path) -> anyhow::Result<()> {
    let img = raster.to_depth(crate::raster::BitDepth::U8, true);
    let Raster::U8(img) = img else { unreachable!() };
    let side = img.width().max(img.height());
    let mut square = RgbaImage::new(side, side);
    image::imageops::overlay(
        &mut square,
        &img,
        ((side - img.width()) / 2) as i64,
        ((side - img.height()) / 2) as i64,
    );
    let mut family = icns::IconFamily::new();
    for size in [16u32, 32, 64, 128, 256, 512, 1024] {
        if size > side.max(16) * 2 && size > 128 {
            break; // nicht unnötig hochrechnen
        }
        let scaled =
            image::imageops::resize(&square, size, size, image::imageops::FilterType::Lanczos3);
        let icon = icns::Image::from_data(icns::PixelFormat::RGBA, size, size, scaled.into_raw())?;
        family.add_icon(&icon).ok();
    }
    let file = std::fs::File::create(path)?;
    family
        .write(std::io::BufWriter::new(file))
        .with_context(|| format!("Could not save {}", path.display()))
}

fn load_pcx(path: &Path) -> anyhow::Result<Raster> {
    let mut reader = pcx::Reader::from_file(path)?;
    let (w, h) = (reader.width() as u32, reader.height() as u32);
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    reader.read_rgb_pixels(&mut rgb)?;
    let img = Buffer::<u8>::from_fn(w, h, |x, y| {
        let i = ((y * w + x) * 3) as usize;
        Rgba([rgb[i], rgb[i + 1], rgb[i + 2], 255])
    });
    Ok(Raster::U8(img))
}

/// Als PCX (24 Bit RGB, ohne Transparenz).
pub fn save_pcx(raster: &Raster, path: &Path) -> anyhow::Result<()> {
    let img = raster.to_depth(crate::raster::BitDepth::U8, true);
    let Raster::U8(img) = img else { unreachable!() };
    let (w, h) = img.dimensions();
    if w > u16::MAX as u32 || h > u16::MAX as u32 {
        bail!("PCX can store at most 65535 × 65535 pixels");
    }
    let mut writer = pcx::WriterRgb::create_file(path, (w as u16, h as u16), (300, 300))?;
    for row in img.rows() {
        let rgb: Vec<u8> = row.flat_map(|p| [p[0], p[1], p[2]]).collect();
        writer.write_row(&rgb)?;
    }
    writer.finish()?;
    Ok(())
}

fn load_jxl(path: &Path) -> anyhow::Result<Raster> {
    use jxl_oxide::{EnumColourEncoding, JxlImage, PixelFormat, RenderingIntent};
    let mut image = JxlImage::builder()
        .open(path)
        .map_err(|e| anyhow::anyhow!("Could not read the JPEG XL file: {e}"))?;
    image.request_color_encoding(EnumColourEncoding::srgb(RenderingIntent::Relative));
    let format = image.pixel_format();
    let render = image
        .render_frame(0)
        .map_err(|e| anyhow::anyhow!("Could not decode the JPEG XL file: {e}"))?;
    let fb = render.image_all_channels();
    let (w, h, n) = (fb.width() as u32, fb.height() as u32, fb.channels());
    let buf = fb.buf();
    let q = |v: f32| (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
    let img = Buffer::<u16>::from_fn(w, h, |x, y| {
        let i = (y * w + x) as usize * n;
        let p = &buf[i..i + n];
        let px = match format {
            PixelFormat::Gray => [p[0], p[0], p[0], 1.0],
            PixelFormat::Graya => [p[0], p[0], p[0], p[1]],
            PixelFormat::Rgba => [p[0], p[1], p[2], p[3]],
            _ => [p[0], p[1], p[2], 1.0],
        };
        Rgba(px.map(q))
    });
    Ok(Raster::U16(img))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::temp;
    use crate::raster::BitDepth;

    fn picture() -> Raster {
        Raster::from_fn(12, 8, BitDepth::U8, |x, y| {
            [
                x as f32 / 12.0,
                y as f32 / 8.0,
                0.5,
                if x < 6 { 1.0 } else { 0.5 },
            ]
        })
    }

    #[test]
    fn psd_roundtrip_keeps_pixels_and_transparency() {
        let src = picture();
        let path = temp("roundtrip.psd");
        save_psd(&src, &path, "Picture").unwrap();
        let back = load_psd(&path).unwrap();
        assert_eq!((back.width, back.height), (12, 8));
        assert_eq!(back.layers.len(), 1);
        assert_eq!(back.layers[0].name, "Picture");
        let crate::layers::LayerKind::Image(r) = &back.layers[0].kind else {
            panic!("image layer expected")
        };
        for (x, y) in [(0, 0), (11, 7), (3, 5)] {
            let (a, b) = (r.color_at(x, y), src.color_at(x, y));
            for c in 0..4 {
                assert!((a[c] - b[c]).abs() < 0.01, "{x},{y}: {a:?} {b:?}");
            }
        }
    }

    #[test]
    fn psd_16_bit_reads_the_composite() {
        let src = Raster::from_fn(9, 5, BitDepth::U16, |x, y| {
            [x as f32 / 9.0, y as f32 / 5.0, 0.25, 1.0]
        });
        let path = temp("roundtrip16.psd");
        save_psd(&src, &path, "Sixteen").unwrap();
        let back = load_psd(&path).unwrap();
        assert!(back.layers.is_empty(), "16-bit: composite only");
        assert_eq!(back.composite.depth(), BitDepth::U16);
        assert!(back.composite.region_eq(&src, 0, 0, 9, 5));
    }

    #[test]
    fn pcx_and_icns_roundtrip() {
        let src = picture();
        let path = temp("roundtrip.pcx");
        save_pcx(&src, &path).unwrap();
        let back = load_pcx(&path).unwrap();
        assert_eq!(back.dimensions(), (12, 8));
        let (a, b) = (back.color_at(2, 3), src.color_at(2, 3));
        assert!((a[0] - b[0]).abs() < 0.01 && (a[1] - b[1]).abs() < 0.01);

        let path = temp("roundtrip.icns");
        save_icns(&src, &path).unwrap();
        let back = load_icns(&path).unwrap();
        assert_eq!(back.dimensions().0, back.dimensions().1, "square");
        assert!(back.dimensions().0 >= 16);
    }

    #[test]
    fn svg_renders_at_the_requested_size() {
        let path = temp("shape.svg");
        std::fs::write(
            &path,
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10">
                 <rect x="0" y="0" width="10" height="10" fill="#ff0000"/></svg>"##,
        )
        .unwrap();
        assert_eq!(
            svg_size(&path).unwrap(),
            (1024, 512),
            "small icons start at 1024 px"
        );
        let r = load_svg(&path, Some((40, 20))).unwrap();
        assert_eq!(r.dimensions(), (40, 20));
        assert_eq!(r.color_at(5, 10), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(r.color_at(35, 10)[3], 0.0);
    }
}
