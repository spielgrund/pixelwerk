//! Bilddateien laden und das fertige Bild exportieren.

use std::path::Path;

use anyhow::Context;
use image::{DynamicImage, ImageFormat};

use crate::raster::{BitDepth, Raster, ViewTransform};

/// Was sich öffnen bzw. als Ebene einfügen lässt.
pub const IMAGE_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "jpe", "jfif", "bmp", "dib", "gif", "webp", "tif", "tiff", "ico", "exr",
    "hdr", "tga", "pnm", "ppm", "pgm", "pbm", "pam", "dds", "qoi", "ff", "psd", "svg", "svgz",
    "icns", "pcx", "jxl",
];

/// Exportformate: (Name im Dialog, Endungen). Die erste Endung ist die übliche.
pub const SAVE_FORMATS: &[(&str, &[&str])] = &[
    ("PNG (8/16-bit)", &["png"]),
    ("TIFF (8/16/32-bit)", &["tif", "tiff"]),
    ("OpenEXR (32-bit float)", &["exr"]),
    ("JPEG (8-bit)", &["jpg", "jpeg"]),
    ("WebP (8-bit, lossless)", &["webp"]),
    ("AVIF (8-bit)", &["avif"]),
    ("Photoshop with layers (8/16-bit)", &["psd"]),
    ("GIF (8-bit)", &["gif"]),
    ("BMP (8-bit)", &["bmp"]),
    ("TGA (8-bit)", &["tga"]),
    ("ICO (up to 256 px)", &["ico"]),
    ("macOS icon (ICNS)", &["icns"]),
    ("PCX (8-bit)", &["pcx"]),
    ("PNM (8/16-bit)", &["ppm", "pam", "pgm"]),
    ("QOI (8-bit)", &["qoi"]),
    ("Farbfeld (16-bit)", &["ff"]),
    ("Radiance HDR (32-bit float)", &["hdr"]),
];

pub fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// Lädt ein Bild in der Genauigkeit der Datei (16-Bit-PNG → 16 Bit, EXR → 32 Bit …).
/// PSD: das Gesamtbild (die Ebenen lädt [`crate::formats::load_psd`]); SVG in Standardgröße.
pub fn load_image(path: &Path) -> anyhow::Result<Raster> {
    if let Some(r) = crate::formats::load(path) {
        return r;
    }
    let image = image::ImageReader::open(path)
        .and_then(|r| r.with_guessed_format())
        .map_err(anyhow::Error::from)
        .and_then(|r| r.decode().map_err(anyhow::Error::from))
        .with_context(|| format!("Could not open {}", path.display()))?;
    Ok(Raster::from_dynamic(image))
}

/// How to write an export.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExportOptions {
    /// `None`: highest depth the format can store.
    pub depth: Option<BitDepth>,
    pub dither: bool,
    /// 32-bit source to 8/16-bit file: bake exposure and view transform in (as on screen).
    pub view: Option<(f32, ViewTransform)>,
    /// JPEG and AVIF: 1..100.
    pub quality: u8,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            depth: None,
            dither: true,
            view: None,
            quality: 90,
        }
    }
}

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

/// Bit depths the format of `path` can store, best first (empty: unknown format).
pub fn depths_for_path(path: &Path) -> &'static [BitDepth] {
    match extension(path).as_str() {
        "psd" | "ppm" | "pam" | "pgm" => &[BitDepth::U16, BitDepth::U8],
        "icns" | "pcx" => &[BitDepth::U8],
        _ => ImageFormat::from_path(path).map_or(&[], depths_for),
    }
}

/// Uses a quality setting (JPEG, AVIF)?
pub fn has_quality(path: &Path) -> bool {
    matches!(extension(path).as_str(), "jpg" | "jpeg" | "avif")
}

/// Bit depths a format can store, best first.
pub fn depths_for(format: ImageFormat) -> &'static [BitDepth] {
    match format {
        ImageFormat::Png | ImageFormat::Pnm => &[BitDepth::U16, BitDepth::U8],
        ImageFormat::Tiff => &[BitDepth::F32, BitDepth::U16, BitDepth::U8],
        ImageFormat::OpenExr | ImageFormat::Hdr => &[BitDepth::F32],
        ImageFormat::Farbfeld => &[BitDepth::U16],
        _ => &[BitDepth::U8],
    }
}

/// Speichert das Bild. Ohne gewählte Tiefe in der höchsten, die das Format kann.
/// Gibt einen Hinweis zurück, wenn dabei Genauigkeit verloren geht.
pub fn export(
    raster: &Raster,
    path: &Path,
    options: ExportOptions,
) -> anyhow::Result<Option<String>> {
    let depths = depths_for_path(path);
    if depths.is_empty() {
        anyhow::bail!("Unknown file format: {}", path.display());
    }
    let depth = raster.depth();
    let target = options
        .depth
        .filter(|d| depths.contains(d))
        .unwrap_or_else(|| {
            // Höchste Tiefe des Formats, aber nicht mehr als die Quelle (außer reine 32/16-Formate)
            depths
                .iter()
                .copied()
                .find(|d| d.bytes_per_channel() <= depth.bytes_per_channel())
                .unwrap_or(depths[0])
        });

    let baked;
    let raster = match options.view {
        Some((exposure, view)) if depth == BitDepth::F32 && target != BitDepth::F32 => {
            baked = raster.with_view_transform(exposure, view);
            &baked
        }
        _ => raster,
    };
    let converted = if target == depth {
        raster.clone()
    } else {
        raster.to_depth(target, options.dither)
    };
    write(&converted, path, options.quality)?;
    let lossy = target.bytes_per_channel() < depth.bytes_per_channel();
    Ok(lossy.then(|| format!("saved as {}", target.label())))
}

/// Datei schreiben – Bit-Tiefe ist schon passend.
fn write(raster: &Raster, path: &Path, quality: u8) -> anyhow::Result<()> {
    use image::codecs::{avif::AvifEncoder, jpeg::JpegEncoder};
    let ctx = || format!("Could not save {}", path.display());
    let name = path
        .file_stem()
        .map_or_else(|| "Layer".to_owned(), |s| s.to_string_lossy().into_owned());
    match extension(path).as_str() {
        "psd" => return crate::formats::save_psd(raster, path, &name),
        "icns" => return crate::formats::save_icns(raster, path),
        "pcx" => return crate::formats::save_pcx(raster, path),
        _ => {}
    }
    let format = ImageFormat::from_path(path).with_context(ctx)?;
    let quality = quality.clamp(1, 100);
    let image = raster.clone().into_dynamic();
    let file = || -> anyhow::Result<std::io::BufWriter<std::fs::File>> {
        Ok(std::io::BufWriter::new(
            std::fs::File::create(path).with_context(ctx)?,
        ))
    };
    match format {
        // JPEG kennt keinen Alphakanal
        ImageFormat::Jpeg => DynamicImage::ImageRgb8(image.to_rgb8())
            .write_with_encoder(JpegEncoder::new_with_quality(file()?, quality))
            .with_context(ctx),
        ImageFormat::Avif => DynamicImage::ImageRgba8(image.to_rgba8())
            .write_with_encoder(AvifEncoder::new_with_speed_quality(file()?, 6, quality))
            .with_context(ctx),
        // ICO: höchstens 256 × 256
        ImageFormat::Ico => {
            let (w, h) = (image.width(), image.height());
            let fitted = if w > 256 || h > 256 {
                image.resize(256, 256, image::imageops::FilterType::Lanczos3)
            } else {
                image
            };
            fitted.save_with_format(path, format).with_context(ctx)
        }
        ImageFormat::Hdr => DynamicImage::ImageRgb32F(image.to_rgb32f())
            .save_with_format(path, format)
            .with_context(ctx),
        ImageFormat::Pnm | ImageFormat::Gif | ImageFormat::Bmp | ImageFormat::Qoi
            if matches!(image, DynamicImage::ImageRgba32F(_)) =>
        {
            DynamicImage::ImageRgba8(image.to_rgba8())
                .save_with_format(path, format)
                .with_context(ctx)
        }
        ImageFormat::Farbfeld => DynamicImage::ImageRgba16(image.to_rgba16())
            .save_with_format(path, format)
            .with_context(ctx),
        _ => image.save_with_format(path, format).with_context(ctx),
    }
}

#[cfg(test)]
pub(crate) fn temp(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("pixelwerk-tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::Buffer;
    use image::Rgba;

    #[test]
    fn every_export_format_writes_and_reads_back() {
        let img = Raster::from_fn(20, 12, BitDepth::U16, |x, y| {
            [x as f32 / 20.0, y as f32 / 12.0, 0.4, 1.0]
        });
        for (name, exts) in SAVE_FORMATS {
            let path = temp(&format!("all-formats.{}", exts[0]));
            export(&img, &path, ExportOptions::default())
                .unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert!(std::fs::metadata(&path).unwrap().len() > 0, "{name}");
            // AVIF lässt sich (noch) nicht öffnen; ICNS wird quadratisch
            if matches!(exts[0], "avif" | "icns") {
                continue;
            }
            let back = load_image(&path).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert_eq!(back.dimensions(), (20, 12), "{name}");
            let (a, b) = (back.color_at(10, 6), img.color_at(10, 6));
            let tolerance = if matches!(exts[0], "jpg" | "gif") {
                0.12
            } else {
                0.03
            };
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() < tolerance, "{name}: {a:?} vs {b:?}");
            }
        }
        // Größere Bilder werden für ICO auf 256 px verkleinert
        let big = Raster::filled(600, 300, BitDepth::U8, [1.0; 4]);
        let path = temp("big.ico");
        export(&big, &path, ExportOptions::default()).unwrap();
        assert_eq!(load_image(&path).unwrap().dimensions(), (256, 128));
    }

    #[test]
    fn png16_keeps_16_bit() {
        let img = Raster::U16(Buffer::from_fn(8, 8, |x, y| {
            Rgba([x as u16 * 1001 + 7, y as u16 * 999 + 3, 12345, 65535])
        }));
        let path = temp("roundtrip16.png");
        assert!(export(&img, &path, ExportOptions::default())
            .unwrap()
            .is_none());
        let back = load_image(&path).unwrap();
        assert_eq!(back.depth(), BitDepth::U16);
        assert!(back.region_eq(&img, 0, 0, 8, 8));
    }

    #[test]
    fn exr_keeps_hdr_values() {
        let img = Raster::F32(Buffer::from_pixel(4, 4, Rgba([3.5f32, 0.25, 0.0, 1.0])));
        let path = temp("roundtrip.exr");
        assert!(export(&img, &path, ExportOptions::default())
            .unwrap()
            .is_none());
        let back = load_image(&path).unwrap();
        assert_eq!(back.depth(), BitDepth::F32);
        assert!(
            back.to_display(-2.0, crate::raster::ViewTransform::Standard)
                .get_pixel(0, 0)[0]
                > 200
        );
    }

    #[test]
    fn jpeg_reports_reduction() {
        let img = Raster::filled(4, 4, BitDepth::U16, [1.0; 4]);
        assert!(export(&img, &temp("reduced.jpg"), ExportOptions::default())
            .unwrap()
            .is_some());
    }

    #[test]
    fn float_to_png_uses_chosen_depth_and_view() {
        let img = Raster::F32(Buffer::from_pixel(2, 2, Rgba([4.0f32, 0.18, 0.0, 1.0])));
        let path = temp("float8.png");
        let options = ExportOptions {
            depth: Some(BitDepth::U8),
            dither: false,
            view: Some((0.0, ViewTransform::Aces)),
            ..Default::default()
        };
        assert!(export(&img, &path, options).unwrap().is_some());
        let back = load_image(&path).unwrap();
        assert_eq!(back.depth(), BitDepth::U8);
        let [r, ..] = back.color_at(0, 0);
        assert!(r < 0.995, "ACES rolls 4.0 off below white: {r}");

        let path = temp("float16.png");
        let options = ExportOptions {
            depth: Some(BitDepth::U16),
            ..ExportOptions::default()
        };
        export(&img, &path, options).unwrap();
        assert_eq!(load_image(&path).unwrap().depth(), BitDepth::U16);
    }
}
