//! Bilddateien laden und das fertige Bild exportieren.

use std::path::Path;

use anyhow::Context;
use image::{DynamicImage, ImageFormat};

use crate::raster::{BitDepth, Raster, ViewTransform};

pub const IMAGE_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "bmp", "gif", "webp", "tif", "tiff", "ico", "exr", "hdr",
];

pub fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// Lädt ein Bild in der Genauigkeit der Datei (16-Bit-PNG → 16 Bit, EXR → 32 Bit …).
pub fn load_image(path: &Path) -> anyhow::Result<Raster> {
    let image = image::open(path).with_context(|| format!("Could not open {}", path.display()))?;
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
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            depth: None,
            dither: true,
            view: None,
        }
    }
}

pub fn format_of(path: &Path) -> Option<ImageFormat> {
    ImageFormat::from_path(path).ok()
}

/// Bit depths a format can store, best first.
pub fn depths_for(format: ImageFormat) -> &'static [BitDepth] {
    match format {
        ImageFormat::Png | ImageFormat::Tiff => &[BitDepth::U16, BitDepth::U8],
        ImageFormat::OpenExr => &[BitDepth::F32],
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
    let format = ImageFormat::from_path(path)
        .with_context(|| format!("Unknown file format: {}", path.display()))?;
    let depth = raster.depth();
    let target = options
        .depth
        .filter(|d| depths_for(format).contains(d))
        .unwrap_or_else(|| target_depth(format, depth));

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
    let image = match format {
        // JPEG kennt keinen Alphakanal.
        ImageFormat::Jpeg => DynamicImage::ImageRgb8(converted.into_dynamic().to_rgb8()),
        _ => converted.into_dynamic(),
    };
    image
        .save_with_format(path, format)
        .with_context(|| format!("Could not save {}", path.display()))?;
    let lossy = target.bytes_per_channel() < depth.bytes_per_channel();
    Ok(lossy.then(|| format!("saved as {}", target.label())))
}

/// Höchste Bit-Tiefe, die `format` speichern kann (höchstens `depth`, außer EXR: immer 32 Bit).
fn target_depth(format: ImageFormat, depth: BitDepth) -> BitDepth {
    match format {
        ImageFormat::Png | ImageFormat::Tiff if depth == BitDepth::F32 => BitDepth::U16,
        ImageFormat::Png | ImageFormat::Tiff => depth,
        ImageFormat::OpenExr => BitDepth::F32,
        _ => BitDepth::U8,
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
