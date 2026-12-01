//! Zwischenablage: intern in voller Genauigkeit (8/16/32 Bit) und zusätzlich in der
//! Zwischenablage des Systems (8 Bit RGBA), damit Bilder mit anderen Programmen hin und her
//! gehen. Beim Einfügen gewinnt ein Bild aus einem anderen Programm; stammt das Bild im
//! System von uns selbst, wird die genauere interne Kopie genommen.

use std::borrow::Cow;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::raster::{BitDepth, Raster};

/// Kopierte Pixel und wo sie herkommen (linke obere Ecke auf der Leinwand).
#[derive(Clone)]
pub(super) struct Clip {
    pub pixels: Arc<Raster>,
    /// `None`: aus einem anderen Programm – wird zentriert eingefügt.
    pub offset: Option<[i64; 2]>,
}

impl Clip {
    /// Auf eine Leinwand `w`×`h` legen: an die alte Stelle, sonst zentriert.
    pub fn place(&self, w: u32, h: u32, depth: BitDepth) -> Raster {
        let src = if self.pixels.depth() >= depth {
            (*self.pixels).clone()
        } else {
            self.pixels.to_depth(depth, false)
        };
        let (pw, ph) = src.dimensions();
        let [x, y] = self
            .offset
            .unwrap_or([(w as i64 - pw as i64) / 2, (h as i64 - ph as i64) / 2]);
        let mut out = Raster::filled(w, h, src.depth(), [0.0; 4]);
        out.paste_at(&src, x, y);
        out
    }
}

/// Zugang zur Zwischenablage des Systems.
#[derive(Default)]
pub(super) struct SystemClipboard {
    /// Bleibt offen: unter Linux (X11) verschwindet der Inhalt sonst mit dem Objekt.
    inner: Option<arboard::Clipboard>,
    /// Prüfsumme des Bildes, das wir zuletzt hineingelegt haben.
    stamp: Option<u64>,
}

fn stamp(width: usize, height: usize, bytes: &[u8]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (width, height).hash(&mut h);
    bytes.hash(&mut h);
    h.finish()
}

impl SystemClipboard {
    fn clipboard(&mut self) -> Option<&mut arboard::Clipboard> {
        if self.inner.is_none() {
            self.inner = arboard::Clipboard::new().ok();
        }
        self.inner.as_mut()
    }

    /// Bild als 8-Bit-RGBA hineinlegen.
    pub fn write(&mut self, pixels: &Raster) -> Result<(), String> {
        let rgba = pixels.to_depth(BitDepth::U8, true);
        let Raster::U8(img) = &rgba else {
            return Err("conversion failed".to_owned());
        };
        let (w, h) = (img.width() as usize, img.height() as usize);
        let bytes = img.as_raw();
        let s = stamp(w, h, bytes);
        let cb = self.clipboard().ok_or("no system clipboard")?;
        cb.set_image(arboard::ImageData {
            width: w,
            height: h,
            bytes: Cow::Borrowed(bytes),
        })
        .map_err(|e| e.to_string())?;
        self.stamp = Some(s);
        Ok(())
    }

    /// Bild aus einem anderen Programm – `None`, wenn keins da ist oder es von uns stammt.
    pub fn read_foreign(&mut self) -> Option<Raster> {
        let own = self.stamp;
        let img = self.clipboard()?.get_image().ok()?;
        if own == Some(stamp(img.width, img.height, &img.bytes)) {
            return None;
        }
        let buffer = image::RgbaImage::from_raw(
            img.width as u32,
            img.height as u32,
            img.bytes.into_owned(),
        )?;
        Some(Raster::U8(buffer))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clips_go_back_to_where_they_came_from() {
        let px = Raster::filled(2, 2, BitDepth::U8, [1.0, 0.0, 0.0, 1.0]);
        let clip = Clip {
            pixels: Arc::new(px),
            offset: Some([3, 1]),
        };
        let out = clip.place(6, 4, BitDepth::U16);
        assert_eq!(out.depth(), BitDepth::U16);
        assert_eq!(out.color_at(3, 1), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(out.color_at(2, 1)[3], 0.0);
        let centered = Clip {
            offset: None,
            ..clip
        };
        assert_eq!(centered.place(6, 4, BitDepth::U8).color_at(2, 1)[3], 1.0);
    }
}
