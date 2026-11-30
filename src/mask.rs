//! Ebenenmasken wie in Photoshop: eine Graustufen-Map pro Ebene, die man selbst malt.
//! Weiß = die Ebene wirkt voll, Schwarz = gar nicht (man sieht, was darunter liegt),
//! Grau dazwischen. Die Auswahl ist davon getrennt (siehe [`crate::selection`]).
//!
//! Die Map ist ein 8-Bit-[`Raster`] (Grau in R = G = B, Alpha voll), damit Pinsel,
//! Radierer, Undo-Kacheln und Teil-Rendern ohne Sonderfall funktionieren. Ausgewertet wird
//! sie zu einem 16-Bit-Grau-[`Raster`] (siehe [`Mask::evaluate`]), das beim Überblenden als
//! Deckkraft pro Pixel dient. Dichte und weiche Kante sind nicht-destruktiv.
//!
//! Statt der eigenen Map kann eine Maske auf einen **Pass** verlinken (eine nicht
//! angezeigte Bild- oder Vektorebene, siehe [`crate::layers`]): Dann liefert ein Kanal
//! dieses Passes die Werte, und Änderungen am Pass wirken sofort.

use std::hash::Hasher;
use std::sync::Arc;

use image::{imageops, Rgba};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::layers::LayerId;
use crate::raster::{map_raster, rebuild, BitDepth, Buffer, Raster};

/// Welcher Kanal eines Bildes als Grauwert dient.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Channel {
    Red,
    Green,
    Blue,
    /// Helligkeit (wie man sie sieht).
    Luma,
    Alpha,
}

impl Channel {
    pub const ALL: [Channel; 5] = [
        Channel::Red,
        Channel::Green,
        Channel::Blue,
        Channel::Luma,
        Channel::Alpha,
    ];

    /// Die Farbkanäle zum Einfügen von Pixeln (ohne Alpha).
    pub const COLOR: [Channel; 4] = [Channel::Red, Channel::Green, Channel::Blue, Channel::Luma];

    pub fn label(self) -> &'static str {
        match self {
            Channel::Red => "Red",
            Channel::Green => "Green",
            Channel::Blue => "Blue",
            Channel::Luma => "Luma",
            Channel::Alpha => "Alpha",
        }
    }
}

/// Verweis einer Maske auf einen Pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassLink {
    pub pass: LayerId,
    pub channel: Channel,
}

#[derive(Clone)]
pub struct Mask {
    /// Aus: die Ebene wirkt überall (die Maske bleibt erhalten).
    pub enabled: bool,
    /// 8 Bit, Grau in R = G = B.
    pub map: Arc<Raster>,
    /// 1 = die Maske wirkt voll, 0 = gar nicht (Schwarz verbirgt dann nur teilweise).
    pub density: f32,
    /// Weiche Kante in Pixeln.
    pub feather: f32,
    /// Werte aus einem Pass statt aus `map` (die Map bleibt erhalten).
    pub link: Option<PassLink>,
}

impl Mask {
    /// Maske, überall `value` (1 = Ebene sichtbar).
    pub fn new(width: u32, height: u32, value: f32) -> Self {
        Self::from_map(Arc::new(gray_raster(width, height, value)))
    }

    pub fn from_map(map: Arc<Raster>) -> Self {
        Self {
            enabled: true,
            map,
            density: 1.0,
            feather: 0.0,
            link: None,
        }
    }

    pub fn same(&self, o: &Mask) -> bool {
        Arc::ptr_eq(&self.map, &o.map)
            && self.enabled == o.enabled
            && self.density == o.density
            && self.feather == o.feather
            && self.link == o.link
    }

    /// Alle Einstellungen außer den Pixeln (für den Render-Cache).
    pub fn hash_settings(&self, h: &mut impl Hasher) {
        h.write_u32(self.density.to_bits());
        h.write_u32(self.feather.to_bits());
        if let Some(l) = self.link {
            h.write_u64(l.pass);
            std::hash::Hash::hash(&l.channel, h);
        }
    }

    fn sigma(&self) -> f32 {
        self.feather / 2.0
    }

    /// Wie weit die Auswertung um ein Pixel herum liest (weiche Kante).
    pub fn margin(&self) -> u32 {
        if self.feather > 0.0 {
            (self.sigma() * 4.0).ceil() as u32 + 2
        } else {
            0
        }
    }

    /// Wertet einen Ausschnitt der Quelle aus – der Map oder, bei einem Link, des Passes
    /// (dessen Kanal zählt). Ergebnis: 16-Bit-Grau in derselben Größe.
    pub fn evaluate(&self, source: &Raster) -> Raster {
        let (w, h) = source.dimensions();
        let mut values = match self.link {
            Some(l) => channel_values(source, l.channel),
            None => gray_values(source),
        };
        if self.feather > 0.0 {
            values = blur_values(&values, w, h, self.sigma());
        }
        let d = self.density.clamp(0.0, 1.0);
        if d < 1.0 {
            values
                .par_iter_mut()
                .for_each(|v| *v = 1.0 - d * (1.0 - *v));
        }
        gray16(&values, w, h)
    }
}

// --- Graue Raster ------------------------------------------------------------------

/// 8-Bit-Raster, überall Grau `value`.
pub fn gray_raster(width: u32, height: u32, value: f32) -> Raster {
    let v = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
    Raster::U8(Buffer::from_pixel(width, height, Rgba([v, v, v, 255])))
}

/// Grauwerte 0..1 aus Kanal R (bei 32 Bit linear, sonst wie gespeichert).
pub fn gray_values(r: &Raster) -> Vec<f32> {
    match r {
        Raster::U8(img) => img
            .as_raw()
            .par_chunks(4)
            .map(|p| p[0] as f32 / 255.0)
            .collect(),
        Raster::U16(img) => img
            .as_raw()
            .par_chunks(4)
            .map(|p| p[0] as f32 / 65535.0)
            .collect(),
        Raster::F32(img) => img.as_raw().par_chunks(4).map(|p| p[0]).collect(),
    }
}

/// Ein Kanal eines Bildes als Werte 0..1, wie man ihn sieht (sRGB-kodiert, mit der Deckkraft
/// multipliziert – Transparentes ist schwarz).
pub fn channel_values(r: &Raster, ch: Channel) -> Vec<f32> {
    let pick = |p: [f32; 4]| -> f32 {
        let a = p[3];
        match ch {
            Channel::Red => p[0] * a,
            Channel::Green => p[1] * a,
            Channel::Blue => p[2] * a,
            Channel::Luma => (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) * a,
            Channel::Alpha => a,
        }
    };
    match r {
        Raster::U8(img) => img
            .as_raw()
            .par_chunks(4)
            .map(|p| pick([p[0], p[1], p[2], p[3]].map(|v| v as f32 / 255.0)))
            .collect(),
        Raster::U16(img) => img
            .as_raw()
            .par_chunks(4)
            .map(|p| pick([p[0], p[1], p[2], p[3]].map(|v| v as f32 / 65535.0)))
            .collect(),
        Raster::F32(_) => channel_values(&r.to_depth(BitDepth::U16, false), ch),
    }
}

/// Ob alle Pixel grau sind (R = G = B) und voll decken – dann braucht ein Einfügen in eine
/// Maske keine Kanalwahl.
pub fn is_gray(r: &Raster) -> bool {
    match r {
        Raster::U8(img) => img
            .as_raw()
            .par_chunks(4)
            .all(|p| p[0] == p[1] && p[1] == p[2] && p[3] == 255),
        Raster::U16(img) => img
            .as_raw()
            .par_chunks(4)
            .all(|p| p[0] == p[1] && p[1] == p[2] && p[3] == 65535),
        Raster::F32(img) => img
            .as_raw()
            .par_chunks(4)
            .all(|p| p[0] == p[1] && p[1] == p[2] && p[3] >= 1.0),
    }
}

/// 8-Bit-Grau-Raster aus Werten 0..1.
pub fn gray8(values: &[f32], width: u32, height: u32) -> Raster {
    let data: Vec<u8> = values
        .par_iter()
        .flat_map_iter(|v| {
            let g = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            [g, g, g, 255]
        })
        .collect();
    Raster::U8(rebuild(width, height, data))
}

/// Ausgewertete Maske (16 Bit) aus Grauwerten 0..1.
fn gray16(values: &[f32], width: u32, height: u32) -> Raster {
    let data: Vec<u16> = values
        .par_iter()
        .flat_map_iter(|v| {
            let g = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
            [g, g, g, 65535]
        })
        .collect();
    Raster::U16(rebuild(width, height, data))
}

/// Die Deckkraft-Werte einer ausgewerteten Maske (RGBA, Kanal R zählt).
pub fn factors(evaluated: &Raster) -> &[u16] {
    match evaluated {
        Raster::U16(img) => img.as_raw(),
        _ => panic!("ausgewertete Masken sind 16 Bit"),
    }
}

/// Grau umkehren (Weiß ↔ Schwarz).
pub fn invert(map: &Raster) -> Raster {
    let (w, h) = map.dimensions();
    let values: Vec<f32> = gray_values(map).into_iter().map(|v| 1.0 - v).collect();
    gray8(&values, w, h)
}

pub(crate) fn blur_values(values: &[f32], w: u32, h: u32, sigma: f32) -> Vec<f32> {
    let data: Vec<f32> = values.iter().flat_map(|&v| [v, v, v, 1.0]).collect();
    let img: Buffer<f32> = rebuild(w, h, data);
    let blurred = imageops::blur(&img, sigma);
    blurred.as_raw().chunks_exact(4).map(|p| p[0]).collect()
}

/// Map in eine andere Größe bringen (z. B. eingefügt aus einem anderen Bild).
pub fn fit_map(map: &Raster, width: u32, height: u32) -> Raster {
    if map.dimensions() == (width, height) {
        return map.to_depth(BitDepth::U8, false);
    }
    let src = map.to_depth(BitDepth::U8, false);
    map_raster!(&src, img => imageops::resize(img, width, height, imageops::FilterType::Triangle))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(r: &Raster, x: u32, y: u32) -> f32 {
        r.color_at(x, y)[0]
    }

    #[test]
    fn map_density_and_feather() {
        let mut v = vec![0.0; 36];
        for y in 2..4 {
            for x in 2..4 {
                v[y * 6 + x] = 1.0;
            }
        }
        let mut m = Mask::from_map(Arc::new(gray8(&v, 6, 6)));
        let ev = m.evaluate(&m.map);
        assert_eq!(value(&ev, 3, 3), 1.0);
        assert_eq!(value(&ev, 0, 0), 0.0);

        m.density = 0.25;
        let half = m.evaluate(&m.map);
        assert!(
            (value(&half, 0, 0) - 0.75).abs() < 0.01,
            "black hides only 25 %"
        );

        m.density = 1.0;
        m.feather = 2.0;
        let soft = m.evaluate(&m.map);
        assert!(value(&soft, 1, 3) > 0.05 && value(&soft, 3, 3) < 1.0);
    }

    #[test]
    fn channels_and_linked_evaluation() {
        let img = Raster::filled(2, 1, BitDepth::U8, [1.0, 0.5, 0.0, 1.0]);
        assert!(!is_gray(&img));
        assert!(is_gray(&gray8(&[0.2, 0.7], 2, 1)));
        let v = |ch| channel_values(&img, ch)[0];
        assert_eq!(v(Channel::Red), 1.0);
        assert!((v(Channel::Green) - 0.5).abs() < 0.01);
        assert_eq!(v(Channel::Blue), 0.0);
        assert!((v(Channel::Luma) - (0.2126 + 0.7152 * 0.5)).abs() < 0.01);
        // Transparent zählt als schwarz
        let clear = Raster::filled(1, 1, BitDepth::F32, [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(channel_values(&clear, Channel::Luma)[0], 0.0);

        let mut m = Mask::new(2, 1, 1.0);
        m.link = Some(PassLink {
            pass: 1,
            channel: Channel::Blue,
        });
        let ev = m.evaluate(&img);
        assert_eq!(value(&ev, 0, 0), 0.0, "blue channel of the pass hides");
    }

    #[test]
    fn invert_swaps_black_and_white() {
        let inv = invert(&gray8(&[0.0, 1.0], 2, 1));
        assert_eq!((value(&inv, 0, 0), value(&inv, 1, 0)), (1.0, 0.0));
    }
}
