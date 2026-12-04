//! Pixelpuffer in drei Bit-Tiefen: 8 Bit, 16 Bit (Ganzzahl, sRGB-kodiert) und
//! 32 Bit Float (linear, Werte über 1.0 erlaubt → HDR).
//!
//! Algorithmen werden **einmal generisch** über [`Sample`] geschrieben. Die Makros
//! [`with_raster!`] und [`map_raster!`] verteilen dann auf die konkrete Bit-Tiefe:
//!
//! ```ignore
//! let blurred = map_raster!(&raster, img => imageops::blur(img, 2.0));
//! let toned = raster.map_perceptual(|[r, g, b, a]| [r * 0.9, g, b, a]);
//! ```
//!
//! Hinweis: `ImageBuffer<Rgba<S>, _>` lässt sich nicht generisch über `S` schreiben
//! (die `image`-Crate verlangt einen privaten Trait). Generischer Code arbeitet deshalb
//! auf rohen Kanal-Slices (`&mut **img`); nur die Makro-Zweige sehen die konkreten Puffer.

use image::{DynamicImage, ImageBuffer, Rgba, RgbaImage};
use rayon::prelude::*;

/// Ein RGBA-Bild mit Kanaltyp `S`.
pub type Buffer<S> = ImageBuffer<Rgba<S>, Vec<S>>;

/// Ordered by precision: `U8 < U16 < F32`.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum BitDepth {
    #[default]
    U8,
    U16,
    F32,
}

impl BitDepth {
    pub const ALL: [BitDepth; 3] = [BitDepth::U8, BitDepth::U16, BitDepth::F32];

    pub fn label(self) -> &'static str {
        match self {
            BitDepth::U8 => "8-bit",
            BitDepth::U16 => "16-bit",
            BitDepth::F32 => "32-bit float",
        }
    }

    pub fn bytes_per_channel(self) -> usize {
        match self {
            BitDepth::U8 => 1,
            BitDepth::U16 => 2,
            BitDepth::F32 => 4,
        }
    }
}

/// Ein Kanalwert (u8, u16 oder f32).
pub trait Sample: image::Primitive + Send + Sync + 'static {
    const DEPTH: BitDepth;
    /// `true`: Werte sind lineares Licht. `false`: sRGB-kodiert (wie in normalen Bilddateien).
    const LINEAR: bool;

    /// Als Kommazahl, 0..1 (bei f32 unbegrenzt).
    fn to_f32(self) -> f32;

    /// Aus 0..1 zurückwandeln; `offset` (in Stufen dieses Typs) dient zum Dithern.
    fn quantize(v: f32, offset: f32) -> Self;

    fn from_f32(v: f32) -> Self {
        Self::quantize(v, 0.0)
    }
}

impl Sample for u8 {
    const DEPTH: BitDepth = BitDepth::U8;
    const LINEAR: bool = false;

    fn to_f32(self) -> f32 {
        self as f32 / 255.0
    }

    fn quantize(v: f32, offset: f32) -> Self {
        (v * 255.0 + offset).round().clamp(0.0, 255.0) as u8
    }
}

impl Sample for u16 {
    const DEPTH: BitDepth = BitDepth::U16;
    const LINEAR: bool = false;

    fn to_f32(self) -> f32 {
        self as f32 / 65535.0
    }

    fn quantize(v: f32, offset: f32) -> Self {
        (v * 65535.0 + offset).round().clamp(0.0, 65535.0) as u16
    }
}

impl Sample for f32 {
    const DEPTH: BitDepth = BitDepth::F32;
    const LINEAR: bool = true;

    fn to_f32(self) -> f32 {
        self
    }

    fn quantize(v: f32, _offset: f32) -> Self {
        if v.is_finite() {
            v
        } else {
            0.0
        }
    }
}

// --- Farbraum ------------------------------------------------------------------

pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

pub fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// sRGB-Farbe (0..1, wie im Farbwähler) → Pixelwert in der Kodierung von `S`.
pub fn encode_color<S: Sample>(c: [f32; 4]) -> [S; 4] {
    let rgb = |v: f32| S::from_f32(if S::LINEAR { srgb_to_linear(v) } else { v });
    [rgb(c[0]), rgb(c[1]), rgb(c[2]), S::from_f32(c[3])]
}

/// Pixelwert → sRGB-Farbe (0..1, für den Farbwähler).
pub fn decode_color<S: Sample>(p: [S; 4]) -> [f32; 4] {
    let rgb = |v: S| {
        let v = v.to_f32();
        (if S::LINEAR { linear_to_srgb(v) } else { v }).clamp(0.0, 1.0)
    };
    [
        rgb(p[0]),
        rgb(p[1]),
        rgb(p[2]),
        p[3].to_f32().clamp(0.0, 1.0),
    ]
}

/// Geordnetes 4×4-Bayer-Dithering, Versatz in -0.5..0.5 Stufen.
fn bayer(x: usize, y: usize) -> f32 {
    const M: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];
    (M[y & 3][x & 3] as f32 + 0.5) / 16.0 - 0.5
}

/// Bit-Tiefe wechseln. `gain` multipliziert lineare Quellen (Belichtung), `dither` vermeidet
/// Stufen beim Reduzieren der Genauigkeit.
fn convert<S: Sample, D: Sample>(raw: &[S], w: u32, dither: bool, gain: f32) -> Vec<D> {
    let mut out = vec![D::from_f32(0.0); raw.len()];
    if raw.is_empty() {
        return out;
    }
    let row_len = w as usize * 4;
    let to_linear = !S::LINEAR && D::LINEAR;
    let to_srgb = S::LINEAR && !D::LINEAR;
    let reduces = D::DEPTH != BitDepth::F32 && S::DEPTH != D::DEPTH && S::DEPTH != BitDepth::U8;
    let dither = dither && reduces;

    out.par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(y, row)| {
            let src_row = &raw[y * row_len..(y + 1) * row_len];
            for x in 0..w as usize {
                let t = if dither { bayer(x, y) } else { 0.0 };
                for c in 0..4 {
                    let mut v = src_row[x * 4 + c].to_f32();
                    let offset = if c < 3 {
                        if S::LINEAR {
                            v *= gain;
                        }
                        if to_linear {
                            v = srgb_to_linear(v);
                        } else if to_srgb {
                            v = linear_to_srgb(v);
                        }
                        t
                    } else {
                        0.0
                    };
                    row[x * 4 + c] = D::quantize(v, offset);
                }
            }
        });
    out
}

/// How linear 32-bit values are shown on screen. Only affects the display, never the image.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum ViewTransform {
    /// Plain sRGB, values above 1.0 clip – looks exactly like the same image in 8/16-bit.
    #[default]
    Standard,
    /// Simple per-channel curve x / (1 + x); keeps highlights, flattens contrast.
    Reinhard,
    /// Filmic S-curve (ACES approximation by Krzysztof Narkowicz).
    Aces,
    /// AgX: highlights desaturate towards white instead of skewing hue.
    Agx,
    /// No transform: linear values go to the screen as they are (looks darker, values above
    /// 1.0 clip). Useful to inspect data such as masks or normals.
    Raw,
}

impl ViewTransform {
    pub const ALL: [ViewTransform; 5] = [
        ViewTransform::Standard,
        ViewTransform::Reinhard,
        ViewTransform::Aces,
        ViewTransform::Agx,
        ViewTransform::Raw,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ViewTransform::Standard => "sRGB (Standard)",
            ViewTransform::Reinhard => "Reinhard",
            ViewTransform::Aces => "ACES Filmic",
            ViewTransform::Agx => "AgX",
            ViewTransform::Raw => "Linear (none)",
        }
    }

    pub fn tip(self) -> &'static str {
        match self {
            ViewTransform::Standard => {
                "Plain sRGB – values above 1.0 clip. Looks the same as 8/16-bit."
            }
            ViewTransform::Reinhard => "Soft roll-off for highlights, lower contrast",
            ViewTransform::Aces => "Filmic contrast curve with highlight roll-off",
            ViewTransform::Agx => "Natural highlight roll-off; bright colors fade to white",
            ViewTransform::Raw => {
                "No transform: linear values kept as they are (looks darker, values above 1.0 clip)"
            }
        }
    }

    /// Linear scene color → sRGB-encoded display color (0..1).
    pub fn apply(self, rgb: [f32; 3]) -> [f32; 3] {
        // Half-float range keeps the curves free of inf/NaN
        let [r, g, b] = rgb.map(|v| {
            if v.is_finite() {
                v.clamp(-65504.0, 65504.0)
            } else {
                0.0
            }
        });
        let srgb = |v: f32| linear_to_srgb(v.clamp(0.0, 1.0));
        match self {
            ViewTransform::Standard => [srgb(r), srgb(g), srgb(b)],
            ViewTransform::Reinhard => {
                let f = |v: f32| {
                    let v = v.max(0.0);
                    srgb(v / (1.0 + v))
                };
                [f(r), f(g), f(b)]
            }
            ViewTransform::Aces => {
                let f = |v: f32| {
                    let v = v.max(0.0);
                    srgb((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14))
                };
                [f(r), f(g), f(b)]
            }
            ViewTransform::Agx => agx([r, g, b]).map(srgb),
            ViewTransform::Raw => [r, g, b].map(|v| v.clamp(0.0, 1.0)),
        }
    }
}

fn mat3(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

/// Minimal AgX (after Benjamin Wrensch): linear sRGB in, linear sRGB out.
#[allow(clippy::excessive_precision)]
fn agx(rgb: [f32; 3]) -> [f32; 3] {
    const INSET: [[f32; 3]; 3] = [
        [0.842_479_06, 0.078_433_6, 0.079_223_745],
        [0.042_328_24, 0.878_468_6, 0.079_166_13],
        [0.042_375_655, 0.078_433_6, 0.879_142_97],
    ];
    const OUTSET: [[f32; 3]; 3] = [
        [1.196_879, -0.098_020_88, -0.099_029_74],
        [-0.052_896_85, 1.151_903_1, -0.098_961_18],
        [-0.052_971_635, -0.098_043_45, 1.151_073_7],
    ];
    const MIN_EV: f32 = -12.473_93;
    const MAX_EV: f32 = 4.026_069;
    let curve = |v: f32| {
        let x = ((v.max(1e-10).log2()).clamp(MIN_EV, MAX_EV) - MIN_EV) / (MAX_EV - MIN_EV);
        let x2 = x * x;
        let x4 = x2 * x2;
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
            - 0.002_32
    };
    let encoded = mat3(INSET, rgb).map(curve);
    mat3(OUTSET, encoded).map(|v| v.max(0.0).powf(2.2))
}

/// Linear f32 pixels → dithered 8-bit display pixels.
fn display_linear(raw: &[f32], w: u32, gain: f32, view: ViewTransform) -> Vec<u8> {
    let mut out = vec![0u8; raw.len()];
    let row_len = w as usize * 4;
    if row_len == 0 {
        return out;
    }
    out.par_chunks_mut(row_len)
        .zip(raw.par_chunks(row_len))
        .enumerate()
        .for_each(|(y, (row, src))| {
            for (x, (o, p)) in row.chunks_exact_mut(4).zip(src.chunks_exact(4)).enumerate() {
                let t = bayer(x, y);
                let clean = |v: f32| if v.is_finite() { v * gain } else { 0.0 };
                let rgb = view.apply([clean(p[0]), clean(p[1]), clean(p[2])]);
                for c in 0..3 {
                    o[c] = u8::quantize(rgb[c], t);
                }
                o[3] = u8::quantize(p[3].clamp(0.0, 1.0), 0.0);
            }
        });
    out
}

/// A rectangle in image pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Region {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl Region {
    pub fn union(self, o: Region) -> Region {
        let x = self.x.min(o.x);
        let y = self.y.min(o.y);
        let right = (self.x + self.w).max(o.x + o.w);
        let bottom = (self.y + self.h).max(o.y + o.h);
        Region {
            x,
            y,
            w: right - x,
            h: bottom - y,
        }
    }

    /// Grow by `margin` on every side, clipped to a `width` × `height` image.
    pub fn expand(self, margin: u32, width: u32, height: u32) -> Region {
        let x = self.x.saturating_sub(margin);
        let y = self.y.saturating_sub(margin);
        let right = (self.x + self.w).saturating_add(margin).min(width);
        let bottom = (self.y + self.h).saturating_add(margin).min(height);
        Region {
            x,
            y,
            w: right - x,
            h: bottom - y,
        }
    }

    /// Start snapped down to a multiple of `n` (keeps dither patterns aligned).
    pub fn align(self, n: u32) -> Region {
        let x = self.x / n * n;
        let y = self.y / n * n;
        Region {
            x,
            y,
            w: self.w + self.x - x,
            h: self.h + self.y - y,
        }
    }
}

/// Bounding box of the pixels that differ between two equally sized buffers.
fn diff_bounds<S: PartialEq + Sync>(a: &[S], b: &[S], width: u32) -> Option<Region> {
    let row_len = width as usize * 4;
    if row_len == 0 {
        return None;
    }
    a.par_chunks(row_len)
        .zip(b.par_chunks(row_len))
        .enumerate()
        .filter_map(|(y, (ra, rb))| {
            if ra == rb {
                return None;
            }
            let px = |i: usize| (i / 4) as u32;
            let first = ra.iter().zip(rb).position(|(p, q)| p != q)?;
            let last = ra.iter().zip(rb).rposition(|(p, q)| p != q)?;
            Some(Region {
                x: px(first),
                y: y as u32,
                w: px(last) - px(first) + 1,
                h: 1,
            })
        })
        .reduce_with(Region::union)
}

/// Siehe [`Raster::map_perceptual_xy`].
fn map_perceptual<S: Sample>(
    src: &[S],
    width: u32,
    f: &(impl Fn(u32, u32, [f32; 4]) -> [f32; 4] + Sync),
) -> Vec<S> {
    const CHUNK: usize = 1024;
    let w = width.max(1) as usize;
    let mut out = src.to_vec();
    out.par_chunks_mut(4 * CHUNK)
        .enumerate()
        .for_each(|(n, chunk)| {
            for (i, p) in chunk.chunks_exact_mut(4).enumerate() {
                let idx = n * CHUNK + i;
                let (x, y) = ((idx % w) as u32, (idx / w) as u32);
                let mut v = [p[0].to_f32(), p[1].to_f32(), p[2].to_f32(), p[3].to_f32()];
                if S::LINEAR {
                    for c in &mut v[..3] {
                        *c = linear_to_srgb(*c);
                    }
                }
                let mut r = f(x, y, v);
                if S::LINEAR {
                    for c in &mut r[..3] {
                        *c = srgb_to_linear(*c);
                    }
                }
                for c in 0..4 {
                    p[c] = S::from_f32(r[c]);
                }
            }
        });
    out
}

/// Siehe [`Raster::map_raw`].
fn map_raw<S: Sample>(src: &[S], f: &(impl Fn([f32; 4]) -> [f32; 4] + Sync)) -> Vec<S> {
    let mut out = src.to_vec();
    out.par_chunks_mut(4 * 1024).for_each(|chunk| {
        for p in chunk.chunks_exact_mut(4) {
            let r = f([p[0].to_f32(), p[1].to_f32(), p[2].to_f32(), p[3].to_f32()]);
            for c in 0..4 {
                p[c] = S::from_f32(r[c]);
            }
        }
    });
    out
}

#[allow(clippy::too_many_arguments)]
fn region_eq<S: Sample>(ra: &[S], rb: &[S], width: u32, x: u32, y: u32, w: u32, h: u32) -> bool {
    let stride = width as usize * 4;
    (y..y + h).all(|row| {
        let start = row as usize * stride + x as usize * 4;
        let end = start + w as usize * 4;
        ra[start..end] == rb[start..end]
    })
}

/// Rohe Kanäle wieder in einen `ImageBuffer` derselben Größe verpacken.
pub(crate) fn rebuild<S>(w: u32, h: u32, data: Vec<S>) -> ImageBuffer<Rgba<S>, Vec<S>>
where
    Rgba<S>: image::Pixel<Subpixel = S>,
{
    ImageBuffer::from_raw(w, h, data).expect("buffer size matches")
}

// --- Raster ----------------------------------------------------------------------

#[derive(Clone)]
pub enum Raster {
    U8(Buffer<u8>),
    U16(Buffer<u16>),
    F32(Buffer<f32>),
}

/// Führt `$body` mit `$img` als konkretem Puffer aus (`&Buffer<u8>` / `<u16>` / `<f32>`).
macro_rules! with_raster {
    ($raster:expr, $img:ident => $body:expr) => {
        match $raster {
            $crate::raster::Raster::U8($img) => $body,
            $crate::raster::Raster::U16($img) => $body,
            $crate::raster::Raster::F32($img) => $body,
        }
    };
}

/// Wie [`with_raster!`], verpackt das Ergebnis aber wieder in dieselbe Bit-Tiefe.
macro_rules! map_raster {
    ($raster:expr, $img:ident => $body:expr) => {
        match $raster {
            $crate::raster::Raster::U8($img) => $crate::raster::Raster::U8($body),
            $crate::raster::Raster::U16($img) => $crate::raster::Raster::U16($body),
            $crate::raster::Raster::F32($img) => $crate::raster::Raster::F32($body),
        }
    };
}

#[allow(unused_imports)] // with_raster! ist Baustein für neue Werkzeuge/Filter
pub(crate) use {map_raster, with_raster};

impl Raster {
    /// Neues Bild, gefüllt mit einer sRGB-Farbe.
    pub fn filled(width: u32, height: u32, depth: BitDepth, color: [f32; 4]) -> Self {
        match depth {
            BitDepth::U8 => {
                Raster::U8(Buffer::from_pixel(width, height, Rgba(encode_color(color))))
            }
            BitDepth::U16 => {
                Raster::U16(Buffer::from_pixel(width, height, Rgba(encode_color(color))))
            }
            BitDepth::F32 => {
                Raster::F32(Buffer::from_pixel(width, height, Rgba(encode_color(color))))
            }
        }
    }

    /// Übernimmt die Genauigkeit der Datei: 16-Bit-PNG/TIFF → 16 Bit, EXR/HDR → 32 Bit, sonst 8 Bit.
    pub fn from_dynamic(img: DynamicImage) -> Self {
        use image::ColorType::*;
        match img.color() {
            L16 | La16 | Rgb16 | Rgba16 => Raster::U16(img.into_rgba16()),
            Rgb32F | Rgba32F => Raster::F32(img.into_rgba32f()),
            _ => Raster::U8(img.into_rgba8()),
        }
    }

    pub fn into_dynamic(self) -> DynamicImage {
        match self {
            Raster::U8(i) => DynamicImage::ImageRgba8(i),
            Raster::U16(i) => DynamicImage::ImageRgba16(i),
            Raster::F32(i) => DynamicImage::ImageRgba32F(i),
        }
    }

    pub fn depth(&self) -> BitDepth {
        match self {
            Raster::U8(_) => BitDepth::U8,
            Raster::U16(_) => BitDepth::U16,
            Raster::F32(_) => BitDepth::F32,
        }
    }

    pub fn dimensions(&self) -> (u32, u32) {
        with_raster!(self, img => img.dimensions())
    }

    pub fn byte_size(&self) -> usize {
        let (w, h) = self.dimensions();
        w as usize * h as usize * 4 * self.depth().bytes_per_channel()
    }

    /// In eine andere Bit-Tiefe umwandeln (32 Bit ↔ 8/16 Bit inklusive linear ↔ sRGB).
    pub fn to_depth(&self, depth: BitDepth, dither: bool) -> Raster {
        if depth == self.depth() {
            return self.clone();
        }
        let (w, h) = self.dimensions();
        match depth {
            BitDepth::U8 => Raster::U8(rebuild(
                w,
                h,
                with_raster!(self, img => convert(img.as_raw(), w, dither, 1.0)),
            )),
            BitDepth::U16 => Raster::U16(rebuild(
                w,
                h,
                with_raster!(self, img => convert(img.as_raw(), w, dither, 1.0)),
            )),
            BitDepth::F32 => Raster::F32(rebuild(
                w,
                h,
                with_raster!(self, img => convert(img.as_raw(), w, dither, 1.0)),
            )),
        }
    }

    /// 8-bit sRGB image for the screen. `exposure` (stops) and `view` only affect 32-bit images.
    pub fn to_display(&self, exposure: f32, view: ViewTransform) -> RgbaImage {
        let (w, h) = self.dimensions();
        match self {
            Raster::U8(img) => img.clone(),
            Raster::U16(img) => rebuild(w, h, convert(img.as_raw(), w, true, 1.0)),
            Raster::F32(img) => {
                rebuild(w, h, display_linear(img.as_raw(), w, exposure.exp2(), view))
            }
        }
    }

    /// Where `self` differs from `other`. `None`: identical. Different size or depth: everything.
    pub fn changed_region(&self, other: &Raster) -> Option<Region> {
        let (w, h) = self.dimensions();
        let all = Some(Region { x: 0, y: 0, w, h });
        if other.dimensions() != (w, h) {
            return all;
        }
        match (self, other) {
            (Raster::U8(a), Raster::U8(b)) => diff_bounds(a.as_raw(), b.as_raw(), w),
            (Raster::U16(a), Raster::U16(b)) => diff_bounds(a.as_raw(), b.as_raw(), w),
            (Raster::F32(a), Raster::F32(b)) => diff_bounds(a.as_raw(), b.as_raw(), w),
            _ => all,
        }
    }

    /// 32-bit only: exposure and view transform baked into the pixels, so that converting
    /// to 8/16-bit afterwards gives what the screen shows. Other depths are returned as is.
    pub fn with_view_transform(&self, exposure: f32, view: ViewTransform) -> Raster {
        let Raster::F32(img) = self else {
            return self.clone();
        };
        let gain = exposure.exp2();
        let mut out = img.clone();
        out.par_chunks_mut(4).for_each(|p| {
            let rgb = view.apply([p[0] * gain, p[1] * gain, p[2] * gain]);
            for c in 0..3 {
                p[c] = srgb_to_linear(rgb[c]);
            }
        });
        Raster::F32(out)
    }

    pub fn crop_region(&self, r: Region) -> Raster {
        self.crop(r.x, r.y, r.w, r.h)
    }

    pub fn crop(&self, x: u32, y: u32, w: u32, h: u32) -> Raster {
        map_raster!(self, img => image::imageops::crop_imm(img, x, y, w, h).to_image())
    }

    /// `tile` an Position (x, y) einsetzen. Beide müssen dieselbe Bit-Tiefe haben.
    pub fn paste(&mut self, tile: &Raster, x: u32, y: u32) {
        self.paste_at(tile, x as i64, y as i64);
    }

    /// Wie [`Raster::paste`], auch teilweise außerhalb (wird abgeschnitten).
    pub fn paste_at(&mut self, tile: &Raster, x: i64, y: i64) {
        use image::imageops::replace;
        match (self, tile) {
            (Raster::U8(d), Raster::U8(s)) => replace(d, s, x, y),
            (Raster::U16(d), Raster::U16(s)) => replace(d, s, x, y),
            (Raster::F32(d), Raster::F32(s)) => replace(d, s, x, y),
            _ => panic!("paste: unterschiedliche Bit-Tiefen"),
        }
    }

    /// Ob ein Rechteck in beiden Bildern gleich ist (gleiche Größe und Bit-Tiefe vorausgesetzt).
    pub fn region_eq(&self, other: &Raster, x: u32, y: u32, w: u32, h: u32) -> bool {
        match (self, other) {
            (Raster::U8(a), Raster::U8(b)) => region_eq(a, b, a.width(), x, y, w, h),
            (Raster::U16(a), Raster::U16(b)) => region_eq(a, b, a.width(), x, y, w, h),
            (Raster::F32(a), Raster::F32(b)) => region_eq(a, b, a.width(), x, y, w, h),
            _ => false,
        }
    }

    /// Farbe an (x, y) als sRGB 0..1.
    pub fn color_at(&self, x: u32, y: u32) -> [f32; 4] {
        with_raster!(self, img => decode_color(img.get_pixel(x, y).0))
    }

    /// Jedes Pixel durch `f` schicken. Die Werte sind immer **wahrnehmungsnah** (sRGB-kodiert,
    /// 0..1), damit Filter in allen Bit-Tiefen gleich aussehen; 32-Bit-Werte über 1.0 bleiben erhalten.
    pub fn map_perceptual(&self, f: impl Fn([f32; 4]) -> [f32; 4] + Sync) -> Raster {
        self.map_perceptual_xy(|_, _, v| f(v))
    }

    /// Wie [`Raster::map_perceptual`], `f` bekommt zusätzlich die Pixelposition.
    pub fn map_perceptual_xy(&self, f: impl Fn(u32, u32, [f32; 4]) -> [f32; 4] + Sync) -> Raster {
        let (w, h) = self.dimensions();
        map_raster!(self, img => rebuild(w, h, map_perceptual(img.as_raw(), w, &f)))
    }

    /// Jedes Pixel durch `f` schicken – mit den **gespeicherten** Werten: bei 8/16 Bit
    /// sRGB-kodiert (0..1), bei 32 Bit lineares Licht (für Farbraum-Umrechnungen).
    pub fn map_raw(&self, f: impl Fn([f32; 4]) -> [f32; 4] + Sync) -> Raster {
        let (w, h) = self.dimensions();
        map_raster!(self, img => rebuild(w, h, map_raw(img.as_raw(), &f)))
    }

    /// Neues Bild aus einer Funktion, die für jedes Pixel eine sRGB-Farbe (0..1) liefert.
    pub fn from_fn(
        width: u32,
        height: u32,
        depth: BitDepth,
        f: impl Fn(u32, u32) -> [f32; 4] + Sync,
    ) -> Raster {
        Raster::filled(width, height, depth, [0.0; 4]).map_perceptual_xy(|x, y, _| f(x, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient_u8() -> Raster {
        Raster::U8(Buffer::from_fn(256, 2, |x, y| {
            Rgba([
                x as u8,
                255 - x as u8,
                (x / 2) as u8,
                if y == 0 { 255 } else { x as u8 },
            ])
        }))
    }

    #[test]
    fn u8_roundtrips_exactly_through_16_and_32_bit() {
        let src = gradient_u8();
        for depth in [BitDepth::U16, BitDepth::F32] {
            let back = src.to_depth(depth, true).to_depth(BitDepth::U8, true);
            assert!(back.region_eq(&src, 0, 0, 256, 2), "Verlust über {depth:?}");
        }
    }

    #[test]
    fn white_is_one_in_float() {
        let f = Raster::filled(1, 1, BitDepth::U8, [1.0; 4]).to_depth(BitDepth::F32, false);
        let Raster::F32(img) = f else { unreachable!() };
        assert!((img.get_pixel(0, 0)[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn mid_grey_is_linearised() {
        let f =
            Raster::filled(1, 1, BitDepth::U8, [0.5, 0.5, 0.5, 1.0]).to_depth(BitDepth::F32, false);
        let Raster::F32(img) = f else { unreachable!() };
        // sRGB 0.5 ≈ linear 0.214
        assert!((img.get_pixel(0, 0)[0] - 0.214).abs() < 0.002);
    }

    #[test]
    fn dither_keeps_average_brightness() {
        // 16-Bit-Wert genau zwischen zwei 8-Bit-Stufen
        let v = (100.5 / 255.0 * 65535.0) as u16;
        let src = Raster::U16(Buffer::from_pixel(64, 64, Rgba([v, v, v, 65535])));
        let Raster::U8(out) = src.to_depth(BitDepth::U8, true) else {
            unreachable!()
        };
        let mean = out.pixels().map(|p| p[0] as f64).sum::<f64>() / (64.0 * 64.0);
        assert!((mean - 100.5).abs() < 0.1, "Mittelwert {mean}");
    }

    #[test]
    fn hdr_values_survive_and_exposure_darkens() {
        let src = Raster::F32(Buffer::from_pixel(1, 1, Rgba([4.0, 4.0, 4.0, 1.0])));
        assert_eq!(
            src.to_display(0.0, ViewTransform::Standard).get_pixel(0, 0)[0],
            255
        );
        let dark = src
            .to_display(-3.0, ViewTransform::Standard)
            .get_pixel(0, 0)[0]; // 4 / 8 = 0.5 linear
        assert!((185..=190).contains(&dark), "{dark}");
    }

    #[test]
    fn standard_view_matches_8bit() {
        // 8-bit → 32-bit must look identical with the default view transform
        let src = gradient_u8();
        let shown = src
            .to_depth(BitDepth::F32, false)
            .to_display(0.0, ViewTransform::default());
        let Raster::U8(orig) = &src else {
            unreachable!()
        };
        let max_diff = orig
            .as_raw()
            .iter()
            .zip(shown.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(max_diff <= 1, "max diff {max_diff}");
    }

    #[test]
    fn tone_mappers_keep_highlights_and_black() {
        for view in ViewTransform::ALL {
            let [black, ..] = view.apply([0.0; 3]);
            assert!(black < 0.02, "{view:?} black {black}");
            let mid = view.apply([0.18; 3])[0];
            if view == ViewTransform::Raw {
                assert_eq!(mid, 0.18, "raw passes values through");
            } else {
                assert!((0.2..0.7).contains(&mid), "{view:?} mid grey {mid}");
            }
            let bright = view.apply([4.0; 3]);
            let brighter = view.apply([16.0; 3]);
            assert!(brighter[0] >= bright[0], "{view:?} monotonic");
            if !matches!(view, ViewTransform::Standard | ViewTransform::Raw) {
                assert!(bright[0] < 0.999, "{view:?} should not clip at 4.0");
            }
            assert!(view
                .apply([f32::MAX, 0.0, -1.0])
                .iter()
                .all(|v| v.is_finite()));
        }
    }

    #[test]
    fn changed_region_finds_bounds() {
        let a = gradient_u8();
        let mut b = a.clone();
        assert_eq!(a.changed_region(&b), None);
        b.paste(&Raster::filled(3, 1, BitDepth::U8, [0.3; 4]), 40, 1);
        b.paste(&Raster::filled(1, 1, BitDepth::U8, [0.9; 4]), 10, 0);
        assert_eq!(
            a.changed_region(&b),
            Some(Region {
                x: 10,
                y: 0,
                w: 33,
                h: 2
            })
        );
        let r = Region {
            x: 5,
            y: 1,
            w: 2,
            h: 1,
        };
        assert_eq!(
            r.align(4),
            Region {
                x: 4,
                y: 0,
                w: 3,
                h: 2
            }
        );
        assert_eq!(
            r.expand(10, 12, 3),
            Region {
                x: 0,
                y: 0,
                w: 12,
                h: 3
            }
        );
    }

    #[test]
    fn crop_paste_roundtrip() {
        let mut a = gradient_u8();
        let tile = a.crop(10, 0, 20, 2);
        let blank = Raster::filled(20, 2, BitDepth::U8, [0.0; 4]);
        a.paste(&blank, 10, 0);
        assert!(!a.region_eq(&gradient_u8(), 10, 0, 20, 2));
        a.paste(&tile, 10, 0);
        assert!(a.region_eq(&gradient_u8(), 0, 0, 256, 2));
    }
}
