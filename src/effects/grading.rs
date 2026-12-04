//! Farbkorrektur: Vibrance, Channel Mixer, LUT, Duo- und Tri-Tone, OCIO-Farbräume, LAB.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use super::{At, Effect};
use crate::params::{Param, Values};
use crate::raster::{linear_to_srgb, srgb_to_linear, Raster};

fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

// --- Vibrance -----------------------------------------------------------------------

/// Sättigung, die blasse Farben stärker anhebt als schon kräftige (Hauttöne bleiben eher).
pub struct Vibrance;

static VIBRANCE_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("vibrance", "Vibrance", -100.0, 100.0, 50.0)
            .tip("Raises the saturation of dull colors more than that of strong ones"),
        Param::slider("saturation", "Saturation", -100.0, 100.0, 0.0)
            .tip("Changes all colors equally"),
    ]
});

impl Effect for Vibrance {
    fn id(&self) -> &'static str {
        "vibrance"
    }
    fn name(&self) -> &'static str {
        "Vibrance"
    }
    fn params(&self) -> &'static [Param] {
        &VIBRANCE_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let vibrance = v.num("vibrance") / 100.0;
        let saturation = v.num("saturation") / 100.0;
        src.map_perceptual(|[r, g, b, a]| {
            let l = luma(r, g, b);
            let sat = (r.max(g).max(b) - r.min(g).min(b)).clamp(0.0, 1.0);
            // Blasse Farben (sat ≈ 0) bekommen die volle Wirkung, kräftige kaum noch
            let k = 1.0 + saturation + vibrance * (1.0 - sat);
            let k = k.max(0.0);
            [l + (r - l) * k, l + (g - l) * k, l + (b - l) * k, a]
        })
    }
}

// --- Channel Mixer ------------------------------------------------------------------

/// Jeder Ausgabekanal als Mischung aus Rot, Grün und Blau plus Konstante.
pub struct ChannelMixer;

static MIXER_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    let s = |key, label, default| Param::slider(key, label, -200.0, 200.0, default).unit(" %");
    let c = |key, label| Param::slider(key, label, -100.0, 100.0, 0.0).unit(" %");
    vec![
        s("rr", "Red ← red", 100.0),
        s("rg", "Red ← green", 0.0),
        s("rb", "Red ← blue", 0.0),
        c("rc", "Red + constant"),
        s("gr", "Green ← red", 0.0),
        s("gg", "Green ← green", 100.0),
        s("gb", "Green ← blue", 0.0),
        c("gc", "Green + constant"),
        s("br", "Blue ← red", 0.0),
        s("bg", "Blue ← green", 0.0),
        s("bb", "Blue ← blue", 100.0),
        c("bc", "Blue + constant"),
        Param::toggle("mono", "Monochrome", false)
            .tip("All three channels use the red mix – for black-and-white conversions"),
    ]
});

impl Effect for ChannelMixer {
    fn id(&self) -> &'static str {
        "channel_mixer"
    }
    fn name(&self) -> &'static str {
        "Channel Mixer"
    }
    fn params(&self) -> &'static [Param] {
        &MIXER_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let row = |o: &str| {
            let k = |i: &str| v.num(&format!("{o}{i}")) / 100.0;
            [k("r"), k("g"), k("b"), k("c")]
        };
        let mono = v.bool("mono");
        let red = row("r");
        let rows = if mono {
            [red, red, red]
        } else {
            [red, row("g"), row("b")]
        };
        src.map_perceptual(|[r, g, b, a]| {
            let out = rows.map(|m| m[0] * r + m[1] * g + m[2] * b + m[3]);
            [out[0], out[1], out[2], a]
        })
    }
}

// --- LUT ----------------------------------------------------------------------------

/// Eine geladene .cube-Datei.
#[derive(Debug)]
pub struct Lut {
    size: usize,
    /// 3D: Rot läuft am schnellsten. 1D: ein Wert pro Stufe.
    data: Vec<[f32; 3]>,
    three_d: bool,
    min: [f32; 3],
    max: [f32; 3],
}

impl Lut {
    /// .cube lesen (Adobe/Resolve: `LUT_3D_SIZE` oder `LUT_1D_SIZE`, `DOMAIN_MIN/MAX`).
    pub fn parse(text: &str) -> Result<Lut, String> {
        let (mut size, mut three_d) = (0, true);
        let (mut min, mut max) = ([0.0; 3], [1.0; 3]);
        let mut data = Vec::new();
        let triple = |parts: &[&str]| -> Result<[f32; 3], String> {
            let v: Vec<f32> = parts
                .iter()
                .map(|p| p.parse::<f32>().map_err(|_| format!("Not a number: {p}")))
                .collect::<Result<_, _>>()?;
            v.try_into()
                .map_err(|_| "Three numbers expected".to_owned())
        };
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            match parts[0] {
                "TITLE" => {}
                "LUT_3D_SIZE" | "LUT_1D_SIZE" => {
                    three_d = parts[0] == "LUT_3D_SIZE";
                    size = parts
                        .get(1)
                        .and_then(|s| s.parse().ok())
                        .ok_or("Invalid LUT size")?;
                }
                "DOMAIN_MIN" => min = triple(&parts[1..])?,
                "DOMAIN_MAX" => max = triple(&parts[1..])?,
                "LUT_3D_INPUT_RANGE" | "LUT_1D_INPUT_RANGE" => {
                    let lo: f32 = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    let hi: f32 = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(1.0);
                    (min, max) = ([lo; 3], [hi; 3]);
                }
                first
                    if first
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_alphabetic()) =>
                {
                    // unbekanntes Schlüsselwort überspringen
                }
                _ => data.push(triple(&parts)?),
            }
        }
        if size < 2 {
            return Err("No LUT size in the file".into());
        }
        let expected = if three_d { size * size * size } else { size };
        if data.len() != expected {
            return Err(format!("{} values instead of {expected}", data.len()));
        }
        Ok(Lut {
            size,
            data,
            three_d,
            min,
            max,
        })
    }

    /// Farbe durch die LUT schicken (3D trilinear, 1D linear pro Kanal).
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = self.size;
        let pos: [f32; 3] = std::array::from_fn(|c| {
            let t = (rgb[c] - self.min[c]) / (self.max[c] - self.min[c]).max(1e-6);
            t.clamp(0.0, 1.0) * (n - 1) as f32
        });
        let split = |p: f32| {
            let i = (p.floor() as usize).min(n - 2);
            (i, p - i as f32)
        };
        if !self.three_d {
            return std::array::from_fn(|c| {
                let (i, f) = split(pos[c]);
                mix(self.data[i][c], self.data[i + 1][c], f)
            });
        }
        let (r, fr) = split(pos[0]);
        let (g, fg) = split(pos[1]);
        let (b, fb) = split(pos[2]);
        let at = |r: usize, g: usize, b: usize| self.data[r + n * (g + n * b)];
        std::array::from_fn(|c| {
            let l = |r, g, b| at(r, g, b)[c];
            let x00 = mix(l(r, g, b), l(r + 1, g, b), fr);
            let x10 = mix(l(r, g + 1, b), l(r + 1, g + 1, b), fr);
            let x01 = mix(l(r, g, b + 1), l(r + 1, g, b + 1), fr);
            let x11 = mix(l(r, g + 1, b + 1), l(r + 1, g + 1, b + 1), fr);
            mix(mix(x00, x10, fg), mix(x01, x11, fg), fb)
        })
    }
}

/// Geladene LUTs nach Pfad und Änderungszeit – jede Datei wird nur einmal gelesen.
type LutCache = HashMap<String, (Option<std::time::SystemTime>, Arc<Lut>)>;
static LUTS: LazyLock<Mutex<LutCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));

fn load_lut(path: &str) -> Option<Arc<Lut>> {
    if path.is_empty() {
        return None;
    }
    let modified = std::fs::metadata(path).and_then(|m| m.modified()).ok();
    let mut cache = LUTS.lock().ok()?;
    if let Some((m, lut)) = cache.get(path) {
        if *m == modified {
            return Some(lut.clone());
        }
    }
    let lut = Arc::new(Lut::parse(&std::fs::read_to_string(path).ok()?).ok()?);
    cache.insert(path.to_owned(), (modified, lut.clone()));
    Some(lut)
}

pub struct LutEffect;

static LUT_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::file("file", "LUT file", "Cube LUT", &["cube"])
            .tip(".cube file (3D or 1D), as from Resolve, Photoshop or a camera maker"),
        Param::choice("input", "Values", &["Display (sRGB)", "Linear"], 0)
            .tip("What the LUT expects: display values (most LUTs) or linear light"),
        Param::slider("amount", "Strength", 0.0, 100.0, 100.0).unit(" %"),
    ]
});

impl Effect for LutEffect {
    fn id(&self) -> &'static str {
        "lut"
    }
    fn name(&self) -> &'static str {
        "LUT"
    }
    fn params(&self) -> &'static [Param] {
        &LUT_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let Some(lut) = load_lut(v.path("file")) else {
            return src.clone();
        };
        let linear = v.choice("input") == 1;
        let amount = v.num("amount") / 100.0;
        src.map_perceptual(|[r, g, b, a]| {
            let input = if linear {
                [r, g, b].map(srgb_to_linear)
            } else {
                [r, g, b]
            };
            let mut out = lut.apply(input);
            if linear {
                out = out.map(linear_to_srgb);
            }
            [
                mix(r, out[0], amount),
                mix(g, out[1], amount),
                mix(b, out[2], amount),
                a,
            ]
        })
    }
}

// --- Duo und Tri Tone ---------------------------------------------------------------

/// Helligkeit → zwei Farben (Tiefen und Lichter).
pub struct DuoTone;

static DUO_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::color("shadows", "Shadows", [0.0, 0.0, 0.0, 1.0]),
        Param::color("highlights", "Highlights", [1.0, 1.0, 1.0, 1.0]),
        Param::slider("balance", "Balance", -100.0, 100.0, 0.0)
            .tip("Moves the change from shadows to highlights"),
        Param::slider("amount", "Strength", 0.0, 100.0, 100.0).unit(" %"),
    ]
});

/// Helligkeit verschieben: Balance −1..1 als Gamma.
fn balanced(l: f32, balance: f32) -> f32 {
    l.clamp(0.0, 1.0).powf(2f32.powf(balance))
}

impl Effect for DuoTone {
    fn id(&self) -> &'static str {
        "duotone"
    }
    fn name(&self) -> &'static str {
        "Duo Tone"
    }
    fn params(&self) -> &'static [Param] {
        &DUO_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let (lo, hi) = (v.color("shadows"), v.color("highlights"));
        let balance = v.num("balance") / 100.0;
        let amount = v.num("amount") / 100.0;
        src.map_perceptual(|[r, g, b, a]| {
            let t = balanced(luma(r, g, b), balance);
            let c: [f32; 3] = std::array::from_fn(|i| mix(lo[i], hi[i], t));
            [
                mix(r, c[0], amount),
                mix(g, c[1], amount),
                mix(b, c[2], amount),
                a,
            ]
        })
    }
}

/// Helligkeit → drei Farben (Tiefen, Mitten, Lichter).
pub struct TriTone;

static TRI_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::color("shadows", "Shadows", [0.0, 0.0, 0.0, 1.0]),
        Param::color("midtones", "Midtones", [0.5, 0.5, 0.5, 1.0]),
        Param::color("highlights", "Highlights", [1.0, 1.0, 1.0, 1.0]),
        Param::slider("balance", "Balance", -100.0, 100.0, 0.0)
            .tip("Moves the midtones towards the shadows or the highlights"),
        Param::slider("amount", "Strength", 0.0, 100.0, 100.0).unit(" %"),
    ]
});

impl Effect for TriTone {
    fn id(&self) -> &'static str {
        "tritone"
    }
    fn name(&self) -> &'static str {
        "Tri Tone"
    }
    fn params(&self) -> &'static [Param] {
        &TRI_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let (lo, mid, hi) = (
            v.color("shadows"),
            v.color("midtones"),
            v.color("highlights"),
        );
        let balance = v.num("balance") / 100.0;
        let amount = v.num("amount") / 100.0;
        src.map_perceptual(|[r, g, b, a]| {
            let t = balanced(luma(r, g, b), balance);
            let c: [f32; 3] = if t < 0.5 {
                std::array::from_fn(|i| mix(lo[i], mid[i], t * 2.0))
            } else {
                std::array::from_fn(|i| mix(mid[i], hi[i], t * 2.0 - 1.0))
            };
            [
                mix(r, c[0], amount),
                mix(g, c[1], amount),
                mix(b, c[2], amount),
                a,
            ]
        })
    }
}

// --- OCIO-Farbräume -----------------------------------------------------------------

type M3 = [[f32; 3]; 3];

fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn apply_m(m: &M3, v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

fn invert(m: &M3) -> M3 {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    let k = 1.0 / det;
    [
        [
            (e * i - f * h) * k,
            (c * h - b * i) * k,
            (b * f - c * e) * k,
        ],
        [
            (f * g - d * i) * k,
            (a * i - c * g) * k,
            (c * d - a * f) * k,
        ],
        [
            (d * h - e * g) * k,
            (b * g - a * h) * k,
            (a * e - b * d) * k,
        ],
    ]
}

/// Farbumfang → XYZ (D65).
#[derive(Clone, Copy)]
enum Gamut {
    Ap0,
    Ap1,
    Rec709,
    Rec2020,
    P3D65,
    ArriWide3,
    SGamut3Cine,
}

/// D60 (ACES-Weißpunkt) → D65, Bradford.
const D60_TO_D65: M3 = [
    [0.987_224, -0.006_113_27, 0.015_953_3],
    [-0.007_598_36, 1.001_86, 0.005_330_02],
    [0.003_072_57, -0.005_095_95, 1.081_68],
];

impl Gamut {
    fn to_xyz(self) -> M3 {
        match self {
            Gamut::Ap0 => mul(
                &D60_TO_D65,
                &[
                    [0.952_552_4, 0.0, 0.000_093_678_6],
                    [0.343_966_45, 0.728_166_1, -0.072_132_55],
                    [0.0, 0.0, 1.008_825_2],
                ],
            ),
            Gamut::Ap1 => mul(
                &D60_TO_D65,
                &[
                    [0.662_454_2, 0.134_004_2, 0.156_187_69],
                    [0.272_228_72, 0.674_081_8, 0.053_689_52],
                    [-0.005_574_65, 0.004_060_734, 1.010_339_1],
                ],
            ),
            Gamut::Rec709 => [
                [0.412_456_4, 0.357_576_1, 0.180_437_5],
                [0.212_672_9, 0.715_152_2, 0.072_175],
                [0.019_333_9, 0.119_192, 0.950_304_1],
            ],
            Gamut::Rec2020 => [
                [0.636_958, 0.144_616_9, 0.168_881],
                [0.262_700_2, 0.677_998_1, 0.059_301_7],
                [0.0, 0.028_072_7, 1.060_985_1],
            ],
            Gamut::P3D65 => [
                [0.486_570_9, 0.265_667_7, 0.198_217_3],
                [0.228_974_6, 0.691_738_5, 0.079_286_9],
                [0.0, 0.045_113_4, 1.043_944_4],
            ],
            Gamut::ArriWide3 => [
                [0.638_008, 0.214_704, 0.097_744],
                [0.291_954, 0.823_841, -0.115_795],
                [0.002_798, -0.067_034, 1.153_294],
            ],
            Gamut::SGamut3Cine => [
                [0.599_083_9, 0.248_925_5, 0.102_446_5],
                [0.215_075_8, 0.885_068_5, -0.100_144_32],
                [-0.032_065_85, -0.027_658_39, 1.148_782],
            ],
        }
    }
}

/// Kodierung der Werte (Übertragungsfunktion).
#[derive(Clone, Copy)]
enum Transfer {
    Linear,
    Srgb,
    /// Rec.1886: reine Potenz 2.4.
    Gamma24,
    AcesCct,
    LogC3,
    SLog3,
}

impl Transfer {
    fn decode(self, v: f32) -> f32 {
        match self {
            Transfer::Linear => v,
            Transfer::Srgb => srgb_to_linear(v.max(0.0)),
            Transfer::Gamma24 => v.max(0.0).powf(2.4),
            Transfer::AcesCct => {
                if v <= 0.155_251_14 {
                    (v - 0.072_905_53) / 10.540_237
                } else {
                    (v * 17.52 - 9.72).exp2()
                }
            }
            Transfer::LogC3 => {
                let (a, b, c, d, e, f, cut) = LOGC3;
                if v > e * cut + f {
                    (10f32.powf((v - d) / c) - b) / a
                } else {
                    (v - f) / e
                }
            }
            Transfer::SLog3 => {
                if v >= 171.210_3 / 1023.0 {
                    10f32.powf((v * 1023.0 - 420.0) / 261.5) * 0.19 - 0.01
                } else {
                    (v * 1023.0 - 95.0) * 0.01125 / (171.210_3 - 95.0)
                }
            }
        }
    }

    fn encode(self, v: f32) -> f32 {
        match self {
            Transfer::Linear => v,
            Transfer::Srgb => linear_to_srgb(v.max(0.0)),
            Transfer::Gamma24 => v.max(0.0).powf(1.0 / 2.4),
            Transfer::AcesCct => {
                if v <= 0.007_812_5 {
                    10.540_237 * v + 0.072_905_53
                } else {
                    (v.log2() + 9.72) / 17.52
                }
            }
            Transfer::LogC3 => {
                let (a, b, c, d, e, f, cut) = LOGC3;
                if v > cut {
                    c * (a * v + b).log10() + d
                } else {
                    e * v + f
                }
            }
            Transfer::SLog3 => {
                if v >= 0.01125 {
                    (420.0 + ((v + 0.01) / 0.19).log10() * 261.5) / 1023.0
                } else {
                    (v * (171.210_3 - 95.0) / 0.01125 + 95.0) / 1023.0
                }
            }
        }
    }
}

/// ARRI LogC3 bei EI 800: a, b, c, d, e, f, cut.
const LOGC3: (f32, f32, f32, f32, f32, f32, f32) = (
    5.555_556, 0.052_272, 0.247_19, 0.385_537, 5.367_655, 0.092_809, 0.010_591,
);

/// Die Farbräume wie in der ACES-Config von OCIO.
const SPACES: &[(&str, Gamut, Transfer)] = &[
    ("ACES2065-1", Gamut::Ap0, Transfer::Linear),
    ("ACEScg", Gamut::Ap1, Transfer::Linear),
    ("ACEScct", Gamut::Ap1, Transfer::AcesCct),
    ("Linear Rec.709 (sRGB)", Gamut::Rec709, Transfer::Linear),
    ("sRGB - Display", Gamut::Rec709, Transfer::Srgb),
    (
        "Rec.1886 Rec.709 - Display",
        Gamut::Rec709,
        Transfer::Gamma24,
    ),
    ("Linear Rec.2020", Gamut::Rec2020, Transfer::Linear),
    (
        "Rec.1886 Rec.2020 - Display",
        Gamut::Rec2020,
        Transfer::Gamma24,
    ),
    ("Linear P3-D65", Gamut::P3D65, Transfer::Linear),
    ("Display P3 - Display", Gamut::P3D65, Transfer::Srgb),
    ("ARRI LogC3 (EI800)", Gamut::ArriWide3, Transfer::LogC3),
    (
        "Sony S-Log3 S-Gamut3.Cine",
        Gamut::SGamut3Cine,
        Transfer::SLog3,
    ),
];

const SPACE_NAMES: &[&str] = &[
    "ACES2065-1",
    "ACEScg",
    "ACEScct",
    "Linear Rec.709 (sRGB)",
    "sRGB - Display",
    "Rec.1886 Rec.709 - Display",
    "Linear Rec.2020",
    "Rec.1886 Rec.2020 - Display",
    "Linear P3-D65",
    "Display P3 - Display",
    "ARRI LogC3 (EI800)",
    "Sony S-Log3 S-Gamut3.Cine",
];

/// Farbraum-Umrechnung wie ein OCIO-ColorSpaceTransform (ohne Tone-Mapping).
pub struct Ocio;

static OCIO_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice("from", "Input space", SPACE_NAMES, 1)
            .tip("How the stored values are meant: in 8/16 bit they are sRGB-encoded numbers, in 32 bit linear light"),
        Param::choice("to", "Output space", SPACE_NAMES, 4),
        Param::slider("exposure", "Exposure", -10.0, 10.0, 0.0)
            .unit(" EV")
            .decimals(2)
            .tip("Applied in linear light between the two spaces"),
    ]
});

impl Effect for Ocio {
    fn id(&self) -> &'static str {
        "ocio"
    }
    fn name(&self) -> &'static str {
        "OCIO"
    }
    fn params(&self) -> &'static [Param] {
        &OCIO_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let (_, g_in, t_in) = SPACES[v.choice("from").min(SPACES.len() - 1)];
        let (_, g_out, t_out) = SPACES[v.choice("to").min(SPACES.len() - 1)];
        let gain = v.num("exposure").exp2();
        let m = mul(&invert(&g_out.to_xyz()), &g_in.to_xyz());
        src.map_raw(|[r, g, b, a]| {
            let lin = [r, g, b].map(|c| t_in.decode(c) * gain);
            let out = apply_m(&m, lin).map(|c| t_out.encode(c));
            [out[0], out[1], out[2], a]
        })
    }
}

// --- LAB ----------------------------------------------------------------------------

/// Farben im CIELAB-Raum ändern (aus GlitchR): L Helligkeit, a Grün↔Magenta, b Blau↔Gelb;
/// Chroma und Farbton in der runden LCh-Form, Kanäle tauschen, in Stufen schneiden, Farben
/// außerhalb des Bildschirms abschneiden oder überlaufen lassen.
pub struct LabColors;

static LAB_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::slider("l_shift", "L displacement", -100.0, 100.0, 0.0)
            .tip("Raises or lowers the lightness without changing the colors"),
        Param::slider("l_contrast", "L contrast", 0.0, 400.0, 100.0)
            .unit(" %")
            .tip("Around the middle lightness (L 50)"),
        Param::toggle("l_invert", "Invert lightness", false)
            .tip("Light turns dark, the colors stay"),
        Param::slider("a_shift", "a displacement", -128.0, 128.0, 0.0)
            .tip("Negative: greener, positive: more magenta"),
        Param::slider("a_gain", "a strength", -400.0, 400.0, 100.0)
            .unit(" %")
            .tip("Negative swaps green and magenta"),
        Param::slider("b_shift", "b displacement", -128.0, 128.0, 0.0)
            .tip("Negative: bluer, positive: yellower"),
        Param::slider("b_gain", "b strength", -400.0, 400.0, 100.0)
            .unit(" %")
            .tip("Negative swaps blue and yellow"),
        Param::slider("chroma", "Chroma", 0.0, 400.0, 150.0)
            .unit(" %")
            .tip("0 %: gray, 100 %: unchanged, above ever more colorful – lightness stays"),
        Param::slider("hue", "Rotate hue", -180.0, 180.0, 0.0)
            .unit("°")
            .decimals(2),
        Param::choice(
            "swap",
            "Swap channels",
            &["None", "a ↔ b", "L ↔ a", "L ↔ b", "Rotate L → a → b → L"],
            0,
        )
        .tip("L is converted to the range of a and b for this (and back)"),
        Param::slider("steps", "Steps", 0.0, 64.0, 0.0)
            .tip("Cuts L, a and b into this many steps; 0 = stepless"),
        Param::choice("gamut", "Outside the gamut", &["Clip", "Overflow"], 0).tip(
            "Colors the screen cannot show: set them to the edge or let them overflow (hard color jumps)",
        ),
        Param::slider("amount", "Strength", 0.0, 100.0, 100.0).unit(" %"),
    ]
});

// D65-Weißpunkt
const XN: f32 = 0.950_47;
const ZN: f32 = 1.088_83;

/// sRGB (kodiert) → L, a, b.
pub fn to_lab([r, g, b]: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = [r, g, b].map(srgb_to_linear);
    let x = (0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b) / XN;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175 * b;
    let z = (0.019_333_9 * r + 0.119_192 * g + 0.950_304_1 * b) / ZN;
    let f = |t: f32| {
        if t > 216.0 / 24389.0 {
            t.cbrt()
        } else {
            (24389.0 / 27.0 * t + 16.0) / 116.0
        }
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// L, a, b → sRGB (kodiert, unbegrenzt).
pub fn from_lab([l, a, b]: [f32; 3]) -> [f32; 3] {
    let fy = (l + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b / 200.0;
    let inv = |t: f32| {
        if t * t * t > 216.0 / 24389.0 {
            t * t * t
        } else {
            (116.0 * t - 16.0) / (24389.0 / 27.0)
        }
    };
    let (x, y, z) = (inv(fx) * XN, inv(fy), inv(fz) * ZN);
    let r = 3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z;
    let g = -0.969_266 * x + 1.876_010_8 * y + 0.041_556 * z;
    let b = 0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z;
    [r, g, b].map(|v| {
        if v < 0.0 {
            12.92 * v
        } else {
            linear_to_srgb(v)
        }
    })
}

impl Effect for LabColors {
    fn id(&self) -> &'static str {
        "lab"
    }
    fn name(&self) -> &'static str {
        "LAB Colors"
    }
    fn params(&self) -> &'static [Param] {
        &LAB_PARAMS
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let l_shift = v.num("l_shift");
        let l_contrast = v.num("l_contrast") / 100.0;
        let l_invert = v.bool("l_invert");
        let (a_shift, a_gain) = (v.num("a_shift"), v.num("a_gain") / 100.0);
        let (b_shift, b_gain) = (v.num("b_shift"), v.num("b_gain") / 100.0);
        let chroma = v.num("chroma") / 100.0;
        let (hue_sin, hue_cos) = v.num("hue").to_radians().sin_cos();
        let turn = chroma != 1.0 || v.num("hue") != 0.0;
        let swap = v.choice("swap");
        let steps = v.num("steps").round() as i32;
        let wrap = v.choice("gamut") == 1;
        let amount = v.num("amount") / 100.0;
        let l_to_ab = |v: f32| (v - 50.0) * 2.56;
        let ab_to_l = |v: f32| v / 2.56 + 50.0;
        src.map_perceptual(|[r, g, b, alpha]| {
            if alpha <= 0.0 {
                return [r, g, b, alpha];
            }
            let [mut l, mut a, mut bb] = to_lab([r, g, b]);
            if l_invert {
                l = 100.0 - l;
            }
            l = (l - 50.0) * l_contrast + 50.0 + l_shift;
            if turn {
                (a, bb) = (
                    (a * hue_cos - bb * hue_sin) * chroma,
                    (a * hue_sin + bb * hue_cos) * chroma,
                );
            }
            // Danach die Farbachsen – so färbt eine Verschiebung auch ein graues Bild
            a = a * a_gain + a_shift;
            bb = bb * b_gain + b_shift;
            match swap {
                1 => (a, bb) = (bb, a),
                2 => (l, a) = (ab_to_l(a), l_to_ab(l)),
                3 => (l, bb) = (ab_to_l(bb), l_to_ab(l)),
                4 => (l, a, bb) = (ab_to_l(bb), l_to_ab(l), a),
                _ => {}
            }
            if steps > 0 {
                let step = |v: f32, lo: f32, hi: f32| {
                    let size = (hi - lo) / steps as f32;
                    lo + (((v - lo) / size).floor().clamp(0.0, steps as f32 - 1.0) + 0.5) * size
                };
                l = step(l, 0.0, 100.0);
                a = step(a, -128.0, 128.0);
                bb = step(bb, -128.0, 128.0);
            }
            let out = from_lab([l, a, bb]).map(|c| {
                if wrap {
                    // Überlauf geht am anderen Ende weiter
                    (c * 255.0).round().rem_euclid(256.0) / 255.0
                } else {
                    c.clamp(0.0, 1.0)
                }
            });
            [
                mix(r, out[0], amount),
                mix(g, out[1], amount),
                mix(b, out[2], amount),
                alpha,
            ]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Value;
    use crate::raster::BitDepth;

    fn picture(depth: BitDepth) -> Raster {
        Raster::from_fn(8, 4, depth, |x, y| {
            [x as f32 / 7.0, y as f32 / 3.0, 0.4, 1.0]
        })
    }

    fn close(a: [f32; 4], b: [f32; 4], tol: f32) -> bool {
        (0..4).all(|c| (a[c] - b[c]).abs() <= tol)
    }

    #[test]
    fn vibrance_lifts_dull_colors_more() {
        let src = Raster::from_fn(2, 1, BitDepth::U16, |x, _| {
            if x == 0 {
                [0.55, 0.5, 0.45, 1.0] // blass
            } else {
                [0.9, 0.2, 0.1, 1.0] // kräftig
            }
        });
        let v = Values::defaults(Vibrance.params());
        let out = Vibrance.apply(&src, &v, At::whole(&src));
        let gain = |x| {
            let (a, b) = (src.color_at(x, 0), out.color_at(x, 0));
            (b[0] - b[2]) / (a[0] - a[2])
        };
        assert!(gain(0) > 1.4 && gain(1) < 1.15, "{} {}", gain(0), gain(1));
    }

    #[test]
    fn channel_mixer_defaults_change_nothing_and_swap_works() {
        let src = picture(BitDepth::U16);
        let mut v = Values::defaults(ChannelMixer.params());
        let same = ChannelMixer.apply(&src, &v, At::whole(&src));
        assert!(same.region_eq(&src, 0, 0, 8, 4));
        // Rot ← Blau, Blau ← Rot
        for (k, n) in [("rr", 0.0), ("rb", 100.0), ("bb", 0.0), ("br", 100.0)] {
            v.set(k, Value::Num(n));
        }
        let out = ChannelMixer.apply(&src, &v, At::whole(&src));
        let (a, b) = (src.color_at(7, 0), out.color_at(7, 0));
        assert!(
            (b[0] - a[2]).abs() < 0.01 && (b[2] - a[0]).abs() < 0.01,
            "{a:?} {b:?}"
        );
    }

    #[test]
    fn cube_luts_parse_and_interpolate() {
        // 2³-Identität mit Domäne, plus Umkehrung
        let identity =
            "TITLE \"id\"\n# Kommentar\nLUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n\
            0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
        let lut = Lut::parse(identity).unwrap();
        let c = [0.25, 0.5, 0.75];
        let out = lut.apply(c);
        assert!((0..3).all(|i| (out[i] - c[i]).abs() < 1e-5), "{out:?}");
        let invert = "LUT_1D_SIZE 3\n1 1 1\n0.5 0.5 0.5\n0 0 0\n";
        let lut = Lut::parse(invert).unwrap();
        assert!((lut.apply([0.25, 0.0, 1.0])[0] - 0.75).abs() < 1e-5);
        assert!(Lut::parse("LUT_3D_SIZE 2\n0 0 0\n").is_err());
        // Als Effekt über eine Datei
        let path = crate::export::temp("invert.cube");
        std::fs::write(&path, invert).unwrap();
        let mut v = Values::defaults(LutEffect.params());
        v.set("file", Value::Path(path.display().to_string()));
        let src = picture(BitDepth::U8);
        let out = LutEffect.apply(&src, &v, At::whole(&src));
        let (a, b) = (src.color_at(7, 3), out.color_at(7, 3));
        assert!((b[0] - (1.0 - a[0])).abs() < 0.01, "{a:?} {b:?}");
        // Ohne Datei unverändert
        v.set("file", Value::Path(String::new()));
        assert!(LutEffect
            .apply(&src, &v, At::whole(&src))
            .region_eq(&src, 0, 0, 8, 4));
    }

    #[test]
    fn duo_and_tri_tone_map_brightness_to_colors() {
        let src = picture(BitDepth::U16);
        let mut v = Values::defaults(DuoTone.params());
        v.set("shadows", Value::Color([0.0, 0.0, 1.0, 1.0]));
        v.set("highlights", Value::Color([1.0, 1.0, 0.0, 1.0]));
        let out = DuoTone.apply(&src, &v, At::whole(&src));
        let black = Raster::filled(1, 1, BitDepth::U16, [0.0, 0.0, 0.0, 1.0]);
        let dark = DuoTone.apply(&black, &v, At::whole(&black)).color_at(0, 0);
        assert!(close(dark, [0.0, 0.0, 1.0, 1.0], 0.01), "{dark:?}");
        assert!(out.color_at(7, 3)[0] > out.color_at(0, 0)[0]);
        let mut v = Values::defaults(TriTone.params());
        v.set("midtones", Value::Color([1.0, 0.0, 0.0, 1.0]));
        let gray = Raster::filled(1, 1, BitDepth::U16, [0.5, 0.5, 0.5, 1.0]);
        let mid = TriTone.apply(&gray, &v, At::whole(&gray)).color_at(0, 0);
        assert!(close(mid, [1.0, 0.0, 0.0, 1.0], 0.02), "{mid:?}");
    }

    #[test]
    fn ocio_spaces_roundtrip_and_known_values() {
        let names: Vec<&str> = SPACES.iter().map(|s| s.0).collect();
        assert_eq!(names, SPACE_NAMES);
        for (_, gamut, transfer) in SPACES {
            for x in [0.0, 0.01, 0.18, 0.9, 4.0] {
                let back = transfer.decode(transfer.encode(x));
                assert!((back - x).abs() < 1e-3 * x.max(1.0), "{x} → {back}");
            }
            let m = mul(&invert(&gamut.to_xyz()), &gamut.to_xyz());
            assert!((m[0][0] - 1.0).abs() < 1e-4 && m[0][1].abs() < 1e-4);
        }
        // 18 % Grau: ACEScct ≈ 0.4135, LogC3 ≈ 0.391, S-Log3 ≈ 0.4106
        assert!((Transfer::AcesCct.encode(0.18) - 0.4135).abs() < 0.001);
        assert!((Transfer::LogC3.encode(0.18) - 0.391).abs() < 0.002);
        assert!((Transfer::SLog3.encode(0.18) - 0.4106).abs() < 0.001);
        // Weiß bleibt Weiß (alle Räume haben denselben Weißpunkt nach der Anpassung)
        let src = Raster::filled(1, 1, BitDepth::F32, [1.0; 4]);
        let mut v = Values::defaults(Ocio.params());
        v.set("from", Value::Choice(3)); // Linear Rec.709
        v.set("to", Value::Choice(1)); // ACEScg
        let out = Ocio.apply(&src, &v, At::whole(&src));
        let Raster::F32(img) = &out else { panic!() };
        assert!(
            img.as_raw()[..3].iter().all(|c| (c - 1.0).abs() < 0.01),
            "{:?}",
            &img.as_raw()[..3]
        );
        // Linear Rec.709 → sRGB - Display in 32 Bit: gespeicherte Werte werden kodiert
        v.set("to", Value::Choice(4));
        let mid = Raster::filled(1, 1, BitDepth::F32, [0.5, 0.5, 0.5, 1.0]);
        let Raster::F32(lin) = &mid else { panic!() };
        let lin = lin.as_raw()[0];
        let out = Ocio.apply(&mid, &v, At::whole(&mid));
        let Raster::F32(img) = &out else { panic!() };
        assert!((img.as_raw()[0] - linear_to_srgb(lin)).abs() < 1e-4);
    }

    #[test]
    fn lab_roundtrip_and_glitchr_behavior() {
        for c in [
            [0.2, 0.5, 0.8],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.9, 0.1, 0.3],
        ] {
            let back = from_lab(to_lab(c));
            assert!(
                (0..3).all(|i| (back[i] - c[i]).abs() < 1e-3),
                "{c:?} {back:?}"
            );
        }
        let gray = Raster::filled(1, 1, BitDepth::U16, [0.5, 0.5, 0.5, 1.0]);
        let mut v = Values::defaults(LabColors.params());
        // Standard (Chroma 150 %) lässt Grau grau
        let out = LabColors.apply(&gray, &v, At::whole(&gray)).color_at(0, 0);
        assert!(close(out, [0.5, 0.5, 0.5, 1.0], 0.01), "{out:?}");
        // b verschieben färbt auch Grau (gelb)
        v.set("b_shift", Value::Num(60.0));
        let out = LabColors.apply(&gray, &v, At::whole(&gray)).color_at(0, 0);
        assert!(out[0] > out[2] + 0.2 && out[1] > out[2] + 0.2, "{out:?}");
        // Helligkeit umkehren
        let mut v = Values::defaults(LabColors.params());
        v.set("l_invert", Value::Bool(true));
        let dark = Raster::filled(1, 1, BitDepth::U16, [0.1, 0.1, 0.1, 1.0]);
        let out = LabColors.apply(&dark, &v, At::whole(&dark)).color_at(0, 0);
        assert!(out[0] > 0.8, "{out:?}");
    }
}
