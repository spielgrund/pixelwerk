//! Textebenen: mehrzeiliger Text in einer Systemschrift, Größe, Farbe, fett/kursiv,
//! Ausrichtung, Zeilen- und Zeichenabstand. Gezeichnet wird über ein kleines SVG mit resvg
//! (Schriftsatz mit rustybuzz, Kantenglättung mit tiny-skia); die Lage hält eine affine
//! Matrix, damit Verschieben, Skalieren und Drehen mit dem Transformieren-Werkzeug
//! verlustfrei bleiben – der Text bleibt bearbeitbar.

use std::hash::Hasher;
use std::sync::{Arc, LazyLock};

use resvg::usvg::fontdb::Database;
use serde::{Deserialize, Serialize};

use crate::raster::{BitDepth, Raster};
use crate::tools::Point;

/// Die Systemschriften, einmal geladen (dauert ein paar Sekunden – beim Start im Hintergrund).
pub fn fonts() -> Arc<Database> {
    static FONTS: LazyLock<Arc<Database>> = LazyLock::new(|| {
        let mut db = Database::new();
        db.load_system_fonts();
        Arc::new(db)
    });
    FONTS.clone()
}

/// Namen aller Schriftfamilien, alphabetisch.
pub fn families() -> &'static [String] {
    static FAMILIES: LazyLock<Vec<String>> = LazyLock::new(|| {
        let mut names: Vec<String> = fonts()
            .faces()
            .filter_map(|f| f.families.first().map(|(n, _)| n.clone()))
            .collect();
        names.sort_by_key(|n| n.to_lowercase());
        names.dedup();
        names
    });
    &FAMILIES
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Align {
    #[default]
    Left,
    Center,
    Right,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextLayer {
    pub text: String,
    /// Schriftfamilie; leer: die serifenlose Standardschrift.
    pub font: String,
    /// Schriftgröße in Pixeln.
    pub size: f32,
    /// sRGB 0..1, gerade Deckkraft.
    pub color: [f32; 4],
    pub bold: bool,
    pub italic: bool,
    pub align: Align,
    /// Zeilenabstand als Vielfaches der Schriftgröße.
    pub line_height: f32,
    /// Zusätzlicher Zeichenabstand in Pixeln.
    pub letter_spacing: f32,
    /// Lage: Textkoordinaten → Bild, wie [`crate::geometry::Affine`] (a b c / d e f).
    /// Im Text liegt (0, 0) oben am Ausrichtungspunkt der ersten Zeile.
    pub matrix: [f32; 6],
}

impl Default for TextLayer {
    fn default() -> Self {
        Self {
            text: String::new(),
            font: String::new(),
            size: 48.0,
            color: [0.0, 0.0, 0.0, 1.0],
            bold: false,
            italic: false,
            align: Align::Left,
            line_height: 1.2,
            letter_spacing: 0.0,
            matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        }
    }
}

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if (c as u32) < 0x20 && c != '\t' => {}
            c => out.push(c),
        }
    }
    out
}

impl TextLayer {
    /// Neuer Text mit dem Ausrichtungspunkt bei `at`.
    pub fn at(at: Point, color: [f32; 4], size: f32) -> Self {
        let mut t = Self {
            color,
            size,
            ..Self::default()
        };
        t.matrix[2] = at[0];
        t.matrix[5] = at[1];
        t
    }

    /// Verschieben um (dx, dy).
    pub fn translate(&mut self, dx: f32, dy: f32) {
        self.matrix[2] += dx;
        self.matrix[5] += dy;
    }

    /// Erst die bisherige Lage, dann `m` (a b c / d e f).
    pub fn then(&mut self, m: [f32; 6]) {
        let [a, b, c, d, e, f] = self.matrix;
        let [na, nb, nc, nd, ne, nf] = m;
        self.matrix = [
            na * a + nb * d,
            na * b + nb * e,
            na * c + nb * f + nc,
            nd * a + ne * d,
            nd * b + ne * e,
            nd * c + ne * f + nf,
        ];
    }

    /// Das SVG, das den Text in Weiß auf einer `w`×`h`-Fläche zeichnet.
    fn svg(&self, w: u32, h: u32) -> String {
        let family = if self.font.is_empty() {
            "sans-serif".to_owned()
        } else {
            format!("'{}', sans-serif", escape(&self.font))
        };
        let anchor = match self.align {
            Align::Left => "start",
            Align::Center => "middle",
            Align::Right => "end",
        };
        let [a, b, c, d, e, f] = self.matrix;
        let mut svg = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><text font-family="{family}" font-size="{}" font-weight="{}" font-style="{}" letter-spacing="{}" text-anchor="{anchor}" fill="#ffffff" xml:space="preserve" transform="matrix({a} {d} {b} {e} {c} {f})">"##,
            self.size.max(0.1),
            if self.bold { 700 } else { 400 },
            if self.italic { "italic" } else { "normal" },
            self.letter_spacing,
        );
        for (k, line) in self.text.split('\n').enumerate() {
            let line = line.strip_suffix('\r').unwrap_or(line);
            // die Grundlinie: etwa 0,8 Schriftgrößen unter der Oberkante der Zeile
            let y = self.size * (0.8 + k as f32 * self.line_height);
            svg.push_str(&format!(r#"<tspan x="0" y="{y}">{}</tspan>"#, escape(line)));
        }
        svg.push_str("</text></svg>");
        svg
    }

    fn tree(&self, w: u32, h: u32) -> Option<resvg::usvg::Tree> {
        let options = resvg::usvg::Options {
            fontdb: fonts(),
            ..Default::default()
        };
        resvg::usvg::Tree::from_str(&self.svg(w.max(1), h.max(1)), &options).ok()
    }

    /// Deckung 0..1 je Pixel.
    pub fn coverage(&self, w: u32, h: u32) -> Vec<f32> {
        let n = (w * h) as usize;
        if self.text.trim().is_empty() {
            return vec![0.0; n];
        }
        let (Some(tree), Some(mut pixmap)) = (self.tree(w, h), resvg::tiny_skia::Pixmap::new(w, h))
        else {
            return vec![0.0; n];
        };
        resvg::render(
            &tree,
            resvg::tiny_skia::Transform::identity(),
            &mut pixmap.as_mut(),
        );
        pixmap
            .pixels()
            .iter()
            .map(|p| p.alpha() as f32 / 255.0)
            .collect()
    }

    /// Der Text in seiner Farbe auf Transparenz, in Leinwandgröße.
    pub fn render(&self, w: u32, h: u32, depth: BitDepth) -> Raster {
        let cov = self.coverage(w, h);
        let c = self.color;
        Raster::from_fn(w, h, depth, |x, y| {
            let a = cov[(y * w + x) as usize] * c[3];
            if a <= 0.0 {
                [0.0; 4]
            } else {
                [c[0], c[1], c[2], a]
            }
        })
    }

    /// Umgebendes Rechteck (x0, y0, x1, y1) in Bildkoordinaten. Ohne Text: ein Kasten um den
    /// Ausrichtungspunkt, damit man die Ebene trotzdem greifen kann.
    pub fn bounds(&self, w: u32, h: u32) -> [f32; 4] {
        if !self.text.trim().is_empty() {
            if let Some(tree) = self.tree(w, h) {
                let r = tree.root().abs_bounding_box();
                if r.width() > 0.0 && r.height() > 0.0 {
                    return [r.left(), r.top(), r.right(), r.bottom()];
                }
            }
        }
        let [_, _, x, _, _, y] = self.matrix;
        let s = self.size
            * (self.matrix[0] * self.matrix[4] - self.matrix[1] * self.matrix[3])
                .abs()
                .sqrt();
        [x - s * 0.1, y, x + s * 0.5, y + s]
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        h.write(self.text.as_bytes());
        h.write_u8(0xFF);
        h.write(self.font.as_bytes());
        h.write_u8(0xFF);
        for v in [self.size, self.line_height, self.letter_spacing]
            .iter()
            .chain(&self.color)
            .chain(&self.matrix)
        {
            h.write_u32(v.to_bits());
        }
        h.write_u8(self.bold as u8 | (self.italic as u8) << 1 | (self.align as u8) << 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_draws_where_it_is_placed_and_moves() {
        let mut t = TextLayer::at([10.0, 10.0], [1.0, 0.0, 0.0, 1.0], 30.0);
        t.text = "Hi <&>\nzwei".to_owned();
        let r = t.render(200, 120, BitDepth::U16);
        let inked = |r: &Raster, x0: u32, x1: u32| {
            (x0..x1).any(|x| (0..120).any(|y| r.color_at(x, y)[3] > 0.5))
        };
        assert!(inked(&r, 10, 60), "text drawn");
        assert!(!inked(&r, 0, 8), "nothing left of the anchor");
        let c = (0..200 * 120)
            .map(|i| r.color_at(i % 200, i / 200))
            .find(|c| c[3] > 0.9)
            .unwrap();
        assert!(c[0] > 0.99 && c[1] < 0.01, "in its color");
        let [x0, y0, x1, y1] = t.bounds(200, 120);
        assert!(
            x0 >= 9.0 && y0 >= 5.0 && x1 > x0 + 20.0 && y1 > y0 + 40.0,
            "two lines {:?}",
            [x0, y0, x1, y1]
        );
        t.translate(100.0, 0.0);
        let moved = t.render(200, 120, BitDepth::U8);
        assert!(!inked(&moved, 0, 100));
        // leer: nichts, aber greifbar
        t.text.clear();
        assert!(t.coverage(50, 50).iter().all(|&c| c == 0.0));
        let b = t.bounds(50, 50);
        assert!(b[2] > b[0] && b[3] > b[1]);
    }
}
