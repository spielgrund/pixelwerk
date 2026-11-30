use super::{pixel_at, Opt, Point, Tool, ToolState};
use crate::raster::{linear_to_srgb, srgb_to_linear, Raster, Sample};
use crate::selection::{self, gray_of, Edit};

/// Füllwerkzeug (4-Nachbarschaft): füllt zusammenhängende Pixel, die der angeklickten Farbe
/// ähneln (Toleranz pro Kanal). Verglichen wird, was man sieht: die Farbe zählt nur so weit,
/// wie das Pixel deckt – radierte (transparente) Stellen gelten also alle als gleich, egal
/// welche Farbe vorher dort war. Auf einer Maske füllt es die Vordergrundfarbe als Grau.
/// Mit Auswahl füllt es nur darin.
pub struct Fill;

impl Tool for Fill {
    fn name(&self) -> &'static str {
        "Fill"
    }

    fn key(&self) -> char {
        'F'
    }

    fn options(&self) -> &'static [Opt] {
        &[Opt::Color, Opt::FillTolerance]
    }

    fn hint(&self) -> &'static str {
        "Fills the connected area of similar color.\nOn a mask: the foreground color as gray."
    }

    fn press(&mut self, image: &mut Raster, pos: Point, state: &mut ToolState) -> bool {
        let Some((x, y)) = pixel_at(image, pos) else {
            return false;
        };
        let op = if state.on_mask {
            Edit::Gray(gray_of(state.color))
        } else {
            Edit::Fill(state.color)
        };
        let (w, h) = image.dimensions();
        let tolerance = state.fill_tolerance;
        let sel = state.selection.clone();
        let sel = sel
            .as_deref()
            .filter(|s| s.dimensions() == (w, h))
            .map(selection::raw);
        match image {
            Raster::U8(i) => flood_fill(i, w, h, (x, y), op, tolerance, sel),
            Raster::U16(i) => flood_fill(i, w, h, (x, y), op, tolerance, sel),
            Raster::F32(i) => flood_fill(i, w, h, (x, y), op, tolerance, sel),
        }
    }
}

/// Farbe, wie man sie sieht: sRGB-kodiert (0..1) und mit der Deckkraft multipliziert.
fn visible<S: Sample>(p: &[S]) -> [f32; 4] {
    let a = p[3].to_f32().clamp(0.0, 1.0);
    let c = |v: S| {
        let v = v.to_f32();
        let v = if S::LINEAR {
            linear_to_srgb(v.clamp(0.0, 1.0))
        } else {
            v
        };
        v * a
    };
    [c(p[0]), c(p[1]), c(p[2]), a]
}

/// Zusammenhängende ähnliche Pixel ab `start` füllen; mit Auswahl nur ausgewählte Pixel,
/// gewichtet mit ihrer Abdeckung.
fn flood_fill<S: Sample>(
    img: &mut [S],
    w: u32,
    h: u32,
    start: (u32, u32),
    op: Edit,
    tolerance: f32,
    sel: Option<&[u8]>,
) -> bool {
    let (w, h) = (w as usize, h as usize);
    let first = start.1 as usize * w + start.0 as usize;
    if selection::factor(sel, first) <= 0.0 {
        return false;
    }
    let target = visible(&img[first * 4..first * 4 + 4]);
    // Ein halber Schritt Spielraum, damit Rundung bei Toleranz 0 nicht stört
    let tol = tolerance.clamp(0.0, 1.0) + 0.5 / 255.0;
    let similar = |p: &[S]| {
        let v = visible(p);
        (0..4).all(|c| (v[c] - target[c]).abs() <= tol)
    };
    let op = match op {
        Edit::Fill(c) if S::LINEAR => Edit::Fill([
            srgb_to_linear(c[0]),
            srgb_to_linear(c[1]),
            srgb_to_linear(c[2]),
            c[3],
        ]),
        other => other,
    };

    let mut visited = vec![false; w * h];
    let mut stack = vec![(start.0 as usize, start.1 as usize)];
    let mut changed = false;
    while let Some((x, y)) = stack.pop() {
        let i = y * w + x;
        if visited[i] {
            continue;
        }
        visited[i] = true;
        let p = i * 4;
        let k = selection::factor(sel, i);
        if k <= 0.0 || !similar(&img[p..p + 4]) {
            continue;
        }
        let base: [f32; 4] = std::array::from_fn(|c| img[p + c].to_f32());
        let out: [S; 4] = selection::apply(base, k, op).map(S::from_f32);
        changed |= img[p..p + 4] != out;
        img[p..p + 4].copy_from_slice(&out);
        if x > 0 {
            stack.push((x - 1, y));
        }
        if x + 1 < w {
            stack.push((x + 1, y));
        }
        if y > 0 {
            stack.push((x, y - 1));
        }
        if y + 1 < h {
            stack.push((x, y + 1));
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::BitDepth;

    #[test]
    fn fills_enclosed_region_only() {
        for depth in BitDepth::ALL {
            let mut img = Raster::filled(5, 5, depth, [1.0; 4]);
            // senkrechte Wand bei x = 2
            img.paste(&Raster::filled(1, 5, depth, [0.0, 0.0, 0.0, 1.0]), 2, 0);
            let mut state = ToolState {
                color: [1.0, 0.0, 0.0, 1.0],
                fill_tolerance: 0.0,
                ..ToolState::default()
            };
            assert!(Fill.press(&mut img, [0.5, 0.5], &mut state));
            let near =
                |a: [f32; 4], b: [f32; 4]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4);
            assert!(near(img.color_at(1, 4), [1.0, 0.0, 0.0, 1.0]), "{depth:?}");
            assert!(near(img.color_at(3, 0), [1.0; 4]), "{depth:?}");
        }
    }

    #[test]
    fn fills_only_inside_the_selection() {
        let mut img = Raster::filled(4, 1, BitDepth::U8, [1.0; 4]);
        let sel = crate::mask::gray8(&[1.0, 1.0, 0.0, 0.0], 4, 1);
        let mut state = ToolState {
            selection: Some(std::sync::Arc::new(sel)),
            ..ToolState::default()
        };
        assert!(Fill.press(&mut img, [0.5, 0.5], &mut state));
        assert_eq!(img.color_at(1, 0)[0], 0.0);
        assert_eq!(img.color_at(3, 0)[0], 1.0);
        assert!(
            !Fill.press(&mut img, [3.5, 0.5], &mut state),
            "outside: nothing"
        );
    }

    #[test]
    fn erased_pixels_count_as_one_area() {
        // links rot, rechts blau – dann alles radiert (Farbe bleibt unsichtbar erhalten)
        let mut img = Raster::filled(4, 1, BitDepth::U8, [1.0, 0.0, 0.0, 1.0]);
        img.paste(
            &Raster::filled(2, 1, BitDepth::U8, [0.0, 0.0, 1.0, 1.0]),
            2,
            0,
        );
        let all = crate::selection::all(4, 1);
        crate::selection::edit(&mut img, &all, crate::selection::Edit::Clear);
        let mut state = ToolState {
            color: [0.0, 1.0, 0.0, 1.0],
            fill_tolerance: 0.0,
            ..ToolState::default()
        };
        assert!(Fill.press(&mut img, [0.5, 0.5], &mut state));
        assert_eq!(
            img.color_at(3, 0),
            [0.0, 1.0, 0.0, 1.0],
            "whole erased area"
        );
    }

    #[test]
    fn tolerance_includes_similar_colors() {
        let mut img = Raster::filled(3, 1, BitDepth::U16, [0.5, 0.5, 0.5, 1.0]);
        img.paste(
            &Raster::filled(1, 1, BitDepth::U16, [0.55, 0.5, 0.5, 1.0]),
            1,
            0,
        );
        img.paste(
            &Raster::filled(1, 1, BitDepth::U16, [0.9, 0.5, 0.5, 1.0]),
            2,
            0,
        );
        let mut state = ToolState {
            fill_tolerance: 0.1,
            ..ToolState::default()
        };
        Fill.press(&mut img, [0.5, 0.5], &mut state);
        assert_eq!(img.color_at(1, 0)[0], 0.0, "similar: filled");
        assert!(img.color_at(2, 0)[0] > 0.8, "too different: kept");
    }
}
