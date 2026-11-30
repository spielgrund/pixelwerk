use super::{Opt, Point, Tool, ToolState};
use crate::raster::{srgb_to_linear, Raster, Sample};
use crate::selection::{self, gray_of, Edit};

/// Runder Pinsel mit Härte und Stärke. Im Radiermodus werden Pixel transparent.
/// Auf einer Maske malt der Pinsel die Vordergrundfarbe als Grau, der Radierer die
/// Hintergrundfarbe (wie in Photoshop). Mit Auswahl wirkt er nur darin.
///
/// Innerhalb eines Strichs summiert sich die Stärke nicht auf: jedes Pixel bekommt die
/// stärkste Abdeckung, die der Strich dort hatte, angewendet auf das Bild vor dem Strich.
pub struct Brush {
    erase: bool,
    last: Option<Point>,
    /// Das Bild vor dem Strich.
    base: Option<Raster>,
    /// Stärkste Abdeckung pro Pixel in diesem Strich.
    coverage: Vec<f32>,
}

impl Brush {
    pub fn paint() -> Self {
        Self::new(false)
    }

    pub fn eraser() -> Self {
        Self::new(true)
    }

    fn new(erase: bool) -> Self {
        Self {
            erase,
            last: None,
            base: None,
            coverage: Vec::new(),
        }
    }

    fn op(&self, state: &ToolState) -> Edit {
        match (state.on_mask, self.erase) {
            (true, false) => Edit::Gray(gray_of(state.color)),
            (true, true) => Edit::Gray(gray_of(state.background)),
            (false, true) => Edit::Clear,
            (false, false) => Edit::Fill(state.color),
        }
    }

    fn dabs(&mut self, image: &mut Raster, from: Point, to: Point, state: &ToolState) -> bool {
        let Some(base) = &self.base else {
            return false;
        };
        let (w, h) = image.dimensions();
        let brush = Dab {
            diameter: state.size,
            hardness: state.hardness.clamp(0.0, 1.0),
            strength: state.strength.clamp(0.0, 1.0),
            op: self.op(state),
        };
        let cov = &mut self.coverage;
        let sel = state.selection_for(image);
        match (image, base) {
            (Raster::U8(i), Raster::U8(b)) => stroke(i, b, w, h, cov, sel, from, to, &brush),
            (Raster::U16(i), Raster::U16(b)) => stroke(i, b, w, h, cov, sel, from, to, &brush),
            (Raster::F32(i), Raster::F32(b)) => stroke(i, b, w, h, cov, sel, from, to, &brush),
            _ => false,
        }
    }
}

impl Tool for Brush {
    fn name(&self) -> &'static str {
        if self.erase {
            "Eraser"
        } else {
            "Brush"
        }
    }

    fn key(&self) -> char {
        if self.erase {
            'E'
        } else {
            'B'
        }
    }

    fn options(&self) -> &'static [Opt] {
        if self.erase {
            &[Opt::Size, Opt::Hardness, Opt::Strength]
        } else {
            &[Opt::Color, Opt::Size, Opt::Hardness, Opt::Strength]
        }
    }

    fn hint(&self) -> &'static str {
        if self.erase {
            "On a mask: paints the background color as gray (X swaps colors)"
        } else {
            "On a mask: paints the foreground color as gray – black hides, white reveals"
        }
    }

    fn press(&mut self, image: &mut Raster, pos: Point, state: &mut ToolState) -> bool {
        self.last = Some(pos);
        let (w, h) = image.dimensions();
        self.base = Some(image.clone());
        self.coverage = vec![0.0; (w * h) as usize];
        self.dabs(image, pos, pos, state)
    }

    fn drag(&mut self, image: &mut Raster, pos: Point, state: &mut ToolState) -> bool {
        let from = self.last.unwrap_or(pos);
        self.last = Some(pos);
        self.dabs(image, from, pos, state)
    }

    fn release(&mut self) {
        self.last = None;
        self.base = None;
        self.coverage = Vec::new();
    }
}

struct Dab {
    diameter: f32,
    hardness: f32,
    strength: f32,
    op: Edit,
}

impl Dab {
    /// Abdeckung bei Abstand `d` (in Radien) vom Mittelpunkt.
    fn falloff(&self, d: f32) -> f32 {
        let f = if d <= self.hardness {
            1.0
        } else if d >= 1.0 {
            0.0
        } else {
            let t = (d - self.hardness) / (1.0 - self.hardness);
            1.0 - t * t * (3.0 - 2.0 * t)
        };
        f * self.strength
    }
}

/// Linie aus überlappenden Stempeln, damit schnelle Mausbewegungen keine Lücken lassen.
#[allow(clippy::too_many_arguments)]
fn stroke<S: Sample>(
    img: &mut [S],
    base: &[S],
    w: u32,
    h: u32,
    cov: &mut [f32],
    sel: Option<&[u8]>,
    a: Point,
    b: Point,
    dab: &Dab,
) -> bool {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let dist = (dx * dx + dy * dy).sqrt();
    let step = (dab.diameter / 4.0).max(0.5);
    let n = ((dist / step).ceil() as usize).max(1);
    let mut changed = false;
    for i in 0..=n {
        let t = i as f32 / n as f32;
        changed |= stamp(
            img,
            base,
            w,
            h,
            cov,
            sel,
            [a[0] + dx * t, a[1] + dy * t],
            dab,
        );
    }
    changed
}

/// Einen runden Stempel setzen. Gibt zurück, ob ein Pixel stärker abgedeckt wurde.
#[allow(clippy::too_many_arguments)]
fn stamp<S: Sample>(
    img: &mut [S],
    base: &[S],
    w: u32,
    h: u32,
    cov: &mut [f32],
    sel: Option<&[u8]>,
    center: Point,
    dab: &Dab,
) -> bool {
    let r = (dab.diameter / 2.0).max(0.5);
    let (cx, cy) = (center[0], center[1]);
    let x0 = ((cx - r).floor() as i64).clamp(0, w as i64) as u32;
    let x1 = ((cx + r).ceil() as i64).clamp(0, w as i64) as u32;
    let y0 = ((cy - r).floor() as i64).clamp(0, h as i64) as u32;
    let y1 = ((cy + r).ceil() as i64).clamp(0, h as i64) as u32;

    // Farbe in der Kodierung des Bildes (32 Bit: linear)
    let encode = |c: [f32; 4]| -> [f32; 4] {
        if S::LINEAR {
            [
                srgb_to_linear(c[0]),
                srgb_to_linear(c[1]),
                srgb_to_linear(c[2]),
                c[3],
            ]
        } else {
            c
        }
    };
    let op = match dab.op {
        Edit::Fill(c) => Edit::Fill(encode(c)),
        other => other,
    };

    let mut changed = false;
    for y in y0..y1 {
        for x in x0..x1 {
            let ddx = x as f32 + 0.5 - cx;
            let ddy = y as f32 + 0.5 - cy;
            let d = (ddx * ddx + ddy * ddy).sqrt() / r;
            if d >= 1.0 {
                continue;
            }
            let i = (y * w + x) as usize;
            let k = dab.falloff(d) * selection::factor(sel, i);
            if k <= cov[i] {
                continue;
            }
            cov[i] = k;
            changed = true;
            let p = i * 4;
            let b: [f32; 4] = std::array::from_fn(|c| Sample::to_f32(base[p + c]));
            let out = selection::apply(b, k, op);
            for c in 0..4 {
                img[p + c] = S::from_f32(out[c]);
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::BitDepth;

    fn state(size: f32) -> ToolState {
        ToolState {
            color: [1.0, 0.0, 0.0, 1.0],
            size,
            hardness: 1.0,
            ..ToolState::default()
        }
    }

    #[test]
    fn stamp_paints_center_only() {
        let mut img = Raster::filled(10, 10, BitDepth::U8, [0.0, 0.0, 0.0, 1.0]);
        assert!(Brush::paint().press(&mut img, [5.0, 5.0], &mut state(3.0)));
        assert_eq!(img.color_at(5, 5), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(img.color_at(0, 0), [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn stamp_outside_does_nothing() {
        let mut img = Raster::filled(4, 4, BitDepth::U16, [0.0; 4]);
        assert!(!Brush::paint().press(&mut img, [-20.0, -20.0], &mut state(3.0)));
    }

    #[test]
    fn line_has_no_gaps() {
        let mut img = Raster::filled(50, 3, BitDepth::F32, [0.0; 4]);
        let mut b = Brush::paint();
        let mut s = state(1.0);
        b.press(&mut img, [0.5, 1.5], &mut s);
        b.drag(&mut img, [49.5, 1.5], &mut s);
        assert!((0..50).all(|x| img.color_at(x, 1)[0] > 0.99));
    }

    #[test]
    fn brush_paints_same_color_in_every_depth() {
        let mut s = ToolState {
            color: [1.0, 0.5, 0.0, 1.0],
            size: 4.0,
            hardness: 1.0,
            ..ToolState::default()
        };
        for depth in BitDepth::ALL {
            let mut img = Raster::filled(10, 10, depth, [0.0, 0.0, 0.0, 1.0]);
            assert!(Brush::paint().press(&mut img, [5.0, 5.0], &mut s));
            let c = img.color_at(5, 5);
            assert!((c[1] - 0.5).abs() < 0.003, "{depth:?}: {c:?}");
        }
    }

    #[test]
    fn strength_does_not_build_up_within_a_stroke() {
        let mut img = Raster::filled(20, 5, BitDepth::U16, [0.0, 0.0, 0.0, 1.0]);
        let mut s = ToolState {
            color: [1.0; 4],
            size: 4.0,
            hardness: 1.0,
            strength: 0.5,
            ..ToolState::default()
        };
        let mut b = Brush::paint();
        b.press(&mut img, [10.0, 2.5], &mut s);
        for _ in 0..10 {
            b.drag(&mut img, [10.2, 2.5], &mut s);
        }
        b.release();
        assert!((img.color_at(10, 2)[0] - 0.5).abs() < 0.01);
        // neuer Strich: wieder bis zur halben Strecke dazu
        b.press(&mut img, [10.0, 2.5], &mut s);
        assert!((img.color_at(10, 2)[0] - 0.75).abs() < 0.01);
    }

    #[test]
    fn soft_brush_fades_out() {
        let mut img = Raster::filled(21, 1, BitDepth::F32, [0.0, 0.0, 0.0, 1.0]);
        let mut s = ToolState {
            color: [1.0; 4],
            size: 20.0,
            hardness: 0.0,
            ..ToolState::default()
        };
        Brush::paint().press(&mut img, [10.5, 0.5], &mut s);
        let v = |x| img.color_at(x, 0)[0];
        assert!(v(10) > 0.99 && v(15) > 0.1 && v(15) < 0.9 && v(19) < v(15));
    }

    #[test]
    fn eraser_and_mask_modes() {
        let mut img = Raster::filled(5, 5, BitDepth::U8, [1.0; 4]);
        let mut s = state(3.0);
        Brush::eraser().press(&mut img, [2.5, 2.5], &mut s);
        assert_eq!(img.color_at(2, 2)[3], 0.0, "erased to transparent");

        // Maske: Pinsel malt Vordergrund als Grau, Radierer Hintergrund
        let mut mask = crate::mask::gray_raster(5, 5, 1.0);
        s.on_mask = true;
        s.default_colors();
        Brush::paint().press(&mut mask, [2.5, 2.5], &mut s);
        assert_eq!(mask.color_at(2, 2), [0.0, 0.0, 0.0, 1.0], "black hides");
        Brush::eraser().press(&mut mask, [2.5, 2.5], &mut s);
        assert_eq!(mask.color_at(2, 2), [1.0; 4], "eraser: white background");
    }

    #[test]
    fn selection_limits_the_brush() {
        let mut img = Raster::filled(10, 1, BitDepth::U8, [0.0, 0.0, 0.0, 1.0]);
        let left: Vec<f32> = (0..10).map(|x| if x < 5 { 1.0 } else { 0.0 }).collect();
        let mut s = ToolState {
            color: [1.0; 4],
            size: 30.0,
            hardness: 1.0,
            selection: Some(std::sync::Arc::new(crate::mask::gray8(&left, 10, 1))),
            ..ToolState::default()
        };
        Brush::paint().press(&mut img, [5.0, 0.5], &mut s);
        assert_eq!(img.color_at(2, 0)[0], 1.0, "inside");
        assert_eq!(img.color_at(7, 0)[0], 0.0, "outside untouched");
    }
}
