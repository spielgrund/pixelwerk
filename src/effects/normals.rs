//! Normal Map aus dem Bild: Helligkeit (oder ein Kanal) als Höhe, die Neigung als Farbe.

use std::sync::LazyLock;

use super::{At, Effect};
use crate::params::{Param, Values};
use crate::raster::{linear_to_srgb, BitDepth, Raster};

pub struct Normals;

static NORMALS_PARAMS: LazyLock<Vec<Param>> = LazyLock::new(|| {
    vec![
        Param::choice(
            "source",
            "Height from",
            &["Brightness", "Red", "Green", "Blue", "Alpha"],
            0,
        ),
        Param::slider("strength", "Strength", 0.1, 50.0, 4.0)
            .decimals(1)
            .logarithmic()
            .tip("How steep the height differences become"),
        Param::slider("smooth", "Smooth", 0.0, 20.0, 1.0)
            .unit(" px")
            .decimals(1)
            .tip("Softens the height first – less noise, broader shapes"),
        Param::toggle("invert", "Invert height", false).tip("Dark is high instead of light"),
        Param::choice("format", "Format", &["OpenGL (Y+)", "DirectX (Y−)"], 0).tip(
            "Direction of the green channel: OpenGL for Blender, Godot, Unity – DirectX for Unreal",
        ),
    ]
});

impl Effect for Normals {
    fn id(&self) -> &'static str {
        "normals"
    }
    fn name(&self) -> &'static str {
        "Normals"
    }
    fn params(&self) -> &'static [Param] {
        &NORMALS_PARAMS
    }
    fn margin(&self, v: &Values) -> u32 {
        (v.num("smooth") * 1.5).ceil() as u32 + 2
    }
    fn apply(&self, src: &Raster, v: &Values, _: At) -> Raster {
        let (w, h) = src.dimensions();
        let source = v.choice("source");
        let strength = v.num("strength");
        let invert = v.bool("invert");
        let flip_y = v.choice("format") == 1;
        // Höhe pro Pixel (wahrnehmungsnah, 0..1)
        let lin = src.to_depth(BitDepth::F32, false);
        let Raster::F32(img) = &lin else {
            unreachable!("F32 erwartet")
        };
        let mut height: Vec<f32> = img
            .as_raw()
            .chunks_exact(4)
            .map(|p| {
                let [r, g, b] = [p[0], p[1], p[2]].map(|c| linear_to_srgb(c.max(0.0)));
                let v = match source {
                    1 => r,
                    2 => g,
                    3 => b,
                    4 => p[3],
                    _ => 0.2126 * r + 0.7152 * g + 0.0722 * b,
                };
                if invert {
                    1.0 - v
                } else {
                    v
                }
            })
            .collect();
        let smooth = v.num("smooth");
        if smooth > 0.0 {
            height = crate::mask::blur_values(&height, w, h, smooth / 2.0);
        }
        let at = |x: i64, y: i64| {
            let x = x.clamp(0, w as i64 - 1) as usize;
            let y = y.clamp(0, h as i64 - 1) as usize;
            height[y * w as usize + x]
        };
        src.map_perceptual_xy(|x, y, p| {
            let (x, y) = (x as i64, y as i64);
            // Sobel: Neigung nach rechts und nach unten
            let dx = (at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1))
                - (at(x - 1, y - 1) + 2.0 * at(x - 1, y) + at(x - 1, y + 1));
            let dy = (at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1))
                - (at(x - 1, y - 1) + 2.0 * at(x, y - 1) + at(x + 1, y - 1));
            let (mut nx, mut ny, mut nz) = (-dx * strength / 4.0, dy * strength / 4.0, 1.0);
            if flip_y {
                ny = -ny;
            }
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            (nx, ny, nz) = (nx / len, ny / len, nz / len);
            [nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5, p[3]]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Value;

    #[test]
    fn flat_is_blue_and_slopes_tilt_the_normal() {
        let flat = Raster::filled(6, 6, BitDepth::U8, [0.5, 0.5, 0.5, 1.0]);
        let v = Values::defaults(Normals.params());
        let c = Normals.apply(&flat, &v, At::whole(&flat)).color_at(3, 3);
        assert!(
            (c[0] - 0.5).abs() < 0.01 && (c[1] - 0.5).abs() < 0.01 && c[2] > 0.99,
            "{c:?}"
        );
        // Nach rechts heller = ansteigend: Normale zeigt nach links (Rot < 0.5)
        let ramp = Raster::from_fn(16, 8, BitDepth::U16, |x, _| {
            let g = x as f32 / 15.0;
            [g, g, g, 1.0]
        });
        let mut v = Values::defaults(Normals.params());
        v.set("smooth", Value::Num(0.0));
        let c = Normals.apply(&ramp, &v, At::whole(&ramp)).color_at(8, 4);
        assert!(c[0] < 0.45 && (c[1] - 0.5).abs() < 0.01, "{c:?}");
        // Nach unten heller = Normale zeigt nach oben: OpenGL Grün > 0.5, DirectX < 0.5
        let down = Raster::from_fn(8, 16, BitDepth::U16, |_, y| {
            let g = y as f32 / 15.0;
            [g, g, g, 1.0]
        });
        let gl = Normals.apply(&down, &v, At::whole(&down)).color_at(4, 8);
        v.set("format", Value::Choice(1));
        let dx = Normals.apply(&down, &v, At::whole(&down)).color_at(4, 8);
        assert!(gl[1] > 0.55 && dx[1] < 0.45, "{gl:?} {dx:?}");
    }
}
