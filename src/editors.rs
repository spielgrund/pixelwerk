//! Editoren für Kurven und Farbverläufe in den Ebenen-Einstellungen.
//!
//! Kurve: Klick setzt einen Punkt, Ziehen verschiebt ihn, Doppelklick oder aus dem Feld ziehen
//! löscht ihn (die Endpunkte bleiben). Verlauf: Klick in den Balken setzt einen Stopp, Stopps
//! lassen sich ziehen, nach unten wegziehen löscht (mindestens zwei bleiben).

use std::hash::Hash;

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};

use crate::curves::{Curve, Curves, Gradient, Stop};
use crate::params::color_button;

#[derive(Clone, Copy, Default)]
struct CurveUi {
    channel: usize,
    dragging: Option<usize>,
}

fn channel_color(i: usize) -> Color32 {
    match i {
        1 => Color32::from_rgb(230, 80, 80),
        2 => Color32::from_rgb(90, 200, 90),
        3 => Color32::from_rgb(90, 140, 240),
        _ => Color32::from_gray(230),
    }
}

/// Kurveneditor. Die Antwort ist „geändert“, wenn sich die Kurve geändert hat.
pub fn curves_editor(ui: &mut egui::Ui, id: impl Hash, c: &mut Curves) -> egui::Response {
    let id = ui.make_persistent_id(id);
    let mut st: CurveUi = ui.data_mut(|d| *d.get_temp_mut_or_default(id));
    let mut changed = false;

    let inner = ui.vertical(|ui| {
        ui.horizontal(|ui| {
            for (i, name) in Curves::CHANNELS.iter().enumerate() {
                ui.selectable_value(&mut st.channel, i, *name);
            }
            if ui
                .small_button("⟲")
                .on_hover_text("Reset this channel")
                .clicked()
            {
                *c.channel_mut(st.channel) = Curve::default();
                changed = true;
            }
        });
        let side = (ui.available_width() - 10.0).clamp(120.0, 240.0);
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(side), Sense::click_and_drag());
        let to_screen = |p: [f32; 2]| {
            Pos2::new(
                rect.left() + p[0] * rect.width(),
                rect.bottom() - p[1] * rect.height(),
            )
        };
        let to_curve = |p: Pos2| {
            [
                ((p.x - rect.left()) / rect.width()).clamp(0.0, 1.0),
                ((rect.bottom() - p.y) / rect.height()).clamp(0.0, 1.0),
            ]
        };

        // --- Bedienen -------------------------------------------------------------------
        let curve = c.channel_mut(st.channel);
        let nearest = |curve: &Curve, pos: Pos2| {
            curve
                .0
                .iter()
                .enumerate()
                .map(|(i, p)| (i, to_screen(*p).distance(pos)))
                .filter(|(_, d)| *d < 9.0)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i)
        };
        if let Some(pos) = response.interact_pointer_pos() {
            if response.double_clicked() {
                if let Some(i) = nearest(curve, pos) {
                    if i != 0 && i != curve.0.len() - 1 {
                        curve.0.remove(i);
                        changed = true;
                    }
                }
                st.dragging = None;
            } else if response.drag_started() || (response.clicked() && st.dragging.is_none()) {
                st.dragging = match nearest(curve, pos) {
                    Some(i) => Some(i),
                    None => {
                        let p = to_curve(pos);
                        curve.0.push(p);
                        curve.normalize();
                        changed = true;
                        curve.0.iter().position(|q| *q == p)
                    }
                };
            }
            if let (true, Some(i)) = (response.dragged(), st.dragging) {
                let n = curve.0.len();
                let outside = pos.y < rect.top() - 24.0 || pos.y > rect.bottom() + 24.0;
                if outside && i != 0 && i != n - 1 && n > 2 {
                    curve.0.remove(i);
                    st.dragging = None;
                    changed = true;
                } else if i < n {
                    let mut p = to_curve(pos);
                    let lo = if i > 0 { curve.0[i - 1][0] + 0.01 } else { 0.0 };
                    let hi = if i + 1 < n {
                        curve.0[i + 1][0] - 0.01
                    } else {
                        1.0
                    };
                    p[0] = p[0].clamp(lo.min(hi), hi.max(lo));
                    if curve.0[i] != p {
                        curve.0[i] = p;
                        changed = true;
                    }
                }
            }
        }
        if response.drag_stopped() {
            st.dragging = None;
        }

        // --- Zeichnen -------------------------------------------------------------------
        let painter = ui.painter_at(rect.expand(4.0));
        painter.rect_filled(rect, 2.0, Color32::from_gray(28));
        let grid = Stroke::new(1.0_f32, Color32::from_gray(55));
        for k in 1..4 {
            let f = k as f32 / 4.0;
            painter.line_segment([to_screen([f, 0.0]), to_screen([f, 1.0])], grid);
            painter.line_segment([to_screen([0.0, f]), to_screen([1.0, f])], grid);
        }
        painter.line_segment([to_screen([0.0, 0.0]), to_screen([1.0, 1.0])], grid);
        let line = |curve: &Curve, color: Color32, width: f32| {
            let s = curve.sampler();
            let steps = (rect.width() as usize).max(32);
            let pts: Vec<Pos2> = (0..=steps)
                .map(|k| {
                    let x = k as f32 / steps as f32;
                    to_screen([x, s.eval(x)])
                })
                .collect();
            painter.add(egui::Shape::line(pts, Stroke::new(width, color)));
        };
        for i in 0..4 {
            if i != st.channel && !c.channel(i).is_identity() {
                line(c.channel(i), channel_color(i).gamma_multiply(0.45), 1.0);
            }
        }
        let active = c.channel(st.channel);
        line(active, channel_color(st.channel), 2.0);
        for (i, p) in active.0.iter().enumerate() {
            let fill = if st.dragging == Some(i) {
                channel_color(st.channel)
            } else {
                Color32::from_gray(20)
            };
            painter.circle(
                to_screen(*p),
                4.0,
                fill,
                Stroke::new(1.5_f32, channel_color(st.channel)),
            );
        }
        response.on_hover_text("Click: add point · drag: move · double-click or drag out: remove")
    });

    ui.data_mut(|d| d.insert_temp(id, st));
    let mut response = inner.inner;
    if changed {
        response.mark_changed();
    }
    response
}

#[derive(Clone, Copy, Default)]
struct GradientUi {
    selected: usize,
    dragging: Option<usize>,
}

fn color32(c: [f32; 4]) -> Color32 {
    let [r, g, b, a] = c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

/// Verlaufseditor. Die Antwort ist „geändert“, wenn sich der Verlauf geändert hat.
pub fn gradient_editor(ui: &mut egui::Ui, id: impl Hash, g: &mut Gradient) -> egui::Response {
    let id = ui.make_persistent_id(id);
    let mut st: GradientUi = ui.data_mut(|d| *d.get_temp_mut_or_default(id));
    let mut changed = false;

    let inner = ui.vertical(|ui| {
        let width = (ui.available_width() - 10.0).clamp(120.0, 260.0);
        let (area, response) =
            ui.allocate_exact_size(Vec2::new(width, 38.0), Sense::click_and_drag());
        let bar = Rect::from_min_size(
            area.min + Vec2::new(6.0, 0.0),
            Vec2::new(width - 12.0, 22.0),
        );
        let marker_y = bar.bottom() + 8.0;
        let x_of = |t: f32| bar.left() + t * bar.width();
        let t_of = |x: f32| ((x - bar.left()) / bar.width()).clamp(0.0, 1.0);

        // --- Bedienen -------------------------------------------------------------------
        if let Some(pos) = response.interact_pointer_pos() {
            if response.drag_started() || (response.clicked() && st.dragging.is_none()) {
                let near =
                    g.0.iter()
                        .enumerate()
                        .map(|(i, s)| (i, (x_of(s.pos) - pos.x).abs()))
                        .filter(|(_, d)| *d < 7.0)
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|(i, _)| i);
                st.dragging = match near {
                    Some(i) if pos.y > bar.bottom() - 2.0 => Some(i),
                    _ => {
                        let t = t_of(pos.x);
                        g.0.push(Stop {
                            pos: t,
                            color: g.sample(t),
                        });
                        g.sort();
                        changed = true;
                        g.0.iter().position(|s| s.pos == t)
                    }
                };
                if let Some(i) = st.dragging {
                    st.selected = i;
                }
            }
            if let (true, Some(i)) = (response.dragged(), st.dragging) {
                if pos.y > area.bottom() + 24.0 && g.0.len() > 2 {
                    g.0.remove(i);
                    st.dragging = None;
                    st.selected = 0;
                    changed = true;
                } else if i < g.0.len() {
                    let t = t_of(pos.x);
                    if g.0[i].pos != t {
                        g.0[i].pos = t;
                        let moved = g.0[i];
                        g.sort();
                        let j = g.0.iter().position(|s| *s == moved).unwrap_or(i);
                        st.dragging = Some(j);
                        st.selected = j;
                        changed = true;
                    }
                }
            }
        }
        if response.drag_stopped() {
            st.dragging = None;
        }

        // --- Zeichnen -------------------------------------------------------------------
        let painter = ui.painter_at(area.expand(2.0));
        // Schachbrett für Transparenz
        let cell = 6.0;
        let (cols, rows) = (
            (bar.width() / cell).ceil() as usize,
            (bar.height() / cell).ceil() as usize,
        );
        for y in 0..rows {
            for x in 0..cols {
                let r = Rect::from_min_size(
                    bar.min + Vec2::new(x as f32, y as f32) * cell,
                    Vec2::splat(cell),
                )
                .intersect(bar);
                let shade = if (x + y) % 2 == 0 { 90 } else { 140 };
                painter.rect_filled(r, 0.0, Color32::from_gray(shade));
            }
        }
        let mut mesh = egui::Mesh::default();
        let mut stops: Vec<Stop> = g.0.clone();
        if let Some(f) = stops.first().copied() {
            stops.insert(0, Stop { pos: 0.0, ..f });
        }
        if let Some(l) = stops.last().copied() {
            stops.push(Stop { pos: 1.0, ..l });
        }
        for w in stops.windows(2) {
            let (a, b) = (w[0], w[1]);
            let base = mesh.vertices.len() as u32;
            let (ca, cb) = (color32(a.color), color32(b.color));
            mesh.colored_vertex(Pos2::new(x_of(a.pos), bar.top()), ca);
            mesh.colored_vertex(Pos2::new(x_of(b.pos), bar.top()), cb);
            mesh.colored_vertex(Pos2::new(x_of(b.pos), bar.bottom()), cb);
            mesh.colored_vertex(Pos2::new(x_of(a.pos), bar.bottom()), ca);
            mesh.add_triangle(base, base + 1, base + 2);
            mesh.add_triangle(base, base + 2, base + 3);
        }
        painter.add(mesh);
        painter.rect_stroke(bar, 0.0, Stroke::new(1.0_f32, Color32::from_gray(20)));
        for (i, s) in g.0.iter().enumerate() {
            let x = x_of(s.pos);
            let tip = Pos2::new(x, bar.bottom() + 1.0);
            let selected = i == st.selected;
            let outline = if selected {
                Color32::WHITE
            } else {
                Color32::from_gray(20)
            };
            painter.add(egui::Shape::convex_polygon(
                vec![
                    tip,
                    Pos2::new(x + 6.0, marker_y + 6.0),
                    Pos2::new(x - 6.0, marker_y + 6.0),
                ],
                color32([s.color[0], s.color[1], s.color[2], 1.0]),
                Stroke::new(if selected { 2.0_f32 } else { 1.0 }, outline),
            ));
        }
        let response = response
            .on_hover_text("Click the bar: add a stop · drag a stop: move · drag down: remove");

        // --- Gewählter Stopp ------------------------------------------------------------
        st.selected = st.selected.min(g.0.len().saturating_sub(1));
        ui.horizontal(|ui| {
            if let Some(s) = g.0.get_mut(st.selected) {
                changed |= color_button(ui, &mut s.color).changed();
                let mut pct = s.pos * 100.0;
                if ui
                    .add(
                        egui::DragValue::new(&mut pct)
                            .range(0.0..=100.0)
                            .speed(0.5)
                            .suffix(" %"),
                    )
                    .changed()
                {
                    s.pos = pct / 100.0;
                    let moved = *s;
                    g.sort();
                    st.selected = g.0.iter().position(|x| *x == moved).unwrap_or(0);
                    changed = true;
                }
            }
            if ui
                .add_enabled(g.0.len() > 2, egui::Button::new("✖").small())
                .on_hover_text("Remove this stop")
                .clicked()
            {
                g.0.remove(st.selected);
                st.selected = 0;
                changed = true;
            }
            if ui
                .small_button("↔")
                .on_hover_text("Reverse the gradient")
                .clicked()
            {
                g.reverse();
                changed = true;
            }
        });
        response
    });

    ui.data_mut(|d| d.insert_temp(id, st));
    let mut response = inner.inner;
    if changed {
        response.mark_changed();
    }
    response
}
