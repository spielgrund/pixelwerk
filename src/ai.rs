//! Lokale KI- und Hilfswerkzeuge als externe Programme: Freistellen, Hochskalieren,
//! Vektorisieren. Pixelwerk schreibt das Bild als PNG in einen Temp-Ordner, startet den
//! eingestellten Befehl im Hintergrund und liest das Ergebnis zurück (PNG bzw. SVG).
//!
//! Ein Befehl ist eine Zeile wie `rembg i {input} {output}`; Platzhalter: `{input}`,
//! `{output}`, `{scale}` (Faktor fürs Hochskalieren), `{dir}` (der Temp-Ordner). Er wird in
//! Wörter zerlegt (Anführungszeichen halten Leerzeichen zusammen) und ohne Shell gestartet,
//! Pfade mit Leerzeichen sind also kein Problem. Gespeichert wird die Liste in
//! `ai_tools.json` im Einstellungsordner.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Context;
use serde::{Deserialize, Serialize};

use crate::raster::{BitDepth, Raster};
use crate::vector::{Anchor, SubPath};

/// Was ein Werkzeug tut – und was mit seinem Ergebnis geschieht.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    /// PNG mit Transparenz → Maske oder neue Ebene.
    Cutout,
    /// Größeres PNG → neues Bild.
    Upscale,
    /// SVG → Vektorebenen.
    Vectorize,
}

impl Kind {
    pub const ALL: [Kind; 3] = [Kind::Cutout, Kind::Upscale, Kind::Vectorize];

    pub fn label(self) -> &'static str {
        match self {
            Kind::Cutout => "Remove background",
            Kind::Upscale => "Upscale",
            Kind::Vectorize => "Vectorize",
        }
    }

    /// Endung der Datei, die das Werkzeug schreibt.
    pub fn output_extension(self) -> &'static str {
        match self {
            Kind::Vectorize => "svg",
            _ => "png",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tool {
    pub name: String,
    pub kind: Kind,
    pub command: String,
}

/// Vorlagen für verbreitete lokale Werkzeuge.
pub fn presets() -> Vec<Tool> {
    let tool = |name: &str, kind, command: &str| Tool {
        name: name.to_owned(),
        kind,
        command: command.to_owned(),
    };
    vec![
        tool(
            "rembg (U²-Net)",
            Kind::Cutout,
            "rembg i -m u2net {input} {output}",
        ),
        tool(
            "rembg (BiRefNet)",
            Kind::Cutout,
            "rembg i -m birefnet-general {input} {output}",
        ),
        tool(
            "Real-ESRGAN (photos, ×4)",
            Kind::Upscale,
            "realesrgan-ncnn-vulkan -i {input} -o {output} -n realesrgan-x4plus -s 4",
        ),
        tool(
            "Real-ESRGAN (drawings, ×2–4)",
            Kind::Upscale,
            "realesrgan-ncnn-vulkan -i {input} -o {output} -n realesr-animevideov3 -s {scale}",
        ),
        tool(
            "vtracer",
            Kind::Vectorize,
            "vtracer --input {input} --output {output} --hierarchical cutout",
        ),
    ]
}

/// `ai_tools.json` im Einstellungsordner.
pub fn config_path() -> Option<PathBuf> {
    eframe::storage_dir("Pixelwerk").map(|d| d.join("ai_tools.json"))
}

/// Die eingestellten Werkzeuge; ohne Datei die Vorlagen. Bei einem Lesefehler zusätzlich die Meldung.
pub fn load() -> (Vec<Tool>, Option<String>) {
    let Some(path) = config_path() else {
        return (presets(), None);
    };
    match std::fs::read_to_string(&path) {
        Err(_) => (presets(), None),
        Ok(text) => match serde_json::from_str(&text) {
            Ok(tools) => (tools, None),
            Err(err) => (presets(), Some(format!("ai_tools.json: {err}"))),
        },
    }
}

pub fn save(tools: &[Tool]) -> anyhow::Result<PathBuf> {
    let path = config_path().context("no settings folder")?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&path, serde_json::to_string_pretty(tools)?)?;
    Ok(path)
}

/// Eine Befehlszeile in Wörter: Leerzeichen trennen, `"…"` und `'…'` halten zusammen.
/// Backslashes bleiben, wie sie sind (Windows-Pfade).
pub fn split_command(line: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut quote: Option<char> = None;
    let mut started = false;
    for c in line.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => word.push(c),
            None if c == '"' || c == '\'' => {
                quote = Some(c);
                started = true;
            }
            None if c.is_whitespace() => {
                if started {
                    words.push(std::mem::take(&mut word));
                    started = false;
                }
            }
            None => {
                word.push(c);
                started = true;
            }
        }
    }
    if started {
        words.push(word);
    }
    words
}

/// Die Wörter des Befehls mit eingesetzten Platzhaltern.
pub fn fill(command: &str, input: &Path, output: &Path, dir: &Path, scale: u32) -> Vec<String> {
    split_command(command)
        .into_iter()
        .map(|w| {
            w.replace("{input}", &input.to_string_lossy())
                .replace("{output}", &output.to_string_lossy())
                .replace("{dir}", &dir.to_string_lossy())
                .replace("{scale}", &scale.to_string())
        })
        .collect()
}

/// Bild als PNG (8 Bit bleibt 8 Bit, sonst 16 Bit).
pub fn write_png(raster: &Raster, path: &Path) -> anyhow::Result<()> {
    match raster.to_depth(
        if raster.depth() == BitDepth::U8 {
            BitDepth::U8
        } else {
            BitDepth::U16
        },
        false,
    ) {
        Raster::U8(img) => img.save(path)?,
        Raster::U16(img) => img.save(path)?,
        Raster::F32(_) => unreachable!("in 8 oder 16 Bit umgerechnet"),
    }
    Ok(())
}

/// Ein laufendes Werkzeug. Beim Verwerfen wird es beendet und sein Temp-Ordner gelöscht.
pub struct Job {
    child: Arc<Mutex<Option<Child>>>,
    done: Receiver<Result<PathBuf, String>>,
    pub dir: PathBuf,
    pub started: Instant,
    /// Die ausgeführte Zeile, zum Anzeigen.
    pub line: String,
}

/// Das Programm eines Befehls: wie angegeben, wenn es einen Pfad hat oder auf dem PATH liegt –
/// sonst in den Ordnern, in die die Werkzeuge gewöhnlich installiert werden (`pip install
/// --user`, `cargo install`, entpackt nach `%LOCALAPPDATA%\Programs\<name>`).
pub fn locate(program: &str) -> PathBuf {
    let given = PathBuf::from(program);
    if given.components().count() > 1 || on_path(program) {
        return given;
    }
    let exe = if cfg!(windows) && given.extension().is_none() {
        format!("{program}.exe")
    } else {
        program.to_owned()
    };
    let env = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(local) = env("LOCALAPPDATA") {
        let programs = local.join("Programs");
        // auch kürzere Ordnernamen: realesrgan-ncnn-vulkan → realesrgan
        let stem = program.split('-').next().unwrap_or(program);
        dirs.extend([programs.join(program), programs.join(stem)]);
    }
    if let Some(roaming) = env("APPDATA") {
        if let Ok(entries) = std::fs::read_dir(roaming.join("Python")) {
            dirs.extend(entries.flatten().map(|e| e.path().join("Scripts")));
        }
    }
    if let Some(home) = env("USERPROFILE").or_else(|| env("HOME")) {
        dirs.extend([
            home.join(".cargo").join("bin"),
            home.join(".local").join("bin"),
        ]);
    }
    dirs.into_iter()
        .map(|d| d.join(&exe))
        .find(|p| p.is_file())
        .unwrap_or(given)
}

fn on_path(program: &str) -> bool {
    let names: Vec<String> = if cfg!(windows) && Path::new(program).extension().is_none() {
        vec![
            format!("{program}.exe"),
            format!("{program}.cmd"),
            format!("{program}.bat"),
        ]
    } else {
        vec![program.to_owned()]
    };
    std::env::var_os("PATH").is_some_and(|path| {
        std::env::split_paths(&path).any(|d| names.iter().any(|n| d.join(n).is_file()))
    })
}

impl Job {
    /// Schreibt `input` in einen neuen Temp-Ordner und startet `tool` darauf.
    pub fn start(tool: &Tool, input: &Raster, scale: u32) -> anyhow::Result<Job> {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "pixelwerk-ai-{}-{}",
            std::process::id(),
            COUNT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir)?;
        let input_path = dir.join("input.png");
        let output = dir.join(format!("output.{}", tool.kind.output_extension()));
        write_png(input, &input_path)?;
        let words = fill(&tool.command, &input_path, &output, &dir, scale);
        let Some((program, args)) = words.split_first() else {
            let _ = std::fs::remove_dir_all(&dir);
            anyhow::bail!("the command of “{}” is empty", tool.name);
        };
        let mut cmd = Command::new(locate(program));
        cmd.args(args)
            .current_dir(&dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // kein Konsolenfenster aufpoppen lassen
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                let _ = std::fs::remove_dir_all(&dir);
                anyhow::bail!(
                    "could not start “{program}”: {err} – is it installed and on the PATH? (AI ▸ Tools… sets the command)"
                );
            }
        };
        let mut stderr = child.stderr.take();
        let child = Arc::new(Mutex::new(Some(child)));
        let (tx, done) = channel();
        let watched = child.clone();
        let out = output.clone();
        std::thread::spawn(move || {
            // Fehlerausgabe nebenher lesen, sonst kann ein volles Rohr das Werkzeug blockieren
            let reader = std::thread::spawn(move || {
                let mut text = String::new();
                if let Some(e) = stderr.as_mut() {
                    let _ = e.read_to_string(&mut text);
                }
                text
            });
            let status = loop {
                let mut guard = watched.lock().expect("Werkzeug");
                let Some(c) = guard.as_mut() else {
                    break None;
                };
                match c.try_wait() {
                    Ok(Some(s)) => break Some(s),
                    Ok(None) => {}
                    Err(_) => break None,
                }
                drop(guard);
                std::thread::sleep(Duration::from_millis(50));
            };
            let errors = reader.join().unwrap_or_default();
            let last: Vec<&str> = errors.lines().filter(|l| !l.trim().is_empty()).collect();
            let tail = last[last.len().saturating_sub(3)..].join(" · ");
            let result = match status {
                None => Err("cancelled".to_owned()),
                Some(s) if s.success() && out.exists() => Ok(out),
                Some(s) if s.success() => Err(format!(
                    "finished, but wrote no {} file{}",
                    out.extension()
                        .map_or_else(String::new, |e| e.to_string_lossy().to_uppercase()),
                    if tail.is_empty() {
                        String::new()
                    } else {
                        format!(": {tail}")
                    }
                )),
                Some(s) => Err(format!(
                    "failed ({s}){}",
                    if tail.is_empty() {
                        String::new()
                    } else {
                        format!(": {tail}")
                    }
                )),
            };
            let _ = tx.send(result);
        });
        Ok(Job {
            child,
            done,
            dir,
            started: Instant::now(),
            line: words.join(" "),
        })
    }

    /// Fertig? Dann der Pfad des Ergebnisses oder die Fehlermeldung.
    pub fn poll(&self) -> Option<Result<PathBuf, String>> {
        self.done.try_recv().ok()
    }

    /// Beendet das Werkzeug.
    pub fn cancel(&self) {
        if let Some(mut c) = self.child.lock().expect("Werkzeug").take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Die Flächen eines SVG als Pfade, nach Füllfarbe zusammengefasst (in der Reihenfolge, in der
/// die Farben zuerst vorkommen), auf `width` × `height` Pixel umgerechnet. Konturen und
/// Verläufe werden übergangen.
pub fn svg_shapes(
    data: &[u8],
    width: u32,
    height: u32,
) -> anyhow::Result<Vec<([f32; 4], Vec<SubPath>)>> {
    use resvg::usvg::{tiny_skia_path::PathSegment, Node, Paint, Transform, Tree};
    let tree = Tree::from_data(data, &resvg::usvg::Options::default())?;
    let size = tree.size();
    let fit = Transform::from_scale(
        width as f32 / size.width().max(1e-3),
        height as f32 / size.height().max(1e-3),
    );
    let mut shapes: Vec<([f32; 4], Vec<SubPath>)> = Vec::new();
    // in Dokumentreihenfolge: Kinder einer Gruppe vor den nachfolgenden Geschwistern
    let mut order: Vec<&resvg::usvg::Path> = Vec::new();
    fn walk<'a>(g: &'a resvg::usvg::Group, out: &mut Vec<&'a resvg::usvg::Path>) {
        for node in g.children() {
            match node {
                Node::Group(g) => walk(g, out),
                Node::Path(p) => out.push(p),
                _ => {}
            }
        }
    }
    walk(tree.root(), &mut order);
    for path in order {
        let Some(f) = path.fill() else { continue };
        let Paint::Color(c) = f.paint() else { continue };
        let color = [
            c.red as f32 / 255.0,
            c.green as f32 / 255.0,
            c.blue as f32 / 255.0,
            f.opacity().get(),
        ];
        let Some(data) = path
            .data()
            .clone()
            .transform(path.abs_transform().post_concat(fit))
        else {
            continue;
        };
        let mut subs: Vec<SubPath> = Vec::new();
        let mut cur: Option<SubPath> = None;
        let close = |sp: &mut SubPath| {
            // ein Endpunkt auf dem Anfang ist derselbe Anker
            if sp.anchors.len() > 1 {
                let (first, last) = (sp.anchors[0], sp.anchors[sp.anchors.len() - 1]);
                if crate::vector::dist(first.pos, last.pos) < 1e-3 {
                    sp.anchors[0].in_h = last.in_h;
                    sp.anchors.pop();
                }
            }
            sp.closed = true;
        };
        for seg in data.segments() {
            match seg {
                PathSegment::MoveTo(p) => {
                    if let Some(sp) = cur.take() {
                        subs.push(sp);
                    }
                    cur = Some(SubPath {
                        anchors: vec![Anchor::corner([p.x, p.y])],
                        closed: false,
                    });
                }
                PathSegment::LineTo(p) => {
                    if let Some(sp) = cur.as_mut() {
                        sp.anchors.push(Anchor::corner([p.x, p.y]));
                    }
                }
                PathSegment::QuadTo(q, p) => {
                    if let Some(sp) = cur.as_mut() {
                        let last = sp.anchors.last_mut().expect("Anfang gesetzt");
                        let p0 = last.pos;
                        last.out_h = [
                            p0[0] + (q.x - p0[0]) * 2.0 / 3.0,
                            p0[1] + (q.y - p0[1]) * 2.0 / 3.0,
                        ];
                        let mut a = Anchor::corner([p.x, p.y]);
                        a.in_h = [p.x + (q.x - p.x) * 2.0 / 3.0, p.y + (q.y - p.y) * 2.0 / 3.0];
                        sp.anchors.push(a);
                    }
                }
                PathSegment::CubicTo(c1, c2, p) => {
                    if let Some(sp) = cur.as_mut() {
                        sp.anchors.last_mut().expect("Anfang gesetzt").out_h = [c1.x, c1.y];
                        let mut a = Anchor::corner([p.x, p.y]);
                        a.in_h = [c2.x, c2.y];
                        sp.anchors.push(a);
                    }
                }
                PathSegment::Close => {
                    if let Some(mut sp) = cur.take() {
                        close(&mut sp);
                        subs.push(sp);
                    }
                }
            }
        }
        if let Some(sp) = cur.take() {
            subs.push(sp);
        }
        subs.retain(|s| s.anchors.len() >= 2);
        if subs.is_empty() {
            continue;
        }
        match shapes.iter_mut().find(|(k, _)| *k == color) {
            Some((_, list)) => list.extend(subs),
            None => shapes.push((color, subs)),
        }
    }
    Ok(shapes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_split_and_fill() {
        assert_eq!(
            split_command(r#"tool -i "a b.png"  'x y' C:\dir\z"#),
            vec!["tool", "-i", "a b.png", "x y", r"C:\dir\z"]
        );
        assert_eq!(split_command(r#"a "" b"#), vec!["a", "", "b"]);
        let words = fill(
            "up -i {input} -o {output} -s {scale}",
            Path::new("C:/t mp/in.png"),
            Path::new("C:/t mp/out.png"),
            Path::new("C:/t mp"),
            3,
        );
        assert_eq!(
            words,
            vec![
                "up",
                "-i",
                "C:/t mp/in.png",
                "-o",
                "C:/t mp/out.png",
                "-s",
                "3"
            ]
        );
    }

    #[test]
    fn presets_use_input_and_output() {
        for t in presets() {
            assert!(
                t.command.contains("{input}") && t.command.contains("{output}"),
                "{}",
                t.name
            );
        }
        let json = serde_json::to_string(&presets()).unwrap();
        let back: Vec<Tool> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, presets());
    }

    #[test]
    fn svg_becomes_paths_grouped_by_color() {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10" viewBox="0 0 20 10">
            <path d="M0 0 L10 0 L10 10 L0 10 Z" fill="#ff0000"/>
            <g transform="translate(10 0)"><path d="M0 0 C5 0 10 5 10 10 L0 10 Z" fill="#0000ff"/></g>
            <path d="M2 2 L4 2 L4 4 Z" fill="#ff0000"/>
        </svg>"##;
        // doppelt so groß wie die Zeichnung
        let shapes = svg_shapes(svg, 40, 20).unwrap();
        assert_eq!(shapes.len(), 2, "two colors");
        let (red, red_paths) = &shapes[0];
        assert_eq!(*red, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(red_paths.len(), 2);
        assert!(red_paths[0].closed);
        assert_eq!(red_paths[0].anchors.len(), 4, "closing point merged");
        assert_eq!(red_paths[0].anchors[2].pos, [20.0, 20.0], "scaled");
        let (_, blue) = &shapes[1];
        assert_eq!(
            blue[0].anchors[0].pos,
            [20.0, 0.0],
            "group transform applied"
        );
        assert_eq!(blue[0].anchors[0].out_h, [30.0, 0.0], "curve handle");
    }

    #[test]
    fn a_missing_program_reports_an_error() {
        let tool = Tool {
            name: "nope".into(),
            kind: Kind::Cutout,
            command: "pixelwerk-no-such-tool-xyz {input} {output}".into(),
        };
        let img = Raster::filled(4, 4, BitDepth::U8, [1.0; 4]);
        let err = Job::start(&tool, &img, 2).err().expect("cannot start");
        assert!(err.to_string().contains("could not start"), "{err}");
    }

    #[test]
    #[cfg(windows)]
    fn a_tool_runs_and_its_output_comes_back() {
        // „Werkzeug“: kopiert die Eingabe als Ausgabe
        let tool = Tool {
            name: "copy".into(),
            kind: Kind::Cutout,
            command: r#"cmd /C copy /Y {input} {output}"#.into(),
        };
        let img = Raster::filled(4, 3, BitDepth::U8, [0.2, 0.4, 0.6, 1.0]);
        let job = Job::start(&tool, &img, 2).unwrap();
        let t = Instant::now();
        let out = loop {
            if let Some(r) = job.poll() {
                break r.unwrap();
            }
            assert!(t.elapsed() < Duration::from_secs(20), "timeout");
            std::thread::sleep(Duration::from_millis(20));
        };
        let back = crate::export::load_image(&out).unwrap();
        assert_eq!(back.dimensions(), (4, 3));
        let dir = job.dir.clone();
        drop(job);
        assert!(!dir.exists(), "temp folder removed");
    }

    /// Alle Vorlagen mit den echten Werkzeugen (müssen installiert sein): `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn presets_run_with_installed_tools() {
        let img = Raster::from_fn(96, 64, BitDepth::U8, |x, y| {
            let inside = (x as f32 - 48.0).hypot(y as f32 - 32.0) < 20.0;
            if inside {
                [0.9, 0.3, 0.1, 1.0]
            } else {
                [0.1, 0.4, 0.8, 1.0]
            }
        });
        for tool in presets() {
            let job = Job::start(&tool, &img, 2).unwrap_or_else(|e| panic!("{}: {e}", tool.name));
            let result = loop {
                if let Some(r) = job.poll() {
                    break r;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            };
            let path = result.unwrap_or_else(|e| panic!("{}: {e}", tool.name));
            match tool.kind {
                Kind::Vectorize => {
                    let shapes = svg_shapes(&std::fs::read(&path).unwrap(), 96, 64).unwrap();
                    assert!(shapes.len() >= 2, "{}", tool.name);
                }
                _ => {
                    let out = image::open(&path).unwrap();
                    assert!(out.width() >= 96, "{}", tool.name);
                }
            }
            println!("{} ok", tool.name);
        }
    }
}
