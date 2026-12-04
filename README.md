# Pixelwerk

Plattformübergreifendes Bildbearbeitungstool in Rust (Windows, macOS, Linux) – mit Ebenen,
nicht-destruktiven Effekten und 8, 16 oder 32 Bit pro Kanal.

## Stack

| Bereich        | Crate              | Warum |
|----------------|--------------------|-------|
| GUI            | `eframe` / `egui`  | Pure Rust, läuft nativ auf allen drei Plattformen, GPU-beschleunigt |
| Bilder         | `image`            | PNG, JPEG, WebP, BMP, GIF, TIFF, ICO, OpenEXR, HDR + Basisoperationen |
| Parallel       | `rayon`            | Pixelschleifen auf mehreren Kernen |
| Projekte       | `zip`, `serde_json`| `.pixelwerk`-Datei |
| Datei-Dialoge  | `rfd`              | Native Öffnen/Speichern-Dialoge pro Betriebssystem |
| Zwischenablage | `arboard`          | Bilder mit anderen Programmen austauschen |
| Formate        | `psd`, `resvg`, `icns`, `pcx`, `jxl-oxide` | Photoshop mit Ebenen, SVG, macOS-Icons, PCX, JPEG XL |
| Priorität      | `thread-priority`  | Render-Threads mit niedriger Priorität |

## Bauen & Starten

Rust installieren: <https://rustup.rs>

```sh
cargo run                         # Debug
cargo run -- bild.png             # direkt ein Bild öffnen
cargo run -- projekt.pixelwerk    # oder ein Projekt
cargo run --release               # schnell
cargo test
```

**Linux** braucht zusätzlich ein paar Systembibliotheken, z. B. unter Debian/Ubuntu:

```sh
sudo apt install libxkbcommon-dev libwayland-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev libgl1-mesa-dev
```

## Projektstruktur

```
src/
├── main.rs          Einstiegspunkt, Fenster-Setup
├── app.rs           Menüs, Werkzeuge, Ebenenpanel, Statusleiste, Dialoge, Shortcuts
├── app/             frame.rs (Transformieren, Freistellen, Größen-Dialoge),
│                    clipboard.rs (Zwischenablage), search.rs (Schnellsuche),
│                    shortcuts.rs (Tastenkürzel, shortcuts.txt), tabs.rs (Tabs),
│                    unsaved.rs (Nachfrage bei Änderungen), svg.rs (SVG-Größe),
│                    ai.rs (Menü AI: Dialoge, Ergebnisse einfügen)
├── ai.rs            Externe KI-Werkzeuge: Befehle, Vorlagen, Ausführen, SVG → Pfade
├── canvas.rs        Bildanzeige als Textur, Zoom/Pan, Maus → Bildkoordinaten
├── document.rs      Geöffnetes Projekt: Ebenen, Auswahl, Undo-Logik
├── layers.rs        Ebenenbaum: Gruppen, Container, verschieben, löschen, duplizieren
├── mask.rs          Ebenenmasken: Graustufen-Map, Dichte, weiche Kante
├── selection.rs     Auswahl: Formen, Zauberstab, verrechnen, verändern, Ameisenlinie
├── vector.rs        Vektorebenen: Bezier-Pfade, teilen, füllen, Kontur, Auswahl → Pfad
├── text.rs          Textebenen: Systemschriften, Satz über resvg, Lage als Matrix
├── geometry.rs      Leinwand-/Bildgröße, Freistellen, Ebenen verschieben/skalieren/drehen
├── curves.rs        Gradationskurven (monotoner Spline) und Farbverläufe als Werte
├── editors.rs       Kurven- und Verlaufseditor für die Ebenen-Einstellungen
├── render.rs        Renderer mit Cache + Hintergrund-Thread, Leistungseinstellungen
├── blend.rs         Blendmodi, Übereinanderlegen
├── params.rs        Deklarative Einstellungen → Oberfläche, Speichern, Cache-Schlüssel
├── effects/         Effekte (Trait `Effect`) und Leinwand-Transformationen: color.rs,
│                    filters.rs, grading.rs (Vibrance … LAB, OCIO), normals.rs, optics.rs,
│                    light.rs (Glow, Light Leaks/Rays/Streaks, Drop Shadow), reduce.rs
│                    (Dither, Reduce Colors, Palette From Image, Fill Areas), minmax.rs,
│                    depth.rs (Z-Map), warp.rs (Displace, Kaleidoscope, Polar, Sphere
│                    Transform, Turbulence, Twist; gemeinsamer Abtaster mit Randarten),
│                    tile.rs (Grid, Shift, Tiling, Transform), keys.rs (Luma/Color/Find
│                    Key mit Bildanalyse), glitch.rs (Pixelsort, Pixelstretch, Pixelbleed,
│                    Bleed, Datamosh, Block-Glitch, Bitcrush, RGB-Distort, Slice shift,
│                    Slitscan), pixels.rs (Pixel-Helfer)
├── generators.rs    Generatoren (Trait `Generator`): Farbfläche, Verlauf, Muster, Zellen;
├── generators/      bands.rs, patterns.rs (Color Pattern, Geometric), shape.rs,
│                    noise_field.rs (Noise), sky.rs
├── noise.rs         Perlin-, Wert-, Worley-, Voronoi- und weißes Rauschen (aus GlitchR)
├── raster.rs        Pixelpuffer in 8/16/32 Bit, Umrechnung, Dithering, Anzeige
├── history.rs       Undo/Redo mit Speicherbudget, Kachel-Diffs
├── project.rs       Projektdatei .pixelwerk
├── export.rs        Bilder laden, Ergebnis exportieren (alle Formate, Bit-Tiefe, Qualität)
├── formats.rs       Sonderformate: PSD lesen (Ebenen), SVG, ICNS, PCX, JPEG XL
├── psd_write.rs     PSD mit Ebenen, Gruppen und Masken schreiben
├── rng.rs           Reproduzierbarer Zufall (Rauschen, Körnung)
└── tools/           Werkzeuge (Trait `Tool`): Verschieben, Freistellen, Pinsel, Radierer,
                     Füllen (mit Toleranz), Pipette, Rechteck, Ellipse, Lasso, Zauberstab,
                     Zeichenstift, Pfadauswahl, Text
```

Alles außer `app.rs`, `app/`, `canvas.rs` und `editors.rs` hängt nicht von der GUI ab und ist mit Unit-Tests abgedeckt.

## Ebenen

Der Stapel besteht aus **Bildebenen**, **Generator-Ebenen** und **Effekt-Ebenen**. Jede Ebene hat
Sichtbarkeit, Deckkraft und Blendmodus (Normal, Multiplizieren, Negativ multiplizieren,
Ineinanderkopieren, Abdunkeln, Aufhellen, Addieren, Differenz).

- Eine Bild- oder Generator-Ebene beginnt eine **Gruppe**: Effekte darüber (eingerückt) wirken nur
  auf sie. Das Ergebnis wird dann auf die Ebenen darunter gelegt.
- Eine **Einstellungsebene** (+ Einstellung, oder der Schalter „Einstellungsebene“) wirkt auf alles
  darunter, wie in Photoshop. Effekte direkt darüber verfeinern sie.
- Verschieben, Duplizieren und Löschen einer Gruppenebene nimmt ihre Effekte mit; Effekte bewegen
  sich innerhalb ihrer Gruppe.
- **Container** (+ Container, oder Strg+G für die gewählte Ebene) enthalten eigene Ebenen mit
  **eigener Bit-Tiefe** – oder der darüber, dann sind sie eine normale Ebenengruppe. Sie werden für
  sich gerendert (Einstellungsebenen darin wirken nur innerhalb) und am Ausgang umgerechnet:
  von 32 Bit nach 8/16 Bit mit **Exposure und Profil** (sRGB, Reinhard, ACES, AgX, Linear).
  Typisch: Leinwand in 16 Bit, darin ein 32-Bit-Container für ein Rendering samt HDR-Einstellungen.
  Was sich im Container nicht ändert, bleibt im Cache – Malen darüber rechnet ihn nicht neu.
  Neue Ebenen kommen in den Container, wenn er gewählt ist. Hoch/Runter (Strg+Bild↑/↓) schiebt eine Ebene samt Effekten in einen Container
  daneben hinein bzw. am Rand wieder heraus. Strg+Shift+G löst einen Container auf. Effekte über einem Container wirken auf sein
  Ergebnis.
- Rauschen und Körnung sehen bei jedem Rendern gleich aus; der Regler **Variation** gibt ein
  anderes Muster mit demselben Charakter.
- **Strg+J** dupliziert die Ebene; mit Auswahl nur den ausgewählten Teil, als neue Pixelebene
  darüber (Deckkraft und Blendmodus bleiben).
- Pinsel, Radierer und Füllen malen in die gewählte Bildebene; die Pipette nimmt die Farbe aus dem
  sichtbaren Gesamtbild.
- Weitere Bilder kommen per Strg+I, „+ Bild…“ oder Drag & Drop als Ebene dazu (zentriert,
  in die Bit-Tiefe der Leinwand umgerechnet).
- „Ebene → Auf eine Ebene reduzieren“ ersetzt den Stapel durch das Ergebnis.
- **Drag & Drop im Ebenenpanel:** Ebene am Namen greifen und auf eine andere Zeile ziehen – eine
  Linie zeigt, ob sie darüber oder darunter landet, ein Rahmen, dass sie in einen Container
  kommt. Gruppenebenen nehmen ihre Effekte mit und landen nie mitten in einer anderen Gruppe;
  ein einzelner Effekt wandert zur Gruppe darunter. Auf die Überschrift „Passes“ gezogen wird
  eine Bild- oder Vektorebene zum Pass, Passes lassen sich ebenso zurückziehen.

**Rendern** läuft im Hintergrund, die Oberfläche bleibt bedienbar. Jeder Schritt wird zwischengespeichert
und nur neu berechnet, wenn sich seine Eingaben oder Einstellungen ändern: Deckkraft oder Modus ändern
rechnet den Effekt selbst nicht neu, Änderungen oben im Stapel lassen die Gruppen darunter in Ruhe.

Beim **Malen** rechnet der Renderer nur das geänderte Rechteck neu – durch alle Effekte und Ebenen
darüber (Weichzeichnen mit entsprechendem Rand); auch Anzeige und GPU-Textur werden nur dort
aktualisiert. Effekte bekommen dafür `origin` (Position des Ausschnitts) und melden mit `margin`,
wie weit sie um ein Pixel herum lesen.

Generator-Ebenen kann man nicht bemalen (Cursor zeigt das); ein Klick bietet an, sie in eine
Pixelebene umzuwandeln (auch: Layer → Convert to pixel layer).

**Settings → Performance…**: wie viele Kerne rendern (Standard: drei Viertel) und ob mit niedriger
Priorität (Standard: an), damit Musik, Videos und der Browser nicht ruckeln.
**Settings → Interface brightness**: Helligkeit der Oberfläche (Standard: dunkelgrau).
Einstellungen, View Transform und Fensterzustand bleiben über einen Neustart erhalten.

Die Oberfläche ist auf Englisch; Code-Kommentare und diese Datei sind (noch) Deutsch.

## Masken und Auswahl

Wie in Photoshop sind Maske und Auswahl zwei verschiedene Dinge.

**Ebenenmaske:** Jede Ebene kann eine Maske haben – Bild-, Generator-, Effekt- und
Einstellungsebenen und Container. Sie ist eine Graustufen-Map, die man selbst malt:
weiß = die Ebene wirkt, schwarz = man sieht, was darunter liegt, grau dazwischen.

- **Anlegen:** Knopf **◑ Mask** im Ebenenpanel (oder Layer ▸ Add mask) – mit aktiver Auswahl
  wird sie sofort zur Maske, sonst entsteht eine weiße. Im Maskenbereich zusätzlich
  „Reveal all“ (weiß) oder „Hide all“ (schwarz); mit aktiver Auswahl
  „Reveal selection“ / „Hide selection“ – die Auswahl wird zur Maske. Neue Generatoren und
  Effekte bekommen eine aktive Auswahl automatisch als Maske.
- **Malen:** das ◑ neben der Ebene anklicken (oder „Paint on: Mask“). Pinsel und Füllen malen
  die Vordergrundfarbe als Grau, der Radierer die Hintergrundfarbe. **D** setzt
  Schwarz/Weiß, **X** tauscht. Die **rote Anzeige** (\) zeigt, was verborgen ist.
- **Einstellungen:** **Dichte** (wie stark Schwarz verbirgt) und **weiche Kante** – beides
  nicht-destruktiv. Dazu **Invert**, **Select** (Maske als Auswahl laden), **Apply** (bei
  Bildebenen: Verborgenes wird transparent), Kopieren/Einfügen, Löschen.
- Am ◑: **Strg+Klick** lädt die Maske als Auswahl, **Shift+Klick** schaltet sie an/aus.

**Auswahl:** gehört zum Bild, nicht zu einer Ebene, und wird als Ameisenlinie angezeigt.

- **Rechteck (M)**, **Ellipse (O)**, **Lasso (L)**, **Zauberstab (W)** (Toleranz,
  zusammenhängend, aus dem sichtbaren Bild), jeweils mit weicher Kante. Im Werkzeugpanel
  New / Add / Subtract / Intersect, oder beim Ziehen **Shift** / **Alt** / **Shift+Alt**.
  Klicken ohne Ziehen hebt die Auswahl auf.
- **Select-Menü:** Alles (Strg+A), Aufheben (Strg+D), Umkehren (Strg+Shift+I), Verändern
  (Erweitern, Verkleinern, Glätten, weiche Kante), aus Ebenenmaske laden, **aus der Transparenz
  der Ebene** (auch Knopf „Select pixels“ oder Strg+Klick auf den Ebenennamen; Shift fügt
  hinzu, Alt zieht ab).
- Pinsel, Radierer und Füllen wirken **nur in der Auswahl**. **Entf** löscht die
  ausgewählten Pixel (ohne Auswahl: die Ebene), **Alt+Rücktaste** / **Strg+Rücktaste** füllen
  sie mit Vorder- / Hintergrundfarbe.
- Auswahl und Masken sind Teil von Undo und Drehen/Spiegeln; Masken werden im Projekt (als PNG)
  gespeichert, die Auswahl nicht. Malen auf einer Maske rechnet nur den geänderten Bereich neu.

## Vektorebenen und Passes

**Vektorebenen** enthalten Bezier-Pfade mit Füllung und Kontur (wie Formebenen in Photoshop).
„+ Vector layer“ legt eine leere an; der **Zeichenstift (P)** legt auch selbst eine an, wenn
keine gewählt ist.

- **Zeichenstift (P):** Klick = Eckpunkt, Ziehen = Kurvenpunkt mit Griffen (Alt: nur der Griff
  nach vorne). Klick auf den ersten Punkt schließt den Pfad, Enter/Esc beendet ihn offen,
  Rücktaste nimmt den letzten Punkt zurück. Klick auf eine vorhandene Kurve fügt einen Punkt ein.
- **Pfadauswahl (A):** Punkte und Griffe ziehen (der Gegengriff dreht mit, Alt: nicht), eine
  Kurve ziehen verschiebt den ganzen Teilpfad. Alt+Klick auf einen Punkt macht ihn eckig,
  Alt+Ziehen zieht neue Griffe heraus, Entf löscht den gewählten Punkt.
- **Make selection** (Strg+Enter, auch Select ▸ From vector paths): Auswahl aus den Pfaden,
  Shift fügt hinzu, Alt zieht ab. Innere Pfade sind Löcher.
- **Fill** (an/aus, Farbe) und **Stroke** (Breite in Pixeln, Farbe) in den Ebenen-Einstellungen.
  Die Kontur liegt mittig auf dem Pfad, hat runde Ecken und Enden und bleibt live änderbar.
  Offene Pfade bekommen nur eine Kontur – so entstehen Linien (Fill aus).
- **Select ▸ To vector layer:** Der Umriss der Auswahl wird zu Pfaden in einer neuen Vektorebene
  (gerade Strecken, Ecken liegen auf den Pixelkanten, Löcher bleiben Löcher). Danach mit der
  Pfadauswahl bearbeiten, mit einer Kontur nachziehen oder wieder eine Auswahl daraus machen.
- „Convert to pixel layer“ rastert die Pfade; Pfade drehen und spiegeln sich mit dem Bild.

**Passes** liegen in einem eigenen Bereich unter den Ebenen: Bild-, Vektor- und Generatorebenen,
die nicht im Bild erscheinen. Generatoren bleiben dort einstellbar – sie werden wie überall live
gerendert und zwischengespeichert, eine Pixelkopie ist nicht nötig. „⏷ To passes“ / „⏶ To layers“ verschieben sie. Ist ein Pass gewählt, zeigt
die Leinwand nur ihn – man kann darauf malen bzw. Pfade bearbeiten. Eine neue Pixel- oder
Vektorebene bei gewähltem Pass landet ebenfalls in den Passes.

Eine **Maske kann auf einen Pass verlinken** (Mask ▸ Source): Dann liefert ein Kanal des Passes
(Red, Green, Blue, Luma oder Alpha) die Werte, Änderungen am Pass wirken sofort. Die eigene Map
bleibt erhalten und gilt wieder, sobald der Link aufgehoben wird.

**Pixel in eine Maske kopieren:** Strg+C kopiert die gewählte Ebene (mit Auswahl nur den
ausgewählten Teil; beim Malen auf die Maske deren Map). Strg+V fügt beim Malen auf eine Maske
in die Maske ein – bei farbigen Pixeln fragt Pixelwerk, ob Red, Green, Blue oder Luma die Maske
wird. Sonst fügt Strg+V eine neue Pixelebene ein.

## Text

**Textebenen** bleiben bearbeitbar. Das **Text-Werkzeug (T)**: Klick auf die Leinwand legt eine
neue Textebene in der Vordergrundfarbe an, das Textfeld im Eigenschaftenpanel hat sofort den
Fokus – tippen, Enter macht eine neue Zeile. In einen Text klicken und ziehen verschiebt ihn
(der Rahmen zeigt, wo er liegt). Auch: „+ Text layer“ im Menü der Ebenen oder die Schnellsuche.

- **Einstellungen:** Schrift (alle Systemschriften, beim Start im Hintergrund geladen), Größe,
  Farbe, fett, kursiv, links/zentriert/rechts, Zeilen- und Zeichenabstand.
- **Verschieben / Transformieren (V)** skaliert und dreht Text verlustfrei – er bleibt Text.
- Gesetzt wird über resvg (Schriftsatz mit rustybuzz, Kantenglättung mit tiny-skia), die Farbe
  kommt in voller Bit-Tiefe darauf. „Convert to pixel layer“ macht Pixel daraus; Malen auf einer
  Textebene bietet das ebenfalls an. Im Projekt steht der Schriftname – fehlt die Schrift auf
  einem anderen Rechner, springt die serifenlose Standardschrift ein. PSD-Export: als Pixel.

## KI-Werkzeuge (lokal)

Menü **AI** (und Schnellsuche): **Remove background**, **Upscale**, **Vectorize**. Pixelwerk
rechnet nicht selbst mit Modellen, sondern startet lokale Programme – ohne Cloud, mit jedem
Modell, das ein Kommandozeilenwerkzeug hat:

- **Ablauf:** Die gewählte Ebene (oder das sichtbare Bild) geht als PNG in einen Temp-Ordner, das
  Programm läuft im Hintergrund (Fenster unten rechts mit Abbrechen), das Ergebnis kommt zurück;
  der Temp-Ordner wird danach gelöscht. Wechselt man den Tab, wartet das Ergebnis, bis man
  zurückkommt.
- **Remove background:** Das Ergebnis (PNG mit Transparenz) wird die **Maske** der Ebene –
  zerstörungsfrei, mit dem Pinsel nachbesserbar – oder eine neue Ebene.
- **Upscale:** Das Ergebnis öffnet sich als **neues Bild** im eigenen Tab. Faktor ×2/×3/×4 füllt
  `{scale}`; Werkzeuge mit festem Faktor ignorieren ihn.
- **Vectorize:** Das SVG wird zu **bearbeitbaren Vektorebenen**, eine pro Farbe, in einem
  Container (Kurven bleiben Kurven). Bei mehr als 256 Farben oder auf Wunsch als Bildebene.
- **AI ▸ Tools…:** Name, Art und Befehl jedes Werkzeugs; Platzhalter `{input}`, `{output}`
  (PNG, beim Vektorisieren SVG), `{scale}`, `{dir}`. Anführungszeichen halten Leerzeichen
  zusammen, eine Shell ist nicht beteiligt. Gespeichert in `ai_tools.json` im
  Einstellungsordner. Vorlagen:
  - `rembg i -m u2net {input} {output}` (auch mit `-m birefnet-general`) – `pip install "rembg[cli]"`;
    das Modell steht fest im Befehl, weil rembgs Standard (BRIA RMBG) nur nicht-kommerziell
    genutzt werden darf; U²-Net und BiRefNet sind frei nutzbar
  - `realesrgan-ncnn-vulkan -i {input} -o {output} -n realesrgan-x4plus -s 4` (Fotos) bzw.
    `-n realesr-animevideov3 -s {scale}` (Zeichnungen) – läuft über Vulkan auf jeder GPU;
    Release von xinntao/Real-ESRGAN nach `%LOCALAPPDATA%\Programs\realesrgan` entpacken
  - `vtracer --input {input} --output {output} --hierarchical cutout` – „cutout“ liefert
    Flächen ohne Überlappung, die sich sauber nach Farben in Ebenen teilen lassen; Windows-Release
    von visioncortex/vtracer nach `%LOCALAPPDATA%\Programs\vtracer` entpacken (das Crate hat
    kein Kommandozeilenprogramm mehr)
- **Wo Programme gefunden werden:** auf dem PATH, sonst in `%LOCALAPPDATA%\Programs\<name>` (auch
  der Teil vor dem ersten Bindestrich, z. B. `realesrgan`), im Scripts-Ordner von
  `pip install --user` und in `~/.cargo/bin`; anderswo den vollen Pfad in den Befehl schreiben.
  `cargo test -- --ignored` startet alle Vorlagen einmal mit den installierten Werkzeugen.
- **Eigene Werkzeuge:** jedes Programm, das eine Datei liest und eine schreibt – z. B. ein
  Python-Skript mit einem eigenen Modell oder ein ComfyUI-Workflow über die Kommandozeile.

## Transformieren, Größe, Freistellen

- **Verschieben / Transformieren (V):** Um die gewählte Ebene liegt ein Rahmen. Innen ziehen
  verschiebt (sofort übernommen, um ganze Pixel – verlustfrei). Ein Griff skaliert (Shift:
  Seitenverhältnis halten), der runde Griff über der oberen Kante oder außerhalb ziehen
  dreht (Shift: 15°-Schritte); dann läuft eine
  **freie Transformation**, die immer vom Original rechnet: Enter übernimmt, Esc verwirft.
  **Strg+T** startet sie direkt. Im Werkzeugpanel: X/Y, Breite/Höhe in %, Winkel, Spiegeln.
- Gilt für Bild-, Vektor- und Textebenen (Pfade und Text bleiben scharf) und – bei „Paint on: Mask“ – für die
  Maske. **Mit Auswahl** bewegt sich nur der ausgewählte Teil, die Auswahl wandert mit.
- Bildebenen sind so groß wie die Leinwand: Was nach dem Übernehmen außerhalb liegt, ist weg.
- **Freistellen (C):** Rechteck aufziehen, mit den Griffen anpassen, Enter stellt frei.
  Auch: Image ▸ Crop to selection.
- **Image ▸ Image size…** skaliert alles (Ebenen, Masken, Auswahl, Pfade), mit Prozentangabe
  und festem Seitenverhältnis. **Image ▸ Canvas size…** ändert die Leinwand mit Anker; neue
  Fläche ist transparent, in Masken weiß.

## Zwischenablage, Schnellsuche, Kurven und Verläufe

- **Strg+C** kopiert die gewählte Ebene (mit Auswahl nur das Rechteck darum), auch in die
  Zwischenablage des Systems. **Strg+V** fügt an derselben Stelle wieder ein – oder ein Bild
  aus einem anderen Programm (zentriert). Intern bleibt die volle Bit-Tiefe erhalten.
- **Schnellsuche (Strg+F):** Befehle, Werkzeuge, Effekte und Generatoren tippen, mit ↑/↓
  wählen, Enter führt aus.
- **Tastenkürzel** lassen sich für jeden Befehl der Schnellsuche vergeben (auch für jeden Effekt,
  Generator und jedes Werkzeug): **Settings ▸ Keyboard shortcuts…** – Kürzel anklicken, neue
  Tasten drücken; „+“ fügt ein weiteres hinzu, Doppelbelegungen sind markiert. Gespeichert wird in
  `shortcuts.txt` im Einstellungsordner (Windows: `%APPDATA%\Pixelwerk\data`), eine Zeile pro
  Befehl (`file.save = Ctrl+S`, mehrere mit Komma, leer = keins; Effekte heißen nach ihrer festen
  Id, z. B. `effect.twist` und `adjustment.twist`). Die Datei lässt sich auch von
  Hand bearbeiten und mit „Reload file“ neu einlesen.
- **Curves** (Effekt/Einstellungsebene): Kurven für RGB, Rot, Grün und Blau. Klick setzt einen
  Punkt, Ziehen verschiebt, Doppelklick oder aus dem Feld ziehen löscht.
- **Verlauf (Generator „Gradient“):** linear oder radial, Start- und Endpunkt zieht man mit dem
  Verschieben-Werkzeug (V) direkt auf der Leinwand (Shift: 45°-Schritte) oder stellt sie in
  Prozent der Leinwand ein. **Repeat:** None (Endfarbe bleibt), Repeat (beginnt neu), Mirror
  (läuft hin und zurück).
- **Pattern** (Generator): Schachbrett, Streifen, Punkte oder Gitter in zwei Farben (Schwarz/
  Weiß), mit Größe, Breite und Winkel; kantenglatt.
- **Cells** (Generator): Zellmuster – Abstand zum Zellpunkt, Kanten zwischen den Zellen oder ein
  Grau pro Zelle; Größe, Unregelmäßigkeit, Kantenbreite und Variation.

**Generatoren aus GlitchR** (statt „Reroll“ gibt es überall den Regler **Variation**; die
Zeit-Animation von GlitchR gibt es in Pixelwerk nicht):

- **Color Bands:** eine Form (linear, gespiegelt, radial, Winkel, Raute, Quadrat, Spirale) läuft
  mehrmals durch einen Verlauf – weich, in harten Stufen oder hart an den Farbstopps; Wellen und
  Turbulenz biegen die Bänder.
- **Color Pattern:** geometrische Muster (Streifen, Schachbrett, Sechsecke, Ringe, Truchet …) als
  Verlauf, je Band oder schwarz/weiß.
- **Geometric:** Op-Art aus Bändern und Linien, schwarz/weiß oder als Verlauf.
- **Shape:** Linie, Dreieck, Vieleck, Stern, Kreis oder Ring als Distanzfeld – Größe, Streckung,
  Drehung, runde Ecken, weiche Kante; Füllung Farbe oder Verlauf (linear, radial, Winkel, vom
  Rand) mit Wiederholungen, Kontur, Hintergrund (auch transparent).
- **Noise** (ersetzt das alte Rauschen): Perlin, fraktal, Grate, Zellen (Worley), Wert-, weißes
  Rauschen oder Voronoi in eine Richtung; Größe, Streckung, Detail und Kontrast wechseln von
  einem Start- zu einem Endwert; zwei Farben.
- **Sky:** Himmel durch eine Kamera, als 360°-Panorama oder Fischauge – Verlauf, Preetham oder
  physikalisch (Nishita: Luft, Staub, Ozon, Höhe); Sonne, flache oder aufgetürmte Wolken mit
  Drift, Blitze, Sterne; darunter Boden, spiegelndes Wasser oder Himmel; Belichtung und
  filmisches Tone-Mapping. Statt der Zeit gibt es „Cloud drift“; das Flackern der Blitze (nur
  mit Animation sinnvoll) fehlt.
- **Verlaufseditor** im Generator „Gradient“ und im Effekt **Ramp** (Helligkeit →
  Verlaufsfarbe): Klick in den Balken setzt einen Stopp, Stopps ziehen, nach unten wegziehen
  löscht; Farbe, Position und Umkehren darunter. Beide starten mit Schwarz → Weiß.

## Effekte

Jeder Effekt geht als Effektebene (wirkt auf die Ebene darunter) oder als Einstellungsebene
(wirkt auf alles darunter), auch über die Schnellsuche. Effekte und Generatoren stehen in den
Menüs alphabetisch.

- **Farbe:** Lighting (Belichtung, Kontrast, Lichter, Mitteltöne, Tiefen, Weiß, Schwarz – wie in
  Lightroom), Brightness / Contrast, Levels, Curves, Exposure (in linearem Licht, für 32 Bit),
  Hue / Saturation (auch mit HDR-Werten), **Ramp** (Verlauf nach Helligkeit, Durchschnitt,
  hellstem/dunkelstem Kanal, Sättigung, Farbton oder einem Kanal; Mischmodi, Wiederholungen
  gespiegelt oder mit Sprüngen, Verschieben, Umkehren, Stärke; Standard Schwarz → Weiß),
  Threshold, Posterize, Tint, Grayscale, Invert.
- **Vibrance:** hebt blasse Farben stärker an als kräftige; dazu normale Sättigung.
- **Channel Mixer:** jeder Ausgabekanal aus Rot, Grün und Blau (−200…200 %) plus Konstante;
  Monochrome für Schwarzweiß-Mischungen.
- **LUT:** `.cube`-Datei (3D trilinear oder 1D, mit `DOMAIN_MIN/MAX`) wählen; Werte als
  Anzeige (sRGB, die meisten LUTs) oder linear; Stärke. Im Projekt steht der Pfad – fehlt die
  Datei, bleibt das Bild unverändert und der Name wird markiert.
- **Duo Tone / Tri Tone:** Helligkeit → zwei bzw. drei Farben (Tiefen, Mitten, Lichter), Balance
  und Stärke; Start Schwarz → (Grau →) Weiß.
- **OCIO:** Umrechnung zwischen den Farbräumen der ACES-Config: ACES2065-1, ACEScg, ACEScct,
  Linear Rec.709/sRGB, sRGB, Rec.1886 Rec.709, Linear Rec.2020, Rec.1886 Rec.2020, Linear
  P3-D65, Display P3, ARRI LogC3 (EI800), Sony S-Log3/S-Gamut3.Cine; Belichtung dazwischen.
  Gerechnet wird mit den gespeicherten Werten (8/16 Bit sRGB-kodiert, 32 Bit linear), ohne
  Tone-Mapping. `.ocio`-Configs laden geht noch nicht (bräuchte die OpenColorIO-Bibliothek).
- **LAB Colors** (aus GlitchR): L, a und b verschieben und verstärken, Helligkeit umkehren,
  Chroma und Farbton (LCh), Kanäle tauschen, in Stufen schneiden, außerhalb des Farbraums
  abschneiden oder überlaufen lassen.
- **Blur:** Gauss, Box, Direction, Radial (Zoom) und Spin um eine Mitte, Lens (Bokeh-Scheibe);
  wahlweise nur Rot, Grün, Blau, Alpha, nur die Helligkeit oder nur die Farbe.
- **Sharpen:** Sharpen (direkte Nachbarn) und Unsharp Mask (Radius, Schwelle); RGB oder nur
  Helligkeit; negative Stärke weicht auf. Klarheit gibt es in Structure.
- **Structure:** Structure (feine Details), Clarity (größere Formen, Mitteltöne) und Dehaze
  (Dunst entfernen oder hinzufügen).
- **Optics:** Linsenfehler um eine optische Mitte – Bulge (Tonne/Kissen, optional bildfüllend),
  chromatische Aberration rot/cyan oder **spektral**, Unschärfe zum Rand, Vignette (Stärke,
  Größe, Weichheit).
- **Grain:** Filmkorn wie in GlitchR – Menge, Korngröße, weich oder kantig, feinere Körner
  dazwischen, grau oder farbig, am stärksten in den Mitteltönen (wie Film), gleichmäßig, in den
  Tiefen oder in den Lichtern; Variation für ein anderes Muster.
- **Curves:** die RGB-Kurve wirkt auf die Farben oder nur auf die Helligkeit; Stärke.
- **Aus GlitchR** (Zufall über den Regler **Variation**):
  **Glow** (Lichter strahlen, optional mit Streifen), **Light Streaks** (Sternfilter-Strahlen),
  **Light Rays** (Lichtstrahlen von einem Punkt), **Light Leaks** (warme Lichteinfälle am Rand),
  **Drop Shadow** (Schatten aus Transparenz oder dunklen Teilen); **Dither** (14 Verfahren, u. a.
  Bayer, Blue Noise, Floyd–Steinberg, Atkinson; feste oder eigene Paletten), **Reduce Colors**,
  **Palette From Image** (Palette aus einer Bilddatei auf das Bild übertragen), **Fill Areas**
  (Flächen gleicher Farbe füllen, mit Ausschnitt und Kantenglättung), **Minimum / Maximum**
  (Erodieren, Dilatieren, Öffnen, Schließen in verschiedenen Formen) und **Z-Map** (Tiefenkarte
  aus Schärfe, Lage, Helligkeit, Sättigung und Mitte geschätzt, kantentreu geglättet). Effekte,
  die das ganze Bild auswerten, rechnen bei Änderungen das ganze Bild neu. Text- und
  Byte-Paletten aus GlitchRs Palette Transfer fehlen.
- **Verzerren und Kacheln** (aus GlitchR): **Displace** (Pixel entlang Rauschen verschieben –
  Perlin, fraktal, Grate, Zellen, Wert- oder weißes Rauschen; die Maske steuert die Stärke),
  **Kaleidoscope** (Faltungen, auch ineinander), **Polar coordinates** (rechteckig ↔ polar,
  kleiner Planet, Tunnel; Wiederholen, Spirale, Naht verstecken), **Sphere transform** (Blick in
  eine Kuppel: Linien laufen in Zenit/Nadir zusammen, Zug zu Streifen), **Turbulence** (Farben
  fließen wie Marmorierung, im ganzen Bild oder in einem Schwellenbereich, mit Filmfarben),
  **Twist** (Wirbel mit Profilen und Ringen), **Grid** (Kopien in Spalten und Zeilen – Lücken,
  versetzt wie Ziegel, gespiegelt, gedreht), **Shift** (Verschieben mit Wiederholung,
  Spiegeln), **Tiling** (Kacheln, nahtlos oder stochastisch gemischt, Helligkeit/Farbe
  ausgleichen) und **Transform** (Verschieben, Skalieren, Scheren, Drehen, Spiegeln um eine
  Mitte). Am Rand wählbar: transparent, wiederholen, spiegeln oder Kante strecken; mehrere
  Abtastpunkte je Pixel glätten enge Windungen. Mitten werden über Regler gesetzt (keine
  Griffe auf der Leinwand), Bewegungsunschärfe aus der Animation fehlt.
- **Keys** (aus GlitchR) machen Teile des Bildes transparent: **Luma Key** (dunkle oder helle
  Teile, Schwelle und Weichheit), **Color Key** (eine Farbe wie beim Green Screen – Toleranz,
  Weichheit, Gewicht der Helligkeit, Spill-Unterdrückung) und **Find Key** (behält, was eine
  einfache Bildanalyse findet: Motiv, Hintergrund, Himmel oder Nahes nach der Z-Map; kein
  gelerntes Modell). Alle drei: Kante weichzeichnen, Choke (Kante hinein/heraus), umkehren,
  Matte zeigen. Find Key zeigt nur die Einstellungen der gewählten Art und rechnet die Analyse
  nicht neu, solange sich nur die Matte-Einstellungen ändern.
- **Glitch** (aus GlitchR): **Pixelsort** (Läufe zwischen zwei Helligkeitsschwellen sortieren –
  nach Helligkeit, Farbton, Sättigung oder Kanal, in jedem Winkel, mit Überhang in leere
  Flächen), **Pixelstretch** (Pixel eines Schwellenbereichs dehnen – überdeckend oder schiebend),
  **Pixelbleed** (Pixel laufen in Streifen aus und gehen in eine Zielfarbe über), **Bleed** (Blut
  sammelt sich an den Unterkanten von Formen und tropft ab, mit Glanz; „Progress“ steuert, wie
  weit), **Datamosh** (Makroblöcke werden wie in einem Video ohne Schlüsselbilder mitgezogen),
  **Block-Glitch** (Rechtecke verschieben, Kanäle tauschen, invertieren, verschmieren, vergröbern,
  Median), **Bitcrush** (weniger Bits je Kanal, Bayer- oder Rausch-Dithering, große Pixel),
  **RGB-Distort** (Kanäle gegeneinander verschieben, Welle, Kanalreihenfolge), **Slice shift**
  (zufällige Streifen verschieben, auch nur ein Kanal) und **Slitscan** (Zeilen zunehmend
  verschieben – linear, exponentiell, zufällig). Zufall über „Variation“. Pixelsort, Pixelstretch
  und Pixelbleed arbeiten auf Wunsch mit großen Pixeln (Blockgröße 1–32 px oder zufällig in
  Bändern); unveränderte Stellen bleiben dabei scharf.
- **Normals:** Normal Map aus Helligkeit oder einem Kanal – Stärke, Glätten, Höhe umkehren,
  OpenGL (Y+) oder DirectX (Y−).
- **Weitere Filter:** Pixelate (Zellen hängen an der Leinwand). Filter rechnen in
  linearem Licht mit vormultiplizierter Deckkraft – keine dunklen Säume an transparenten Kanten.
- **Mit Pass:** Effekte können wie Masken auf einen **Pass verlinken** (Source + Kanal).
  **Displace (pass)** verschiebt Pixel nach dem Pass (50 % Grau bleibt, Weiß/Schwarz verschieben am
  weitesten in bzw. gegen die Richtung). **Variable Blur** macht weiß unscharf und schwarz
  scharf (umkehrbar) – z. B. Tiefenunschärfe aus einem Tiefen-Pass. Änderungen am Pass wirken
  sofort.

## Bit-Tiefen

| Modus | Kanal | Kodierung | Laden / Exportieren |
|-------|-------|-----------|-------------------|
| 8 Bit | `u8` | sRGB | alle Formate |
| 16 Bit | `u16` | sRGB | PNG, TIFF |
| 32 Bit Float | `f32` | linear, Werte > 1.0 erlaubt (HDR) | OpenEXR (laden auch Radiance HDR) |

- Beim Öffnen wird die Genauigkeit der Datei übernommen (16-Bit-PNG → 16 Bit, EXR → 32 Bit).
- **Image → Mode** wechselt die Bit-Tiefe der Leinwand und der Gruppen, die sie übernehmen
  (ein Undo-Schritt). Container mit eigener Bit-Tiefe behalten sie.
- **Bildebenen verlieren nie Genauigkeit.** Eine 32-Bit-Ebene in einer 16-Bit-Liste (Leinwand
  oder Container) wird erst beim Rendern heruntergerechnet (gecacht, mit Dithering) – mit eigenem
  **Output-Profil und Exposure** in ihren Eigenschaften, wie bei einem Container; stellt man die
  Liste zurück auf 32 Bit, sind die Werte über 1.0 noch da. Weniger genaue Ebenen werden beim
  Einfügen, Verschieben oder Umstellen verlustfrei hochgerechnet, damit man in voller Genauigkeit
  malt. Kehrseite: Herunterstellen spart keinen Speicher.
- Exportieren nimmt die höchste Tiefe, die das Format kann; geht Genauigkeit verloren (z. B. 16 Bit als
  JPEG), steht ein Hinweis in der Statusleiste.
- Blendmodi rechnen bei 8/16 Bit mit sRGB-Werten (wie Photoshop), bei 32 Bit in linearem Licht.
- Angezeigt wird immer eine 8-Bit-Version. Bei 32 Bit regeln **Exposure** und **View Transform**
  (Statusleiste oder View → View transform) nur die Anzeige, nicht das Bild:
  sRGB (Standard, sieht aus wie 8/16 Bit, über 1.0 wird abgeschnitten), Reinhard, ACES Filmic, AgX,
  Linear (none: lineare Werte ohne Kurve).
- Export als PNG/TIFF fragt nach der Bit-Tiefe (8/16 Bit) und Dithering; aus 32 Bit wahlweise
  mit eingerechnetem View Transform und Belichtung (so wie auf dem Bildschirm).

## Dateiformate

**Öffnen und als Ebene einfügen:** PNG, JPEG, GIF, BMP, TIFF, WebP, ICO, TGA, PNM (PPM/PGM/PBM/
PAM), DDS, QOI, Farbfeld, OpenEXR, Radiance HDR, **Photoshop (PSD)**, **SVG/SVGZ**, macOS-Icons
(ICNS), PCX und **JPEG XL**.

- **PSD** mit 8 Bit öffnet mit allen Ebenen, Gruppen (als Container), Sichtbarkeit, Deckkraft und
  den passenden Blendmodi; 16-Bit-PSD öffnet als Gesamtbild.
- **SVG** fragt nach der Pixelgröße (kleine Icons starten bei 1024 px, als Ebene passend zur
  Leinwand) und rendert scharf in dieser Größe.

**Exportieren:** PNG (8/16 Bit), TIFF (8/16/32 Bit), OpenEXR (32 Bit), JPEG und AVIF (mit
Qualität), WebP (verlustfrei), **Photoshop mit Ebenen** (8/16 Bit), GIF, BMP, TGA, ICO (bis
256 px, größere Bilder werden verkleinert), ICNS (16–1024 px), PCX, PNM (8/16 Bit), QOI,
Farbfeld und Radiance HDR.

- **PSD-Export:** Gruppen und Container werden Ebenengruppen; Bild-, Vektor- und Generatorebenen
  werden Pixelebenen mit Name (auch mit Umlauten), Sichtbarkeit, Deckkraft, Blendmodus und
  Ebenenmaske. Effekte kennt Photoshop nicht: Ein Effekt wird eine Pixelebene „… (applied)“ mit
  seinem Ergebnis, die Ebenen darunter in derselben Liste bleiben erhalten, sind aber
  ausgeblendet – die Datei sieht also aus wie in Pixelwerk. Passes landen in einer
  ausgeblendeten Gruppe „Passes“. 8 Bit wird RLE-komprimiert, Ebenen auf ihren Inhalt
  zugeschnitten.

Noch nicht: HEIC und das Öffnen von AVIF (brauchen native Bibliotheken wie in Bildwerk) sowie
Kamera-RAW.

## Undo

Bis 100 Schritte bzw. 1 GiB. Ein ganzer Slider-Zug oder Pinselstrich ist ein Schritt.
Pinselstriche speichern nur die geänderten 256×256-Kacheln; Einstellungsänderungen speichern den
Ebenenstapel, der sich die Pixel mit dem aktuellen Stand teilt und daher fast nichts kostet.

## Projekte

**Tabs:** Jedes geöffnete oder neue Bild bekommt einen eigenen Tab über der Leinwand (das leere
Startbild wird ersetzt, solange es unberührt ist). Klick wechselt, × oder Mittelklick schließt,
Strg+Tab / Strg+Shift+Tab blättert, Strg+W schließt. Jeder Tab merkt sich Zoom und Ausschnitt.
• hinter dem Namen heißt: ungespeicherte Änderungen.

Beim Schließen eines Tabs und des Fensters fragt Pixelwerk nach, wenn es ungespeicherte
Änderungen gibt: Save, Don't save oder Cancel – beim Beenden für jedes geänderte Dokument
nacheinander.

**File ▸ Open recent** listet die zuletzt geöffneten und gespeicherten Dateien (bis 12).

Strg+S speichert ein `.pixelwerk`-Projekt: ein ZIP mit `project.json` (Leinwand, alle Ebenen,
Einstellungen) und den Bildebenen unter `images/` – 8/16 Bit als PNG, 32 Bit als OpenEXR,
jedes Bild nur einmal. Das Projekt ist damit vollständig, auch wenn die Originalbilder verschoben werden.
Effekte, die eine Pixelwerk-Version nicht kennt, werden beim Laden übersprungen (mit Hinweis);
neue Einstellungen bekommen ihren Standardwert.

Strg+E exportiert das fertige Bild (alle Exportformate, PSD mit Ebenen).

## Bedienung

Die Standardbelegung – alles änderbar unter Settings ▸ Keyboard shortcuts:

| Aktion                        | Taste |
|-------------------------------|-------|
| Neu / Öffnen                  | Strg+N / Strg+O (macOS: ⌘) |
| Tab schließen / wechseln      | Strg+W / Strg+Tab, Strg+Shift+Tab |
| Bild als Ebene einfügen       | Strg+I oder Drag & Drop |
| Neue Pixelebene (leer)        | Strg+Shift+N |
| Projekt speichern / unter     | Strg+S / Strg+Shift+S |
| Bild exportieren              | Strg+E |
| Rückgängig / Wiederholen      | Strg+Z / Strg+Y oder Strg+Shift+Z |
| Ebene duplizieren (mit Auswahl: nur der Teil) / löschen | Strg+J / Entf |
| In Container packen / auflösen | Strg+G / Strg+Shift+G |
| Ebene hoch / runter           | Strg+Bild↑ / Strg+Bild↓ |
| Einpassen / 100 %             | Strg+0 / Strg+1 |
| Verschieben / Freistellen     | V / C |
| Frei transformieren           | Strg+T (Enter übernimmt, Esc verwirft) |
| Schnellsuche                  | Strg+F |
| Pinsel / Radierer / Füllen / Pipette | B / E / F / I |
| Rechteck / Ellipse / Lasso / Zauberstab | M / O / L / W |
| Auswahl hinzufügen / abziehen / Schnittmenge | Shift / Alt / Shift+Alt |
| Alles / Aufheben / Umkehren   | Strg+A / Strg+D / Strg+Shift+I |
| Auswahl löschen / mit Vorder- / Hintergrundfarbe füllen | Entf / Alt+Rücktaste / Strg+Rücktaste |
| Farben Schwarz/Weiß / tauschen | D / X |
| Rote Masken-Anzeige           | \ |
| Zeichenstift / Pfadauswahl    | P / A |
| Text                          | T |
| Auswahl aus Pfaden            | Strg+Enter |
| Kopieren / Einfügen           | Strg+C / Strg+V |
| Zoom                          | Mausrad |
| Verschieben                   | Mittlere Maustaste oder Leertaste + Ziehen |

## Erweitern

- **Neuer Effekt** (`src/effects/mod.rs`): Struct anlegen, `Effect` implementieren, in `EFFECTS`
  eintragen (alphabetisch – ein Test prüft das). Die Einstellungen als `LazyLock<Vec<Param>>`
  beschreiben (`Param::slider`, `choice`, `toggle`, `color`, `curves`, `gradient`, `file`) –
  Oberfläche, Projektdatei und Cache ergeben sich daraus; `.shown_when("key", &[…])` zeigt
  einen Regler nur bei bestimmten Werten einer Auswahl. Farbraum-Umrechnungen mit den
  gespeicherten Werten: `src.map_raw(…)`.
  Pro-Pixel: `src.map_perceptual(|[r, g, b, a]| …)` bzw. `map_perceptual_xy` mit Position
  (dann `origin` addieren – `src` kann ein Ausschnitt sein); liest der Effekt Nachbarpixel,
  `margin()` überschreiben;
  `imageops`: `map_raster!(src, img => imageops::…(img))`. Zufall über `rng::unit(rng::stream(seed, n), x, y)` mit
  einem Seed aus den Werten (z. B. Regler „Variation“).
  `apply` muss bei gleichen Werten immer dasselbe liefern.
- **Neuer Generator** (`src/generators.rs`): `Generator` implementieren, in `GENERATORS` eintragen
  (alphabetisch);
  `Raster::from_fn(w, h, depth, |x, y| [r, g, b, a])` erzeugt das Bild in jeder Bit-Tiefe.
- **Neues Werkzeug** (`src/tools/`): `Tool` implementieren, in `default_tools()` eintragen. Die
  Pixelarbeit generisch über `S: Sample` auf einer `View<S>` schreiben und mit
  `with_view!(image, v => …)` aufrufen.
- `id()` von Effekten und Generatoren steht in Projektdateien – nie ändern.
- Farben laufen zwischen UI und Bild immer als sRGB `[f32; 4]` (0..1)
  (`encode_color` / `decode_color` / `Raster::color_at`).

## Nächste Schritte

- **Formate:** HEIC lesen und schreiben, AVIF lesen (brauchen native Bibliotheken), Kamera-RAW.
- **OCIO:** echte `.ocio`-Configs laden (OpenColorIO-Bibliothek), ACES-Tone-Mapping.
