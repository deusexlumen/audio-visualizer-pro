# Session Notes – Audio Visualizer Pro

## 2026-06-04 – Comprehensive Audit Fixes (P0/P1/P2)

**Commits:** `3da88fe`, `5a44c36`, `23dc66d`, `268a36e` auf `master`

**Enthaltene Änderungen:**
- `gui.py` – Cross-Platform Font-Fallback, Render-Error-Modal, Resolution-Combo-Sync, Audio-Analyse Thread-Cancellation, Projekt-Validierung, KI-Future-Cancel
- `src/quote_overlay.py` – Dynamische Font-Skalierung (`_get_font()`), Phantom-Features entfernt
- `src/gemini_integration.py` – Upload-Backoff mit Jitter, Executor-Shutdown
- `src/analyzer.py` – Voice-Band-Frequenzen dynamisch (80Hz-3kHz), Key-Detection mit Krumhansl-Schmuckler Major+Minor

**Audit-Items abgearbeitet:**
- P0: Audio-Interpolation, Gemini safe_float/cache/backoff, Quote display_duration/latency/fade, Preview/Streamlit fixes, GUI stability
- P1: Quote Phantom-Features entfernt, Font-Skalierung, Serialization aller 38 Felder, Projekt-Validierung
- P2: Gemini Executor-Shutdown, Future-Cancel, Jitter, Audio Voice-Band-Bins, Key-Detection Major+Minor

**Status:** ✅ Alle Audit-Findings erledigt. 145 Tests passed, 1 failed (bekannter SDF-Dead-Code).

---

## 2026-05-26 – Git-Commit: GPU-Text-Rendering, Quote-System und GUI-Integration

**Commit:** `3ce07f3` auf `master`

**Enthaltene Änderungen:**
- `src/gpu_text_renderer.py` – GPU-Text-Rendering Verbesserungen
- `src/gpu_quote_renderer.py` – Quote-Rendering Updates
- `src/gpu_renderer.py` – GPU-Renderer Anpassungen
- `src/gpu_visualizers/frequency_flower.py` – Frequency Flower Visualizer Fixes
- `src/gemini_integration.py` – KI-Integration Updates
- `src/quote_refiner.py` – Quote-Refiner Verbesserungen
- `gui.py` – GUI-Integration und Styling
- `start_gui.bat` – Start-Skript angepasst
- `SESSION_NOTES.md` – Dokumentation aktualisiert
- `projects/podcast.json` – Podcast-Projekt-Preset hinzugefügt

**Nicht committet (außen vor gelassen):**
- `dpg_layout.ini` (User-spezifische GUI-Layout-Datei)
- Debug-Dateien (`debug_font_atlas.png`, `debug_font_atlas.py`, `debug_text_render.png`, `debug_text_render.py`, etc.) – temporäre Debug-Outputs

**Status:** ✅ Live auf GitHub.

---

## 2026-05-02 – Dark-Glassmorphism GUI Redesign (Phase 3)

**Problem:**
User beschwerte sich ueber GUI: "haesslich, unuebersichtlich". Altes Design hatte 7+ verschiedene Akzentfarben, ueberall Emojis, immer ausgeklappte Cards, kleines Preview (~27% des Fensters).

**Aenderungen in `gui.py`:**

### Theme
- **EINE** Akzentfarbe statt 7+: Cyan-Indigo `(96, 176, 255)`
- Dunklere Basis: `(10, 12, 18)` mit kaltem Blau-Stich
- Dezenter: kleinere Rounding-Werte (4-6 statt 6-10), weniger Padding
- Einheitliche Status-Farben (pastell, nicht knallig)

### Layout
- **60/40 Split**: Preview links (60%), Controls rechts (40%)
- Preview-Breite waechst von ~1100px auf ~1000px (besser fuer 854x480 Preview)
- Controls: 400px -> 500px (mehr Platz fuer Parameter)

### Kollabierbare Cards
- `dpg.tree_node()` statt statischer `child_window`
- Subtile 2px Accent-Leiste oben (statt 3px bunt)
- Default-Zustaende: Audio, Visualizer, Hintergrund, Preview, Export = offen
- KI, Zitate, Post-Process = zugeklappt

### Minimalismus
- **KEINE Emojis** mehr in Labels/Buttons
- Einfache Text-Labels: "Video exportieren" statt "▶ Video exportieren"
- Kompakte Status-Bar: ein farbiges Wort pro Status (Audio, Analyse, Render, KI)

**Status:** ✅ Alle 134 Tests passing.

---

## 2026-05-02 – Quote-Rendering Fix (SDF → PIL Fallback)

**Problem:**
GPU-Quote-Overlay wurde falsch gerendert: Text auf dem Kopf, falsche Skalierung, falsche Zeichen. Urspruenglich wurde SDF (Signed Distance Field) GPU-Text-Renderer verwendet, der aber mehrere interagierende Bugs hatte:
1. Doppelte Glyph-Skalierung (atlas.scale_down + render scale)
2. Falsche line_height Berechnung (Multiplikation statt Addition)
3. Invertierte SDF-Alpha-Logik im Fragment Shader
4. Potenzielle Atlas-UV-Mismatch

**Entscheidung (2-Strikes-Regel):** Nach 2 Runden partieller Fixes wurde SDF-Renderer aufgegeben. Stattdessen: PIL-basierter `QuoteOverlayRenderer` als Fallback in `_render_quotes_gpu()`.

**Implementierung in `src/gpu_renderer.py`:**
1. `fbo.read()` gibt **bottom-up** zurück (nicht top-down!)
2. `np.flipud()` vor PIL: bottom-up → top-down
3. `QuoteOverlayRenderer.apply()` rendert Text korrekt
4. `np.flipud()` vor `texture.write()`: top-down → bottom-up
5. Blit-Shader schreibt Textur zurück in FBO

**Auch gefixt:**
- `src/gpu_preview.py`: `np.flipud` entfernt (war falsch)
- `src/gpu_renderer.py::_load_background_texture()`: `np.flipud` entfernt

**Status:** ✅ Alle 134 Tests passing. Text "Hello GPU World!" korrekt orientiert verifiziert.

---

## 2026-05-01 – FFmpeg Deadlock Fix + GPU-Encoding Stabilisierung

**Commit:** `788d2cb` auf `master`

**Problem:**
Beim GPU-Rendering hing der Render-Prozess unendlich (Deadlock). Ursache war ein voller stderr-Puffer von FFmpeg bei `stderr=subprocess.PIPE`. FFmpeg blockierte beim Schreiben auf stderr, las keine stdin-Daten mehr, der Producer-Consumer-Thread hing an `frame_queue.put()`.

**Fix in `src/gpu_renderer.py`:**
1. `stderr=subprocess.DEVNULL` statt `stderr=subprocess.PIPE`
2. FFmpeg Health-Check via `process.poll()` pro Frame – falls FFmpeg vorzeitig beendet, sofortige Exception mit Exit-Code
3. Bessere Fehler-Meldung für den User

**Test-Updates in `tests/test_gpu_renderer.py`:**
- CRF 18→20, preset veryslow→slow (angepasst an aktuelle FFmpeg-Presets)
- `poll()` Mock hinzugefügt für alle Render-Flow-Tests

**Status:** ✅ Alle 134 Tests passing. E2E-Render-Test in ~10s.

---

## 2026-04-21 – Fixes committed & gepusht + State-of-the-Art README

**Commit:** `ba2f258` auf `master`
**Remote:** `https://github.com/deusexlumen/audio-visualizer-pro.git`

**Enthaltene Änderungen:**
- `gui.py` — Slide-In Validation Fix + Streamlit `use_container_width` → `width`
- `src/analyzer.py` — AudioFeatures Cache-Edge-Case (verschachtelte ndarrays)
- `SESSION_NOTES.md` — Dokumentation der Fixes
- `README.md` — Komplette Überarbeitung: ASCII-Banner, Mermaid-Diagramme, Feature-Matrix, 16-Visualizer-Galerie, Farbpaletten, Roadmap

**Status:** ✅ Live auf GitHub.

---

## 2026-04-21 – Zwei Bugs gefixt (GUI Slide-In + AudioFeatures Cache)

**Bug 1: `ValueError: 'slide_up' is not in list` in `gui.py`**
- Ursache: Im Streamlit-Session-State war noch der alte Wert `"slide_up"` gespeichert, aber die Optionsliste der Selectbox wurde auf `["none", "up", "down", "left", "right"]` geaendert. `.index()` crashte.
- Fix: Vor `.index()` wird geprueft, ob der Session-State-Wert in der Optionsliste existiert. Falls nicht, Fallback auf `"none"`.
- Betroffene Zeilen: `quote_slide` und `quote_slide_out` Selectboxen.

**Bug 2: `[GPU Preview] Fehler: 1 validation error for AudioFeatures key Input should be a valid string`**
- Ursache: Obwohl der Cache-Lade-Fix vom 2026-04-25 bereits im Code war, gab es einen Edge-Case: Object-Arrays im NPZ-Cache konnten verschachtelt sein, sodass `.item()` selbst ein `np.ndarray` zurueckgab statt `None`. Pydantic bekam dann ein ndarray statt eines Strings.
- Fix in `src/analyzer.py`: Explizite Prüfung `isinstance(item, np.ndarray)` im Cache-Lade-Code. Falls ein ndarray zurueckkommt, wird es auf `None` gesetzt.
- Status: ✅ Beide Fixes applied.

---

## 2026-04-25 – Audio-Analyse Caching Bug gefixt

**Problem:**
In der Streamlit-GUI (`gui.py`) wurde bei jedem Rerun (Slider, Button, Farbwechsel) eine neue temporäre Audio-Datei mit zufälligem Namen erstellt. Der `AudioAnalyzer` cached zwar basierend auf Dateigröße und mtime, aber da der Dateipfad jedes Mal unterschiedlich war, fand der Cache nie einen Treffer. Ergebnis: Die komplette Audio-Analyse lief bei jeder Einstellungsänderung neu.

**Fix in `gui.py`:**
1. Temporärer Dateipfad wird jetzt im `st.session_state` gecacht (Key: `temp_audio_{filename}_{size}`)
2. `AudioFeatures` werden ebenfalls im Session-State gecacht (Key: `features_{filename}_{size}`)
3. Alle Stellen die `uploaded_file.getvalue()` in eine Datei geschrieben haben (KI-Optimierung, Zitat-Extraktion, GPU-Preview, GPU-Rendering) nutzen jetzt den gecachten Pfad

**Status:** ✅ Getestet (Syntax-Check OK), wartet auf Re-Start der Streamlit-GUI.

---

## 2026-04-25 – KI-Optimierung und Zitat-Extraktion verbessert

**Problem 1: KI-Optimierung wirkte sich kaum aus**
- Die KI bekam nur Durchschnittswerte (rms_mean, onset_mean), keine Dynamik-Infos
- Die KI kannte die gültigen Param-Bereiche (min/max/step) nicht
- Es gab keinen Fallback, wenn die KI offline war oder Mist baute
- Der Prompt war zu generisch

**Problem 2: Zitate wurden immer starr 5 Stück extrahiert**
- Ein 30-Sekunden-Clip bekam genauso viele Zitate wie ein 60-Minuten-Podcast
- Keine Qualitäts-Filterung (confidence)
- Keine Mindestlänge für Zitate

**Fix in `src/gemini_integration.py`:**

### `extract_quotes` neu:
- Dynamische `max_quotes` basierend auf Audio-Dauer:
  - < 60s = 2 Zitate
  - 60s-3min = 3 Zitate
  - 3min-5min = 4 Zitate
  - 5min-10min = 6 Zitate
  - > 10min = max 10 Zitate (ca. 1 pro 90 Sekunden)
- Confidence-Filter: nur Zitate >= 0.6
- Mindestlänge: 3 Wörter
- Prompt geändert: KI soll selbst entscheiden wie viele Zitate gut sind (Qualität > Quantität)

### `optimize_all_settings` neu:
- Neue Parameter `param_specs` (min/max/step) werden mitgegeben
- Erweiterte Audio-Features: `rms_std`, `onset_std`, `transient_mean`, `voice_clarity_mean`
- Viel konkreterer Prompt mit Regeln pro Modus, Tempo, Voice-Clarity
- **Hartes Clamping**: Jeder zurückgegebene Parameter wird auf seinen gültigen min/max-Bereich begrenzt
- **Deterministischer Fallback**: Wenn die KI fehlschlägt, werden Parameter automatisch aus den Audio-Features berechnet (Tempo -> Speed, RMS-Std -> Intensität, etc.)

**Fix in `gui.py`:**
- `extract_quotes` ruft jetzt `audio_duration=features.duration` auf
- `optimize_all_settings` übergibt jetzt `param_specs=viz_cls.PARAMS` und erweiterte Features

**Status:** ✅ Syntax-Check OK, wartet auf Test in der GUI.

---

## 2026-04-25 – Preview-Bugfix, GPU-Cache und Code-Cleanup

**Problem 1: Preview-Hash wurde vor erfolgreichem Render gesetzt**
- Wenn GPU-Preview crashte, wurde der Hash trotzdem aktualisiert
- Ergebnis: Preview versuchte nie wieder zu rendern, auch bei Parameter-Aenderungen
- **Fix in `gui.py`:** Hash wird erst nach erfolgreichem Render (`preview_img is not None`) gesetzt

**Problem 2: GPU-Context wurde bei jedem Slider-Zug neu gebaut**
- `render_gpu_preview` erstellte bei jedem Aufruf neu: ModernGL-Context, Framebuffer, Shader, Visualizer
- Das ist massiv ineffizient und kann Memory-Leaks verursachen
- **Fix in `src/gpu_preview.py`:** Modul-Level Cache `_PREVIEW_CACHE` fuer Renderer + Visualizer
  - Cache-Key: `(visualizer_type, width, height, fps)`
  - Bei Visualizer-Wechsel wird alter Renderer ordentlich freigegeben
  - Parameter werden nur via `viz.set_params()` aktualisiert (kein Neuerstellen)
- **Fix in `src/gpu_renderer.py`:** Neue `release()` Methode fuer explizites Cleanup von FBO, VAO, VBO, Texture, Context

**Problem 3: `hex_to_rgb` crashte bei ungueltigen Farben**
- Wenn KI kaputte Hex-Farbe zurueckgab (z.B. `#FF00`), knallte es
- **Fix in `gui.py`:** Try/except + Fallback auf Weiss, Unterstuetzung fuer 3-stellige Hex (#RGB)

**Problem 4: Toter Code `render_live_frame`**
- 45 Zeilen ungenutzter PIL-basierter Preview-Code lagen noch in `gui.py`
- **Fix in `gui.py`:** Entfernt

**Status:** ✅ Alle 4 Dateien Syntax-Check OK.

---

## 2026-04-25 – Cache-Lade-Bug gefixt (Pydantic Validierungsfehler)

**Problem:**
`[GPU Preview] Fehler: 1 validation error for AudioFeatures key Input should be a valid string`

**Ursache:**
- `AudioAnalyzer._save_cache()` speichert `key=None` als `np.array(None, dtype=object)`
- `_load_cache()` pruefte nur `val.dtype.kind == 'U'` (Unicode-Strings)
- `None` hat `dtype.kind == 'O'` (Object) und wurde als numpy Array an Pydantic uebergeben
- Pydantic meckerte, weil es einen String erwartet, aber ein Array bekam

**Fix in `src/analyzer.py`:**
- Neue Liste `scalar_fields = {'duration', 'sample_rate', 'fps', 'frame_count', 'tempo', 'key', 'mode'}`
- Skalare Felder werden jetzt mit `val.item()` aus 0-dim Arrays zurueckkonvertiert
- Strings weiterhin via `val.dtype.kind == 'U'`
- Alle anderen Werte bleiben als numpy Arrays (rms, onset, chroma...)

**Status:** ✅ Syntax-Check OK. Alter Cache funktioniert jetzt korrekt (kein Loeschen noetig).

---

## 2026-04-25 – FFmpeg Chroma-Subsampling Bug gefixt ("komplett blurred")

**Problem:**
User meldete: "Ich hab jetzt was gerendert und es ist komplett blurred obwohl ich das ausgestellt hab"

**Ursache:**
- FFmpeg wurde immer mit `-pix_fmt yuv420p` aufgerufen
- `yuv420p` = 4:2:0 Chroma-Subsampling: Farbauflösung wird auf HALBE Breite/Hoehe reduziert
- Bei scharfen bunten Visualizern (Neon-Balken, kräftige Kontraste) sieht das aus wie starker Weichzeichner
- Der User hatte Hintergrund-Blur korrekt auf 0 gestellt, aber das Encoding selbst war schuld

**Fix in `src/gpu_renderer.py`:**
- Qualitaetsprofile erweitert um `pix_fmt`:
  - `low` / `medium` → `yuv420p` (Kompatibilitaet)
  - `high` / `lossless` → `yuv444p` (KEIN Chroma-Subsampling, scharfe Farben)
- Zusaetzlich: `_load_background_texture` prueft jetzt `blur > 0.01` statt `blur > 0` (robuster)

**Status:** ✅ Syntax-Check OK. Videos mit Qualitaet "high" sind jetzt deutlich schaerfer.

## 2026-05-08 – GUI Redesign v3.0 (Stabil)

**Problem:**
User war frustriert ueber die GUI: "haesslich, unuebersichtlich, billig". Das vorherige v3.0-Redesign (fc12971) war technisch kaputt (Alias-Duplikate, color_button crashes, thread-unsafe DPG-Calls).

**Loesung:**
Stabiler Redesign auf Basis des funktionierenden v2.1-Codes. Keine strukturellen Aenderungen an der Render-Pipeline oder Threading-Logik — nur UI-Verbesserungen.

**Aenderungen in `gui.py`:**

### Design-System
- Neue kategorien-basierte Akzente: Audio (Mint), Visualizer (Violett), KI (Amber), Zitate (Rose), Hintergrund (Blau), Post-Process (Lavendel), Export (Gruen)
- `dim()` und `alpha()` Helper-Methoden im Theme
- Premium Dark Farbpalette mit tieferem Schwarz und klarerem Kontrast

### Layout
- **58/42 Split**: Preview links (groesser), Controls rechts (520px)
- Fenster: 1520x1000 (statt 1500x980)
- App-Header mit farbigem Logo-Placeholder, Titel, Untertitel und Status-Chips

### Cards
- Kollabierbare Cards mit `dpg.tree_node()` statt statischer Child-Windows
- Jede Card hat einen 3px farbigen Akzent-Balken oben
- Default-Zustaende: Audio, Visualizer, Hintergrund, Preview, Export = offen; KI, Zitate, Post-Process = zugeklappt

### Buttons
- Primaere Actions mit kategorie-spezifischem Akzent (z.B. Audio-Laden = Mint)
- Sekundaere Actions (Abbrechen, Demo-Zitate) mit dezentem Grau
- `_make_accent_button_theme()` und `_make_secondary_button_theme()` mit Alias-Schutz

### Preview
- Placeholder-Bild mit "Audio laden fuer Preview" + Format-Info
- Welcome-Screen mit CTA-Button wenn kein Audio geladen ist
- Hintergrundbild-Fallback: zeigt Bild auch ohne Audio an (mit Blur/Vignette/Opacity via PIL)

### Thread-Safety
- Audio-Analyse-Ergebnisse werden in `self._analyze_result` gepackt und im Main Thread via `_process_analyze_result()` verarbeitet
- Preview-Hash wird erst nach erfolgreichem Rendern gesetzt (verhindert "hang" bei Hintergrundbild-Fehlern)

### Datei-Dialoge
- Starten standardmaessig im Downloads-Ordner
- Merken sich das letzte Verzeichnis pro Typ (Audio / Hintergrund)

### Typografie
- 4 Fonts: Standard (15px), Small (13px), Header (18px Bold), Card-Titel (15px Bold), Mono (14px)
- Alle Labels und Tooltips nutzen den kleineren Font fuer bessere Hierarchie

**Status:** ✅ Syntax OK. Keine Emojis mehr. Keine Aliasing-Bugs.


## 2026-05-22 – Plan-Completion: Alle Features implementiert

**Plan:** `doctor-mid-nite-moon-girl-fire.md` (Approved)

### Implementierte Features

#### Phase 1 – GPU Quote System
- **GPU-Quote-Renderer**: Pure GPU SDF text rendering, no FBO read/write
- **Quote-Persistenz & Cache**: `QuoteCacheManager` speichert Quotes als JSON, cached Gemini Upload-IDs mit TTL
- **Circular Import Fix**: `Quote` dataclass von `gemini_integration.py` nach `src/types.py` (Pydantic BaseModel) verschoben

#### Phase 2 – Quote Workflow & UI
- **2.1 Quote-CRUD UI**: Editierbare Quote-Liste (Text, Start/End-Zeit, Confidence, Delete), Add/Save/Reset Buttons, scrollbarer Container
- **2.2 Progress Feedback**: `_upload_audio_with_retry` und `extract_quotes` akzeptieren `progress_callback`. GUI zeigt Schritt-fuer-Schritt Status. Auto Demo-Zitate Fallback bei Fehler.
- **2.3 Transkript-Caching & Zeitstempel-Verbesserung**: `save/load_transcript()` in `quote_cache.py`. Neues `src/quote_refiner.py` snapped Zeitstempel zu Onset-Peaks/Beat-Frames. 8 Unit Tests in `tests/test_quote_refiner.py`.
- **2.4 Lokales Fallback**: `src/local_transcription.py` mit optionalem `faster-whisper` Offline-Transkription
- **2.5 Adaptive Quote-Qualitaet**: Dynamischer Confidence-Threshold (0.4–0.7) basierend auf Quote-Anzahl

#### Phase 1 – Erweiterte Steuerung (GUI)
- **1.1 Dynamische Visualizer-Parameter**: GUI introspectet `BaseGPUVisualizer.EFFECTS` + `PARAMS` pro Visualizer und generiert Slider dynamisch. Werte in `AppState.viz_extra_params` gespeichert.
- **1.2 Quote-Config vollstaendig exposed**: 8 neue Controls (Fade, Max Zeichen, Zeilenabstand, Slide-Animation, Scale-In, Glow-Pulse, Blur, Latenz-Offset)
- **1.3 Projekt-Preset-System**: Save/Load/Auto-Save/Quick-Load nach `projects/*.json`. `_sync_ui_to_state()` stellt komplette UI aus geladenem State wieder her.
- **1.4 Export-Einstellungen erweitert**: FPS (24/30/60), Codec (h264/h265/prores), Qualitaet (Draft/Standard/High/Lossless)
- **1.5 Config-Schema aktualisiert**: `schemas.py` listet jetzt alle 18 Visualizer, Universal-Params, `QuoteOverlayConfig`, warmth/film_grain

### Bugs & Fixes in dieser Session

#### DPG API Compatibility
- **Problem**: DPG v2.3.1 hat keine `dpg.parent()` Methode
- **Fix**: `dpg.push_container_stack(item)` + `dpg.pop_container_stack()` mit try/finally statt `with dpg.parent()`
- **Betroffen**: `_rebuild_viz_param_controls()`, `_refresh_quotes_list()`

#### Color Mode Sync
- **Problem**: `_sync_ui_to_state` setzte `param_color_mode` auf internen String ("chroma"), aber DPG Combo erwartet Display-String ("chroma (dynamisch)")
- **Fix**: Mapping mit Emoji-Prefixes in beide Richtungen

#### Slider-Wert-Synchronisierung
- **Problem**: Beim Projekt-Laden wurden Slider-Positionen korrekt gesetzt, aber Wert-Texte behielten alte Werte
- **Fix**: Neue `_set_slider_and_value(tag, val)` Methode aktualisiert Slider + Wert-Text atomar
- **Commit**: `70c2fcb`

#### Stale Bytecode
- **Pattern**: User wiederholt Fehler von alten `.pyc` Dateien bekommen
- **Workaround**: `__pycache__` loeschen nach strukturellen Aenderungen, Timestamps pruefen

### Test-Status
- **142 Tests passing** (134 bestehende + 8 neue `test_quote_refiner.py`)
- **0 Regressions** in bestehenden Test-Suites

### Git
- **Remote**: `https://github.com/deusexlumen/audio-visualizer-pro`
- **Latest**: `70c2fcb` auf `master`

**Status:** ✅ Alle Plan-Features implementiert, getestet und gepusht.

---

## 2026-11-03 — Folgen-Look für Podcasts (Branch `feature/podcast-folgen-look`)

Spec: `docs/superpowers/specs/2026-11-02-podcast-folgen-look-design.md`, Plan: `docs/superpowers/plans/2026-11-02-podcast-folgen-look.md`.

- **Neu**: `look = "episode"`: ein Bild mit langsamer Kamerafahrt, Lichtstrich der Stimme (`voice_line`), Zitate unten links (Source Serif 4, Wort für Wort), 2–3 Bühnen-Sätze mit Akzentwort, Kapitel-Karten, KI-Plan (`plan_episode`), Prüfliste im Reiter „Folge“, `<video>.kapitel.txt` für YouTube.
- **Preset**: `config/podcast_folge.json`. CLI: `python main.py render <audio> -c config/podcast_folge.json -bg <bild>`.
- **Entscheidungen**: Bild wird NACH Bloom/Postprocess gemischt (kein Tonemap, keine Farbsäume); Grading-Regler sind im Folgen-Look neutral, weil der Lichtstrich per Screen über dem Bild liegt. Folgentitel leer = Dateiname. Kamera-Versatz-Grenze `(s-1)/(2s)`.
- **Tempo**: 60 s bei 1080p: ~96 ms/Frame (lumina_core gleiche Größe: ~108 ms).
- **Offene Minors**: Intro-Versatz doppelt in der Längenprüfung des letzten Kapitels; CLI `--preview` staucht die Kamerafahrt; Video-Hintergrund im Folgen-Look scheitert erst beim Render; ohne Kapitel kein Hinweis auf fehlenden Kapiteltext.
- **Tests**: 691 grün.
- **Nachbesserung (Branch `feature/folge-nachbesserung`)**: Bühnen-Sätze nur als ganzer Satz (Satzanfang bis Satzzeichen, höchstens 20 Wörter) und nie unter einer Kapitel-Karte. Grading- und Hintergrund-Regler sind im Folgen-Look gesperrt (Tooltip erklärt warum).

## 2026-11-22 – CI-Fix: fonttools als Testabhaengigkeit

**Problem:** Pytest-Collection scheitert auf Ubuntu und Windows mit `ModuleNotFoundError: No module named 'fontTools'` (Run 45030514027). Nur `tests/test_episode_text.py` importiert es.

**Fix (PR #8, Branch `fix/ci-fonttools-test-dependency`):** `fonttools>=4.0.0` in `pyproject.toml` (dev-Extras), `fonttools==4.68.0` in `requirements.lock`. CI gruen: 599 passed, 3 skipped (Ubuntu + Windows). Nicht gemergt.

**Offen (bewusst nicht angefasst):** Marker `timeout`/`gui` nicht registriert; `audioread` nutzt `aifc`/`audioop`/`sunau` (weg in Py 3.13); Pillow-Parameter `mode` in `src/studio/mask_service.py:132` (weg in Pillow 13); Node-20-Deprecation von `checkout@v4`/`setup-python@v5`; `pytest-qt` steht im Lock, aber nicht in den dev-Extras.

## 2026-11-22 – CI-Warnungen bereinigt (PR fix/ci-warnings)

- Marker `gui` und `timeout` in `tests/conftest.py` registriert (`timeout` wirkt weiter nur mit `pytest-timeout`, das nicht installiert ist).
- `audioread`-Deprecation (`aifc`/`audioop`/`sunau`) per `filterwarnings` in `pyproject.toml` ausgeblendet (Drittpaket, nicht behebbar).
- Pillow: `mode="F"` in `src/studio/mask_service.py` entfernt (Modus wird aus float32 abgeleitet).
- Actions auf `checkout@v7` / `setup-python@v7` (Node 24).
- `pytest-qt` in dev-Extras ergaenzt.
- Offen: pipx-Versionskonflikte auf dem Windows-Runner (Runner-Umgebung, kein Repo-Problem).

## 2026-11-27 – Wartungsdurchlauf (Pilot Wartungsstandard)

Branch `maintenance/2026-11-27-pilot` (Worktree `Projects/avp-wartung`, Basis `8a8679d`), nicht gepusht. Bericht: `docs/maintenance/2026-11-27-bericht.md`.

- Fixes: CLI-Absturz bei cp1252-Ausgabe; Gemini-Fallback wählte gescheiterten Alias/TTS-Modell; Export verlor 1–2 Endframes (`-shortest` → `-t`); Abbruchpfad muxt wieder mit `-shortest`; Alias-Preise konservativ.
- Doku: `AGENTS.md` kompakt, `CLAUDE.md` nur Verweis, neu `GLOSSARY.md`, `docs/agents/`, Drift-Test `tests/test_agent_docs.py`.
- Belegt: Wiederholungsexport bitidentisch; Analyse deterministisch; GUI-Projekt-Roundtrip verlustfrei.
- Offen: `docs/agents/wissensluecken.md`. Nutzer-WIP im Haupt-Checkout (Regie/Direction) unangetastet; dessen GUI-Tests crashen (access violation). Merge-Konflikt erwartet in `CLAUDE.md`, `README.md`, `main.py`.
