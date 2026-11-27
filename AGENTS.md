# Audio Visualizer Pro – Agenten-Einstieg

Python-CLI und PyQt6-Desktop-App: macht aus einer Tonspur (Podcast-Folge oder Musik) ein GPU-gerendertes, audio-reaktives MP4. Musik ist ein Anwendungsfall, nicht der Hauptzweck. Begriffe: [`GLOSSARY.md`](GLOSSARY.md). Sprache in Code-Kommentaren, Doku und Commits: Deutsch.

## Zwei Arbeitsmodi

1. **Code ändern** (reparieren, erweitern, refaktorieren): diese Datei ist maßgeblich. Für nichttriviale Feature- oder Architekturarbeit zusätzlich den Planungs-Skill [`SKILL.md`](SKILL.md) (Programm-Design-Gate) nutzen.
2. **Video produzieren** aus vorhandenem Audio: Skill [`.agents/skills/audio-visualizer-producer/SKILL.md`](.agents/skills/audio-visualizer-producer/SKILL.md) vollständig lesen und **Preflight → Analyse → Vorschau → Render → QA → Übergabe** ausführen. Ein Produktionsauftrag erlaubt keine Änderungen am Anwendungscode.

## Systemgrenzen

- Lokal: Analyse (librosa), Rendering (ModernGL/OpenGL 3.3, Float16-HDR), Encoding (FFmpeg im PATH oder via `src/ffmpeg_locator.py`).
- Extern, nur mit Auftrag: KI-Funktionen über Gemini (`GEMINI_API_KEY` in `.env`). Sie laden die Tonspur zu Google hoch. Modell und Preise: `config/settings.json`, Override per Env `GEMINI_MODEL`.
- Benutzer-Daten außerhalb des Repos: Analyse-Cache und Logs unter `%LOCALAPPDATA%` (`src/paths.py`), GUI-Einstellungen in QSettings (`AudioVisualizerPro`).

## Landkarte

| Ort | Inhalt |
|-----|--------|
| `main.py` | CLI (Click). Befehle: `python main.py --help` |
| `gui.py`, `src/gui/` | PyQt6-GUI; Zustand und Projektdatei in `src/gui/state.py` |
| `src/analyzer.py`, `src/types.py` | Analyse → `AudioFeatures`, Analyse-Cache |
| `src/gpu_visualizers/` | Visualizer (Auto-Discovery), Basis `base.py`, Rezepte `composite.py`/`blocks.py` |
| `src/gpu_renderer.py`, `src/render_common.py`, `src/gpu_bloom.py` | Render-Pipeline, FFmpeg-Encoding, Audio-Mux |
| `src/episode/` | Folgen-Look (Zitat-Bühne, Kapitel-Karte, Kapiteltext) |
| `src/studio/` | Studio-Engine (`render --studio`) |
| `src/gemini_integration.py`, `src/ai_matcher.py`, `src/ai_costs.py` | KI-Funktionen, Auto-Modus, Kosten-Ledger |
| `config/*.json`, `config/schemas.py` | Presets und ihr Pydantic-v2-Schema; `config/recipes/` Rezepte |
| `tests/`, `tests/golden/` | pytest-Suite; Golden-Set (6 Referenz-Tonspuren) |
| `tools/` | Golden-Set bauen/labeln, Schwellen kalibrieren, Drift messen |
| `build/` | PyInstaller-Spec und Inno-Setup für den Windows-Installer |
| `docs/internal/`, `docs/superpowers/` | Hintergrundnotizen, frühere Pläne und Specs (historisch, nicht normativ) |

## Datenfluss

Tonspur → `AudioAnalyzer.analyze(pfad, fps)` → `AudioFeatures` (gecacht) → `build_features_dict` → je Frame `visualizer.render(features, t)` ins HDR-FBO → Bloom und Final-Pass (Exposure, ACES-Tonemap, Grading, LUT, Vignette, Körnung, Dither) → Zitat-Overlays → PBO-Readback → FFmpeg-Pipe (stummes Video) → `_mux_audio` mit der Original-Tonspur → Export.

## Schnittstellen und Invarianten

- **Visualizer**: `render()` zeichnet in den gebundenen Framebuffer, gibt nichts zurück, endet ohne `clamp`. Parameter nur aus `PARAMS`. Zufall nur geseedet. Details: [`docs/agents/visualizer-authoring.md`](docs/agents/visualizer-authoring.md). Die gültige Liste liefert `python main.py list-visuals`.
- **Analyse**: deterministisch (Kaltlauf = Kaltlauf = Cache, geprüft 2026-11-27). Signatur von `analyze()` nicht ändern; bei geänderter Extraktion `CACHE_VERSION` erhöhen.
- **CLI-Vorrang mit `--config`**: visual, Auflösung und fps kommen immer aus der Config. `-o`, `--intro` und `--intro-fade` gewinnen, außer sie stehen auf ihrem Default. `-p key=value` überschreibt Config-Params. Quelle: `_resolve_config` in `main.py`.
- **Vorschau** (`--preview`): kürzt nur die Dauer (Standard 5 s), nicht die Auflösung.
- **Export**: Länge = gerenderte Frames / fps. Der Ton wird nach AAC 320 kbit/s neu kodiert. Qualität `high`/`lossless` erzeugt bewusst H.264 mit `yuv444p` (Schärfe, Entscheidung 2026-04-25), das viele Player und Browser nicht abspielen. `low`/`medium` erzeugen `yuv420p`.
- **Wiederholbarkeit**: Gleiche Tonspur, gleiche Optionen, gleiche Maschine/Treiber/FFmpeg ergeben ein bitidentisches MP4 (geprüft 2026-11-27).
- **Presets**: jede `config/*.json` muss `load_and_validate_config` bestehen.
- **Namen**: Visualizer-ID = Modulname in `src/gpu_visualizers/` bzw. Dateiname des Rezepts in `config/recipes/`, jeweils snake_case; Parameter-Keys snake_case. Testnamen beschreiben das Verhalten auf Deutsch (`test_export_behaelt_alle_…`).

## Verifikation

```bash
pytest tests/ -m "not gpu"            # wie die CI (.github/workflows/ci.yml), headless
pytest tests/                          # lokal mit GPU: inkl. echter Renders
python main.py render <audio> --visual lumina_core --preview -o vorschau.mp4
ffprobe -v error -show_entries stream=codec_name,pix_fmt,nb_frames,duration -of compact <export.mp4>
ffmpeg -v error -xerror -i <export.mp4> -f null -     # leere Ausgabe = vollständig dekodierbar
```

Eine Änderung am Renderpfad gilt erst als fertig, wenn ein echter Export geprüft ist: Frames = erwartete Frames, Audio- und Videostart bei 0, keine Dekodierfehler. Grüne Mock-Tests allein genügen nicht.

## Weiterführend

- [`docs/agents/visualizer-authoring.md`](docs/agents/visualizer-authoring.md): Visualizer schreiben, Feature-Keys, Analyse erweitern.
- [`docs/agents/wissensluecken.md`](docs/agents/wissensluecken.md): belegte offene Punkte und nicht verifizierte Eigenschaften.
- [`SESSION_NOTES.md`](SESSION_NOTES.md): Verlauf und Entscheidungen; bei Rückkehr in das Projekt zuerst lesen.
