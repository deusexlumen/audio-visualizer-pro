# Belegte Wissenslücken und offene Punkte

Stand 2026-11-27 (Wartungsdurchlauf). Belege, Befehle und Logs: [`docs/maintenance/2026-11-27-bericht.md`](../maintenance/2026-11-27-bericht.md). Ein erledigter Punkt wird gelöscht, nicht abgehakt.

## KI-Funktionen (Gemini)

- **Alias-Ziel nicht verifiziert.** `gemini-flash-lite-latest` meldet bei `models.get` nur die Version „Gemini Flash-Lite Latest“. Das konkrete Modell steht erst in `model_version` einer Generierungsantwort. Dieser Aufruf unterblieb, weil der Abrechnungsstatus des Keys nicht prüfbar war. Für den Alias und das Fallback-Ziel `gemini-3.5-flash-lite` stehen in `config/settings.json` deshalb die höheren Preise (0.30/2.50 USD pro 1 Mio. Token, offizielle Preisliste, abgerufen 2026-11-27). `gemini-2.5-flash-lite` steht auf dem Textpreis 0.10, Audio-Input kostet dort 0.30.
- **Cache überlebt Modellwechsel hinter dem Alias.** Zitat-, Segment- und Folgenplan-Cache verwenden `self.model` (den Alias-String) in der Signatur (`src/gemini_integration.py`). Tauscht Google das Modell hinter dem Alias, liefert der Cache weiter alte Ergebnisse.
- **Tote Konfiguration.** `imagen_model = imagen-4.0-generate-001` liefert real 404, das Modell ist seit 2026-08-17 abgeschaltet. Es wird im Code nirgends aufgerufen.
- **Abschaltung.** `gemini-2.5-flash` endet am 2026-12-01 und wird dann zu `gemini-3.5-flash-lite` umgeleitet. Es steht nur in der Preistabelle und als Fallback-Familie.
- **Kostenschätzung.** `CostLedger` kennt einen Input-Preis pro Modell und unterscheidet nicht zwischen Audio- und Text-Input. Im Free Tier sind die Aufrufe laut Preisliste kostenlos, der Ledger zeigt trotzdem einen Schätzwert.

## Export und Reproduzierbarkeit

- **Abspielbarkeit von `high`.** `high` und `lossless` kodieren H.264 in `yuv444p`. Das ist eine bewusste Entscheidung vom 2026-04-25 (Schärfe vor Kompatibilität, siehe `SESSION_NOTES.md`). Browser, QuickTime und viele Mobilgeräte spielen solche Dateien nicht ab. Der Producer-Skill verlangt eine „abspielbare“ Datei in „hoher Qualität“; beides zugleich ist mit `high` nicht für jede Zielplattform erfüllt.
- **Bitidentität nur lokal belegt.** Belegt ist sie auf AMD Radeon RX Vega 10 (Treiber 30.0.13023.4001) mit FFmpeg 8.0.1, librosa 0.11.0, numpy 2.4.4 und Python 3.11.9. Über Maschinen, GPUs oder Treiber hinweg ist sie nicht geprüft.
- **Analyse-Cache ignoriert Bibliotheksversionen.** Der Schlüssel enthält keine librosa- oder numpy-Version. Nach einem Update können alte Einträge abweichende Werte liefern. Schlägt das Lesen der Datei fehl, fließt vom Inhalt nur die Dateigröße ein. Das mittlere MB wird erst ab 4 MB Dateigröße gehasht.
- **Adaptivität nur grob gemessen.** Die Korrelation zwischen Bildhelligkeit und RMS beträgt bei Musik mit `lumina_core` 0,23. Bei Podcast mit `voice_flow` liegt sie bei 0,09: dieser Visualizer reagiert über die Form, nicht über die Helligkeit. Ein aussagekräftiges Maß für „musikalisch sinnvoll“ fehlt.
- **GUI-Render nicht Ende-zu-Ende geprüft.** Geprüft sind der CLI-Export, der Start der GUI und der Projekt-Roundtrip. Ein aus der GUI ausgelöster Export ist es nicht.

## Installation und Tests

- **`requirements.lock` ist ein breiter `pip freeze`.** Er enthält ungenutzte Pakete wie dearpygui, easyocr, fastapi und Flask. Die Installation ist reproduzierbar, aber nicht minimal.
- **Konsolen-Skripte vermutlich defekt.** `pyproject.toml` deklariert `avp = "main:cli"`, paketiert aber nur `src*`. `main.py` und `config/` fehlen im Paket. Das ist aus der Konfiguration abgeleitet und nicht durch eine Installation geprüft.
- **Tests schreiben in echte GUI-Einstellungen.** `MainWindow` nutzt `QSettings("AudioVisualizerPro", …)`. GUI-Tests verändern so z. B. die zuletzt geöffneten Projekte in der Windows-Registry des Nutzers.

## Begriffe

- **Anzahl der Visualizer.** Das README nennt 26, `list_visualizers()` liefert 28 (zusätzlich `voice_line` für den Folgen-Look und das Beispielrezept `beispiel_puls`). Maßgeblich ist `list-visuals`.
- **Signature-Visualizer.** `list-visuals` markiert drei (`lumina_core`, `voice_flow`, `spectrum_genesis`), das README nennt „Signature Pro (8)“. Welche Menge gilt, entscheidet der Nutzer.
- **„Sample Rate“ der Analyse.** `analyze` meldet immer 44100 Hz, weil die Analyse resampelt, auch bei 48-kHz-Quellen. Der Wert beschreibt die Analyse, nicht die Datei.
