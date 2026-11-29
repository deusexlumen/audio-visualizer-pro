# Unabhängige Abnahme – Auftrag an GPT-6.2

Kopierbarer Prüfauftrag. Wurde **nicht** übertragen; der Nutzer startet die Abnahme selbst.

---

Du bist unabhängiger Abnahmeprüfer für einen Wartungsdurchlauf am Repository `deusexlumen/audio-visualizer-pro`, Branch `maintenance/2026-11-27-pilot` (Basis `8a8679d`). Vertraue keiner Behauptung im Bericht ohne eigenen Beleg.

Lies zuerst `docs/maintenance/2026-11-27-bericht.md`, dann `AGENTS.md`.

Rohbelege liegen nur auf dem Rechner des Nutzers unter `C:/Users/Buxe/Projects/_wartung_backup/`: `logs/` (Testläufe), `prod/` (Exporte R1–R4, `verify*.txt`, `adaptivity.txt`, `gui_out/`, Skripte `run_matrix.sh`, `verify.sh`, `gui_export.py`), `prod/final/` (F1–F5), `orientation/` (Fragen, Ground Truth, Agentenberichte, Spec). Ohne Zugriff darauf alle Messwerte selbst neu erzeugen. GPU-Prüfungen brauchen OpenGL 3.3 und FFmpeg.

Prüfe drei Dimensionen getrennt und vergib je **bestanden / teilweise / nicht bestanden** mit Begründung:

**A – Technische Integrität**
1. `git diff 8a8679d...HEAD` lesen. Ist jede Codeänderung durch einen Regressionstest gedeckt, der auf `8a8679d` rot und auf `HEAD` grün ist? Prüfe mindestens `tests/test_e2e.py::test_export_behaelt_alle_gerenderten_frames_bei_aac` durch Ausführen auf beiden Ständen (benötigt GPU + FFmpeg).
2. `pytest tests/ -m "not gpu"` und, falls GPU vorhanden, `pytest tests/` ausführen.
3. Einen echten Export erzeugen und prüfen: `ffprobe` (Streams, `nb_frames`), `ffmpeg -v error -xerror -i <datei> -f null -` ohne Ausgabe.

**B – Semantische Integrität**
1. Jede Aussage in `AGENTS.md`, `GLOSSARY.md`, `docs/agents/*.md` gegen den Code prüfen. Falsche oder ungeprüfte Aussagen auflisten.
2. Widersprüche zwischen `README.md`, `AGENTS.md`, `CLAUDE.md`, `.agents/skills/audio-visualizer-producer/SKILL.md` suchen.
3. Beantworte als frischer Agent nur mit den Agenten-Dokumenten und gezieltem Code-Lesen: Wo entsteht der Analyse-Cache-Schlüssel? Was ist der `render()`-Vertrag eines Visualizers? Wer gewinnt bei `--config` + `--visual`? Wie prüft man einen Export?

**C – Reproduzierbarkeit**
1. Denselben Export zweimal unter identischen Bedingungen erzeugen und Datei-Hash bzw. `-f framemd5` vergleichen.
2. Mindestens drei unterschiedliche Tonspuren (z. B. `tests/golden/audio/*.m4a`, dazu eine Mono-WAV mit 22,05 kHz) ohne Codeänderung exportieren; Frames = erwartete Frames.
3. Prüfen, ob die im Bericht als UNVERIFIED oder PARTIAL markierten Punkte korrekt eingestuft sind und ob ein als DONE markierter Punkt in Wahrheit unbelegt ist.

Melde zusätzlich: Scope-Verletzungen (neue Features, Produktentscheidungen ohne Nutzer, Test-Abschwächungen), und ob die Arbeit des Nutzers im Haupt-Checkout unberührt blieb. Antworte auf Deutsch, mit Fundstellen.
