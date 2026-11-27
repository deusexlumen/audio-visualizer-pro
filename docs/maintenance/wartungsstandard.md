# Wartungsstandard (Pilot: Audio Visualizer Pro, 2026-11-27)

Übertragbarer Ablauf für einen Wartungsdurchlauf in einem Repository. Entstanden aus diesem Pilotlauf; **nicht** über den Skill `/retro` erzeugt (der ist nur vom Nutzer aufrufbar). Ergebnisse des Pilotlaufs: [`2026-11-27-bericht.md`](2026-11-27-bericht.md).

## 1. Sichern, bevor etwas passiert

1. Commit-SHA, Branches, Worktrees und `git status` erfassen; `git fetch`, Abstand zu `origin` notieren.
2. Uncommittete Nutzerarbeit als Patch plus Tar **außerhalb** des Repos sichern.
3. Wartung in einem eigenen Worktree auf einem eigenen Branch ab `origin/<default>`. Der Checkout des Nutzers bleibt unberührt. Kein Push und kein PR ohne Auftrag.

Fertig, wenn ein Backup-Ordner mit `HEAD.txt`, `status.txt`, Patch und Tar existiert und der Worktree sauber ist.

## 2. Baseline messen, nicht lesen

1. Werkzeugregister konsultieren (`agent-tools/tool-registry`), Interpreter mit den Projektabhängigkeiten bestimmen.
2. Volle Testsuite auf dem unveränderten Stand laufen lassen, Ergebnis als Log ablegen. Den WIP-Checkout getrennt testen, damit vorbestehende Defekte und Nutzer-WIP nicht als eigene Regressionen erscheinen.
3. Die echten Benutzerwege ausführen (CLI-Befehle inkl. `--help`, GUI-Start, echter Export) statt nur Unit-Tests.
4. Externe Abhängigkeiten (Modelle, APIs, Preise) gegen offizielle Quellen prüfen und nur kostenlose Metadaten-Aufrufe verwenden. Nicht Auflösbares heißt UNVERIFIED.

## 3. Defekte: Schleife vor Theorie

Pro Defekt: ein enger, roter Feedback-Loop (Befehl, der das Symptom zeigt) → Hypothesen mit Vorhersage → Probe → Regressionstest an der echten Naht. Der Test muss nachweislich **rot auf dem alten Code** sein; dazu den Fix kurz zurücknehmen. Ein Test, der aus dem falschen Grund rot ist, zählt nicht. Fixes klein, einzeln committen, Ursache in der Commit-Nachricht.

## 4. Reproduzierbarkeit, Generalisierbarkeit, Adaptivität getrennt belegen

- **Reproduzierbar**: identischer Lauf zweimal → Byte- oder Inhalts-Hash vergleichen; Umgebung (Treiber, Bibliotheken, Tools) mitprotokollieren.
- **Generalisierbar**: ≥ 3 verschiedene Eingaben plus Randfälle (Abtastrate, Mono, Format, krumme Länge) mit demselben Befehl, ohne Codeänderung.
- **Adaptiv**: messbare Reaktion auf die Eingabe; schwache Maße als PARTIAL kennzeichnen statt schönrechnen.

## 5. Wissensbasis für Agenten

1. **Vor** dem Umschreiben Orientierungsfragen mit Ground Truth (Datei:Zeile) festlegen und einen frischen Agenten auf dem alten Stand laufen lassen.
2. `AGENTS.md` = kompakter Einstieg (Identität, Grenzen, Landkarte, Datenfluss, Invarianten, Verifikation); Details hinter Verweisen in `docs/agents/`. Modellspezifische Dateien (`CLAUDE.md`) nur als Verweis plus echte Ergänzungen.
3. Zahlen, Listen und Dateibäume, die der Code liefert, nicht abschreiben, sondern auf den Befehl verweisen (`list-visuals`, `--help`).
4. Jede Invariante am Code oder an einem echten Lauf prüfen; Ungeprüftes in eine Lückenliste, nicht in den Einstieg.
5. Glossar nur aus Begriffen, die im Code vorkommen; Doppelbedeutungen trennen.
6. Mechanischer Drift-Schutz: Test, dass Agenten-Dokumente nur existierende Pfade nennen.
7. Denselben Orientierungstest auf dem neuen Stand wiederholen und vergleichen.

## 6. Abnahme

Drei Dimensionen getrennt bewerten: **A** technische Integrität, **B** semantische Integrität, **C** Reproduzierbarkeit. Jedes Ergebnis als DONE, PARTIAL oder BLOCKED einstufen. Zweiachsiges Review (Standards / Auftrag) mit getrennten Sub-Agenten. Abnahmepaket für einen unabhängigen Prüfer als Datei, ohne externe Übertragung.

## Stolpersteine aus dem Pilot

- Windows-Pipes sind cp1252: CLI-Ausgaben mit Symbolen brechen ab, sobald ein Agent sie umleitet.
- `ffmpeg -shortest` schneidet bei AAC-Quellen Endframes ab; die Länge explizit mit `-t` setzen.
- Modell-Aliasse (`*-latest`) verbergen das echte Modell; Preise und Caches, die am Alias hängen, driften still.
- Tests, die echte Benutzereinstellungen (Registry, QSettings) beschreiben, verändern die Umgebung des Nutzers.
