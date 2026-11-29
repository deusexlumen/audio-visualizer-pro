# Audio Visualizer Pro

Verwandelt eine Tonspur (Podcast-Folge oder Musikstück) in ein audio-reaktives Video. Musik ist ein Anwendungsfall, nicht der Hauptzweck.

## Eingabe und Analyse

**Tonspur**:
Die Audiodatei, aus der ein Video entsteht; sie bleibt unverändert und liefert den Ton des Exports.
_Avoid_: Song (wenn Podcasts mitgemeint sind)

**Audio-Feature**:
Ein pro Video-Frame gemessener Wert der Tonspur (z. B. Lautheit, Onset, Chroma, Sprachpräsenz).
_Avoid_: Signal, Metrik

**Analyse**:
Die einmalige Messung aller Audio-Features einer Tonspur bei gegebener Bildrate.

**Analyse-Cache**:
Gespeichertes Ergebnis einer Analyse, gültig für genau diesen Dateiinhalt und diese Bildrate.

**Modus**:
Die Einordnung einer Tonspur als `speech`, `music` oder `hybrid`.
_Avoid_: Typ, Genre

## Bild

**Visualizer**:
Ein benanntes, audio-reaktives Bildmotiv, das pro Frame aus Audio-Features gezeichnet wird.
_Avoid_: Effekt, Visual, Shader (der Shader ist nur seine Umsetzung)

**Signature-Visualizer**:
Ein vom Projekt empfohlener Visualizer; die CLI markiert ihn in `list-visuals`.

**Archetyp**:
Eine Visualizer-Familie aus Version 3.2, die ein Bildmotiv statt einer Spektraldarstellung zeigt.

**Rezept**:
Ein deklarativ aus Bausteinen zusammengesetzter Visualizer, gespeichert als JSON.
_Avoid_: Composite, Vorlage

**Baustein**:
Ein wiederverwendbares Bildelement (Ring, Kern-Glow, Welle, Balken, Partikel, Nebelfeld), aus dem Rezepte bestehen.

**Visualizer-Studio**:
Der GUI-Baukasten, in dem aus Bausteinen ein Rezept entsteht.
_Avoid_: Studio (ohne Zusatz)

**Studio-Engine**:
Der qualitätsgesicherte Renderweg Probe → Solve → ein Render → Verify mit Prüfprotokoll.
_Avoid_: Studio (ohne Zusatz)

**Look**:
Die Gesamtgestaltung eines Videos: `classic` (Visualizer bildfüllend) oder `episode` (Folgen-Look).

**Nachbearbeitung**:
Bildkorrektur nach dem Visualizer (Kontrast, Sättigung, Körnung, Vignette u. a.).
_Avoid_: Post-FX, Filter

## Podcast

**Folge**:
Eine Podcast-Episode als Ganzes, gestaltet im Folgen-Look.
_Avoid_: Episode (im Deutschen), Show

**Folgen-Look**:
Der Look für Podcast-Folgen mit Standbild, Zitat-Bühne und Kapitel-Karte.

**Zitat**:
Eine zeitlich verankerte Textstelle der Tonspur, die im Bild erscheint (`kind: quote`).
_Avoid_: Quote (im Deutschen), Untertitel

**Bühnen-Satz**:
Ein ganzer Satz, der im Folgen-Look groß auf der Bühne steht (`kind: stage`).

**Kapitel**:
Ein benannter Zeitabschnitt einer Folge; erscheint als Kapitel-Karte und als YouTube-Kapiteltext.

**Intro**:
Ein vorhandenes Video, das vor das gerenderte Video gesetzt wird.

## Ablauf und Ergebnis

**Preset**:
Eine geprüfte JSON-Konfiguration für einen Renderauftrag (`config/*.json`).
_Avoid_: Config (wenn die Datei gemeint ist), Template

**Projekt**:
Der gespeicherte GUI-Zustand (`.avproj`), aus dem sich die Sitzung wiederherstellen lässt.

**Vorschau**:
Ein kurzer Render (Standard 5 s) zur Sichtprüfung vor dem Export.
_Avoid_: Preview-Render, Test-Render

**Export**:
Das fertige MP4 mit Bild und Tonspur.
_Avoid_: Output, Rendering (für die Datei)

**Auto-Modus**:
Die Empfehlung von Visualizer, Farben und Parametern aus der Analyse einer Tonspur.

**KI-Funktionen**:
Optionale Aufrufe an Gemini (Transkript, Zitate, Folgenplan); sie übertragen die Tonspur an Google.

**Golden-Set**:
Die festen Referenz-Tonspuren und -Bilder in `tests/golden/`, an denen Qualität gemessen wird.
