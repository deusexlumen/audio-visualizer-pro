# GPU-Visualizer schreiben und ändern

Gilt für Arbeit in `src/gpu_visualizers/` und an der Audioanalyse. Einstieg: [`AGENTS.md`](../../AGENTS.md).

## Ablauf: neuen Visualizer anlegen

1. Gerüst erzeugen: `python main.py create-visualizer mein_visualizer --type shader` (minimal: `create-template`).
2. Die erzeugte Datei `mein_visualizer.py` in `src/gpu_visualizers/` implementieren (Skelett unten).
3. Registrierung erfolgt per Auto-Discovery beim Import (`_discover_visualizers` in `src/gpu_visualizers/__init__.py`). Einträge in `_MANUAL_VISUALIZER_MAP` haben Vorrang und bleiben nur aus Kompatibilität.
4. Fertig, wenn `python main.py list-visuals` den Namen zeigt und `pytest tests/test_visuals.py` grün ist. Der Test rendert jeden registrierten Visualizer in ein 640×480-FBO und prüft Pixel auf Sichtbarkeit und NaN-Freiheit.

## Vertrag von `render()`

- `render(features: dict, time: float)` zeichnet **einen** Frame in den gerade gebundenen OpenGL-Framebuffer. Es gibt keinen Rückgabewert.
- Ausgabe ist HDR (Float16-FBO): Shader enden ohne `clamp`. Tonemapping, Grading, Bloom und Nachbearbeitung macht zentral der Renderer.
- Zufall nur mit festem Seed (z. B. `np.random.default_rng(self._SEED)` wie in `particle_swarm.py`). Sonst sind Exporte nicht wiederholbar. Achtung: das von `create-visualizer` erzeugte Partikel-Gerüst nutzt ungeseedetes `np.random.rand`.

## Gemeinsame Bausteine aus `base.py`

- `create_fullscreen_quad(ctx, prog)` / `create_textured_quad(ctx, prog)` für das Quad-Setup.
- `compose_fragment(body, includes=(...))` mit `LYGIA_MATH_GLSL`, `LYGIA_NOISE_GLSL`, `LYGIA_SDF_GLSL`, `SHADER_COMMON_GLSL` (`aastep`/`aafill`, `tonemapACES`, `hash12`, Dithering).
- `self._features_at_time(features, time)` liefert die skalaren Features des Frames.

```python
import moderngl
from .base import BaseGPUVisualizer, create_fullscreen_quad

class MeinVisualizer(BaseGPUVisualizer):
    """Dokumentation hier."""

    # Parameter: (default, min, max, step) – erscheinen automatisch als GUI-Regler
    PARAMS = {
        "intensity": (1.0, 0.0, 3.0, 0.1),
    }

    def _setup(self):
        self.prog = self.ctx.program(vertex_shader=..., fragment_shader=...)
        self.vao, self.vbo = create_fullscreen_quad(self.ctx, self.prog)

    def render(self, features: dict, time: float):
        f = self._features_at_time(features, time)
        self.prog["u_time"].value = time
        self.prog["u_rms"].value = f["rms"]
        self.prog["u_resolution"].value = (self.width, self.height)
        self.vao.render(mode=moderngl.TRIANGLE_STRIP)
```

Parameter liest ein Visualizer aus `self.params` (Merge aus `EFFECTS`, `COLOR_PARAMS`, `PARAMS`). Die gültigen Parameter eines Visualizers stehen ausschließlich in seinem `PARAMS`-Dict.

## Feature-Keys

Pro Frame von `_features_at_time` / `_get_feature_at_frame` geliefert:

| Key | Bereich | Bedeutung |
|-----|---------|-----------|
| `rms` | 0–1 | Lautheit |
| `onset` | 0–1 | Einsatz-Stärke |
| `chroma` | Array[12] | Tonhöhenklassen C … H |
| `spectral_centroid` | 0–1 | Klanghelligkeit |
| `spectral_rolloff` | 0–1 | Bandbreite |
| `transient` | 0–1 | Kick-/Snare-Transienten |
| `voice_clarity` | 0–1 | Sprachpräsenz |
| `voice_band` | 0–1 | Energie im Sprachband |
| `beat_intensity` | 0–1 | abklingende Beat-Hüllkurve |
| `zero_crossing_rate` | 0–1 | Geräusch- vs. Tonanteil |
| `mfcc0` | float | erster MFCC-Koeffizient (grobe Klangfarbe) |
| `tempo` | BPM | global, pro Frame wiederholt |
| `mode` | str | `music` / `speech` / `hybrid` |

Nur im vollständigen `features`-Dict (nicht pro Frame): `beat_frames`, `mfcc` (komplett), `tempogram`, `fps`, `frame_count`, `duration`. Quelle der Wahrheit: `build_features_dict` in `src/render_common.py`.

## Audioanalyse erweitern

1. Feld in `AudioFeatures` (`src/types.py`) ergänzen.
2. Extraktion in `src/analyzer.py` ergänzen; Signatur von `analyze()` unverändert lassen.
3. `CACHE_VERSION` in `src/analyzer.py` erhöhen. Der Cache-Schlüssel (`_get_cache_path`) ist ein MD5 aus Dateigröße, Teilen des Dateiinhalts (erstes/mittleres/letztes MB), fps, ema_alpha und `CACHE_VERSION`. Ohne erhöhte Version liefern alte Cache-Einträge (unter `%LOCALAPPDATA%`, siehe `src/paths.py`) das neue Feld nicht.
4. Feld in `build_features_dict` (`src/render_common.py`) durchreichen.
