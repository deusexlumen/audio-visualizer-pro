"""
End-to-End Tests fuer die GPU-Rendering-Pipeline.

Diese Tests pruefen den kompletten Flow von Audio-Analyse bis Video-Export.
"""

import os
import subprocess
import tempfile
import wave
import struct
import numpy as np
import pytest

from main import cli
from click.testing import CliRunner
from src.intro_renderer import render_with_intro


def create_test_wav(path: str, duration: float = 2.0, sample_rate: int = 44100):
    """Erstellt eine einfache Test-WAV-Datei mit einem Sinus-Ton."""
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    # 440Hz Sinus + etwas Rauschen fuer realistischere Features
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    noise = 0.05 * np.random.randn(len(t))
    audio = tone + noise
    audio = np.clip(audio, -1.0, 1.0)
    
    # In 16-bit PCM umwandeln
    audio_int16 = (audio * 32767).astype(np.int16)
    
    with wave.open(path, 'w') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_int16.tobytes())


class TestEndToEnd:
    """End-to-End Tests fuer die komplette Pipeline."""
    
    @pytest.fixture
    def test_audio(self):
        """Erstellt eine temporäre Test-Audiodatei."""
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            create_test_wav(f.name, duration=1.5)
            yield f.name
        os.unlink(f.name)
    
    @pytest.fixture
    def runner(self):
        """Click Test-Runner."""
        return CliRunner()
    
    def test_ffmpeg_check_passes(self, runner):
        """FFmpeg-Check sollte bestehen, wenn FFmpeg installiert ist."""
        result = runner.invoke(cli, ['analyze', '--help'])
        # Wenn FFmpeg fehlt, wuerde bereits der Import oder der Check fehlschlagen
        assert result.exit_code == 0
    
    def test_list_visuals_shows_gpu_visualizers(self, runner):
        """list-visuals sollte GPU-Visualizer anzeigen."""
        result = runner.invoke(cli, ['list-visuals'])
        assert result.exit_code == 0
        assert "lumina_core" in result.output
        assert "voice_flow" in result.output
        assert "spectrum_genesis" in result.output
        assert "spectrum_bars" in result.output
    
    def test_create_template_generates_file(self, runner):
        """create-template sollte eine neue Datei erstellen."""
        test_name = "test_e2e_visualizer"
        target = f"src/gpu_visualizers/{test_name}.py"
        
        try:
            result = runner.invoke(cli, ['create-template', test_name])
            assert result.exit_code == 0
            assert os.path.exists(target)
            content = open(target).read()
            assert "BaseGPUVisualizer" in content
            assert test_name in content
        finally:
            if os.path.exists(target):
                os.unlink(target)

    @pytest.mark.gpu
    def test_create_visualizer_generates_and_smoke_tests(self, runner, require_gpu):
        """create-visualizer sollte Datei erstellen, registrieren und smoke-testen."""
        import sys
        from src.gpu_visualizers import refresh_registry

        test_name = "test_e2e_wizard_visualizer"
        target = f"src/gpu_visualizers/{test_name}.py"

        try:
            result = runner.invoke(cli, [
                'create-visualizer', test_name,
                '--type', 'shader',
                '--target-dir', 'src/gpu_visualizers',
            ])
            assert result.exit_code == 0, f"Output: {result.output}"
            assert os.path.exists(target)
            assert "Auto-Registrierung erfolgreich" in result.output
            assert "Smoke-Test bestanden" in result.output

            # Der neue Visualizer sollte in der Registry sein
            refresh_registry()
            from src.gpu_visualizers import list_visualizers
            assert test_name in list_visualizers()
        finally:
            if os.path.exists(target):
                os.unlink(target)
            sys.modules.pop(f"src.gpu_visualizers.{test_name}", None)
            refresh_registry()
    
    def test_analyze_shows_features(self, runner, test_audio):
        """analyze sollte Audio-Features anzeigen."""
        result = runner.invoke(cli, ['analyze', test_audio])
        assert result.exit_code == 0
        assert "Audio-Analyse Ergebnisse" in result.output
        assert "RMS:" in result.output
        assert "Onset:" in result.output
        assert "Transient:" in result.output
        assert "Voice Clarity:" in result.output
    
    @pytest.mark.timeout(120)
    @pytest.mark.gpu
    def test_render_preview_creates_video(self, runner, test_audio, require_gpu):
        """Preview-Rendering sollte ein valides MP4 erstellen."""
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
            output_path = f.name
        
        try:
            result = runner.invoke(cli, [
                'render', test_audio,
                '--visual', 'spectrum_bars',
                '--output', output_path,
                '--preview',
                '--preview-duration', '1.0',
                '--resolution', '640x360',
                '--fps', '30',
            ])
            
            assert result.exit_code == 0, f"Output: {result.output}"
            assert os.path.exists(output_path)
            # Datei sollte nicht leer sein (> 1KB fuer 1 Sekunde Video)
            assert os.path.getsize(output_path) > 1024
            assert "Fertig!" in result.output
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    @pytest.mark.gpu
    def test_render_with_params(self, runner, test_audio, require_gpu):
        """Rendering mit custom Parametern sollte funktionieren."""
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
            output_path = f.name
        
        try:
            result = runner.invoke(cli, [
                'render', test_audio,
                '--visual', 'spectrum_bars',
                '--output', output_path,
                '--preview',
                '--preview-duration', '0.5',
                '--resolution', '320x180',
                '--fps', '15',
                '--param', 'bar_count=20',
                '--param', 'smoothing=0.5',
            ])
            
            assert result.exit_code == 0, f"Output: {result.output}"
            assert os.path.exists(output_path)
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)
    
    @pytest.mark.gpu
    def test_render_invalid_visualizer_fallback(self, runner, test_audio, require_gpu):
        """Ungueltiger Visualizer sollte sinnvoll behandelt werden.

        Reihenfolge wichtig: Die GPU-Tests auf Modulebene danach sind der
        einzige Regressionsschutz fuer die Kontextfreigabe im CLI-Render
        (bc2d1f9) – ohne Freigabe scheitern sie mit 'cannot create program'.
        """
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
            output_path = f.name
        
        try:
            result = runner.invoke(cli, [
                'render', test_audio,
                '--visual', 'nonexistent_visualizer_12345',
                '--output', output_path,
                '--preview',
                '--preview-duration', '0.5',
                '--resolution', '320x180',
            ])
            
            # Sollte fehlschlagen, aber nicht crashen
            assert result.exit_code != 0 or not os.path.exists(output_path)
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    @pytest.mark.timeout(180)
    @pytest.mark.gpu
    def test_render_with_intro_creates_video(self, test_audio, require_gpu):
        """Render + Intro vorne dran setzen sollte ein valides MP4 erzeugen."""
        with tempfile.TemporaryDirectory() as tmpdir:
            intro_path = os.path.join(tmpdir, "intro.mp4")
            main_path = os.path.join(tmpdir, "main.mp4")
            final_path = os.path.join(tmpdir, "final.mp4")

            # Haupt-Video in separatem Prozess rendern, damit der GPU-Kontext
            # zwischen den E2E-Tests nicht haengen bleibt.
            result = subprocess.run([
                'python', '-m', 'main',
                'render', test_audio,
                '--visual', 'spectrum_bars',
                '--output', main_path,
                '--preview',
                '--preview-duration', '1.0',
                '--resolution', '640x360',
                '--fps', '30',
            ], capture_output=True, text=True)
            assert result.returncode == 0, f"Main-Render fehlgeschlagen: {result.stdout}\n{result.stderr}"
            assert os.path.exists(main_path)

            # Intro-Video ohne Ton erzeugen
            subprocess.run([
                'ffmpeg', '-y',
                '-f', 'lavfi', '-i', 'testsrc=duration=1:size=640x360:rate=30',
                '-pix_fmt', 'yuv420p',
                intro_path,
            ], check=True, capture_output=True)
            assert os.path.exists(intro_path)

            # Intro vor das Hauptvideo setzen
            render_with_intro(intro_path, main_path, final_path, fade_duration=0.3)

            assert os.path.exists(final_path)
            assert os.path.getsize(final_path) > 1024

            # Dauer sollte ca. Intro + Hauptvideo minus Fade sein (> 1.5s)
            from src.intro_renderer import get_media_info
            info = get_media_info(final_path)
            assert info["duration"] >= 1.5


def _video_frames(path: str) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return int(out)


def _rendered_frames(audio_path: str, fps: int = 30) -> int:
    """Framezahl, die der Renderer fuer die Audiodatei erzeugt (aus der Analyse)."""
    from src.analyzer import AudioAnalyzer
    return AudioAnalyzer().analyze(audio_path, fps=fps).frame_count


@pytest.mark.timeout(180)
@pytest.mark.gpu
def test_export_behaelt_alle_gerenderten_frames_bei_aac(tmp_path, require_gpu):
    """Regression: Beim Muxen mit AAC-Quelle schnitt -shortest die letzten
    Frames ab (3 s AAC: 91 gerendert, 89 im Video)."""
    wav = tmp_path / "ton.wav"
    create_test_wav(str(wav), duration=3.0)
    aac = tmp_path / "ton.m4a"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "aac", str(aac)],
        check=True,
    )
    out = tmp_path / "out.mp4"
    result = CliRunner().invoke(cli, [
        "render", str(aac), "--visual", "spectrum_bars", "-o", str(out),
        "--resolution", "320x180", "--fps", "30",
    ])
    assert result.exit_code == 0, result.output
    assert _video_frames(str(out)) == _rendered_frames(str(aac))


@pytest.mark.timeout(180)
@pytest.mark.gpu
def test_preview_schneidet_audio_auf_videolaenge(tmp_path, require_gpu):
    """Die Vorschau (1 s Video aus 3 s Audio) endet mit dem Video, nicht mit dem Ton."""
    wav = tmp_path / "ton.wav"
    create_test_wav(str(wav), duration=3.0)
    out = tmp_path / "preview.mp4"
    result = CliRunner().invoke(cli, [
        "render", str(wav), "--visual", "spectrum_bars", "-o", str(out),
        "--preview", "--preview-duration", "1.0",
        "--resolution", "320x180", "--fps", "30",
    ])
    assert result.exit_code == 0, result.output
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True).stdout)
    assert _video_frames(str(out)) == 30
    assert dur == pytest.approx(1.0, abs=0.05)


@pytest.mark.timeout(180)
@pytest.mark.gpu
def test_abgebrochener_export_hat_keinen_ton_ueber_das_videoende(tmp_path, require_gpu):
    """Regression aus dem Review: Nach Abbruch darf der Mux die Ausgabe nicht
    auf die geplante Laenge (-t) strecken; der Ton endet mit dem Video."""
    import threading
    from src.gpu_renderer import GPUBatchRenderer

    wav = tmp_path / "ton.wav"
    create_test_wav(str(wav), duration=3.0)
    out = tmp_path / "abbruch.mp4"
    cancel = threading.Event()

    def progress(frame, total):
        if frame >= 15:
            cancel.set()

    renderer = GPUBatchRenderer(width=320, height=180, fps=30)
    try:
        renderer.render(audio_path=str(wav), visualizer_type="spectrum_bars",
                        output_path=str(out), progress_callback=progress,
                        cancel_event=cancel)
    finally:
        renderer.release()

    def stream_duration(kind):
        return float(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", kind,
             "-show_entries", "stream=duration", "-of", "csv=p=0", str(out)],
            capture_output=True, text=True, check=True).stdout)

    assert _video_frames(str(out)) < 90
    assert stream_duration("a") <= stream_duration("v") + 0.1
