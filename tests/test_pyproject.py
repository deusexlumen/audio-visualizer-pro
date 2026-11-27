"""pyproject.toml muss die Paket-Metadaten-Validierung bestehen.

Regression: Der ungueltige Classifier 'Intended Audience :: Content Creators'
liess 'pip install .' schon beim Metadaten-Schritt scheitern.
"""

from pathlib import Path

from setuptools.config.pyprojecttoml import read_configuration


def test_pyproject_ist_gueltig():
    read_configuration(Path(__file__).resolve().parent.parent / "pyproject.toml")


def test_cli_module_und_ressourcen_sind_paketiert():
    cfg = read_configuration(Path(__file__).resolve().parent.parent / "pyproject.toml")
    setuptools = cfg["tool"]["setuptools"]
    assert "main" in (setuptools.get("py-modules") or [])
    assert "config" in setuptools["packages"]
    assert "assets" in setuptools["packages"]
    assert "*.json" in setuptools["package-data"]["config"]
    assert cfg["project"]["scripts"] == {"avp": "main:cli_entry", "audio-visualizer": "main:cli_entry"}
