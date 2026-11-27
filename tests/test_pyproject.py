"""pyproject.toml muss die Paket-Metadaten-Validierung bestehen.

Regression: Der ungueltige Classifier 'Intended Audience :: Content Creators'
liess 'pip install .' schon beim Metadaten-Schritt scheitern.
"""

from pathlib import Path

from setuptools.config.pyprojecttoml import read_configuration


def test_pyproject_ist_gueltig():
    read_configuration(Path(__file__).resolve().parent.parent / "pyproject.toml")
