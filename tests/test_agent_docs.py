"""Die Agenten-Dokumente duerfen nur auf existierende Pfade verweisen.

Hintergrund: CLAUDE.md verwies auf ein nicht (mehr) existierendes
`cognitive_core/` im Repo-Root; solche Drift faellt hier mechanisch auf.
"""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
DOCS = ["AGENTS.md", "CLAUDE.md", "GLOSSARY.md", *sorted(
    str(p.relative_to(REPO)) for p in (REPO / "docs" / "agents").glob("*.md"))]

# Backtick-Pfade mit Repo-Wurzel-Praefix und Markdown-Links auf lokale Dateien
_PREFIXES = ("src/", "config/", "tests/", "tools/", "docs/", "build/", ".agents/", ".github/")
_TICK = re.compile(r"`([^`\s<>*]+)`")
_LINK = re.compile(r"\]\(([^)#\s]+)\)")


def _referenced_paths(doc: Path):
    text = doc.read_text(encoding="utf-8")
    for m in _TICK.finditer(text):
        token = m.group(1).rstrip(".,;:")
        is_dir = token.endswith("/") and "." not in token.rstrip("/")
        if token.startswith(_PREFIXES) or is_dir or token in ("main.py", "gui.py", "SKILL.md"):
            yield token.split("::")[0], REPO
    for m in _LINK.finditer(text):
        target = m.group(1)
        if not target.startswith(("http://", "https://", "mailto:")):
            yield target, doc.parent


@pytest.mark.parametrize("doc", DOCS)
def test_agenten_doku_verweist_nur_auf_existierende_pfade(doc):
    missing = [ref for ref, base in _referenced_paths(REPO / doc)
               if not (base / ref).exists()]
    assert not missing, f"{doc} verweist auf fehlende Pfade: {missing}"
