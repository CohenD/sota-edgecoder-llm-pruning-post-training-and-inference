"""Every first-party skill and agent must have frontmatter that is valid YAML with name and description."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted(ROOT.glob(".claude/skills/*/SKILL.md")) + sorted(ROOT.glob(".claude/agents/*.md"))


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_frontmatter_parses(path):
    m = re.search(r"^---\n(.*?)\n---", path.read_text(), re.S)
    assert m, "missing frontmatter"
    meta = yaml.safe_load(m.group(1))
    assert meta.get("name") and meta.get("description")
