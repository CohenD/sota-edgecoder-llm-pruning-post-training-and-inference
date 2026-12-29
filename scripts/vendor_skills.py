"""Vendor reviewed third-party skills from pinned clones, with patches and provenance.

    python scripts/vendor_skills.py --clones $SCRATCH/skills_review [--check]

Reads `third_party/skills/manifest.yaml`. For each source it:
1. verifies that the local clone is at the pinned commit,
2. copies the listed skill folders:
   - `install` entries go to `.claude/skills/<name>/` and are listed in every session;
   - `catalog` entries go to `third_party/skills/<source>/<name>/` and are read on demand only,
3. copies **Markdown only** unless the entry sets `include_scripts: true` after a script review
   (scripts are an execution surface),
4. applies the declared patches (strip sections, drop frontmatter keys, replace text, override
   the description, append local notes),
5. adds provenance to the frontmatter and copies the upstream license files.

`--check` reports drift without writing. The script never executes anything from a clone.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "third_party/skills/manifest.yaml"
FM = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def split_frontmatter(text: str) -> tuple[dict, str]:
    m = FM.match(text)
    if not m:
        return {}, text
    return yaml.safe_load(m.group(1)) or {}, text[m.end() :]


def join_frontmatter(meta: dict, body: str) -> str:
    fm = yaml.safe_dump(meta, sort_keys=False, width=100, allow_unicode=True).strip()
    return f"---\n{fm}\n---\n{body}"


def strip_section(body: str, heading: str) -> tuple[str, bool]:
    """Remove a Markdown section (heading line through the next heading of equal/higher level)."""
    lines = body.split("\n")
    level = len(heading) - len(heading.lstrip("#"))
    out, skipping, hit = [], False, False
    for line in lines:
        if line.strip() == heading.strip():
            skipping, hit = True, True
            continue
        if skipping and re.match(rf"^#{{1,{level}}} ", line):
            skipping = False
        if not skipping:
            out.append(line)
    return "\n".join(out).rstrip() + "\n", hit


def patch_skill_md(text: str, entry: dict, source: dict) -> str:
    meta, body = split_frontmatter(text)
    for heading in entry.get("strip_sections", []) + source.get("strip_sections", []):
        body, hit = strip_section(body, heading)
        if not hit and heading in entry.get("strip_sections", []):
            raise SystemExit(f"{entry['path']}: section {heading!r} not found")
    for key in entry.get("drop_keys", []) + source.get("drop_keys", []):
        meta.pop(key, None)
    for old, new in entry.get("replace", []):
        if old not in body:
            raise SystemExit(f"{entry['path']}: replace target not found: {old[:60]!r}")
        body = body.replace(old, new)
    if "description" in entry:
        meta["description"] = entry["description"].strip()
    if "name" in entry:
        meta["name"] = entry["name"]
    meta["license"] = entry.get("license") or meta.get("license") or source["license"]
    md = meta.get("metadata") or {}
    md.update(
        {
            "vendored-from": f"{source['repo']}@{source['commit']}",
            "vendored-path": entry["path"],
            "vendored-review": source["reviewed"],
            "local-patches": entry.get("patch_summary", "see third_party/skills/manifest.yaml"),
        }
    )
    meta["metadata"] = md
    notes = entry.get("notes", []) + source.get("notes", [])
    if notes:
        body = body.rstrip() + "\n\n## Local notes (added when vendored into this repo)\n\n"
        body += "\n".join(f"- {n.strip()}" for n in notes) + "\n"
    return join_frontmatter(meta, body)


def vendor_entry(clone: Path, source: dict, entry: dict, dest: Path, check: bool) -> list[str]:
    src = clone / entry["path"]
    if not (src / "SKILL.md").exists():
        raise SystemExit(f"missing {src}/SKILL.md")
    files = [
        p
        for p in sorted(src.rglob("*"))
        if p.is_file() and (entry.get("include_scripts") or p.suffix.lower() == ".md")
    ]
    exclude = set(entry.get("exclude", []))
    rendered: dict[Path, str] = {}
    for p in files:
        rel = p.relative_to(src)
        if str(rel) in exclude or any(str(rel).startswith(e.rstrip("/") + "/") for e in exclude):
            continue
        text = p.read_text()
        if rel.name == "SKILL.md" and rel.parent == Path("."):
            text = patch_skill_md(text, entry, source)
        rendered[dest / rel] = text
    drift = []
    existing = {p for p in dest.rglob("*") if p.is_file()} if dest.exists() else set()
    for path, text in rendered.items():
        if not path.exists() or path.read_text() != text:
            drift.append(str(path.relative_to(ROOT)))
    drift += [str(p.relative_to(ROOT)) for p in existing - set(rendered)]
    if not check:
        if dest.exists():
            shutil.rmtree(dest)
        for path, text in rendered.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    return drift


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clones", required=True, help="dir holding <owner>__<repo> clones")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    manifest = yaml.safe_load(MANIFEST.read_text())
    all_drift = []
    for source in manifest["sources"]:
        clone = Path(a.clones) / source["clone_dir"]
        head = subprocess.run(
            ["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        if head != source["commit"]:
            raise SystemExit(f"{clone}: HEAD {head} != pinned {source['commit']}")
        lic_dir = ROOT / "third_party/skills" / source["id"]
        for lf in source.get("license_files", []):
            target = lic_dir / Path(lf).name
            if not a.check:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(clone / lf, target)
        for entry in source.get("install", []):
            name = entry.get("name", Path(entry["path"]).name)
            all_drift += vendor_entry(clone, source, entry, ROOT / ".claude/skills" / name, a.check)
        for entry in source.get("catalog", []):
            name = entry.get("name", Path(entry["path"]).name)
            all_drift += vendor_entry(clone, source, entry, lic_dir / name, a.check)
    if a.check and all_drift:
        print("drift:\n  " + "\n  ".join(all_drift))
        return 1
    print("ok" if a.check else f"vendored ({len(all_drift)} files changed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
