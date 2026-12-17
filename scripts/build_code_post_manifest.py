#!/usr/bin/env python
"""Build the manifest of post-cutoff source releases used by the `code_post_v2` evaluation source.

Candidates are the evaluation-side repositories (`repo_split`) of `code_v2`: Python, permissive license in
SWE-rebench-V2, SWE-bench Verified repositories excluded. A repository is used when a PyPI project of the same
name links back to it (project URLs) and declares a permissive license. The entry pins two source releases of
that project, the earliest and the latest sdist uploaded in [--date-from, --date-to), so every line of their
difference was released after --date-from. Added lines that already
exist anywhere in the older release (moved or copied code) do not count towards keeping a hunk. Entries whose rendered Python hunks are empty are dropped.

Reads PyPI's public JSON API and downloads sdists (read as archives, never executed). Writes
src/edgecoder/data/manifests/code_post_v2.json; `sources_v2` pins the file by its sha256.

    python scripts/build_code_post_manifest.py --date-from 2026-11-19 --date-to 2026-12-17
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import UTC, datetime

from edgecoder.data.sources_v2 import (
    MANIFEST_DIR,
    PERMISSIVE_LICENSES,
    SOURCES_V2,
    SWE_BENCH_VERIFIED_REPOS,
    _hf_file,
    fetch_sdist,
    files_diff,
    known_lines,
    pypi_license_is_permissive,
    render_patch,
    repo_key,
    repo_split,
    sdist_text_files,
)


def _version_key(version: str, upload: str):
    from packaging.version import InvalidVersion, Version

    try:
        return (0, Version(version), upload)
    except InvalidVersion:
        return (1, upload, upload)


def pypi_json(name: str) -> dict | None:
    try:
        req = urllib.request.Request(f"https://pypi.org/pypi/{name}/json", headers={"User-Agent": "edgecoder-data"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except Exception:
        return None


def candidate_repos() -> dict[str, str]:
    """{repo: SPDX license} for evaluation-side permissive Python repositories of code_v2."""
    import pyarrow.parquet as pq

    src = SOURCES_V2["code_v2"]
    t = pq.read_table(_hf_file(src, src.files[0]), columns=["repo", "license", "language"])
    out: dict[str, str] = {}
    for r in t.to_pylist():
        if r["language"] == "python" and r["license"] in PERMISSIVE_LICENSES:
            out.setdefault(r["repo"], r["license"])
    return {r: lic for r, lic in sorted(out.items())
            if repo_key(r) not in SWE_BENCH_VERIFIED_REPOS and repo_split(r) == "eval"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date-from", required=True, help="earliest sdist upload date (ISO, UTC), inclusive")
    ap.add_argument("--date-to", required=True, help="latest sdist upload date (ISO, UTC), exclusive")
    ap.add_argument("--out", default=str(MANIFEST_DIR / "code_post_v2.json"))
    a = ap.parse_args()

    entries, skipped = [], {"no_pypi_link": 0, "license": 0, "releases": 0, "empty": 0}
    repos = candidate_repos()
    print(f"{len(repos)} evaluation-side candidate repositories", file=sys.stderr)
    for repo, spdx in repos.items():
        d = pypi_json(repo.split("/")[1])
        info = (d or {}).get("info") or {}
        urls = " ".join([info.get("home_page") or "", *(info.get("project_urls") or {}).values()]).lower()
        if not d or f"github.com/{repo.lower()}" not in urls:
            skipped["no_pypi_link"] += 1
            continue
        expr = info.get("license_expression") or info.get("license") or ""
        classifiers = [c for c in info.get("classifiers", []) if c.startswith("License")]
        if not pypi_license_is_permissive(expr, classifiers):
            skipped["license"] += 1
            continue
        rel = []
        for version, files in d["releases"].items():
            sd = [f for f in files if f["packagetype"] == "sdist" and not f.get("yanked")]
            if sd and a.date_from <= sd[0]["upload_time_iso_8601"][:10] < a.date_to:
                rel.append({"version": version, "upload": sd[0]["upload_time_iso_8601"], "url": sd[0]["url"],
                            "sha256": sd[0]["digests"]["sha256"]})
        rel.sort(key=lambda r: _version_key(r["version"], r["upload"]))
        if len(rel) < 2 or rel[-1]["upload"] <= rel[0]["upload"]:
            skipped["releases"] += 1
            continue
        old, new = rel[0], rel[-1]  # lowest and highest version released in the window
        try:
            old_files = sdist_text_files(fetch_sdist(old["url"], old["sha256"]))
            new_files = sdist_text_files(fetch_sdist(new["url"], new["sha256"]))
            text = render_patch(files_diff(old_files, new_files), known_lines=known_lines(old_files))
        except Exception as e:
            print(f"skip {repo}: {e}", file=sys.stderr)
            skipped["empty"] += 1
            continue
        if not text:
            skipped["empty"] += 1
            continue
        entries.append({"repo": repo, "package": info["name"], "license": spdx,
                        "pypi_license": expr.split("\n", 1)[0][:80], "pypi_classifiers": classifiers,
                        "old": old, "new": new, "rendered_chars": len(text)})
        print(f"{repo}: {old['version']} -> {new['version']} ({len(text)} chars)", file=sys.stderr)
    man = {"description": "Pairs of PyPI source releases, both uploaded in [date_from, date_to), of evaluation-side "
                          "code_v2 repositories",
           "date_from": a.date_from, "date_to": a.date_to, "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
           "candidate_source": f"{SOURCES_V2['code_v2'].dataset}@{SOURCES_V2['code_v2'].revision}",
           "skipped": skipped, "entries": entries}
    with open(a.out, "w") as fh:
        json.dump(man, fh, indent=1)
        fh.write("\n")
    print(f"{len(entries)} entries, {sum(e['rendered_chars'] for e in entries)} rendered chars; skipped {skipped}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
