"""Calibration/evaluation sources, version 2: repository-disjoint splits and template-free agentic windows.

Version 1 (`edgecoder.data.sources`) is kept unchanged for reproducing earlier runs. Version 2 differs in:

* **Split unit.** Agentic and code sources are split by *repository* (`repo_split`, a `doc_split` hash of the
  repository name without its owner, with its own salt, so renamed repositories stay on one side). One salt is shared by every repository-keyed source, so a
  repository lands on the same side everywhere: agentic calibration and code evaluation are repo-disjoint too.
* **Benchmark exclusion.** Repositories of SWE-bench Verified are dropped from every split.
* **Agentic windows.** The system message (tool documentation) and the first user message (the fixed
  instruction template plus the PR text) are removed. Tool calls are rendered in one inline format for both
  record styles of the source. A window starts at an assistant turn after the first one, placed mid-to-late in
  the trajectory.
* **Code.** Python hunks (new side) of changes in permissively licensed repositories. ``code_v2`` comes from a
  pinned dataset of merged PRs (calibration, plus a pre-cutoff evaluation control). ``code_post_v2`` is evaluation
  only: the change between two PyPI source releases of an evaluation-side repository's package, both uploaded on
  or after a date, pinned by sdist sha256 in a manifest that ships with the package (built by
  ``scripts/build_code_post_manifest.py``).
* **Prose and unrelated-domain controls** are delegated to version 1 unchanged.

Window metadata (repository, uid, date, start offset) is returned so analyses can cluster by repository.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch

from edgecoder.data.sources import SOURCES as SOURCES_V1
from edgecoder.data.sources import build_sequences as build_sequences_v1
from edgecoder.data.sources import doc_split

# v2.1: the split key is the repository *name* without its owner (see `split_key`). v2.0 used "edgecoder-v2-repo"
# with the full owner/name, which put renamed repositories (old and new owner) on opposite sides.
REPO_SALT = "edgecoder-v2.1-repo"
MANIFEST_DIR = Path(__file__).with_name("manifests")

# SPDX identifiers accepted as permissive for code text.
PERMISSIVE_LICENSES = frozenset({
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD", "Unlicense", "Zlib", "PSF-2.0",
})

# Repositories of SWE-bench Verified (SWE-bench/SWE-bench_Verified @ 78f471bf655a3137b2e8a75af1501690ec009ec3,
# test split, 500 rows, column `repo`). Excluded from every v2 split.
SWE_BENCH_VERIFIED_REPOS = frozenset({
    "astropy/astropy", "django/django", "matplotlib/matplotlib", "mwaskom/seaborn", "pallets/flask",
    "psf/requests", "pydata/xarray", "pylint-dev/pylint", "pytest-dev/pytest", "scikit-learn/scikit-learn",
    "sphinx-doc/sphinx", "sympy/sympy",
})
_SWE_BENCH_VERIFIED_NAMES = frozenset(r.split("/", 1)[1] for r in SWE_BENCH_VERIFIED_REPOS)


# ---- repository keys and splits -----------------------------------------------------------------------------
# SWE-smith instance id: ``owner__name.<8-hex commit>[.<suffix>]``. The name itself may contain dots
# (``pdfminer__pdfminer.six.<commit>``), so the base ends right before the commit hash, not at the first dot.
_SMITH_INSTANCE = re.compile(r"^(?P<base>[^/]+?__[^/]+?)\.[0-9a-f]{8}(?:\..*)?$")

# The same project under two names (renamed or moved repositories whose name also changed). Keys are ``repo_key``
# values, values are the split unit they join, so both names always land on the same side of the split.
SPLIT_ALIASES: dict[str, str] = {
    "aws-cloudformation/cfn-lint": "cfn-python-lint",
    "qiskit/qiskit": "qiskit-terra",
    "kubernetes-client/python": "client-python",  # formerly kubernetes-incubator/client-python
}


def repo_key(name: str) -> str:
    """Normalise a repository reference to lowercase ``owner/name``.

    Accepts ``owner/name``, SWE-bench-style ``owner__name`` and SWE-smith instance ids
    (``owner__name.<commit>.<suffix>``). GitHub owners cannot contain underscores, so the first ``__`` is the
    owner/name separator.
    """
    s = name.strip()
    if "/" not in s:
        m = _SMITH_INSTANCE.match(s)
        s = m.group("base") if m else s
        owner, sep, repo = s.partition("__")
        if not sep:
            raise ValueError(f"not a repository reference: {name!r}")
        s = f"{owner}/{repo}"
    return s.lower()


def split_key(repo: str) -> str:
    """The split unit: the repository name without its owner.

    GitHub transfers and renames change the owner (e.g. ``pipxproject/pipx`` -> ``pypa/pipx``), and datasets record
    whichever name was current. Keying on the name alone keeps both forms on one side. Unrelated repositories that
    share a name are merged into one unit, which only makes the split more conservative. Renames that also changed
    the name are joined through ``SPLIT_ALIASES``.
    """
    key = repo_key(repo)
    return SPLIT_ALIASES.get(key, key.split("/", 1)[1])


def _pinned_eval_names() -> frozenset[str]:
    """Names of the repositories behind the evaluation-only post-cutoff set: they are evaluation-side everywhere."""
    try:
        entries = json.loads((MANIFEST_DIR / "code_post_v2.json").read_text())
    except FileNotFoundError:
        return frozenset()
    entries = entries["entries"] if isinstance(entries, dict) else entries
    return frozenset(split_key(e["repo"]) for e in entries)


PINNED_EVAL_NAMES = _pinned_eval_names()


def repo_split(repo: str, calib_fraction: float = 0.5) -> str:
    """'calib' or 'eval' for a repository; the same answer in every repository-keyed source and for every owner.

    Repositories of the evaluation-only post-cutoff set (`PINNED_EVAL_NAMES`) are always 'eval', so no copy of them,
    under any owner, reaches a calibration split.
    """
    key = split_key(repo)
    if key in PINNED_EVAL_NAMES:
        return "eval"
    return doc_split(key, calib_fraction, salt=REPO_SALT)


def is_benchmark_repo(repo: str) -> bool:
    """True for SWE-bench Verified repositories, matched by name so renamed or forked copies are excluded too."""
    return split_key(repo) in _SWE_BENCH_VERIFIED_NAMES


def _rank(s: str, salt: str = REPO_SALT) -> int:
    return int(hashlib.sha1((salt + "|" + s).encode()).hexdigest()[:12], 16)


# ---- documents and sources ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Doc:
    group: str                      # split unit: normalised repository key
    text: str
    uid: str                        # stable id (instance id, PR, ...)
    starts: tuple[int, ...] = (0,)  # candidate window starts (char offsets), in preference order
    date: str = ""                  # ISO date (YYYY-MM-DD) of creation, where known


@dataclass(frozen=True)
class SourceV2:
    name: str
    dataset: str                    # HF dataset id, or "pypi" for manifest-pinned source releases
    revision: str                   # full commit sha (HF) or sha256 of the manifest file (pypi)
    license: str                    # license of the compilation; per-repository licenses are filtered separately
    files: tuple[str, ...]          # parquet files within the dataset (or the manifest file name)
    loader: Callable[[SourceV2], Iterator[Doc]]
    splits: tuple[str, ...] = ("calib", "eval")
    eval_date_from: str = ""        # evaluation documents must be dated on or after this (ISO date)
    max_docs_per_group: int = 8     # cap per repository and split (lowest uid hash kept)
    merge_chars: int = 0            # code: concatenate a repository's changes into documents of >= this size
    tool_format: str = ""
    system_prompt: str = ""
    attribution: str = ""
    description: str = ""
    params: dict = field(default_factory=dict)


# ---- agentic trajectories (SWE-smith) -----------------------------------------------------------------------
def _content_text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        return "\n".join(e.get("text", "") for e in c if isinstance(e, dict))
    return c or ""


def _render_tool_call(tc: dict) -> str:
    fn = tc.get("function") or {}
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"arguments": args}
    lines = [f"<function={fn.get('name', '')}>"]
    lines += [f"<parameter={k}>{v}</parameter>" for k, v in (args or {}).items()]
    lines.append("</function>")
    return "\n".join(lines)


def render_trajectory(msgs: Sequence[dict]) -> tuple[str, list[tuple[int, int]]]:
    """Render a SWE-agent trajectory without its fixed prompt.

    Drops every system message and the first user message (instruction template + PR description). Assistant
    turns keep their text and their tool calls, which are rendered inline as
    ``<function=NAME>\\n<parameter=K>V</parameter>\\n</function>`` (the inline style that the other records of the
    source already use). Tool results and later user messages (environment observations) become ``<|tool|>``
    turns. Returns the text and ``(char_offset, assistant_index)`` for every assistant turn.
    """
    parts: list[str] = []
    assistant_starts: list[tuple[int, int]] = []
    pos, seen_user, n_asst = 0, False, 0
    for m in msgs:
        role = m.get("role")
        if role == "system":
            continue
        if role == "user" and not seen_user:
            seen_user = True
            continue
        body = _content_text(m)
        if role == "assistant":
            calls = [_render_tool_call(tc) for tc in (m.get("tool_calls") or [])]
            body = "\n\n".join([b for b in [body.strip()] if b] + calls)
            tag = "assistant"
            assistant_starts.append((pos, n_asst))
            n_asst += 1
        else:
            tag = "tool"
        piece = f"<|{tag}|>\n{body}\n"
        parts.append(piece)
        pos += len(piece)
    return "".join(parts), assistant_starts


def mid_trajectory_starts(text_len: int, assistant_starts: Sequence[tuple[int, int]], uid: str,
                          lo: float = 0.3, hi: float = 0.8, min_assistant_index: int = 1) -> tuple[int, ...]:
    """Assistant-turn offsets ordered by closeness to a per-document target in [lo, hi) of the trajectory.

    The first assistant turn(s) (index < min_assistant_index) are never used: they mostly restate the task.
    """
    if text_len <= 0:
        return ()
    target = lo + (hi - lo) * (_rank(uid, "edgecoder-v2-start") % 10_000) / 10_000
    cands = [off for off, i in assistant_starts if i >= min_assistant_index]
    return tuple(sorted(cands, key=lambda off: (abs(off / text_len - target), off)))


def _hf_file(src: SourceV2, fname: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(src.dataset, fname, repo_type="dataset", revision=src.revision)


def _iter_parquet(src: SourceV2, columns: list[str], batch_size: int = 64) -> Iterator[dict]:
    import pyarrow.parquet as pq

    for fname in src.files:
        pf = pq.ParquetFile(_hf_file(src, fname))
        for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
            yield from batch.to_pylist()


def _load_smith(src: SourceV2) -> Iterator[Doc]:
    seen: set[str] = set()
    for ex in _iter_parquet(src, ["messages", "instance_id", "traj_id"]):
        iid = ex["instance_id"]
        if iid in seen:  # one trajectory per task instance
            continue
        seen.add(iid)
        repo = repo_key(iid)
        if is_benchmark_repo(repo):
            continue
        msgs = json.loads(ex["messages"]) if isinstance(ex["messages"], str) else ex["messages"]
        text, asst = render_trajectory(msgs)
        starts = mid_trajectory_starts(len(text), asst, iid)
        if starts:
            yield Doc(repo, text, iid, starts)


# ---- code: patch rendering ----------------------------------------------------------------------------------
_TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*$|_tests?\.py$|(^|/)conftest\.py$")
_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")


def render_patch(patch: str, exts: tuple[str, ...] = (".py",), min_added_frac: float = 0.5, min_added: int = 3,
                 exclude_tests: bool = True, known_lines: set[str] | None = None) -> str:
    """New-side text of the hunks of a unified diff that are mostly new code.

    Keeps files with one of ``exts`` (tests excluded by default), and hunks whose added lines are at least
    ``min_added`` and at least ``min_added_frac`` of the hunk's new side, so most rendered lines were written in
    the change itself. With ``known_lines`` (stripped lines of the old version of the whole code base), an added
    line counts only if it is not one of them, so code moved or copied from elsewhere does not qualify a hunk.
    Each kept file starts with ``# file: <path>``.
    """
    files: list[tuple[str, list[list[str]]]] = []
    path: str | None = None
    hunk: list[str] | None = None
    old_left = new_left = added = 0

    def close_hunk():
        nonlocal hunk
        if hunk is not None and path is not None and added >= min_added and added >= min_added_frac * len(hunk):
            if not files or files[-1][0] != path:
                files.append((path, []))
            files[-1][1].append(hunk)
        hunk = None

    for line in patch.splitlines():
        if hunk is not None and (old_left > 0 or new_left > 0):
            tag, body = line[:1], line[1:]
            if tag == " " or line == "":
                old_left, new_left = old_left - 1, new_left - 1
                hunk.append(body)
            elif tag == "-":
                old_left -= 1
            elif tag == "+":
                new_left -= 1
                added += known_lines is None or body.strip() not in known_lines
                hunk.append(body)
            elif tag != "\\":  # malformed hunk: stop it
                old_left = new_left = 0
            if old_left <= 0 and new_left <= 0:
                close_hunk()
            continue
        close_hunk()
        if line.startswith("diff --git "):
            path = None
        elif line.startswith("+++ "):
            p = line[4:].split("\t", 1)[0].strip()
            p = p[2:] if p.startswith("b/") else p
            ok = p != "/dev/null" and p.endswith(exts) and not (exclude_tests and _TEST_PATH.search(p))
            path = p if ok else None
        elif (m := _HUNK.match(line)) and path is not None:
            old_left = int(m.group(1)) if m.group(1) is not None else 1
            new_left = int(m.group(2)) if m.group(2) is not None else 1
            hunk, added = [], 0
    close_hunk()
    return "\n\n".join(f"# file: {p}\n" + "\n\n".join("\n".join(h) for h in hunks) for p, hunks in files)


def _pieces(text: str, max_chars: int) -> list[str]:
    """Split rendered code at file headers, and files longer than `max_chars` at blank lines."""
    out: list[str] = []
    for block in re.split(r"\n\n(?=# file: )", text):
        if len(block) <= max_chars:
            out.append(block)
            continue
        cur = ""
        for para in block.split("\n\n"):
            if cur and len(cur) + len(para) > max_chars:
                out.append(cur)
                cur = ""
            cur = f"{cur}\n\n{para}" if cur else para
        if cur:
            out.append(cur)
    return out


def _merge_by_repo(items: Iterable[tuple[str, str, str, str]], merge_chars: int) -> Iterator[Doc]:
    """items: (repo, date, uid, rendered). Each repository's changes (date order), cut at file boundaries (long
    files also at blank lines), are concatenated into documents of at least `merge_chars` characters."""
    by_repo: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for repo, date, uid, text in items:
        if text:
            by_repo[repo].append((date, uid, text))
    for repo in sorted(by_repo):
        buf: list[tuple[str, str, str]] = []

        def emit(b, repo=repo):
            return Doc(repo, "\n\n".join(t for _, _, t in b), b[0][1], (0,), min(d for d, _, _ in b))

        for date, uid, text in sorted(by_repo[repo]):
            for k, piece in enumerate(_pieces(text, 2 * merge_chars) if merge_chars else [text]):
                buf.append((date, f"{uid}:{k}" if k else uid, piece))
                if sum(len(t) for _, _, t in buf) >= merge_chars:
                    yield emit(buf)
                    buf = []
        if buf and sum(len(t) for _, _, t in buf) >= merge_chars // 2:
            yield emit(buf)


def _load_rebench(src: SourceV2) -> Iterator[Doc]:
    lang = src.params.get("language", "python")

    def items():
        for ex in _iter_parquet(src, ["instance_id", "repo", "license", "language", "created_at", "patch"], 256):
            if ex["language"] != lang or ex["license"] not in PERMISSIVE_LICENSES:
                continue
            repo = repo_key(ex["repo"])
            if is_benchmark_repo(repo):
                continue
            yield repo, str(ex["created_at"])[:10], ex["instance_id"], render_patch(ex["patch"])

    yield from _merge_by_repo(items(), src.merge_chars)


# ---- code: post-cutoff releases (PyPI source distributions) pinned in a manifest ----------------------------
# Classifiers / license strings accepted as permissive for PyPI metadata (in addition to PERMISSIVE_LICENSES).
_PERMISSIVE_CLASSIFIERS = frozenset({
    "License :: OSI Approved :: MIT License", "License :: OSI Approved :: MIT No Attribution License (MIT-0)",
    "License :: OSI Approved :: Apache Software License", "License :: OSI Approved :: BSD License",
    "License :: OSI Approved :: ISC License (ISCL)", "License :: OSI Approved :: The Unlicense (Unlicense)",
    "License :: OSI Approved :: zlib/libpng License", "License :: OSI Approved :: Python Software Foundation License",
})
_SDIST_URL = re.compile(r"https://files\.pythonhosted\.org/packages/[0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{60}/[^/]+")


def pypi_license_is_permissive(expression: str, classifiers: Iterable[str]) -> bool:
    """True if PyPI metadata declares a permissive license (SPDX expression, short name or classifier)."""
    expr = (expression or "").strip()
    if expr in PERMISSIVE_LICENSES or any(c in _PERMISSIVE_CLASSIFIERS for c in classifiers):
        return True
    head = expr.split("\n", 1)[0].lower()
    return bool(re.match(r"(the )?(mit|bsd|apache|isc)\b", head)) and "gpl" not in head


def _cache_dir() -> Path:
    return Path(os.environ.get("EDGECODER_CACHE", Path.home() / ".cache" / "edgecoder")) / "pypi"


def fetch_sdist(url: str, sha256: str) -> bytes:
    """Download a PyPI source distribution (cached), verifying its sha256. The archive is only read, never run."""
    if not _SDIST_URL.fullmatch(url) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError(f"unexpected sdist reference {url}")
    cache = _cache_dir() / sha256
    if cache.exists():
        data = cache.read_bytes()
    else:
        import urllib.request

        req = urllib.request.Request(url, headers={"User-Agent": "edgecoder-data"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f"sha256 mismatch for {url}")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
    return data


def sdist_text_files(data: bytes, exts: tuple[str, ...] = (".py",), max_bytes: int = 1 << 20) -> dict[str, str]:
    """{path without the top-level directory: text} for files with `exts` in a .tar.gz or .zip sdist."""
    import io
    import tarfile
    import zipfile

    out: dict[str, str] = {}

    def add(name: str, raw: bytes):
        parts = name.split("/", 1)
        if len(parts) == 2 and name.endswith(exts) and ".." not in name.split("/"):
            out[parts[1]] = raw.decode("utf-8", errors="replace")

    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for i in z.infolist():
                if not i.is_dir() and i.file_size <= max_bytes:
                    add(i.filename, z.read(i))
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as t:
            for m in t.getmembers():
                if m.isfile() and m.size <= max_bytes:
                    f = t.extractfile(m)
                    if f is not None:
                        add(m.name, f.read())
    return out


def files_diff(old: dict[str, str], new: dict[str, str]) -> str:
    """Unified diff (git-style headers) from `old` to `new` file maps; added files diff against nothing."""
    import difflib

    chunks = []
    for path in sorted(new):
        a, b = old.get(path, ""), new[path]
        if a == b:
            continue
        body = list(difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=3))
        if body:
            chunks.append(f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n" + "\n".join(body[2:]))
    return "\n".join(chunks)


def known_lines(files: dict[str, str]) -> set[str]:
    """Stripped lines of a code base, for `render_patch(known_lines=...)`."""
    return {ln.strip() for text in files.values() for ln in text.splitlines()}


def manifest_sha256(fname: str) -> str:
    return hashlib.sha256((MANIFEST_DIR / fname).read_bytes()).hexdigest()


def load_manifest(fname: str) -> dict:
    return json.loads((MANIFEST_DIR / fname).read_text())


def _load_pypi_manifest(src: SourceV2) -> Iterator[Doc]:
    fname = src.files[0]
    if manifest_sha256(fname) != src.revision:
        raise RuntimeError(f"{fname}: sha256 differs from the pinned revision of {src.name}")
    man = load_manifest(fname)

    def items():
        for e in man["entries"]:
            if e["license"] not in PERMISSIVE_LICENSES:
                continue
            old = sdist_text_files(fetch_sdist(e["old"]["url"], e["old"]["sha256"]))
            new = sdist_text_files(fetch_sdist(e["new"]["url"], e["new"]["sha256"]))
            text = render_patch(files_diff(old, new), known_lines=known_lines(old))
            yield repo_key(e["repo"]), e["old"]["upload"][:10], f"{e['package']}@{e['new']['version']}", text

    yield from _merge_by_repo(items(), src.merge_chars)


# ---- source table -------------------------------------------------------------------------------------------
_SMITH_TOOL_FORMAT = (
    "SWE-agent tools (bash, str_replace_editor, submit). The source split mixes OpenAI-style `tool_calls` JSON "
    "(about two thirds of rows) and inline XML calls in the assistant text; both are rendered inline as "
    "<function=NAME>\\n<parameter=K>V</parameter>\\n</function>. Tool results and environment messages become "
    "<|tool|> turns.")
_SMITH_SYSTEM = (
    "Dropped: the system message (tool documentation) and the first user message (fixed instruction template "
    "plus the PR description). Windows start at an assistant turn after the first, targeted at 30-80% of the "
    "rendered trajectory.")

_CODE_POST_MANIFEST = "code_post_v2.json"


def _code_post_revision() -> str:
    try:
        return manifest_sha256(_CODE_POST_MANIFEST)
    except FileNotFoundError:
        return ""


SOURCES_V2: dict[str, SourceV2] = {
    "agentic_v2": SourceV2(
        "agentic_v2", "SWE-bench/SWE-smith-trajectories", "08e109b4a59eaeebf80e4675cd125d42e7ac99a4", "MIT",
        ("data/tool-00002-of-00008.parquet", "data/tool-00004-of-00008.parquet"), _load_smith,
        tool_format=_SMITH_TOOL_FORMAT, system_prompt=_SMITH_SYSTEM,
        description="SWE-agent trajectories (Claude 3.7 Sonnet on SWE-smith tasks); repo-disjoint, prompt removed, "
                    "mid-to-late windows."),
    "code_v2": SourceV2(
        "code_v2", "nebius/SWE-rebench-V2", "d7608f017a29ab256400ad4b73d5248d97204966", "CC-BY-4.0",
        ("data/train-00000-of-00001.parquet",), _load_rebench, merge_chars=3000, params={"language": "python"},
        attribution="SWE-rebench-V2 (Badertdinov et al., 2026, arXiv:2602.23866), CC BY 4.0; code text under each "
                    "repository's own permissive license.",
        description="New-side Python hunks of merged PRs in permissively licensed repos (gold patches, tests "
                    "excluded); PRs dated 2015-2025, so evaluation here is a pre-cutoff control."),
    "code_post_v2": SourceV2(
        "code_post_v2", "pypi", _code_post_revision(), "per-package (permissive only)",
        (_CODE_POST_MANIFEST,), _load_pypi_manifest, splits=("eval",), eval_date_from="2026-11-19",
        merge_chars=3000,
        attribution="Code from the PyPI packages listed in the manifest, under their own permissive licenses.",
        description="New-side Python hunks of the changes between two source releases of the same package, both "
                    "uploaded on or after 2026-11-19, for evaluation-side repositories of code_v2; pinned by sdist "
                    "sha256."),
}

# Prose and unrelated-domain controls are the v1 sources, unchanged (document-hash split).
V1_CONTROLS = ("prose_wiki", "medical", "legal")


# ---- window builder -----------------------------------------------------------------------------------------
def collect_docs(src: SourceV2, calib_fraction: float = 0.5, max_docs_per_group: int | None = None
                 ) -> dict[str, dict[str, list[Doc]]]:
    """{split: {repo: docs}}, keeping per repository the `max_docs_per_group` docs with the lowest uid hash."""
    cap = max_docs_per_group or src.max_docs_per_group
    heaps: dict[str, dict[str, list[tuple[int, int, Doc]]]] = {"calib": defaultdict(list), "eval": defaultdict(list)}
    for i, d in enumerate(src.loader(src)):
        split = repo_split(d.group, calib_fraction)
        if split not in src.splits:
            continue
        if split == "eval" and src.eval_date_from and d.date < src.eval_date_from:
            continue
        h = heaps[split][d.group]
        item = (-_rank(d.uid, "edgecoder-v2-doc"), i, d)
        if len(h) < cap:
            heapq.heappush(h, item)
        elif item[0] > h[0][0]:
            heapq.heapreplace(h, item)
    return {s: {g: [d for _, _, d in sorted(h, key=lambda t: -t[0])] for g, h in groups.items()}
            for s, groups in heaps.items()}


def _round_robin(groups: dict[str, list[Doc]]) -> Iterator[Doc]:
    order = sorted(groups, key=lambda g: _rank(g, "edgecoder-v2-group"))
    depth = max((len(v) for v in groups.values()), default=0)
    for k in range(depth):
        for g in order:
            if k < len(groups[g]):
                yield groups[g][k]


def _window(doc: Doc, tokenizer, seq_len: int, max_tries: int = 8, chars_per_token: int = 16
            ) -> tuple[list[int], int] | None:
    for start in doc.starts[:max_tries]:
        ids = tokenizer(doc.text[start:start + seq_len * chars_per_token], add_special_tokens=False).input_ids
        if len(ids) >= seq_len:
            return ids[:seq_len], start
    return None


def build_windows(name: str, tokenizer, seq_len: int, n_calib: int, n_eval: int, calib_fraction: float = 0.5,
                  max_docs_per_group: int | None = None, docs: dict | None = None) -> dict:
    """{'calib': LongTensor[n_calib, L], 'eval': LongTensor[n_eval, L], 'meta': {split: [per-window dicts]}}.

    Documents are taken round-robin across repositories (hash order), one window per document, so each split
    covers as many repositories as possible. Raises if a split cannot be filled. `docs` (from `collect_docs`
    with the same arguments) avoids reloading the source when building for several tokenizers.
    """
    src = SOURCES_V2[name]
    need = {"calib": n_calib, "eval": n_eval}
    for s, n in need.items():
        if n and s not in src.splits:
            raise ValueError(f"{name} provides no {s} split")
    docs = docs if docs is not None else collect_docs(src, calib_fraction, max_docs_per_group)
    out: dict = {"meta": {}}
    for split, n in need.items():
        rows, meta = [], []
        for d in _round_robin(docs[split]) if n else ():
            w = _window(d, tokenizer, seq_len)
            if w is None:
                continue
            rows.append(w[0])
            meta.append({"repo": d.group, "uid": d.uid, "date": d.date, "start": w[1],
                         "rel_start": round(w[1] / max(1, len(d.text)), 3)})
            if len(rows) >= n:
                break
        if len(rows) < n:
            raise RuntimeError(f"{name}: only {len(rows)}/{n} {split} windows of {seq_len} tokens")
        out[split] = torch.tensor(rows, dtype=torch.long).reshape(len(rows), seq_len)
        out["meta"][split] = meta
    return out


def build_sequences_v2(name: str, tokenizer, seq_len: int, n_calib: int, n_eval: int, **kw) -> dict[str, torch.Tensor]:
    """Drop-in for v1 `build_sequences` by source name: v2 sources, or the v1 prose/unrelated controls."""
    if name in SOURCES_V2:
        r = build_windows(name, tokenizer, seq_len, n_calib, n_eval, **kw)
        return {"calib": r["calib"], "eval": r["eval"]}
    if name in V1_CONTROLS:
        return build_sequences_v1(SOURCES_V1[name], tokenizer, seq_len, n_calib, n_eval)
    raise KeyError(name)


def source_card(name: str) -> dict:
    """Provenance record for run manifests."""
    if name in SOURCES_V2:
        s = SOURCES_V2[name]
        return {"name": s.name, "dataset": s.dataset, "revision": s.revision, "license": s.license,
                "files": list(s.files), "split": f"repo hash ({REPO_SALT})", "splits": list(s.splits),
                "eval_date_from": s.eval_date_from, "tool_format": s.tool_format, "system_prompt": s.system_prompt,
                "attribution": s.attribution}
    s1 = SOURCES_V1[name]
    return {"name": s1.name, "dataset": s1.dataset, "revision": s1.revision, "license": s1.license,
            "config": s1.config, "split": "document hash (v1)"}


# ---- overlap diagnostics ------------------------------------------------------------------------------------
def _ngrams(seq: Sequence[int], n: int) -> list[tuple[int, ...]]:
    return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]


def ngram_overlap(eval_windows, ref_windows, n: int = 8, ref_groups: Sequence[str] | None = None,
                  max_ref_groups: int | None = None) -> list[float]:
    """Per evaluation window: the share of its n-gram positions whose n-gram occurs anywhere in `ref_windows`.

    With `ref_groups` (one label per reference window, e.g. its repository) and `max_ref_groups`, only reference
    n-grams found in at most that many distinct groups count. Format n-grams shared by many repositories (tool
    syntax, scaffold messages, common idioms) are then ignored, leaving group-specific (content) overlap.
    """
    ref_df: dict[tuple[int, ...], set] = defaultdict(set)
    for k, w in enumerate(ref_windows):
        label = ref_groups[k] if ref_groups is not None else 0
        for g in _ngrams(list(map(int, w)), n):
            ref_df[g].add(label)
    if max_ref_groups is None:
        ref = set(ref_df)
    else:
        ref = {g for g, labels in ref_df.items() if len(labels) <= max_ref_groups}
    out = []
    for w in eval_windows:
        g = _ngrams(list(map(int, w)), n)
        out.append(sum(x in ref for x in g) / len(g) if g else 0.0)
    return out


def within_overlap(windows, n: int = 8) -> list[float]:
    """Per window: the share of its n-gram positions whose n-gram occurs in at least one *other* window."""
    grams = [_ngrams(list(map(int, w)), n) for w in windows]
    df: Counter = Counter()
    for g in grams:
        df.update(set(g))
    return [sum(df[x] > 1 for x in g) / len(g) if g else 0.0 for g in grams]
