"""Append-only JSONL artifact manifest (design: ``docs/infra/storage_tiers.md``).

One JSON object per line records where a durable copy of an artifact lives:

- ``name``, ``sha256``, ``size``;
- ``tier`` (``drive`` | ``hf`` | ``local``) and ``location``: a Drive file id and md5, or an HF repo,
  revision and path, or a local path;
- the source run directory and git commit, ``created_at``, and ``verified_at`` once the remote
  copy's metadata has been checked against the local hashes.

The file is never rewritten. Verifying a record appends a new line with ``verified_at`` set, so
the history of every check is kept. The default path is inside ``private/`` (gitignored) because
the manifest names unpublished artifacts.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

DEFAULT_MANIFEST = Path("private/artifacts/manifest.jsonl")
CHUNK_BYTES = 1 << 20  # 1 MiB streaming reads
TIERS = ("drive", "hf", "local")
REMOTE_TIERS = ("drive", "hf")
_REQUIRED_LOCATION = {"drive": ("file_id",), "hf": ("repo", "revision", "path"), "local": ("path",)}


def file_hashes(path: str | Path, algorithms: Iterable[str] = ("sha256", "md5")) -> dict[str, str]:
    """Hex digests of ``path``, read once in 1 MiB chunks (constant memory for large shards)."""
    hashers = {a: hashlib.new(a) for a in algorithms}
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            for h in hashers.values():
                h.update(chunk)
    return {a: h.hexdigest() for a, h in hashers.items()}


def sha256_file(path: str | Path) -> str:
    return file_hashes(path, ("sha256",))["sha256"]


def md5_file(path: str | Path) -> str:
    return file_hashes(path, ("md5",))["md5"]


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@dataclass
class ArtifactRecord:
    name: str
    sha256: str
    size: int
    tier: str
    location: dict = field(default_factory=dict)
    source_run: str | None = None
    git_commit: str | None = None
    created_at: str = field(default_factory=_now)
    verified_at: str | None = None

    def __post_init__(self):
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}, got {self.tier!r}")
        missing = [k for k in _REQUIRED_LOCATION[self.tier] if not self.location.get(k)]
        if missing:
            raise ValueError(f"{self.tier} location is missing {missing}")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ValueError("sha256 must be 64 lowercase hex characters")
        if int(self.size) < 0:
            raise ValueError("size must be non-negative")
        self.size = int(self.size)

    @property
    def verified(self) -> bool:
        return self.verified_at is not None

    @classmethod
    def from_dict(cls, d: dict) -> ArtifactRecord:
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


def verify(record: ArtifactRecord, remote_meta: dict) -> bool:
    """True if remote metadata matches the record: same size and at least one matching hash.

    ``remote_meta`` may use Drive field names (``size``, ``md5Checksum``, ``sha256Checksum``) or
    plain ones (``size``, ``md5``, ``sha256``; Hub LFS files report a sha256). Any hash present on
    both sides must agree; a missing size or no comparable hash means unverified (False).
    """
    size = remote_meta.get("size")
    if size is None or int(size) != record.size:
        return False
    remote = {
        "sha256": remote_meta.get("sha256Checksum") or remote_meta.get("sha256"),
        "md5": remote_meta.get("md5Checksum") or remote_meta.get("md5"),
    }
    local = {"sha256": record.sha256, "md5": record.location.get("md5")}
    compared = False
    for algo in ("sha256", "md5"):
        if remote[algo] and local[algo]:
            if str(remote[algo]).lower() != str(local[algo]).lower():
                return False
            compared = True
    return compared


class Manifest:
    """Append-only manifest at ``path`` (created on first write)."""

    def __init__(self, path: str | Path = DEFAULT_MANIFEST):
        self.path = Path(path)

    def _append(self, record: ArtifactRecord) -> ArtifactRecord:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record), sort_keys=True) + "\n")
        return record

    def records(self) -> Iterator[ArtifactRecord]:
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield ArtifactRecord.from_dict(json.loads(line))

    def add(self, record: ArtifactRecord) -> ArtifactRecord:
        return self._append(record)

    def find_by_hash(self, sha256: str, *, verified_only: bool = False) -> list[ArtifactRecord]:
        """Every record of the artifact with this sha256 (for dedupe before an upload)."""
        sha256 = sha256.lower()
        return [r for r in self.records() if r.sha256 == sha256 and (r.verified or not verified_only)]

    def verify(self, record: ArtifactRecord, remote_meta: dict) -> bool:
        """Check ``record`` against remote metadata; on success append a verified copy of it."""
        ok = verify(record, remote_meta)
        if ok:
            self._append(replace(record, verified_at=_now()))
        return ok

    def safe_to_delete_local(self, path: str | Path) -> bool:
        """True only if a verified remote (drive/hf) record has this file's sha256 and size."""
        p = Path(path)
        if not p.is_file():
            return False
        size = p.stat().st_size
        candidates = [r for r in self.find_by_size(size) if r.tier in REMOTE_TIERS and r.verified]
        if not candidates:
            return False
        digest = sha256_file(p)
        return any(r.sha256 == digest for r in candidates)

    def find_by_size(self, size: int) -> list[ArtifactRecord]:
        """Records with this size: a pre-filter that avoids hashing a file nothing could match."""
        return [r for r in self.records() if r.size == size]
