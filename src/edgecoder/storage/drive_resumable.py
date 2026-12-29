"""Google Drive resumable-upload client (standard library only).

Why: rclone restarts an interrupted file from zero, which is costly for checkpoint shards of tens
of GB (``docs/infra/storage_tiers.md``). This client persists the Drive resumable session so an
interrupted upload continues from the last byte Drive acknowledged.

Protocol (Drive API v3 resumable upload):

1. ``POST {api}/upload/drive/v3/files?uploadType=resumable`` with the file metadata; the
   ``Location`` response header is the session URI.
2. ``PUT`` chunks to the session URI with ``Content-Range: bytes START-END/TOTAL``. Every chunk but
   the last is a multiple of 256 KiB. ``308`` means "send more"; its ``Range: bytes=0-N`` header
   says Drive holds bytes ``0..N``. ``200``/``201`` means the file is complete.
3. To resume, ``PUT`` an empty body with ``Content-Range: bytes */TOTAL`` and read the same
   ``308``/``Range`` answer. ``404``/``410`` means the session expired: start over.
4. ``429`` and ``5xx`` are retried with exponential backoff, re-querying the offset first.
5. When done, ``files.get(fields=size,md5Checksum,sha256Checksum)`` is compared with the local
   hashes.

Credential handling:

- The access token comes from a caller-supplied callable, fetched for every request (tokens last
  about an hour). It is never logged, stored or included in an exception.
- The session URI is itself a credential (anyone holding it can write to the upload). It is kept
  only in a state file created with mode 0600, is excluded from ``repr`` and logs, and the state
  file is deleted once the upload completes.
- Files are created under ``root_folder_id`` only. No permissions or sharing endpoint is called.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from http.client import HTTPException
from pathlib import Path

from edgecoder.storage.manifest import ArtifactRecord, Manifest, file_hashes, verify

log = logging.getLogger(__name__)

DRIVE_API = "https://www.googleapis.com"
DEFAULT_STATE_DIR = Path("private/artifacts/upload_state")
CHUNK_QUANTUM = 256 * 1024
DEFAULT_CHUNK = 32 * CHUNK_QUANTUM  # 8 MiB
METADATA_FIELDS = "id,name,size,md5Checksum,sha256Checksum"
_RANGE = re.compile(r"bytes=(\d+)-(\d+)")


class UploadError(RuntimeError):
    """Upload failed. Messages never contain the access token or the session URI."""


class SessionExpired(UploadError):
    """Drive answered 404/410 for the session: the upload must restart from byte 0."""


class ChecksumMismatch(UploadError):
    """The completed remote file's size or hashes do not match the local file."""

    def __init__(self, message: str, file_id: str, remote: dict):
        super().__init__(message)
        self.file_id = file_id
        self.remote = remote


class _Transient(Exception):
    """Connection-level failure (reset, timeout, refused): retried like a 5xx."""


@dataclass
class UploadState:
    """Persisted resumable-session state. ``session_uri`` is a credential: never print it."""

    session_uri: str
    path: str
    size: int
    sha256: str
    md5: str
    name: str
    root_folder_id: str
    offset: int = 0

    def __repr__(self) -> str:  # keep the session URI out of logs and tracebacks
        return (
            f"UploadState(path={self.path!r}, name={self.name!r}, size={self.size}, "
            f"offset={self.offset}, session_uri=<redacted>)"
        )


@dataclass
class UploadResult:
    file_id: str
    name: str
    size: int
    sha256: str
    md5: str
    remote: dict = field(default_factory=dict)
    skipped: bool = False  # True when the manifest already held a verified copy
    restarts: int = 0  # times the session expired and the upload started over


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Surface 3xx (notably 308 Resume Incomplete) as responses instead of following them."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def default_opener(*, use_env_proxy: bool = True) -> urllib.request.OpenerDirector:
    handlers: list = [_NoRedirect()]
    if not use_env_proxy:
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


def _write_private_json(path: Path, obj: dict) -> None:
    """Atomically write ``obj`` to ``path`` with mode 0600 (directory 0700)."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.chmod(tmp, 0o600)  # in case the tmp file pre-existed with wider permissions
    os.replace(tmp, path)


class DriveResumableUploader:
    """Upload local files into one Drive folder with resumable, verified sessions.

    ``token_provider`` returns a valid OAuth access token (``drive.file`` scope is enough). It is
    called before every request so the caller can refresh tokens as they expire.
    """

    def __init__(
        self,
        token_provider: Callable[[], str],
        root_folder_id: str,
        state_dir: str | Path = DEFAULT_STATE_DIR,
        *,
        api_base: str = DRIVE_API,
        chunk_size: int = DEFAULT_CHUNK,
        max_retries: int = 8,
        max_restarts: int = 3,
        backoff_base: float = 1.0,
        backoff_max: float = 64.0,
        timeout: float = 120.0,
        opener: urllib.request.OpenerDirector | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not root_folder_id:
            raise ValueError("root_folder_id is required: uploads go only into the dedicated folder")
        if chunk_size <= 0 or chunk_size % CHUNK_QUANTUM:
            raise ValueError(f"chunk_size must be a positive multiple of {CHUNK_QUANTUM} bytes")
        self._token_provider = token_provider
        self.root_folder_id = root_folder_id
        self.state_dir = Path(state_dir)
        self.api_base = api_base.rstrip("/")
        self.chunk_size = chunk_size
        self.max_retries = max_retries
        self.max_restarts = max_restarts
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.timeout = timeout
        self._opener = opener or default_opener()
        self._sleep = sleep
        self._rng = random.Random()
        self._api_netloc = urllib.parse.urlsplit(self.api_base).netloc

    # ------------------------------------------------------------------ HTTP plumbing
    def _request(self, method: str, url: str, headers: dict | None = None, data: bytes | None = None):
        """One request; returns ``(status, headers, body)`` for every HTTP status."""
        hdrs = dict(headers or {})
        hdrs["Authorization"] = "Bearer " + self._token_provider()
        payload = data if data is not None else (b"" if method in ("PUT", "POST") else None)
        if payload is not None:
            hdrs["Content-Length"] = str(len(payload))
        req = urllib.request.Request(url, data=payload, headers=hdrs, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as e:
            try:
                body = e.read()
            except Exception:
                body = b""
            return e.code, e.headers, body
        except (urllib.error.URLError, HTTPException, OSError) as e:
            # Do not chain: some URLError reasons echo the request URL (the session URI).
            raise _Transient(type(e).__name__) from None

    def _backoff(self, attempt: int) -> None:
        delay = min(self.backoff_max, self.backoff_base * (2 ** (attempt - 1)))
        delay += self._rng.uniform(0, self.backoff_base / 2)
        log.info("drive upload: transient failure, retry %d after %.1fs", attempt, delay)
        self._sleep(delay)

    def _with_retry(self, what: str, fn):
        """Call ``fn() -> (status, headers, body)``, retrying 429/5xx/connection errors."""
        attempt = 0
        while True:
            try:
                status, headers, body = fn()
            except _Transient:
                status, headers, body = None, None, b""
            if status is not None and status != 429 and status < 500:
                return status, headers, body
            attempt += 1
            if attempt > self.max_retries:
                raise UploadError(f"{what}: gave up after {self.max_retries} retries (last status {status})")
            self._backoff(attempt)

    @staticmethod
    def _json(body: bytes) -> dict:
        try:
            return json.loads(body or b"{}")
        except ValueError:
            return {}

    # ------------------------------------------------------------------ state file
    def state_path(self, path: Path, sha256: str) -> Path:
        return self.state_dir / f"{sha256[:16]}-{path.name}.upload.json"

    def _save(self, sp: Path, state: UploadState) -> None:
        _write_private_json(sp, asdict(state))

    def _load(self, sp: Path, path: Path, size: int, hashes: dict) -> UploadState | None:
        if not sp.exists():
            return None
        if sp.stat().st_mode & 0o077:
            os.chmod(sp, 0o600)
            log.warning("drive upload: state file permissions were too wide; tightened to 0600")
        try:
            state = UploadState(**json.loads(sp.read_text(encoding="utf-8")))
        except (ValueError, TypeError):
            log.warning("drive upload: unreadable state file discarded")
            sp.unlink(missing_ok=True)
            return None
        if (
            state.path != str(path)
            or state.size != size
            or state.sha256 != hashes["sha256"]
            or state.root_folder_id != self.root_folder_id
            or not self._same_host(state.session_uri)
        ):
            log.info("drive upload: saved session does not match the current file; starting over")
            sp.unlink(missing_ok=True)
            return None
        return state

    def _same_host(self, uri: str) -> bool:
        parts = urllib.parse.urlsplit(uri)
        return parts.scheme in ("http", "https") and parts.netloc == self._api_netloc

    # ------------------------------------------------------------------ protocol steps
    def _start_session(self, path: Path, name: str, mime_type: str, size: int, hashes: dict) -> UploadState:
        url = f"{self.api_base}/upload/drive/v3/files?uploadType=resumable"
        body = json.dumps({"name": name, "parents": [self.root_folder_id]}).encode()
        headers = {
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": mime_type,
            "X-Upload-Content-Length": str(size),
        }
        status, resp_headers, _ = self._with_retry(
            "start session", lambda: self._request("POST", url, headers, body)
        )
        location = resp_headers.get("Location") if resp_headers is not None else None
        if status != 200 or not location:
            raise UploadError(f"start session: unexpected HTTP {status}")
        if not self._same_host(location):
            # Never send the bearer token to a host other than the configured API.
            raise UploadError("start session: session URI points to an unexpected host")
        log.info("drive upload: new session for %s (%d bytes)", name, size)
        return UploadState(
            session_uri=location, path=str(path), size=size, sha256=hashes["sha256"], md5=hashes["md5"],
            name=name, root_folder_id=self.root_folder_id,
        )

    @staticmethod
    def _offset_from(headers) -> int:
        m = _RANGE.fullmatch((headers.get("Range") or "").strip()) if headers is not None else None
        return int(m.group(2)) + 1 if m else 0

    def _query(self, state: UploadState) -> dict | None:
        """Ask Drive how much it holds. Updates ``state.offset``; returns file JSON if complete."""
        status, headers, body = self._with_retry(
            "query session",
            lambda: self._request("PUT", state.session_uri, {"Content-Range": f"bytes */{state.size}"}, b""),
        )
        if status in (200, 201):
            return self._json(body)
        if status == 308:
            state.offset = self._offset_from(headers)
            return None
        if status in (404, 410):
            raise SessionExpired("upload session expired")
        raise UploadError(f"query session: unexpected HTTP {status}")

    def _send(self, path: Path, state: UploadState, sp: Path) -> dict:
        """PUT chunks from ``state.offset`` until Drive reports the file complete."""
        failures = 0
        with open(path, "rb") as f:
            while True:
                f.seek(state.offset)
                data = f.read(self.chunk_size)
                if data:
                    crange = f"bytes {state.offset}-{state.offset + len(data) - 1}/{state.size}"
                else:
                    crange = f"bytes */{state.size}"
                try:
                    status, headers, body = self._request(
                        "PUT", state.session_uri, {"Content-Range": crange}, data
                    )
                except _Transient:
                    status, headers, body = None, None, b""
                if status in (200, 201):
                    return self._json(body)
                if status == 308:
                    state.offset = self._offset_from(headers)
                    self._save(sp, state)
                    failures = 0
                    log.info("drive upload: %s %d/%d bytes", state.name, state.offset, state.size)
                    continue
                if status in (404, 410):
                    raise SessionExpired("upload session expired")
                if status is None or status == 429 or status >= 500:
                    failures += 1
                    if failures > self.max_retries:
                        raise UploadError(f"upload: gave up after {self.max_retries} retries (last status {status})")
                    self._backoff(failures)
                    done = self._query(state)  # resynchronise: Drive may hold part of the chunk
                    if done is not None:
                        return done
                    self._save(sp, state)
                    continue
                raise UploadError(f"upload: unexpected HTTP {status}")

    def get_metadata(self, file_id: str) -> dict:
        url = (
            f"{self.api_base}/drive/v3/files/{urllib.parse.quote(file_id, safe='')}"
            f"?fields={urllib.parse.quote(METADATA_FIELDS, safe=',')}"
        )
        status, _, body = self._with_retry("files.get", lambda: self._request("GET", url))
        if status != 200:
            raise UploadError(f"files.get: unexpected HTTP {status}")
        return self._json(body)

    # ------------------------------------------------------------------ public API
    def upload(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        mime_type: str = "application/octet-stream",
        manifest: Manifest | None = None,
        source_run: str | None = None,
        git_commit: str | None = None,
    ) -> UploadResult:
        """Upload ``path`` (resuming a saved session if one matches), then verify the remote hashes.

        With ``manifest``, an artifact whose sha256 already has a verified Drive record is skipped,
        and a successful upload appends a verified record.
        """
        p = Path(path).resolve()
        name = name or p.name
        size = p.stat().st_size
        hashes = file_hashes(p)
        if manifest is not None:
            for r in manifest.find_by_hash(hashes["sha256"], verified_only=True):
                if r.tier == "drive":
                    log.info("drive upload: %s already stored and verified; skipped", name)
                    return UploadResult(
                        file_id=r.location["file_id"], name=r.name, size=r.size, sha256=r.sha256,
                        md5=r.location.get("md5", ""), skipped=True,
                    )

        sp = self.state_path(p, hashes["sha256"])
        state = self._load(sp, p, size, hashes)
        done: dict | None = None
        restarts = 0
        if state is not None:
            try:
                done = self._query(state)
                log.info("drive upload: resuming %s at %d/%d bytes", name, state.offset, size)
                self._save(sp, state)
            except SessionExpired:
                log.info("drive upload: saved session expired; starting over")
                sp.unlink(missing_ok=True)
                state, restarts = None, 1
        while done is None:
            if state is None:
                state = self._start_session(p, name, mime_type, size, hashes)
                self._save(sp, state)
            try:
                done = self._send(p, state, sp)
            except SessionExpired:
                restarts += 1
                sp.unlink(missing_ok=True)
                state = None
                if restarts > self.max_restarts:
                    raise UploadError(f"upload: session expired {restarts} times; giving up") from None
                log.info("drive upload: session expired mid-upload; starting over")
        sp.unlink(missing_ok=True)  # the session URI is no longer needed

        file_id = done.get("id")
        if not file_id:
            raise UploadError("upload completed but Drive returned no file id")
        remote = self.get_metadata(file_id)
        record = ArtifactRecord(
            name=name, sha256=hashes["sha256"], size=size, tier="drive",
            location={"file_id": file_id, "md5": hashes["md5"], "folder_id": self.root_folder_id},
            source_run=source_run, git_commit=git_commit,
        )
        if not verify(record, remote):
            raise ChecksumMismatch(
                f"remote copy of {name} does not match the local file (size or hash differs, or no hash reported)",
                file_id=file_id, remote=remote,
            )
        if manifest is not None:
            manifest.verify(record, remote)
        log.info("drive upload: %s complete and verified", name)
        return UploadResult(
            file_id=file_id, name=name, size=size, sha256=hashes["sha256"], md5=hashes["md5"],
            remote=remote, restarts=restarts,
        )
