"""Storage tests: manifest + resumable Drive uploader against a local fake Drive (127.0.0.1 only)."""

import hashlib
import json
import os
import stat
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from edgecoder.storage import (
    ArtifactRecord,
    ChecksumMismatch,
    DriveResumableUploader,
    Manifest,
    UploadError,
    file_hashes,
    verify,
)
from edgecoder.storage.drive_resumable import CHUNK_QUANTUM, default_opener

TOKEN = "fake-token-for-tests"
FOLDER = "folder-123"
CHUNK = CHUNK_QUANTUM  # 256 KiB keeps the tests fast


# ---------------------------------------------------------------------------- fake Drive
class FakeDrive:
    """Minimal in-memory model of the Drive resumable-upload protocol."""

    def __init__(self):
        self.sessions: dict[str, dict] = {}
        self.files: dict[str, dict] = {}
        self.expired: set[str] = set()
        self.fail_next: list[int] = []  # statuses to return for the next chunk PUTs
        self.corrupt = False
        self.chunk_sizes: list[int] = []
        self.status_queries = 0
        self.paths: list[str] = []
        self.bad_auth = 0
        self.lock = threading.Lock()

    def handler(self):
        drive = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _reply(self, code, body=b"", headers=None):
                self.send_response(code)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _body(self):
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))

            def _auth_ok(self):
                if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                    drive.bad_auth += 1
                    self._reply(401)
                    return False
                return True

            def do_POST(self):
                drive.paths.append(self.path)
                body = self._body()
                if not self._auth_ok():
                    return
                u = urllib.parse.urlsplit(self.path)
                q = urllib.parse.parse_qs(u.query)
                assert u.path == "/upload/drive/v3/files" and q["uploadType"] == ["resumable"]
                meta = json.loads(body)
                with drive.lock:
                    sid = f"s{len(drive.sessions)}"
                    drive.sessions[sid] = {
                        "meta": meta, "total": int(self.headers["X-Upload-Content-Length"]), "data": bytearray(),
                    }
                host, port = self.server.server_address[:2]
                loc = f"http://{host}:{port}/upload/drive/v3/files?uploadType=resumable&upload_id={sid}"
                self._reply(200, headers={"Location": loc})

            def do_PUT(self):
                drive.paths.append(self.path)
                body = self._body()
                if not self._auth_ok():
                    return
                sid = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)["upload_id"][0]
                if sid in drive.expired or sid not in drive.sessions:
                    return self._reply(404)
                s = drive.sessions[sid]
                crange = self.headers["Content-Range"]
                if crange.startswith("bytes */"):
                    drive.status_queries += 1
                    return self._progress(sid, s)
                if drive.fail_next:
                    code = drive.fail_next.pop(0)
                    if code in (404, 410):
                        drive.expired.add(sid)
                    return self._reply(code)
                span, total = crange[len("bytes "):].split("/")
                start, end = (int(x) for x in span.split("-"))
                assert int(total) == s["total"] and start == len(s["data"]) and end - start + 1 == len(body)
                drive.chunk_sizes.append(len(body))
                s["data"].extend(body)
                return self._progress(sid, s)

            def _progress(self, sid, s):
                n = len(s["data"])
                if n < s["total"]:
                    hdr = {"Range": f"bytes=0-{n - 1}"} if n else {}
                    return self._reply(308, headers=hdr)
                if "file_id" not in s:
                    data = bytes(s["data"]) + (b"x" if drive.corrupt else b"")
                    fid = f"file-{sid}"
                    drive.files[fid] = {
                        "id": fid, "name": s["meta"]["name"], "parents": s["meta"]["parents"],
                        "size": str(s["total"]),
                        "md5Checksum": hashlib.md5(data).hexdigest(),
                        "sha256Checksum": hashlib.sha256(data).hexdigest(),
                    }
                    s["file_id"] = fid
                f = drive.files[s["file_id"]]
                self._reply(200, json.dumps({"id": f["id"], "name": f["name"]}).encode(),
                            {"Content-Type": "application/json"})

            def do_GET(self):
                drive.paths.append(self.path)
                if not self._auth_ok():
                    return
                u = urllib.parse.urlsplit(self.path)
                fid = urllib.parse.unquote(u.path.rsplit("/", 1)[-1])
                fields = urllib.parse.parse_qs(u.query)["fields"][0].split(",")
                f = drive.files.get(fid)
                if f is None:
                    return self._reply(404)
                self._reply(200, json.dumps({k: f[k] for k in fields if k in f}).encode())

        return H


@pytest.fixture
def drive():
    fake = FakeDrive()
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    server.daemon_threads = True
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    fake.base = f"http://127.0.0.1:{server.server_address[1]}"
    yield fake
    server.shutdown()
    server.server_close()
    # No permissions/sharing endpoint is ever touched.
    assert not any("permission" in p for p in fake.paths)


def make_file(tmp_path, size, name="shard.bin"):
    p = tmp_path / name
    p.write_bytes(os.urandom(size))
    return p


def uploader(drive, tmp_path, token_provider=lambda: TOKEN, **kw):
    sleeps = []
    up = DriveResumableUploader(
        token_provider, FOLDER, tmp_path / "state", api_base=drive.base, chunk_size=CHUNK,
        opener=default_opener(use_env_proxy=False), sleep=sleeps.append, backoff_base=0.01, **kw,
    )
    up.sleeps = sleeps
    return up


class Crash(Exception):
    pass


def crashing_token(after):
    """Token provider that simulates the process dying after ``after`` requests."""
    calls = {"n": 0}

    def provider():
        calls["n"] += 1
        if calls["n"] > after:
            raise Crash()
        return TOKEN

    return provider


# ---------------------------------------------------------------------------- manifest
def test_streaming_hashes_match_hashlib(tmp_path):
    p = make_file(tmp_path, 3 * (1 << 20) + 17)
    data = p.read_bytes()
    assert file_hashes(p) == {"sha256": hashlib.sha256(data).hexdigest(), "md5": hashlib.md5(data).hexdigest()}


def test_manifest_add_find_verify_and_delete_gate(tmp_path):
    p = make_file(tmp_path, 5000)
    h = file_hashes(p)
    m = Manifest(tmp_path / "m" / "manifest.jsonl")
    assert m.find_by_hash(h["sha256"]) == [] and not m.safe_to_delete_local(p)
    rec = m.add(ArtifactRecord(name="a", sha256=h["sha256"], size=5000, tier="drive",
                               location={"file_id": "F", "md5": h["md5"]}, source_run="runs/x", git_commit="abc"))
    assert [r.name for r in m.find_by_hash(h["sha256"])] == ["a"]
    assert m.find_by_hash(h["sha256"], verified_only=True) == []
    assert not m.safe_to_delete_local(p)  # recorded but not verified

    assert not m.verify(rec, {"size": "5000", "md5Checksum": "0" * 32})  # md5 mismatch
    assert not m.verify(rec, {"size": "4999", "md5Checksum": h["md5"]})  # size mismatch
    assert not m.verify(rec, {"size": "5000"})  # nothing comparable
    assert not m.safe_to_delete_local(p)
    assert m.verify(rec, {"size": "5000", "md5Checksum": h["md5"], "sha256Checksum": h["sha256"]})
    assert m.safe_to_delete_local(p)
    assert len(m.path.read_text().splitlines()) == 2  # append-only: original + verified copy

    p.write_bytes(p.read_bytes()[:-1] + b"\0")  # same size, different content
    assert not m.safe_to_delete_local(p)


def test_local_records_never_allow_delete_and_location_validation(tmp_path):
    p = make_file(tmp_path, 100)
    h = file_hashes(p)
    m = Manifest(tmp_path / "manifest.jsonl")
    rec = m.add(ArtifactRecord(name="a", sha256=h["sha256"], size=100, tier="local", location={"path": str(p)}))
    m.verify(rec, {"size": 100, "sha256": h["sha256"]})
    assert not m.safe_to_delete_local(p)  # only a remote tier can back a deletion
    hf = ArtifactRecord(name="a", sha256=h["sha256"], size=100, tier="hf",
                        location={"repo": "u/r", "revision": "0" * 40, "path": "a.bin"})
    assert verify(hf, {"size": 100, "sha256": h["sha256"]})
    with pytest.raises(ValueError):
        ArtifactRecord(name="a", sha256=h["sha256"], size=1, tier="s3", location={})
    with pytest.raises(ValueError):
        ArtifactRecord(name="a", sha256=h["sha256"], size=1, tier="hf", location={"repo": "u/r"})


# ---------------------------------------------------------------------------- uploader
def test_chunked_upload_with_backoff_and_manifest(drive, tmp_path):
    p = make_file(tmp_path, 4 * CHUNK + 1000)
    drive.fail_next = [503, 429]
    m = Manifest(tmp_path / "manifest.jsonl")
    up = uploader(drive, tmp_path)
    res = up.upload(p, manifest=m, source_run="runs/demo", git_commit="deadbeef")
    data = p.read_bytes()
    assert res.sha256 == hashlib.sha256(data).hexdigest() and res.size == len(data)
    f = drive.files[res.file_id]
    assert f["parents"] == [FOLDER] and f["name"] == "shard.bin"
    assert drive.chunk_sizes == [CHUNK] * 4 + [1000]  # every non-final chunk is a 256 KiB multiple
    assert len(up.sleeps) == 2 and up.sleeps[1] >= 0.02  # exponential backoff on 503 then 429
    assert list((tmp_path / "state").glob("*.json")) == []  # session URI removed when done
    assert m.safe_to_delete_local(p)
    again = up.upload(p, manifest=m)  # dedupe by hash
    assert again.skipped and again.file_id == res.file_id and len(drive.sessions) == 1


def test_interrupted_upload_resumes_from_persisted_state(drive, tmp_path):
    p = make_file(tmp_path, 5 * CHUNK + 7)
    # 1 POST + 2 chunk PUTs succeed, then the "process dies".
    with pytest.raises(Crash):
        uploader(drive, tmp_path, token_provider=crashing_token(3)).upload(p)
    states = list((tmp_path / "state").glob("*.json"))
    assert len(states) == 1
    assert stat.S_IMODE(states[0].stat().st_mode) == 0o600
    saved = json.loads(states[0].read_text())
    assert saved["offset"] == 2 * CHUNK and saved["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert TOKEN not in states[0].read_text()
    assert "<redacted>" in repr(uploader(drive, tmp_path)._load(states[0], p.resolve(), p.stat().st_size,
                                                                  file_hashes(p)))

    res = uploader(drive, tmp_path).upload(p)
    assert drive.status_queries == 1 and len(drive.sessions) == 1 and res.restarts == 0
    assert sum(drive.chunk_sizes) == p.stat().st_size  # no byte sent twice
    assert drive.files[res.file_id]["sha256Checksum"] == res.sha256


def test_expired_session_restarts_from_zero(drive, tmp_path):
    p = make_file(tmp_path, 3 * CHUNK + 5)
    with pytest.raises(Crash):
        uploader(drive, tmp_path, token_provider=crashing_token(2)).upload(p)
    drive.expired.update(drive.sessions)  # the saved session URI is now stale (404)
    res = uploader(drive, tmp_path).upload(p)
    assert res.restarts == 1 and len(drive.sessions) == 2
    assert bytes(drive.sessions["s1"]["data"]) == p.read_bytes()


def test_session_expiring_mid_upload_restarts(drive, tmp_path):
    p = make_file(tmp_path, 3 * CHUNK)
    drive.fail_next = [410]
    res = uploader(drive, tmp_path).upload(p)
    assert res.restarts == 1 and len(drive.sessions) == 2


def test_checksum_mismatch_detected(drive, tmp_path):
    p = make_file(tmp_path, 2 * CHUNK + 3)
    drive.corrupt = True
    m = Manifest(tmp_path / "manifest.jsonl")
    with pytest.raises(ChecksumMismatch) as ei:
        uploader(drive, tmp_path).upload(p, manifest=m)
    assert ei.value.file_id in drive.files
    assert list(m.records()) == [] and not m.safe_to_delete_local(p)
    assert list((tmp_path / "state").glob("*.json")) == []


def test_retries_exhausted_and_bad_config(drive, tmp_path):
    p = make_file(tmp_path, CHUNK + 1)
    drive.fail_next = [503] * 10
    with pytest.raises(UploadError) as ei:
        uploader(drive, tmp_path, max_retries=2).upload(p)
    assert TOKEN not in str(ei.value) and "upload_id" not in str(ei.value)
    with pytest.raises(ValueError):
        DriveResumableUploader(lambda: TOKEN, FOLDER, tmp_path, chunk_size=1000)
    with pytest.raises(ValueError):
        DriveResumableUploader(lambda: TOKEN, "", tmp_path)
