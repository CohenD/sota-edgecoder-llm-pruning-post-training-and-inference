"""Offline tests for the v2 data sources (repository-disjoint splits, template stripping, patch rendering)."""

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from edgecoder.data import sources_v2 as s2  # noqa: E402
from edgecoder.data.sources import doc_split  # noqa: E402


class CharTok:
    """One token per character (enough to test windowing)."""

    def __call__(self, text, add_special_tokens=False):
        from types import SimpleNamespace

        return SimpleNamespace(input_ids=[ord(c) % 997 for c in text])


def test_repo_key_normalises_all_forms():
    assert s2.repo_key("getmoto__moto.694ce1f4.pr_5016") == "getmoto/moto"
    assert s2.repo_key("Project-MONAI__MONAI.a09c1f08.lm_rewrite__x") == "project-monai/monai"
    assert s2.repo_key("python-hyper__h11") == "python-hyper/h11"
    assert s2.repo_key("Pallets/Flask") == "pallets/flask"
    assert s2.repo_key("owner/my__repo.js") == "owner/my__repo.js"
    with pytest.raises(ValueError):
        s2.repo_key("noseparator")


def test_repo_split_is_doc_split_of_the_key_and_consistent_across_forms():
    for name in ["getmoto/moto", "pandas-dev/pandas", "a/b", "tox-dev/pipdeptree"]:
        key = s2.split_key(name)
        expect = "eval" if key in s2.PINNED_EVAL_NAMES else doc_split(key, 0.5, salt=s2.REPO_SALT)
        assert s2.repo_split(name) == expect
        assert s2.repo_split(name.replace("/", "__") + ".deadbeef.pr_1") == expect
    sides = {s2.repo_split(f"o{i}/r{i}") for i in range(50)}
    assert sides == {"calib", "eval"}


def test_verified_repos_are_the_twelve_swe_bench_repos():
    assert len(s2.SWE_BENCH_VERIFIED_REPOS) == 12
    assert "pallets/flask" in s2.SWE_BENCH_VERIFIED_REPOS
    assert all(r == s2.repo_key(r) for r in s2.SWE_BENCH_VERIFIED_REPOS)


TEMPLATE = "<uploaded_files>\n/testbed\n</uploaded_files>\nI've uploaded a python code repository"


def _traj(n_steps=6, tool_calls=True):
    msgs = [{"role": "system", "content": "SYSTEM TOOL DOCS"},
            {"role": "user", "content": TEMPLATE + "<pr_description>FIX THE BUG</pr_description>"}]
    for i in range(n_steps):
        if tool_calls:
            msgs.append({"role": "assistant", "content": f"thought {i}", "tool_calls": [
                {"function": {"name": "bash", "arguments": json.dumps({"command": f"ls {i}"})}}]})
            msgs.append({"role": "tool", "content": [{"type": "text", "text": f"OBSERVATION:\nout {i}"}]})
        else:
            msgs.append({"role": "assistant",
                         "content": f"thought {i}\n\n<function=bash>\n<parameter=command>ls {i}</parameter>\n</function>"})
            msgs.append({"role": "user", "content": f"OBSERVATION:\nout {i}"})
    return msgs


@pytest.mark.parametrize("tool_calls", [True, False])
def test_render_trajectory_strips_prompt_and_normalises_tool_calls(tool_calls):
    text, asst = s2.render_trajectory(_traj(tool_calls=tool_calls))
    assert "SYSTEM TOOL DOCS" not in text and "FIX THE BUG" not in text and "uploaded_files" not in text
    assert "<function=bash>\n<parameter=command>ls 3</parameter>\n</function>" in text
    assert text.count("<|assistant|>") == 6 and text.count("<|tool|>") == 6
    assert [i for _, i in asst] == list(range(6))
    assert all(text[off:].startswith("<|assistant|>") for off, _ in asst)


def test_both_tool_formats_render_identically():
    a, _ = s2.render_trajectory(_traj(tool_calls=True))
    b, _ = s2.render_trajectory(_traj(tool_calls=False))
    assert a == b


def test_mid_trajectory_starts_skip_first_turn_and_target_the_middle():
    text, asst = s2.render_trajectory(_traj(n_steps=20))
    starts = s2.mid_trajectory_starts(len(text), asst, "inst-1")
    assert asst[0][0] not in starts and len(starts) == 19
    rel = starts[0] / len(text)
    assert 0.2 <= rel <= 0.9
    assert starts == s2.mid_trajectory_starts(len(text), asst, "inst-1")  # deterministic


PATCH = """diff --git a/pkg/mod.py b/pkg/mod.py
index 111..222 100644
--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -1,3 +1,6 @@
 import os
+import sys
+
+def new_fn(x):
+    return x + 1

 def old():
@@ -10,4 +13,4 @@ def other():
     a = 1
-    b = 2
+    b = 3
     c = 4
     d = 5
diff --git a/tests/test_mod.py b/tests/test_mod.py
--- a/tests/test_mod.py
+++ b/tests/test_mod.py
@@ -1,1 +1,4 @@
 x = 1
+y = 2
+z = 3
+w = 4
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1,1 +1,4 @@
 t
+a
+b
+c
diff --git a/pkg/gone.py b/pkg/gone.py
deleted file mode 100644
--- a/pkg/gone.py
+++ /dev/null
@@ -1,3 +0,0 @@
-a = 1
-b = 2
-c = 3
"""


def test_render_patch_keeps_new_python_hunks_only():
    out = s2.render_patch(PATCH)
    assert out.startswith("# file: pkg/mod.py\n")
    assert "def new_fn(x):" in out and "import os" in out
    assert "b = 3" not in out          # hunk with 1 added of 4 lines is below min_added_frac
    assert "y = 2" not in out          # tests excluded
    assert "\na\n" not in out          # non-Python files excluded
    assert "a = 1" not in out          # deleted file
    assert s2.render_patch(PATCH, exclude_tests=False).count("# file:") == 2


def test_render_patch_handles_removed_lines_that_look_like_headers():
    patch = ("diff --git a/q.py b/q.py\n--- a/q.py\n+++ b/q.py\n@@ -1,2 +1,4 @@\n"
             "--- x = 1\n+y = 1\n+z = 2\n+w = 3\n keep = 0\n")
    out = s2.render_patch(patch)
    assert out == "# file: q.py\ny = 1\nz = 2\nw = 3\nkeep = 0"


def _fake_source(docs, **kw):
    return s2.SourceV2("fake", "fake/ds", "0" * 40, "MIT", ("f",), lambda src: iter(docs), **kw)


def _docs(n_repos=40, per_repo=5, length=400, date="2025-01-01"):
    return [s2.Doc(f"owner{r}/repo{r}", "".join(chr(97 + (r * 7 + k * 3 + i) % 26) for i in range(length)),
                   f"r{r}-{k}", (0,), date) for r in range(n_repos) for k in range(per_repo)]


def test_build_windows_is_repo_disjoint_capped_and_deterministic(monkeypatch):
    monkeypatch.setitem(s2.SOURCES_V2, "fake", _fake_source(_docs(), max_docs_per_group=2))
    a = s2.build_windows("fake", CharTok(), 64, 20, 20)
    b = s2.build_windows("fake", CharTok(), 64, 20, 20)
    assert torch.equal(a["calib"], b["calib"]) and torch.equal(a["eval"], b["eval"])
    rc = {m["repo"] for m in a["meta"]["calib"]}
    re_ = {m["repo"] for m in a["meta"]["eval"]}
    assert rc.isdisjoint(re_)
    assert all(s2.repo_split(r) == "calib" for r in rc) and all(s2.repo_split(r) == "eval" for r in re_)
    per_repo = {}
    for m in a["meta"]["eval"]:
        per_repo[m["repo"]] = per_repo.get(m["repo"], 0) + 1
    assert max(per_repo.values()) <= 2
    assert a["calib"].shape == (20, 64)


def test_round_robin_prefers_repo_coverage(monkeypatch):
    monkeypatch.setitem(s2.SOURCES_V2, "fake", _fake_source(_docs(n_repos=40, per_repo=5)))
    r = s2.build_windows("fake", CharTok(), 32, 10, 10)
    assert len({m["repo"] for m in r["meta"]["eval"]}) == 10  # 10 windows from 10 different repos


def test_eval_only_source_and_date_filter(monkeypatch):
    old, new = _docs(n_repos=30, date="2026-01-01"), _docs(n_repos=30, date="2026-12-01")
    new = [replace(d, uid=d.uid + "n") for d in new]
    src = _fake_source(old + new, splits=("eval",), eval_date_from="2026-11-19")
    monkeypatch.setitem(s2.SOURCES_V2, "fake", src)
    r = s2.build_windows("fake", CharTok(), 32, 0, 8)
    assert all(m["date"] >= "2026-11-19" for m in r["meta"]["eval"])
    with pytest.raises(ValueError):
        s2.build_windows("fake", CharTok(), 32, 4, 4)


def test_build_windows_raises_when_short(monkeypatch):
    monkeypatch.setitem(s2.SOURCES_V2, "fake", _fake_source(_docs(n_repos=4, per_repo=1)))
    with pytest.raises(RuntimeError):
        s2.build_windows("fake", CharTok(), 32, 10, 10)


def test_ngram_overlap_and_within_overlap():
    a = [list(range(20))]
    b = [list(range(10, 30))]
    assert s2.ngram_overlap(a, b, n=8) == [3 / 13]  # 8-grams starting at 10, 11, 12 of 13 positions
    assert s2.ngram_overlap(a, a, n=8) == [1.0]
    assert s2.within_overlap([list(range(20)), list(range(100, 120))], n=8) == [0.0, 0.0]
    assert s2.within_overlap([list(range(20)), list(range(20))], n=8) == [1.0, 1.0]


def test_source_table_pins_and_provenance():
    for name, src in s2.SOURCES_V2.items():
        pin = r"[0-9a-f]{64}" if src.dataset == "pypi" else r"[0-9a-f]{40}"  # manifest sha256 / dataset commit
        assert re.fullmatch(pin, src.revision), name
        assert src.files and src.license
        card = s2.source_card(name)
        assert card["revision"] == src.revision
    smith = s2.SOURCES_V2["agentic_v2"]
    assert smith.tool_format and smith.system_prompt
    assert s2.source_card("prose_wiki")["split"] == "document hash (v1)"
    assert set(s2.V1_CONTROLS) <= set(s2.SOURCES_V1)


def test_code_post_manifest_is_pinned_post_cutoff_and_eval_side():
    src = s2.SOURCES_V2["code_post_v2"]
    try:
        man = s2.load_manifest(src.files[0])
    except FileNotFoundError:
        pytest.skip("manifest not built")
    assert src.revision == s2.manifest_sha256(src.files[0])
    assert src.splits == ("eval",) and man["date_from"] >= src.eval_date_from
    assert man["entries"]
    for e in man["entries"]:
        for side in ("old", "new"):
            r = e[side]
            assert re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) and s2._SDIST_URL.fullmatch(r["url"])
            assert man["date_from"] <= r["upload"][:10] < man["date_to"]
        assert e["old"]["upload"] < e["new"]["upload"]
        assert e["license"] in s2.PERMISSIVE_LICENSES
        assert s2.pypi_license_is_permissive(e["pypi_license"], e["pypi_classifiers"])
        assert s2.repo_split(e["repo"]) == "eval"
        assert s2.repo_key(e["repo"]) not in s2.SWE_BENCH_VERIFIED_REPOS


def test_render_patch_known_lines_drop_moved_code():
    patch = ("diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -0,0 +1,4 @@\n"
             "+def moved_function_from_elsewhere(x):\n+    return compute_something_long(x)\n"
             "+def brand_new_function(y):\n+    return y * 2\n")
    assert "brand_new_function" in s2.render_patch(patch)
    known = {"def moved_function_from_elsewhere(x):", "return compute_something_long(x)"}
    assert s2.render_patch(patch, known_lines=known) == ""          # 2 novel of 4 lines, below min_added=3
    assert s2.render_patch(patch, known_lines=known, min_added=2) != ""


def _tar(files: dict[str, str]) -> bytes:
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_sdist_diff_roundtrip():
    old = s2.sdist_text_files(_tar({"pkg-1.0/pkg/a.py": "x = 1\n", "pkg-1.0/README": "hi"}))
    new = s2.sdist_text_files(_tar({"pkg-1.1/pkg/a.py": "x = 1\n", "pkg-1.1/pkg/b.py": "def f():\n    a = 1\n    return a\n",
                                    "pkg-1.1/../evil.py": "y = 2\n"}))
    assert old == {"pkg/a.py": "x = 1\n"} and set(new) == {"pkg/a.py", "pkg/b.py"}
    out = s2.render_patch(s2.files_diff(old, new), known_lines=s2.known_lines(old))
    assert out == "# file: pkg/b.py\ndef f():\n    a = 1\n    return a"


def test_pypi_license_and_sdist_reference_checks():
    assert s2.pypi_license_is_permissive("MIT", [])
    assert s2.pypi_license_is_permissive("", ["License :: OSI Approved :: BSD License"])
    assert s2.pypi_license_is_permissive("BSD 3-Clause License  Copyright", [])
    assert not s2.pypi_license_is_permissive("GPL-3.0-or-later", [])
    assert not s2.pypi_license_is_permissive("", ["License :: OSI Approved :: GNU General Public License v3 (GPLv3)"])
    with pytest.raises(ValueError):
        s2.fetch_sdist("https://example.com/x.tar.gz", "0" * 64)


def test_merge_by_repo_splits_large_changes_into_several_documents():
    big = "# file: a.py\n" + "\n\n".join(f"def f{i}():\n    return {i}" for i in range(400))
    small = "# file: b.py\nx = 1\ny = 2\nz = 3"
    docs = list(s2._merge_by_repo([("o/r", "2026-12-01", "o/r@2", big), ("o/r", "2026-11-20", "o/r@1", small),
                                   ("o/s", "2026-12-01", "o/s@1", small)], 1000))
    r_docs = [d for d in docs if d.group == "o/r"]
    assert len(r_docs) >= 5 and all(len(d.text) >= 1000 for d in r_docs[:-1])
    assert len({d.uid for d in r_docs}) == len(r_docs)
    assert r_docs[0].text.startswith("# file: b.py") and r_docs[0].date == "2026-11-20"
    assert not [d for d in docs if d.group == "o/s"]  # below half of merge_chars: dropped
    assert "".join(d.text for d in r_docs).count("def f399") == 1


def test_ngram_overlap_group_filter_keeps_group_specific_ngrams():
    common = list(range(100, 110))
    ref = [common + list(range(0, 10)), common + list(range(50, 60)), common + list(range(70, 80))]
    groups = ["a", "b", "c"]
    ev = [common + list(range(0, 10))]
    assert s2.ngram_overlap(ev, ref, n=4)[0] == 1.0
    only_specific = s2.ngram_overlap(ev, ref, n=4, ref_groups=groups, max_ref_groups=1)[0]
    # the 7 n-grams inside `common` occur in 3 groups and are ignored; the 7 inside range(0, 10) and the 3 that
    # straddle the boundary occur only in group "a"
    assert only_specific == 10 / 17


def test_task_eval_v2_sources_are_opt_in():
    """G002 must not silently enable the optional v2-source sets (they cost extra CU)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "task_eval", Path(__file__).resolve().parents[1] / "scripts" / "jobs" / "task_eval.py")
    te = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(te)

    class Tok:
        vocab_size = 100

    base = {"n_windows": 2, "seq_len": 32}
    with pytest.raises(KeyError):
        te.calib_windows(Tok(), ["agentic_v2"], base, 0, smoke=True)
    ids = te.calib_windows(Tok(), ["agentic_v2"], {**base, "use_v2_sources": True}, 0, smoke=True)
    assert ids.shape == (2, 32)


def test_renamed_repositories_share_a_side():
    """Review finding: owner renames/transfers (old and new name in different datasets) must not straddle the split."""
    pairs = [("pipxproject/pipx", "pypa/pipx"), ("ericmjl/pyjanitor", "pyjanitor-devs/pyjanitor"),
             ("rare-technologies/smart_open", "piskvorky/smart_open"), ("arrow-py/arrow", "crsmithdev/arrow"),
             ("packit/packit", "packit-service/packit"), ("iterative/dvc", "someone/dvc")]
    for a, b in pairs:
        assert s2.repo_split(a) == s2.repo_split(b), (a, b)


def test_post_cutoff_repositories_are_eval_side_under_every_owner():
    import json
    m = json.loads((s2.MANIFEST_DIR / "code_post_v2.json").read_text())
    entries = m["entries"] if isinstance(m, dict) else m
    assert len(s2.PINNED_EVAL_NAMES) == len({s2.split_key(e["repo"]) for e in entries}) > 0
    for e in entries:
        assert s2.repo_split(e["repo"]) == "eval"
        assert s2.repo_split("some-old-owner/" + s2.split_key(e["repo"])) == "eval"


def test_benchmark_repositories_are_excluded_by_name():
    assert s2.is_benchmark_repo("pallets/flask")
    assert s2.is_benchmark_repo("a-fork/flask")
    assert not s2.is_benchmark_repo("pallets/click-extra")


def test_repo_key_keeps_dotted_swe_smith_names():
    assert s2.repo_key("pdfminer__pdfminer.six.1a8bd2f7.lm_rewrite__abc") == "pdfminer/pdfminer.six"
    assert s2.repo_key("pdfminer__pdfminer.six.1a8bd2f7") == "pdfminer/pdfminer.six"
    assert s2.repo_key("pdfminer/pdfminer.six") == "pdfminer/pdfminer.six"


def test_split_aliases_join_renamed_projects():
    assert s2.split_key("aws-cloudformation/cfn-lint") == s2.split_key("awslabs/cfn-python-lint")
    assert s2.split_key("Qiskit/qiskit") == s2.split_key("Qiskit/qiskit-terra")
    assert s2.split_key("kubernetes-client/python") == s2.split_key("kubernetes-incubator/client-python")
    assert s2.split_key("exercism/python") == "python"  # aliases are per repository, not per bare name
    for a, unit in s2.SPLIT_ALIASES.items():
        assert s2.repo_split(a) == s2.repo_split(f"someowner/{unit}")
