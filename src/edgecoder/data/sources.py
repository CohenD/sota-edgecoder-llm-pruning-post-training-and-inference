"""Domain text sources with pinned revisions and deterministic calibration/evaluation splits.

Each source yields raw documents; `build_sequences` tokenizes them into fixed-length windows
(no padding) and assigns each *document* to calib or eval by a hash of its content, so a document
never contributes to both splits.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Source:
    name: str
    dataset: str
    revision: str
    license: str
    config: str | None
    split: str
    render: Callable[[dict], str | None]
    skip_tokens: int = 0  # skip boilerplate prefix (e.g. identical agent system prompts)
    merge_chars: int = 0  # concatenate consecutive short records (same domain) into >= this many chars
    description: str = ""


def _render_smith(ex: dict) -> str | None:
    msgs = json.loads(ex["messages"]) if isinstance(ex["messages"], str) else ex["messages"]
    parts = []
    for m in msgs[1:]:  # skip the shared system prompt
        content = m.get("content")
        if isinstance(content, list):
            content = "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
        parts.append(f"<|{m.get('role', 'user')}|>\n{content}")
    return "\n".join(parts)


def _render_bcb(ex: dict) -> str:
    return ex["complete_prompt"] + ex["canonical_solution"]


def _render_oss_instruct(ex: dict) -> str | None:
    if ex.get("lang") != "python":
        return None
    return ex["problem"] + "\n\n" + ex["solution"]


def _render_pubmed(ex: dict) -> str:
    return "\n".join(ex["context"]["contexts"]) + "\n" + ex["long_answer"]


SOURCES: dict[str, Source] = {
    "agentic_swe": Source(
        "agentic_swe", "SWE-bench/SWE-smith-trajectories", "08e109b4a59eaeebf80e4675cd125d42e7ac99a4", "MIT",
        None, "tool", _render_smith, skip_tokens=256,
        description="Multi-turn SWE-agent trajectories (tool calls, observations, edits, tests)."),
    "code_python": Source(
        "code_python", "bigcode/bigcodebench", "b74c0d0bf70d2c0bc459be537895cca163007f1a", "Apache-2.0", None, "v0.1.0_hf", _render_bcb,
        merge_chars=2500, description="Single-function Python tasks with canonical solutions; several per document."),
    "code_oss_instruct": Source(
        "code_oss_instruct", "ise-uiuc/Magicoder-OSS-Instruct-75K", "5f839b1f368a76b161028bb9edff055db34022b2", "MIT",
        None, "train", _render_oss_instruct, merge_chars=2500,
        description="Python problem/solution pairs generated from open-source seed snippets (second code corpus)."),
    "prose_wiki": Source(
        "prose_wiki", "Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3", "CC-BY-SA-3.0", "wikitext-103-raw-v1", "test",
        lambda ex: ex["text"] if ex["text"].strip() else None, merge_chars=3000,
        description="Encyclopedic prose (general-domain control); consecutive paragraphs merged."),
    "medical": Source(
        "medical", "qiaojin/PubMedQA", "9001f2853fb87cab8d220904e0de81ac6973b318", "MIT", "pqa_labeled", "train", _render_pubmed,
        merge_chars=3000, description="Biomedical abstracts (unrelated-domain control); several per document."),
    "legal": Source(
        "legal", "coastalcph/lex_glue", "c23fdff1a6bf74e0e1a71cb86f1e781d37da888c", "CC-BY-4.0", "scotus", "test", lambda ex: ex["text"],
        description="US Supreme Court opinions (unrelated-domain control)."),
}


def iter_documents(src: Source) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(src.dataset, src.config, split=src.split, streaming=True, revision=src.revision)
    buf: list[str] = []
    for ex in ds:
        text = src.render(ex)
        if not text:
            continue
        if not src.merge_chars:
            yield text
            continue
        buf.append(text)
        if sum(len(t) for t in buf) >= src.merge_chars:
            yield "\n\n".join(buf)
            buf = []


def doc_split(text: str, calib_fraction: float = 0.5, salt: str = "edgecoder-v1") -> str:
    h = int(hashlib.sha1((salt + text).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "calib" if h < calib_fraction else "eval"


def build_sequences(
    src: Source,
    tokenizer,
    seq_len: int,
    n_calib: int,
    n_eval: int,
    max_docs: int = 5000,
) -> dict[str, torch.Tensor]:
    """Return {'calib': [n_calib, seq_len], 'eval': [n_eval, seq_len]} token windows (one per doc)."""
    out: dict[str, list[list[int]]] = {"calib": [], "eval": []}
    need = {"calib": n_calib, "eval": n_eval}
    for i, text in enumerate(iter_documents(src)):
        if i >= max_docs or all(len(out[k]) >= need[k] for k in out):
            break
        split = doc_split(text)
        if len(out[split]) >= need[split]:
            continue
        ids = tokenizer(text, add_special_tokens=False).input_ids
        start = min(src.skip_tokens, max(0, len(ids) - seq_len))
        window = ids[start:start + seq_len]
        if len(window) == seq_len:
            out[split].append(window)
    for k in out:
        if len(out[k]) < need[k]:
            raise RuntimeError(f"{src.name}: only {len(out[k])}/{need[k]} {k} windows of {seq_len} tokens")
    return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}
