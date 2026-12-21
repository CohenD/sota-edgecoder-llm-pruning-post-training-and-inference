"""RUNTIME_v41 GPU job driver, v2 (runs on the Colab VM). Assembled into one file by runtime_v41_job_build.py, which
prepends PAYLOAD = {sources, expert subsets (parameter), prompts, cfg}. Steps:
 1. hardware report; expert tier (resident if the GPU holds experts + spine, else pinned host RAM + device LRU);
    abort if neither fits; Engram scale tables local only if host RAM allows;
 2. GPU self-check of the compiled pieces (fused FP4 dequant must be bit-exact, fused Sinkhorn close); off on failure;
 3. build the first expert subset from Hub byte ranges through the builder plan; every prompt's prefill Engram rows are
    fetched in the background while weights load;
 4. batched greedy generation of the HumanEval+ prompts (chat mode, left-padded parity groups, stop at EOS or at a
    closed code block); per step wall time split into Engram stall vs the rest, network requests/bytes,
    Engram hits/misses, expert-tier H2D;
 5. teacher-forced check on the first rows: unpadded full recompute (B=1) vs the batched greedy tokens;
 6. if time and memory allow, swap to the next expert subset (nested ids reused on the device) and repeat on the same
    prompts; everything to $RT_BASE/rt_out (+ tar), written incrementally.
"""

import base64
import json
import os
import subprocess
import sys
import tarfile
import time
import traceback

T0 = time.time()
cuda = None  # torch.cuda, or a no-op stand-in in the CPU dry run
BASE = os.environ.get("RT_BASE", "/content")
OUT = BASE + "/rt_out"
os.makedirs(OUT, exist_ok=True)
LOGF = open(os.path.join(OUT, "job.log"), "a")  # noqa: SIM115
SCALES_GIB = 6.14  # two Engram E8M0 scale tables, 3.07 GB each (header bytes)


def log(*a):
    s = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:5.0f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOGF.write(s + "\n")
    LOGF.flush()


def save(name, obj):
    with open(os.path.join(OUT, name + ".partial"), "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(os.path.join(OUT, name + ".partial"), os.path.join(OUT, name))


def pack():
    with tarfile.open(BASE + "/rt_out.tar.gz.partial", "w:gz") as t:
        t.add(OUT, arcname="rt_out")
    os.replace(BASE + "/rt_out.tar.gz.partial", BASE + "/rt_out.tar.gz")


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout
    except Exception as e:  # pragma: no cover
        return f"ERR {e}"


def mem_avail_gib():
    m = sh("grep MemAvailable /proc/meminfo").split()
    return int(m[1]) / 2**20 if len(m) > 1 else 0.0


def self_check(R, torch, dev, want_deq, want_hc):
    """Compiled pieces must reproduce the eager ones on this GPU before they are used."""
    rep = {}
    if want_deq:
        try:
            w = torch.randint(0, 256, (2 * 2304, 2560), dtype=torch.uint8, device=dev)
            s = torch.randint(100, 140, (2 * 2304, 160), dtype=torch.uint8, device=dev)
            s[0, 0] = 0
            e = R.deq_fp4(w, s)
            R.enable_fused_deq()
            f = R.deq_fp4(w, s)
            rep["fused_deq_equal"] = bool(torch.equal(e, f))
            if not rep["fused_deq_equal"]:
                R._DEQ["fn"] = None
        except Exception as ex:
            R._DEQ["fn"] = None
            rep["fused_deq_error"] = repr(ex)[:300]
    if want_hc:
        try:
            m = torch.randn(4, 1, 24, device=dev) * 3
            sc, base = torch.rand(3, device=dev) + 0.5, torch.randn(24, device=dev)
            a = R.hc_split_sinkhorn(m, sc, base, 4, 20, 1e-6)
            fc = torch.compile(R.hc_split_sinkhorn, fullgraph=True, dynamic=False)
            b = fc(m, sc, base, 4, 20, 1e-6)
            rep["fused_hc_max_abs"] = max(float((x - y).abs().max()) for x, y in zip(a, b, strict=True))
            rep["fused_hc_ok"] = rep["fused_hc_max_abs"] < 1e-4
        except Exception as ex:
            rep["fused_hc_ok"] = False
            rep["fused_hc_error"] = repr(ex)[:300]
    return rep


def main():
    global cuda
    cfg = PAYLOAD["cfg"]  # noqa: F821
    deadline = T0 + cfg["deadline_s"]
    pkg = BASE + "/rtpkg/edgecoder/flagship"
    os.makedirs(pkg, exist_ok=True)
    open(BASE + "/rtpkg/edgecoder/__init__.py", "w").close()
    open(os.path.join(pkg, "__init__.py"), "w").close()
    for fn, b64 in PAYLOAD["sources"].items():  # noqa: F821
        with open(os.path.join(pkg, fn), "wb") as f:
            f.write(base64.b64decode(b64))
    sys.path.insert(0, BASE + "/rtpkg")
    hw = {"nvidia_smi": sh("nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,compute_cap "
                           "--format=csv"), "meminfo": sh("head -3 /proc/meminfo"), "df": sh("df -h " + BASE),
          "nproc": sh("nproc"), "python": sys.version}
    import torch
    cuda = torch.cuda
    dev = cfg.get("device", "cuda")
    if dev == "cuda":
        hw.update(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
                  total_mem_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
                  capability=torch.cuda.get_device_capability(0))
    else:  # CPU dry run of the driver (reduced layers)
        hw.update(torch=torch.__version__, device="cpu", total_mem_gib=1e9)

        class _C:  # no-op stand-ins for torch.cuda in the dry run (torch.cuda itself is left intact)
            def __getattr__(self, k):
                return lambda *a, **kw: 0
        cuda = _C()
    log("hardware", json.dumps(hw))
    layers = cfg.get("layers") or list(range(40))
    spine_gib = cfg.get("spine_gib", 2.47 + 13.0 * len(layers) / 40)
    first = cfg["configs"][0]
    exp_gib = sum(len(PAYLOAD["keep"][first][str(L)]) for L in layers) * 18800640 / 2**30  # noqa: F821
    avail = mem_avail_gib()
    mode = cfg.get("expert_mode", "auto")
    if mode == "auto":
        mode = "resident" if hw["total_mem_gib"] >= exp_gib + spine_gib + 6 else "host"
    host_cache = int(max(1.0, hw["total_mem_gib"] - spine_gib - cfg.get("gpu_margin_gib", 5.0)) * 2**30)
    host_need = (exp_gib if mode == "host" else 0.0) + 4.0
    scales_local = cfg.get("engram_scales_local", "auto")
    if scales_local == "auto":
        scales_local = avail >= host_need + SCALES_GIB + 2.0
    nproc = int(hw["nproc"].strip() or 2)
    workers = int(cfg.get("engram_workers") or min(512, 32 * nproc))
    log(f"plan: experts {exp_gib:.1f} GiB, spine {spine_gib:.1f} GiB, GPU {hw['total_mem_gib']:.1f} GiB, host avail "
        f"{avail:.1f} GiB -> expert_mode {mode}" + (f", device cache {host_cache / 2**30:.1f} GiB" if mode == "host" else "")
        + f", engram scales local {scales_local}, engram workers {workers}")
    hw.update(expert_mode=mode, host_cache_gib=host_cache / 2**30, plan_exp_gib=exp_gib, plan_spine_gib=spine_gib,
              engram_scales_local=scales_local, engram_workers=workers, host_avail_gib=avail)
    save("hw.json", hw)
    if hw["total_mem_gib"] < spine_gib + 6:
        log("ABORT: GPU too small even for the spine")
        return 2
    if avail < host_need:
        log(f"ABORT: host RAM {avail:.1f} GiB < {host_need:.1f} GiB needed")
        return 2
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    from edgecoder.flagship import prune_checkpoint as P
    from edgecoder.flagship import runtime_v41 as R
    chk = self_check(R, torch, dev, cfg.get("fuse_deq", True), cfg.get("fuse_hc", True))
    log("self-check", json.dumps(chk))
    hw["self_check"] = chk
    save("hw.json", hw)
    fuse_hc = bool(chk.get("fused_hc_ok", False))
    if cfg.get("local_ckpt"):  # offline dry run of this driver on a local (synthetic) checkpoint
        ref = cfg["local_ckpt"]
        src = P.LocalSource(ref)

        class _Reader:
            stats: dict = {}  # noqa: RUF012

            def get(self, f, s, e, cat="weights"):
                st = self.stats.setdefault(cat, {"bytes": 0, "requests": 0, "seconds": 0.0})
                st["bytes"] += e - s
                st["requests"] += 1
                return src.read(f, s, e)

            def snapshot(self):
                return {k: dict(v) for k, v in self.stats.items()}
        reader = _Reader()
    else:
        ref = BASE + "/ref"
        reader = R.RangeReader()
        src = R.hub_source(reader, workers=48, chunk=8 << 20)
        R.fetch_reference(reader, ref)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(ref)
    except Exception:
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast(tokenizer_file=ref + "/tokenizer.json")
    keeps = {k: P.KeepSpec.from_lists(v) for k, v in PAYLOAD["keep"].items()}  # noqa: F821
    for k, ks in keeps.items():
        log("keep", k, ks.fingerprint()[:16], sorted(set(ks.counts().values())))
        assert ks.fingerprint() == PAYLOAD["fingerprints"][k]  # noqa: F821
    prompts = PAYLOAD["prompts"][: cfg["n_prompts"]]  # noqa: F821
    pids = [p["prompt_ids"] for p in prompts]
    load_log = []

    class RT(R.V41Runtime):
        def _load_layer(self, L):
            super()._load_layer(L)
            w = reader.snapshot().get("weights", {})
            el = time.time() - T0
            load_log.append({"layer": L, "t": el, "bytes": w.get("bytes", 0),
                             "alloc_gib": cuda.memory_allocated() / 2**30})
            log(f"loaded L{L:02d} net {w.get('bytes', 0) / 1e9:.1f} GB, alloc {cuda.memory_allocated() / 2**30:.1f} GiB")
            if time.time() > T0 + cfg["load_deadline_s"]:
                raise TimeoutError("load deadline exceeded")
            if len(load_log) == 4 and cfg.get("expected_load_bytes"):
                b1, t1_ = load_log[0]["bytes"], load_log[0]["t"]  # steady state: exclude plan + embed/head
                rate = (w.get("bytes", 0) - b1) / max(1e-6, el - t1_)
                proj = (cfg["expected_load_bytes"] - w.get("bytes", 0)) / rate + el - (t_load - T0)
                log(f"transfer rate {rate / 1e6:.0f} MB/s, projected load {proj:.0f}s")
                if proj > cfg["max_load_s"]:
                    raise TimeoutError(f"projected load {proj:.0f}s > {cfg['max_load_s']}s: abort to save compute")

    cuda.reset_peak_memory_stats()
    t_load = time.time()
    rt = RT(ref, tok, src, reader, keep=keeps[first], device=dev, max_seq_len=cfg["max_seq_len"],
            max_batch=cfg["batch"], layers=cfg.get("layers"), expert_mode=mode, host_cache_bytes=host_cache,
            embed_mode=cfg.get("embed_mode", "resident"), gate_gemm="blas", tiebreak="stable", load_workers=48,
            expert_group=cfg.get("expert_group", 8), engram_scales_local=scales_local, engram_workers=workers,
            fuse_hc=fuse_hc, warm_prompts=pids if cfg.get("warm_engram", True) else None, log=log)
    cuda.synchronize()
    load = {"keep": first, "wall_s": time.time() - t_load, "net": reader.snapshot(), "load_stats": rt.load_stats,
            "resident_bytes": rt.resident_bytes(), "alloc_gib": cuda.memory_allocated() / 2**30,
            "peak_gib": cuda.max_memory_allocated() / 2**30, "reserved_gib": cuda.memory_reserved() / 2**30,
            "engram": dict(rt.engram.stats) if rt.engram else None, "host_avail_gib": mem_avail_gib(),
            "per_layer": load_log}
    log("load", first, json.dumps({k: v for k, v in load.items() if k != "per_layer"}, default=str))
    save(f"load_{first}.json", load)

    fence = cfg.get("stop_on_closed_block", True)

    def stop_fn(i, toks):  # a reply is complete once its ```python block is closed
        return fence and toks and tok.decode(toks[-8:]).count("```") > 0 and tok.decode(toks).count("```") >= 2

    for cname in cfg["configs"]:
        if cname != first:
            if time.time() > deadline - cfg["min_swap_s"]:
                log(f"skip {cname}: not enough time left")
                break
            need = sum(len(PAYLOAD["keep"][cname][str(L)]) for L in rt.layers) * R.EXPERT_BYTES / 2**30  # noqa: F821
            have = rt.store.resident_bytes() / 2**30
            free = mem_avail_gib() if mode == "host" else (hw["total_mem_gib"] * 2**30 - cuda.memory_allocated()) / 2**30
            log(f"swap to {cname}: experts {need:.1f} GiB (now {have:.1f}), free {free:.1f} GiB")
            if free < need - have + cfg.get("swap_margin_gib", 4.0):
                log(f"skip {cname}: insufficient memory")
                break
            t_sw = time.time()
            b0 = reader.snapshot().get("weights", {}).get("bytes", 0)
            rt.swap_keep(keeps[cname])
            cuda.synchronize()
            save(f"load_{cname}.json", {"keep": cname, "wall_s": time.time() - t_sw,
                                        "bytes": reader.snapshot().get("weights", {}).get("bytes", 0) - b0,
                                        "resident_bytes": rt.resident_bytes(),
                                        "alloc_gib": cuda.memory_allocated() / 2**30,
                                        "peak_gib": cuda.max_memory_allocated() / 2**30})
            log(f"swapped {cname} in {time.time() - t_sw:.0f}s alloc {cuda.memory_allocated() / 2**30:.1f} GiB")
        cuda.reset_peak_memory_stats()
        c_deadline = min(deadline, T0 + cfg.get("config_deadline_s", {}).get(cname, cfg["deadline_s"]))
        left = c_deadline - time.time() - cfg.get("tf_reserve_s", 90)
        if left < 60:
            log(f"skip {cname}: deadline")
            break
        t_gen = time.time()
        g = R.generate_batch(rt, pids, cfg["max_new"], stop_ids=(1,), topk_record=3, time_limit_s=left, stop_fn=stop_fn)
        cuda.synchronize()
        gen_wall = time.time() - t_gen
        rows = []
        for p, r in zip(prompts, g["rows"], strict=True):
            if r is None:
                rows.append({"task_id": p["task_id"], "skipped": True})
                continue
            rows.append({"task_id": p["task_id"], "entry_point": p["entry_point"], "tokens": r["tokens"],
                         "text": tok.decode(r["tokens"]), "prompt_len": r["prompt_len"], "pad": r["pad"],
                         "stop": "eos" if r["tokens"] and r["tokens"][-1] == 1 else
                                 ("block" if stop_fn(0, r["tokens"]) else "cap"),
                         "top": [s["top_ids"][:3] for s in r["steps"]], "top_logits": [s["top_logits"][:2] for s in r["steps"]]})
        steps = [s for gi in g["groups"] for s in gi["steps"]]
        dec = sum(s["s"] for s in steps)
        stall = sum(s.get("engram_stall_s", 0.0) for s in steps)
        ntok = sum(len(r["tokens"]) for r in g["rows"] if r)
        summ = {"config": cname, "n_rows": sum(1 for r in g["rows"] if r), "new_tokens": ntok, "gen_wall_s": gen_wall,
                "groups": [{"rows": len(gi["rows"]), "prompt_len": gi["prompt_len"], "prefill_s": gi["prefill_s"],
                            "steps": len(gi["steps"]), "prefill": gi["prefill"], "total": gi["total"],
                            "wall_s": gi["wall_s"]} for gi in g["groups"]],
                "decode_steps": len(steps), "decode_s": dec, "engram_stall_s": stall,
                "decode_tok_s_e2e": ntok / gen_wall if gen_wall else None,
                "decode_step_s_mean": dec / len(steps) if steps else None,
                "decode_step_s_excl_engram_stall": (dec - stall) / len(steps) if steps else None,
                "net_requests": sum(s.get("net_requests", 0) for s in steps),
                "net_bytes": sum(s.get("net_bytes", 0) for s in steps),
                "net_request_s": sum(s.get("net_seconds", 0) for s in steps),
                "engram_hits": sum(s.get("engram_hits", 0) for s in steps),
                "engram_misses": sum(s.get("engram_misses", 0) for s in steps),
                "expert_h2d_bytes": sum(s.get("expert_h2d_bytes", 0) for s in steps),
                "expert_h2d_s": sum(s.get("expert_h2d_s", 0) for s in steps),
                "expert_cache_hits": sum(s.get("expert_hits", 0) for s in steps),
                "expert_cache_misses": sum(s.get("expert_misses", 0) for s in steps),
                "peak_gib": cuda.max_memory_allocated() / 2**30,
                "time_limited": bool(any(r is None for r in g["rows"]))}
        log(cname, "summary", json.dumps({k: v for k, v in summ.items() if k != "groups"}, default=str))
        save(f"gen_{cname}.json", {"summary": summ, "rows": rows, "group_steps": [gi["steps"] for gi in g["groups"]]})
        pack()
        # teacher-forced: unpadded full recompute (B=1) of prompt + batched greedy tokens
        tf = []
        for p, r in list(zip(pids, g["rows"], strict=True))[: cfg.get("tf_rows", 2)]:
            if r is None or len(r["tokens"]) < 2 or time.time() > c_deadline - 30:
                continue
            rec = {"pad": r["pad"], "n": len(r["tokens"])}
            # (a) same frame: B=1 full recompute of the PADDED sequence (pad mask on) -> incremental vs full only;
            # (b) unpadded: adds the absolute-position shift of left padding (not a bug; see RUNTIME_v41.md)
            for tag, pad in (("padded", r["pad"]), ("unpadded", 0)):
                if tag == "padded" and not pad:
                    continue
                seq = [2] * pad + p + r["tokens"][:-1]
                t1 = time.time()
                R.PAD_STATE["pad"] = torch.tensor([pad]) if pad else None
                try:
                    full = rt.forward(torch.tensor([seq]), 0, full_logits=True)[0, pad + len(p) - 1:]
                finally:
                    R.PAD_STATE["pad"] = None
                cuda.synchronize()
                am = full.argmax(-1).tolist()
                srt = full.topk(2, -1).values
                mism = [i for i, (x, y) in enumerate(zip(am, r["tokens"], strict=True)) if x != y]
                rec[tag] = {"argmax_match": len(am) - len(mism), "mismatch_pos": mism[:20],
                            "full_top2_gap_at_mismatch": [float(srt[i, 0] - srt[i, 1]) for i in mism[:20]],
                            "s": time.time() - t1}
                del full
            tf.append(rec)
            log(cname, "tf", json.dumps(rec))
        save(f"tf_{cname}.json", tf)
        save(f"engram_{cname}.json", {"cache": rt.engram.stats if rt.engram else None, "net": reader.snapshot()})
        pack()
    return 0


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception:
        log("FAILED", traceback.format_exc())
    finally:
        try:  # noqa: SIM105
            pack()
        except Exception:
            pass
        log("exit", rc)
    sys.exit(rc)
