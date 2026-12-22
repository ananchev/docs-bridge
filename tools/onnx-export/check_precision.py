"""Compare a reduced-precision export against its own fp32 graph, on one provider.

The export's acceptance check, run on the GPU host right after the export (in the
exporter image, `--gpus all`). It answers one question per model dir: does
model.fp16.onnx compute what model.onnx computes, on the provider production uses?
It is NOT the retrieval gate -- the reranker's is rerank_ab.py against the torch fp32
reference (gate1-runbook §5.5), the embedder's the labelled 14.2 question set.

    python tools/onnx-export/check_precision.py --kind embed  --model-dir /work/bge-m3-onnx \
        --fixture /work/fixture.json --json /work/check-embed.json
    python tools/onnx-export/check_precision.py --kind rerank --model-dir /work/bge-reranker-onnx \
        --fixture /work/fixture.json --json /work/check-rerank.json

Texts are the Gate 1 fixture's (dump_rerank_fixture.py, eval tooling): 8 real queries
with their 40 RRF candidates -- real chunk lengths, real vocabulary.

NO CPU FALLBACK: only CUDAExecutionProvider is requested, and the script fails unless
the session reports it. A CUDA/cuDNN mismatch otherwise makes onnxruntime run on CPU
with a warning, and an fp16 graph on CPU is a different (and far slower) computation.
All of the above is `--device cuda`, the default; `--device cpu` is below.

Before that, FIDELITY: model.onnx against the HF model itself (torch fp32 on CPU, at
the revision in meta.json, from the exporter's HF cache) on the first query's texts --
proof the graph computes the model, which no fp16-vs-fp32 comparison can give.

It also checks PADDING INVARIANCE of every variant: the first query's texts scored
one at a time must match the same texts scored as one padded batch. An export traced
on an unpadded probe can bake "no mask" into the graph (FINDINGS.md finding 2); both
precisions would then agree with each other and still be wrong on every padded batch.

Bars (fixed here, not flags, so a run cannot quietly loosen them):
  both    fidelity: ONNX fp32 vs torch fp32 -- embed dense cosine >= 0.9999, rerank
          max |logit delta| <= 0.001
  embed   dense cosine fp16 vs fp32 >= 0.999 on every text; sparse weight max |delta|
          reported (it feeds a dot product, so it is judged by the question set);
          padding: solo vs batched dense cosine >= 0.999
  rerank  max |logit delta| <= 0.05 -- the bar Gate 1 set for "same ranking numerics"
          (torch fp16 vs fp32 measured 0.0095); padding: solo vs batched max |logit
          delta| <= 0.05. Top-6 agreement is REPORTED, not judged: fixture candidates
          tie (duplicate chunks score identically), so a 0.002 shift can reorder rank 6
          (FINDINGS.md finding 4). Whether a reordering matters is rerank_ab.py's call,
          with the fp32 judge over the deep pool.

`--device cpu` (the CPU line, build-cpu-models.sh): CPUExecutionProvider only, and it
is model.int8.onnx that is compared with model.onnx. Dynamic INT8 is lossy and its
activation scales come from the batch, so a score depends on what it was batched with:
the fp16 bars do not apply. Fidelity and fp32 padding stay binding. INT8 vs fp32 and
INT8 solo vs batched are REPORTED, with one sanity bar that catches a broken
quantisation: embed dense cosine mean >= 0.95, rerank median |logit delta| <= 0.5.
fp32 is slow on CPU, so the work is limited (recorded in the JSON as `limits`): embed
at most 64 texts spread over the length range, batch 8; rerank at most 3 queries with
20 candidates each.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import numpy as np

EMBED_COS_MIN = 0.999
FIDELITY_COS_MIN = 0.9999
FIDELITY_DELTA_MAX = 0.001
RERANK_DELTA_MAX = 0.05
TOP_K = 6
INT8_EMBED_COS_MEAN_MIN = 0.95
INT8_RERANK_MEDIAN_MAX = 0.5
CPU_EMBED_TEXTS, CPU_EMBED_BATCH = 64, 8
CPU_QUERIES, CPU_CANDIDATES = 3, 20
# The reduced variant each device checks against fp32.
REDUCED = {"cuda": ("fp16", "model.fp16.onnx"), "cpu": ("int8", "model.int8.onnx")}
PROVIDERS = {"cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}
DEVICE = "cuda"  # set once by main() from --device


def variants() -> dict:
    return dict([("fp32", "model.onnx"), REDUCED[DEVICE]])


def session(path: str):
    import onnxruntime as ort

    if DEVICE == "cuda" and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()  # the CUDA/cuDNN libraries from the nvidia-* wheels
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(path, sess_options=so, providers=[PROVIDERS[DEVICE]])
    got = s.get_providers()
    if DEVICE == "cpu" and got != [PROVIDERS["cpu"]]:
        raise SystemExit(f"{path}: session providers are {got}, not CPU only")
    if not got or got[0] != PROVIDERS[DEVICE]:
        raise SystemExit(f"{path}: session providers are {got}, not CUDA -- refusing to "
                         "compare (onnxruntime fell back to CPU; check the driver, "
                         "--gpus, and the CUDA/cuDNN majors onnxruntime-gpu expects)")
    return s


def tokenizer(model_dir: str, max_length: int):
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    t.enable_truncation(max_length=max_length)
    t.enable_padding(pad_id=t.token_to_id("<pad>"), pad_token="<pad>")
    return t


def feeds(encs, names) -> dict:
    f = {"input_ids": np.array([e.ids for e in encs], dtype=np.int64),
         "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64)}
    return {k: v for k, v in f.items() if k in names}


def timed(s, feed) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    out = s.run(None, feed)[0]
    return np.asarray(out, dtype=np.float32), time.perf_counter() - t0


def padding_embed(s, tok, names, fx) -> float:
    """Min cosine between each text embedded alone and inside one padded batch."""
    texts = [c["text"] for c in fx["queries"][0]["candidates"][:8]]
    cls = timed(s, feeds(tok.encode_batch(texts), names))[0][:, 0]
    worst = 1.0
    for i, t in enumerate(texts):
        one = timed(s, feeds([tok.encode(t)], names))[0][0, 0]
        worst = min(worst, float(one @ cls[i] / np.linalg.norm(one) / np.linalg.norm(cls[i])))
    return worst


def padding_rerank(s, tok, names, fx) -> float:
    """Max |logit delta| between each pair scored alone and inside one padded batch."""
    q = fx["queries"][0]
    pairs = [(q["query"], c["text"]) for c in q["candidates"][:8]]
    batch = timed(s, feeds(tok.encode_batch(pairs), names))[0].reshape(-1)
    solo = [timed(s, feeds([tok.encode(*p)], names))[0].reshape(-1)[0] for p in pairs]
    return float(np.max(np.abs(batch - np.array(solo))))


def fidelity(kind: str, model_dir: str, meta: dict, fx: dict) -> float:
    """ONNX fp32 (--device) vs the HF model in torch fp32 (CPU), on the first query's texts:
    embed -> min dense cosine, rerank -> max |logit delta|."""
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    q = fx["queries"][0]
    texts = [c["text"] for c in q["candidates"][:8]]
    s = session(os.path.join(model_dir, variants()["fp32"]))
    names = {i.name for i in s.get_inputs()}
    hf = AutoTokenizer.from_pretrained(meta["model_id"], revision=meta["revision"])
    with torch.no_grad():
        if kind == "embed":
            tok = tokenizer(model_dir, 8192)
            onx = timed(s, feeds(tok.encode_batch(texts), names))[0][:, 0]
            m = AutoModel.from_pretrained(meta["model_id"], revision=meta["revision"],
                                          dtype=torch.float32).eval()
            ref = m(**hf(texts, padding=True, return_tensors="pt")).last_hidden_state[:, 0]
            ref = ref.numpy()
            cos = np.sum(onx * ref, 1) / np.linalg.norm(onx, axis=1) / np.linalg.norm(ref, axis=1)
            return float(cos.min())
        max_length = fx["meta"]["baseline"]["max_length"]
        tok = tokenizer(model_dir, max_length)
        onx = timed(s, feeds(tok.encode_batch([(q["query"], t) for t in texts]), names))[0]
        m = AutoModelForSequenceClassification.from_pretrained(
            meta["model_id"], revision=meta["revision"], dtype=torch.float32).eval()
        ref = m(**hf([q["query"]] * len(texts), texts, padding=True, truncation=True,
                     max_length=max_length, return_tensors="pt")).logits.numpy()
        return float(np.max(np.abs(onx.reshape(-1) - ref.reshape(-1))))


def check_embed(model_dir: str, fx: dict, batch: int) -> dict:
    texts = sorted({q["query"] for q in fx["queries"]}
                   | {c["text"] for q in fx["queries"] for c in q["candidates"]}, key=len)
    low = REDUCED[DEVICE][0]
    if DEVICE == "cpu" and len(texts) > CPU_EMBED_TEXTS:
        # evenly spaced over the length-sorted list: shortest and longest included
        texts = [texts[round(i * (len(texts) - 1) / (CPU_EMBED_TEXTS - 1))]
                 for i in range(CPU_EMBED_TEXTS)]
    tok = tokenizer(model_dir, 8192)
    sp = np.load(os.path.join(model_dir, "sparse_linear.npz"))
    res, secs, pad = {}, {}, {}
    for v, f in variants().items():
        s = session(os.path.join(model_dir, f))
        names = {i.name for i in s.get_inputs()}
        s.run(None, feeds(tok.encode_batch(texts[:2]), names))  # warm-up: CUDA init
        dense, sparse, secs[v] = [], [], 0.0
        for i in range(0, len(texts), batch):
            encs = tok.encode_batch(texts[i:i + batch])
            h, dt = timed(s, feeds(encs, names))
            secs[v] += dt
            cls = h[:, 0]
            dense.append(cls / np.linalg.norm(cls, axis=1, keepdims=True))
            w = np.maximum(h @ sp["weight"].T + sp["bias"], 0)[..., 0]
            mask = np.array([e.attention_mask for e in encs], dtype=bool)
            sparse.extend(w[j][mask[j]] for j in range(len(encs)))
        res[v] = (np.concatenate(dense), sparse)
        pad[v] = padding_embed(s, tok, names, fx)
        del s
    cos = np.sum(res["fp32"][0] * res[low][0], axis=1)
    sp_delta = max(float(np.max(np.abs(a - b))) for a, b in zip(res["fp32"][1], res[low][1]))
    sp_max = max(float(np.max(a)) for a in res["fp32"][1])
    if DEVICE == "cpu":
        ok = bool(cos.mean() >= INT8_EMBED_COS_MEAN_MIN) and pad["fp32"] >= EMBED_COS_MIN
        bar = (f"int8 dense_cos_mean >= {INT8_EMBED_COS_MEAN_MIN}, "
               f"fp32 padding_cos_min >= {EMBED_COS_MIN}")
    else:
        ok = bool(cos.min() >= EMBED_COS_MIN) and all(c >= EMBED_COS_MIN for c in pad.values())
        bar = f"dense_cos_min and padding_cos_min >= {EMBED_COS_MIN}"
    return {"texts": len(texts), "batch": batch,
            "dense_cos_min": float(cos.min()), "dense_cos_mean": float(cos.mean()),
            "sparse_weight_max_delta": sp_delta, "sparse_weight_max": sp_max,
            "padding_cos_min": pad,
            "seconds": secs,
            "bar": bar, "pass": ok}


def check_rerank(model_dir: str, fx: dict) -> dict:
    max_length = fx["meta"]["baseline"]["max_length"]
    tok = tokenizer(model_dir, max_length)
    scores, secs, pad = {}, {}, {}
    low = REDUCED[DEVICE][0]
    queries = fx["queries"]
    if DEVICE == "cpu":
        queries = [{**q, "candidates": q["candidates"][:CPU_CANDIDATES]}
                   for q in queries[:CPU_QUERIES]]
    for v, f in variants().items():
        s = session(os.path.join(model_dir, f))
        names = {i.name for i in s.get_inputs()}
        q0 = fx["queries"][0]
        s.run(None, feeds(tok.encode_batch([(q0["query"], "warm-up")]), names))
        scores[v], secs[v] = [], []
        for q in queries:
            encs = tok.encode_batch([(q["query"], c["text"]) for c in q["candidates"]])
            out, dt = timed(s, feeds(encs, names))
            scores[v].append(out.reshape(-1))
            secs[v].append(dt)
        pad[v] = padding_rerank(s, tok, names, fx)
        del s
    per_query = []
    for q, a, b in zip(queries, scores["fp32"], scores[low]):
        top_a = list(np.argsort(-a)[:TOP_K])
        top_b = list(np.argsort(-b)[:TOP_K])
        per_query.append({"query": q["query"][:60], "max_delta": float(np.max(np.abs(a - b))),
                          "top6_identical": top_a == top_b})
        if DEVICE == "cpu":
            per_query[-1]["top6_overlap"] = len(set(top_a) & set(top_b)) / len(top_a)
    worst = max(p["max_delta"] for p in per_query)
    same = sum(p["top6_identical"] for p in per_query)
    extra = {}
    if DEVICE == "cpu":
        median = float(np.median(np.abs(np.concatenate(scores["fp32"])
                                        - np.concatenate(scores[low]))))
        extra = {"median_delta": median,
                 "top6_overlap_mean": statistics.mean(p["top6_overlap"] for p in per_query)}
        ok = median <= INT8_RERANK_MEDIAN_MAX and pad["fp32"] <= RERANK_DELTA_MAX
        bar = (f"int8 median_delta <= {INT8_RERANK_MEDIAN_MAX}, "
               f"fp32 padding_max_delta <= {RERANK_DELTA_MAX}")
    else:
        ok = worst <= RERANK_DELTA_MAX and all(d <= RERANK_DELTA_MAX for d in pad.values())
        bar = f"max_delta and padding_max_delta <= {RERANK_DELTA_MAX}"
    return {"queries": per_query, "max_delta": worst,
            "top6_identical": f"{same}/{len(per_query)}", "padding_max_delta": pad,
            "median_s_per_query": {v: statistics.median(t) for v, t in secs.items()},
            **extra, "bar": bar, "pass": ok}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=["embed", "rerank"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--fixture", required=True, help="the Gate 1 rerank fixture.json")
    ap.add_argument("--batch", type=int, default=16,
                    help=f"embed: texts per run (--device cpu: always {CPU_EMBED_BATCH})")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                    help="cuda: fp16 vs fp32 (default); cpu: int8 vs fp32")
    ap.add_argument("--json", dest="json_out", required=True)
    args = ap.parse_args()
    global DEVICE
    DEVICE = args.device
    if DEVICE == "cpu":
        args.batch = CPU_EMBED_BATCH

    for f in variants().values():
        if not os.path.exists(os.path.join(args.model_dir, f)):
            raise SystemExit(f"{args.model_dir}/{f} not found")
    fx = json.load(open(args.fixture))
    import onnxruntime as ort

    meta = json.load(open(os.path.join(args.model_dir, "meta.json")))
    fid = fidelity(args.kind, args.model_dir, meta, fx)
    fid_ok = (fid >= FIDELITY_COS_MIN if args.kind == "embed" else fid <= FIDELITY_DELTA_MAX)
    res = (check_embed(args.model_dir, fx, args.batch) if args.kind == "embed"
           else check_rerank(args.model_dir, fx))
    res["fidelity_vs_torch_fp32"] = fid
    res["bar"] = (f"fidelity {'cos >=' if args.kind == 'embed' else '|delta| <='} "
                  f"{FIDELITY_COS_MIN if args.kind == 'embed' else FIDELITY_DELTA_MAX}; "
                  + res["bar"])
    res["pass"] = bool(res["pass"] and fid_ok)
    if DEVICE == "cpu":
        res["limits"] = ({"max_texts": CPU_EMBED_TEXTS, "batch": CPU_EMBED_BATCH}
                         if args.kind == "embed" else
                         {"max_queries": CPU_QUERIES, "max_candidates": CPU_CANDIDATES})
    res = {"kind": args.kind, "model_id": meta["model_id"], "revision": meta["revision"],
           "files": {f: meta["files"][f]["sha256"] for f in variants().values()},
           "onnxruntime": ort.__version__, "provider": PROVIDERS[DEVICE],
           "fixture_created_utc": fx["meta"]["created_utc"], **res}
    with open(args.json_out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "queries"}, indent=2))
    print(f"{args.kind}: {'PASS' if res['pass'] else 'FAIL'} ({res['bar']})")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
