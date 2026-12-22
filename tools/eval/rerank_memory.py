#!/usr/bin/env python3
"""Reranker memory and ranking for one batching variant, and variants compared.

onnxruntime scores a batch's pairs together and its CPU memory arena keeps the peak,
so rerank.batch_size and rerank.cpu_mem_arena decide how much RAM the server needs.
Under dynamic INT8 a different batch size also moves the scores. This measures both,
with the production docs_bridge.rerank.OnnxReranker.

MEASURE, inside the server image, one FRESH container per variant (memory.peak and
VmHWM never go down, so a second variant in the same process would inherit them):

    podman run --rm -v <repo>/tools/eval:/t:ro -v <out>:/g --entrypoint python IMAGE \
        /t/rerank_memory.py --fixture /g/fixture.json --batch-size 8 --arena off \
        --json /g/b8-off.json --label b8-off

Each query's first --top-n candidates are scored. One warm-up query, then --rounds
passes over all queries. Recorded: the container's cgroup v2 memory.current and the
`anon` line of memory.stat after each round, memory.peak and this process's VmHWM at
the end, median and max seconds per query in the last round, and its scores.

COMPARE, anywhere (stdlib only):

    python3 rerank_memory.py --compare REF.json CAND.json [CAND2.json ...]

Over the non-control queries: top-1 same, top-3 identical in order, top-5 and top-6
as sets (mean Jaccard, slots changed), and |logit delta|; ties rank by the
candidate's original position. Memory and seconds are printed next to each.

Fixture: queries[].query, .control (bool), .candidates[] with text and chunk_id (the
fixture's own baseline scores are not used).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

CGROUP = "/sys/fs/cgroup"


# --- ranking (pure) -----------------------------------------------------------

def top_k(scores: list, k: int) -> list:
    """Candidate positions of the k best scores; a tie goes to the earlier one."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def compare_runs(ref: dict, cand: dict) -> dict:
    """Ranking and score differences of `cand` against `ref` over the non-control
    queries. Refuses runs that did not score the same candidates."""
    rq, cq = ref["queries"], cand["queries"]
    if [(q["query"], q["chunk_ids"]) for q in rq] != \
            [(q["query"], q["chunk_ids"]) for q in cq]:
        raise ValueError(f"{cand.get('label')} and {ref.get('label')} did not score the "
                         f"same queries and candidates (fixture, --top-n)")
    pairs = [(a["scores"], b["scores"]) for a, b in zip(rq, cq) if not a["control"]]
    if not pairs:
        raise ValueError("no non-control query to compare")
    out = {
        "queries": len(pairs),
        "top1_same": sum(top_k(a, 1) == top_k(b, 1) for a, b in pairs),
        "top3_ordered": sum(top_k(a, 3) == top_k(b, 3) for a, b in pairs),
    }
    for k in (5, 6):
        jaccard, changed, slots = [], 0, 0
        for a, b in pairs:
            x, y = set(top_k(a, k)), set(top_k(b, k))
            jaccard.append(len(x & y) / len(x | y))
            changed += len(x - y)
            slots += len(x)
        out[f"top{k}_jaccard"] = statistics.mean(jaccard)
        out[f"top{k}_changed"] = changed
        out[f"top{k}_slots"] = slots
    deltas = [abs(x - y) for a, b in pairs for x, y in zip(a, b)]
    out["delta_max"] = max(deltas)
    out["delta_median"] = statistics.median(deltas)
    return out


def _gib(n) -> str:
    return "n/a" if n is None else f"{n / 2**30:.2f}"


def _resources(run: dict) -> str:
    mem, sec = run["memory"], run["seconds"]
    last = mem["rounds"][-1]
    return (f"memory GiB: peak {_gib(mem['peak'])}, after last round "
            f"{_gib(last['current'])} (anon {_gib(last['anon'])}), VmHWM "
            f"{_gib(mem['vmhwm'])}; s/query median {sec['median']:.2f} max "
            f"{sec['max']:.2f}")


def compare(paths: list) -> None:
    runs = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            runs.append(json.load(fh))
    ref = runs[0]
    print(f"reference {ref['label']}\n  {_resources(ref)}")
    for cand in runs[1:]:
        r = compare_runs(ref, cand)
        n = r["queries"]
        print(f"\n{cand['label']} vs {ref['label']} ({n} non-control queries)")
        print(f"  top-1 same {r['top1_same']}/{n}, top-3 ordered identical "
              f"{r['top3_ordered']}/{n}")
        for k in (5, 6):
            print(f"  top-{k} set: mean Jaccard {r[f'top{k}_jaccard']:.3f}, slots changed "
                  f"{r[f'top{k}_changed']}/{r[f'top{k}_slots']}")
        print(f"  |logit delta| max {r['delta_max']:.4f}, median {r['delta_median']:.4f}")
        print(f"  {_resources(cand)}")


# --- measuring ----------------------------------------------------------------

def _read_int(path: str):
    try:
        with open(path) as fh:
            return int(fh.read())
    except OSError:
        return None


def _field(path: str, name: str):
    """The number after `name` in a 'name value' file, or None."""
    try:
        with open(path) as fh:
            for line in fh:
                parts = line.split()
                if parts and parts[0] == name:
                    return int(parts[1])
    except OSError:
        pass
    return None


def _memory_now() -> dict:
    return {"current": _read_int(f"{CGROUP}/memory.current"),
            "anon": _field(f"{CGROUP}/memory.stat", "anon")}


def measure(args) -> None:
    from docs_bridge.rerank import OnnxReranker

    with open(args.fixture, encoding="utf-8") as fh:
        fixture = json.load(fh)
    queries = []
    for q in fixture["queries"]:
        cands = q["candidates"][:args.top_n]
        queries.append({"query": q["query"], "control": bool(q["control"]),
                        "chunk_ids": [c["chunk_id"] for c in cands],
                        "texts": [c["text"] for c in cands]})

    rr = OnnxReranker(args.model_dir, device="cpu", precision=args.precision,
                      bucket=args.bucket, max_length=args.max_length,
                      threads=args.threads, batch_size=args.batch_size,
                      cpu_mem_arena=args.arena == "on")
    loaded = _memory_now()
    rr.score(queries[0]["query"], queries[0]["texts"])  # warm-up

    rounds, seconds = [], []
    for n in range(args.rounds):
        seconds = []
        for q in queries:
            t0 = time.perf_counter()
            q["scores"] = [float(x) for x in rr.score(q["query"], q["texts"])]
            seconds.append(time.perf_counter() - t0)
        rounds.append(_memory_now())
        print(f"round {n + 1}/{args.rounds}: current {_gib(rounds[-1]['current'])} GiB, "
              f"anon {_gib(rounds[-1]['anon'])} GiB, median "
              f"{statistics.median(seconds):.2f} s/query", file=sys.stderr, flush=True)

    hwm = _field("/proc/self/status", "VmHWM:")  # kB
    for q in queries:
        del q["texts"]
    run = {
        "label": args.label or f"batch{args.batch_size}-bucket{args.bucket}-arena-{args.arena}",
        "settings": {k: getattr(args, k) for k in (
            "batch_size", "bucket", "arena", "top_n", "max_length", "rounds",
            "precision", "model_dir", "threads")},
        "memory": {"after_load": loaded, "rounds": rounds,
                   "peak": _read_int(f"{CGROUP}/memory.peak"),
                   "vmhwm": None if hwm is None else hwm * 1024},
        "seconds": {"median": statistics.median(seconds), "max": max(seconds)},
        "queries": queries,
    }
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(run, fh, indent=1)
    print(f"{run['label']}: {_resources(run)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compare", nargs="+", metavar="RUN.json",
                    help="reference first, then the runs to compare with it")
    ap.add_argument("--fixture")
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--bucket", type=int, default=0)
    ap.add_argument("--arena", choices=("on", "off"), default="on")
    ap.add_argument("--top-n", type=int, default=30)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--precision", choices=("int8", "fp32"), default="int8")
    ap.add_argument("--model-dir", default="/opt/bge-reranker-onnx")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--json", help="where the run is written")
    ap.add_argument("--label")
    args = ap.parse_args()
    if args.compare:
        if len(args.compare) < 2:
            ap.error("--compare needs a reference and at least one run")
        compare(args.compare)
        return
    if not args.fixture or not args.json:
        ap.error("measuring needs --fixture and --json")
    if args.rounds < 1:
        ap.error("--rounds: at least 1")
    measure(args)


if __name__ == "__main__":
    main()
