"""Load test of a RUNNING docs-bridge server, over HTTP (plan notes/multi-user-rollout-plan.md §6.2).

N virtual users, each its own MCP session (streamable HTTP, like N LibreChat users),
call `search` against the real server while /healthz and `list_subjects` are probed.
Works unchanged against any server image: it only speaks the public MCP/HTTP surface.

Run it INSIDE a container of the server image on the stack's docker network (the image
ships fastmcp, httpx and PyYAML), the way tools/canary/canary.py is run:

    DOCS_BRIDGE_TOKEN=<token> docker run --rm -i --network docs-bridge \\
      -e DOCS_BRIDGE_TOKEN -v $W:/w --entrypoint python <SERVER_IMAGE> - \\
      --url http://docs-bridge:8080 --subject teamcenter-14.2 \\
      --questions /w/questions-teamcenter-14.2.yaml --users 30 --mode burst \\
      --out /w/burst-30-1.json --reference /w/reference.json --gpu-log /w/gpu.csv \\
      < tools/eval/load_test.py

Modes
  burst      every user opens its session, waits on a barrier, then all call `search`
             at the same instant, one search each.
  realistic  each user loops for --duration seconds: one search (30% of the time 2-3
             back to back, agent style), then think time uniform 10-30 s. Start times
             are jittered over the first 5 s. Questions are random from the set.
Both use a seeded RNG (--seed), so a run is repeatable.

Meanwhile: GET /healthz every 500 ms; MCP list_subjects every 2 s on its own session.
--gpu-log is an optional CSV the host fills (`epoch,memory_MiB,util_pct` per line, one
a second; see notes/gate3/README.md); the lines inside the run's window are merged in.

Reference: the first time (no --reference file) every question is run once, single user,
on the idle server and its top-k saved to --reference; later runs load it. Under load a
search whose ordered top-k differs from the reference counts as "answers changed".

The token comes ONLY from env DOCS_BRIDGE_TOKEN and is never printed or written.
Output: one JSON (all raw records + summary) and a short printed summary. Exit status 0
always: the pass bars are read from the summary, not enforced here.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time

import httpx
import yaml
from fastmcp import Client

PROBE_HEALTH_S = 0.5
PROBE_SUBJECTS_S = 2.0


def ident(results) -> list[str]:
    """Identity of each returned chunk, in rank order."""
    out = []
    for r in results or []:
        out.append(str(r.get("chunk_id") or f'{r.get("doc_id")}|{r.get("section")}|{r.get("source_path")}'))
    return out


def payload(res):
    """The tool's list from a fastmcp CallToolResult."""
    sc = getattr(res, "structured_content", None)
    if isinstance(sc, dict) and "result" in sc:
        return sc["result"]
    data = getattr(res, "data", None)
    if isinstance(data, list):
        return [d if isinstance(d, dict) else getattr(d, "__dict__", {}) for d in data]
    return sc if isinstance(sc, list) else []


def tool_error_text(res) -> str:
    return " ".join(getattr(c, "text", "") for c in (res.content or []))[:300]


async def do_search(client, subject, qid, query, k, timeout, user, t_zero):
    rec = {"user": user, "qid": qid, "start": time.time(), "t": time.perf_counter() - t_zero}
    t = time.perf_counter()
    try:
        res = await asyncio.wait_for(
            client.call_tool("search", {"subject": subject, "query": query, "k": k}, raise_on_error=False),
            timeout)
        rec["latency"] = time.perf_counter() - t
        if res.is_error:
            rec.update(ok=False, error="tool error: " + tool_error_text(res))
        else:
            rec.update(ok=True, topk=ident(payload(res)))
    except asyncio.TimeoutError:
        rec.update(latency=time.perf_counter() - t, ok=False, error=f"timeout after {timeout:g} s")
    except Exception as e:  # HTTP errors, dropped connections
        rec.update(latency=time.perf_counter() - t, ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
    return rec


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True, help="server base URL, e.g. http://docs-bridge:8080")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--questions", required=True, help="YAML with questions[].id / .question")
    ap.add_argument("--users", type=int, required=True)
    ap.add_argument("--mode", choices=["burst", "realistic"], required=True)
    ap.add_argument("--duration", type=float, default=600, help="realistic: seconds (default 600)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", help="reference top-k JSON: loaded if present, else computed and saved")
    ap.add_argument("--gpu-log", help="host GPU sample CSV (epoch,memory_MiB,util_pct)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=120, help="per-search timeout, s (default 120)")
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    token = os.environ.get("DOCS_BRIDGE_TOKEN", "")
    if not token:
        print("!! env DOCS_BRIDGE_TOKEN is not set", file=sys.stderr)
        return 2
    url = a.url.rstrip("/")
    qs = [(q["id"], q["question"]) for q in yaml.safe_load(open(a.questions, encoding="utf-8"))["questions"]]
    rng = random.Random(a.seed)

    def conn():
        return Client(url + "/mcp", auth=token)

    # --- reference: every question once, single user, idle server ---
    ref: dict[str, list[str]] = {}
    if a.reference and os.path.exists(a.reference):
        ref = json.load(open(a.reference))
        print(f"[ref] loaded {len(ref)} questions from {a.reference}")
    else:
        t0 = time.perf_counter()
        async with conn() as cl:
            for qid, q in qs:
                r = await do_search(cl, a.subject, qid, q, a.k, a.timeout, -1, t0)
                if not r["ok"]:
                    print(f"!! reference search {qid} failed: {r['error']}", file=sys.stderr)
                    return 2
                ref[qid] = r["topk"]
        if a.reference:
            json.dump(ref, open(a.reference, "w"), indent=1)
        print(f"[ref] computed {len(ref)} questions single-user")

    # --- probes ---
    stop = asyncio.Event()
    health: list[dict] = []
    subj: list[dict] = []

    async def poll_health():
        async with httpx.AsyncClient() as h:
            while not stop.is_set():
                t, w = time.perf_counter(), time.time()
                try:
                    r = await h.get(url + "/healthz", timeout=30)
                    health.append({"start": w, "latency": time.perf_counter() - t, "status": r.status_code})
                except Exception as e:
                    health.append({"start": w, "latency": time.perf_counter() - t, "status": f"{type(e).__name__}: {e}"[:150]})
                await asyncio.sleep(PROBE_HEALTH_S)

    async def poll_subjects():
        try:
            async with conn() as cl:
                while not stop.is_set():
                    t, w = time.perf_counter(), time.time()
                    try:
                        res = await asyncio.wait_for(cl.call_tool("list_subjects", {}, raise_on_error=False), 60)
                        err = tool_error_text(res) if res.is_error else None
                    except Exception as e:
                        err = f"{type(e).__name__}: {str(e)[:150]}"
                    subj.append({"start": w, "latency": time.perf_counter() - t, "error": err})
                    await asyncio.sleep(PROBE_SUBJECTS_S)
        except Exception as e:
            subj.append({"start": time.time(), "latency": None, "error": f"session: {type(e).__name__}: {str(e)[:150]}"})

    # --- the users ---
    searches: list[dict] = []
    t_zero = time.perf_counter()
    barrier = asyncio.Barrier(a.users) if a.mode == "burst" else None
    plans = [random.Random(rng.random()) for _ in range(a.users)]   # one RNG per user
    order = rng.sample(qs, len(qs))

    async def user(i: int):
        ur = plans[i]
        try:
            async with conn() as cl:
                if a.mode == "burst":
                    qid, q = order[i % len(order)]
                    await barrier.wait()
                    searches.append(await do_search(cl, a.subject, qid, q, a.k, a.timeout, i, t_zero))
                    return
                await asyncio.sleep(ur.uniform(0, 5))
                end = time.perf_counter() + a.duration
                while time.perf_counter() < end:
                    for _ in range(ur.randint(2, 3) if ur.random() < 0.3 else 1):
                        qid, q = ur.choice(qs)
                        searches.append(await do_search(cl, a.subject, qid, q, a.k, a.timeout, i, t_zero))
                    await asyncio.sleep(min(ur.uniform(10, 30), max(0, end - time.perf_counter())))
        except Exception as e:  # session could not open / dropped
            searches.append({"user": i, "qid": None, "start": time.time(), "latency": None, "ok": False,
                             "error": f"session: {type(e).__name__}: {str(e)[:200]}"})
            if barrier is not None:
                await barrier.abort()

    w_start = time.time()
    probes = [asyncio.create_task(poll_health()), asyncio.create_task(poll_subjects())]
    await asyncio.gather(*(user(i) for i in range(a.users)), return_exceptions=True)
    await asyncio.sleep(PROBE_SUBJECTS_S)        # one more probe round after the last search
    stop.set()
    await asyncio.gather(*probes, return_exceptions=True)
    w_end = time.time()

    # --- merge GPU samples, summarise ---
    gpu = []
    if a.gpu_log and os.path.exists(a.gpu_log):
        for ln in open(a.gpu_log):
            p = ln.strip().replace(" MiB", "").replace(" %", "").split(",")
            try:
                ts, mem, util = float(p[0]), int(p[1]), int(p[2])
            except (ValueError, IndexError):
                continue
            if w_start - 1 <= ts <= w_end + 1:
                gpu.append({"t": ts, "mem_mib": mem, "util_pct": util})

    ok = [s for s in searches if s["ok"]]
    for s in ok:
        s["same_as_reference"] = s["topk"] == ref.get(s["qid"])
    lat = sorted(s["latency"] for s in ok)

    def pct(p):
        return lat[min(len(lat) - 1, int(p * len(lat)))] if lat else None

    errs = [s for s in searches if not s["ok"]]
    sl = [x["latency"] for x in subj if x["latency"] is not None]
    summary = {
        "label": a.label, "mode": a.mode, "users": a.users, "duration": a.duration if a.mode == "realistic" else None,
        "seed": a.seed, "k": a.k, "subject": a.subject, "window_s": round(w_end - w_start, 1),
        "searches": len(searches), "ok": len(ok), "errors": len(errs),
        "timeouts": sum(1 for s in errs if "timeout" in (s["error"] or "")),
        "busy_errors": sum(1 for s in errs if "busy" in (s["error"] or "").lower()),
        "error_texts": sorted({(s["error"] or "")[:120] for s in errs})[:10],
        "search_p50": statistics.median(lat) if lat else None, "search_p95": pct(0.95),
        "search_max": lat[-1] if lat else None,
        "healthz_n": len(health), "healthz_worst": max((h["latency"] for h in health), default=None),
        "healthz_failures": sum(1 for h in health if h["status"] != 200),
        "list_subjects_n": len(subj), "list_subjects_worst": max(sl, default=None),
        "list_subjects_errors": sum(1 for x in subj if x["error"]),
        "gpu_mem_peak_mib": max((g["mem_mib"] for g in gpu), default=None),
        "gpu_util_peak_pct": max((g["util_pct"] for g in gpu), default=None),
        "answers_changed": sum(1 for s in ok if not s["same_as_reference"]),
        "answers_changed_as_set": sum(1 for s in ok if sorted(s["topk"]) != sorted(ref.get(s["qid"], []))),
    }
    json.dump({"summary": summary, "searches": searches, "healthz": health, "list_subjects": subj,
               "gpu": gpu, "reference": ref, "window": [w_start, w_end]}, open(a.out, "w"), indent=1)

    f = lambda v: "n/a" if v is None else f"{v:.2f}"
    print(f"[{a.label or a.mode}] {a.mode} users={a.users} window={summary['window_s']}s searches={len(searches)} ok={len(ok)}")
    print(f"  search   p50 {f(summary['search_p50'])}  p95 {f(summary['search_p95'])}  max {f(summary['search_max'])} s;"
          f" errors {len(errs)} (timeouts {summary['timeouts']}, busy {summary['busy_errors']})")
    for t in summary["error_texts"]:
        print(f"    error: {t}")
    print(f"  healthz  worst {f(summary['healthz_worst'])} s over {len(health)} polls; failures {summary['healthz_failures']}")
    print(f"  list_subjects worst {f(summary['list_subjects_worst'])} s over {len(subj)} calls; errors {summary['list_subjects_errors']}")
    print(f"  GPU mem peak {summary['gpu_mem_peak_mib']} MiB, util peak {summary['gpu_util_peak_pct']} %")
    print(f"  answers changed {summary['answers_changed']}/{len(ok)} (as set: {summary['answers_changed_as_set']})")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
