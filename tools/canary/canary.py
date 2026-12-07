"""The canary's helpers, one subcommand per step of run-canary.sh.

    config  (inside an image)  live config -> the canary's config: the live one with
                               the canary as its ONLY subject, parsed by the live
                               profiles its --rule GLOB=PROFILE options name, a
                               throwaway manifest and the canary's rerank.top_n.
                               Refuses a live config that already uses the canary's
                               name or collection, or lacks a named profile.
    absent  (inside an image)  fail if the canary collection exists: a leftover from a
                               run that did not clean up (run-canary.sh --drop).
    points  (inside an image)  the canary collection's point count; fails unless it
                               holds more chunks than rerank.top_n (else the first
                               stage hands the reranker everything and is not tested).
    drop    (inside an image)  delete the canary collection -- only it: the config
                               must be a canary config (one subject, the canary's).
    gate    (stdlib, anywhere) read retrieval_ab.py's result: exit 0 only when every
                               question hit and every control abstained.

The image steps stream this file into the image's Python, like tools/eval:

    docker run --rm -i --network docs-bridge -v $W:/canary \\
      --entrypoint python <SERVER_IMAGE> - points --config /canary/config.yaml \\
      < tools/canary/canary.py

The live manifest is never opened: the canary's manifest is a file in the run's work
dir, gone with it, so cleaning up is dropping one collection.
"""

from __future__ import annotations

import argparse
import json
import sys

# The canary's identity. Both must be absent from the live config (`config` checks),
# which is what makes `drop` safe: nothing real is ever named this.
SUBJECT = "canary"
COLLECTION = "canary"


# --- config (inside an image) ---------------------------------------------------
def make_config(args) -> int:
    import yaml

    from docs_bridge import config

    # The live config must load as it is: a canary run on a config the stack itself
    # would refuse proves nothing.
    live = config.load(args.live)
    clash = [s.name for s in live.subjects
             if s.name == SUBJECT or s.collection == COLLECTION]
    if clash:
        print(f"!! the live config already has subject(s) {', '.join(clash)} named "
              f"{SUBJECT!r} or filling collection {COLLECTION!r}; the canary would "
              f"ingest into and then DROP a real collection -- refusing",
              file=sys.stderr)
        return 2
    if not 0 < args.top_n <= live.rerank.top_n:
        print(f"!! --top-n {args.top_n}: between 1 and the live rerank.top_n "
              f"({live.rerank.top_n})", file=sys.stderr)
        return 2

    # The canary is parsed the way live documents are: by the live config's own
    # profiles, which its rules must name.
    rules = []
    for r in args.rule:
        glob, sep, profile = r.rpartition("=")
        if not sep or not glob or profile not in live.parse_profiles:
            print(f"!! --rule {r!r}: GLOB=PROFILE, PROFILE one of the live "
                  f"parse_profiles ({', '.join(live.parse_profiles)})", file=sys.stderr)
            return 2
        rules.append({"match": glob, "profile": profile})

    raw = yaml.safe_load(open(args.live, encoding="utf-8"))
    raw["subjects"] = [{
        "name": SUBJECT, "dir": args.dir, "collection": COLLECTION,
        "description": "docs-bridge canary: a generated test document (throwaway).",
        "parse": rules,
    }]
    raw["manifest_path"] = args.manifest
    # Fewer rerank candidates than the collection has chunks, so the first stage
    # (dense + sparse -> RRF) has to rank and not just hand over every chunk.
    raw["rerank"]["top_n"] = args.top_n
    # Global include/exclude are kept: if the live filters would drop a .pdf at
    # canary/<file>.pdf, real PDFs are dropped too, and the canary should say so.
    with open(args.out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh, sort_keys=False, width=1000)
    cfg = config.load(args.out)               # and it must load as the stack loads it
    print(f"[config] {args.out}: subject {SUBJECT} -> collection {COLLECTION}, "
          f"dir {args.dir}, manifest {args.manifest}; parse {args.rule}; "
          f"embed.mode {cfg.embed.mode}, "
          f"rerank {cfg.rerank.device}/{cfg.rerank.precision} top_n {cfg.rerank.top_n} "
          f"(live {live.rerank.top_n})")
    return 0


def _canary_cfg(path: str):
    """A config that is unmistakably the canary's -- `points` and `drop` touch
    nothing else."""
    from docs_bridge import config

    cfg = config.load(path)
    names = [(s.name, s.collection) for s in cfg.subjects]
    if names != [(SUBJECT, COLLECTION)]:
        raise SystemExit(f"!! {path} is not a canary config (subjects {names}); "
                         f"refusing to touch its collections")
    return cfg


# --- absent (inside an image) ---------------------------------------------------
def absent(args) -> int:
    from docs_bridge import qdrant_io

    cfg = _canary_cfg(args.config)
    if qdrant_io.connect(cfg).collection_exists(COLLECTION):
        print(f"!! collection {COLLECTION!r} already exists: an earlier canary run did "
              f"not clean up. Drop it with run-canary.sh <target> --drop, then re-run",
              file=sys.stderr)
        return 1
    print(f"[absent] {COLLECTION}: not there, good")
    return 0


# --- points (inside an image) ---------------------------------------------------
def points(args) -> int:
    from docs_bridge import qdrant_io

    cfg = _canary_cfg(args.config)
    client = qdrant_io.connect(cfg)
    if not client.collection_exists(COLLECTION):
        print(f"!! collection {COLLECTION!r} does not exist after the ingest",
              file=sys.stderr)
        return 1
    n = client.count(COLLECTION, exact=True).count
    print(f"[points] {COLLECTION}: {n} chunks (rerank.top_n {cfg.rerank.top_n})")
    if n <= cfg.rerank.top_n:
        print(f"!! {n} chunks is not more than rerank.top_n {cfg.rerank.top_n}: the "
              f"parse lost content, or the first stage would not be tested",
              file=sys.stderr)
        return 1
    return 0


# --- drop (inside an image) -----------------------------------------------------
def drop(args) -> int:
    from docs_bridge import qdrant_io

    cfg = _canary_cfg(args.config)
    client = qdrant_io.connect(cfg)
    if not client.collection_exists(COLLECTION):
        print(f"[drop] {COLLECTION}: not there, nothing to drop")
        return 0
    client.delete_collection(COLLECTION)
    if client.collection_exists(COLLECTION):
        print(f"!! {COLLECTION} still exists after delete_collection", file=sys.stderr)
        return 1
    print(f"[drop] {COLLECTION}: dropped")
    return 0


# --- gate (stdlib) --------------------------------------------------------------
def gate(args) -> int:
    out = json.load(open(args.result, encoding="utf-8"))
    s = out["summary"]
    fails = []
    for q in out["questions"]:
        if q["kind"] == "control":
            # No result at all (max_score None) is an abstention too.
            if q["max_score"] is not None and q["max_score"] >= 0:
                fails.append(f"{q['id']}: control ANSWERS (best rerank score "
                             f"{q['max_score']:+.2f}, must be < 0)")
        elif not q["first_hit_rank"]:
            best = q["top"][0] if q["top"] else {}
            fails.append(f"{q['id']}: MISS in top {s['k']} -- {q['question']!r}; "
                         f"rank 1 was {best.get('chunk_id')} [{best.get('section')}]")
    if not s["questions"] or not s["controls"]:
        fails.append(f"the question set has {s['questions']} question(s) and "
                     f"{s['controls']} control(s); the canary needs both")
    verdict = "PASS" if not fails else "FAIL"
    print(f"\nCANARY {verdict}: hit@{s['k']} {s['hit_at_k'] or 0:.2f} "
          f"({round((s['hit_at_k'] or 0) * s['questions'])}/{s['questions']}), "
          f"controls abstaining {s['controls_abstaining']}/{s['controls']}, "
          f"median {s['median_seconds'] or 0:.2f} s/query")
    for f in fails:
        print(f"  - {f}")
    return 0 if verdict == "PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config", help="write the canary's config from the live one")
    c.add_argument("--live", required=True, help="the live config.yaml")
    c.add_argument("--out", required=True, help="where to write the canary config")
    c.add_argument("--dir", required=True, help="the canary subject's dir (container view)")
    c.add_argument("--manifest", required=True, help="the throwaway manifest (container view)")
    c.add_argument("--top-n", type=int, required=True,
                   help="rerank.top_n for the canary (fewer than its chunks)")
    c.add_argument("--rule", action="append", required=True, metavar="GLOB=PROFILE",
                   help="a parse rule for the canary subject, in order (repeatable); "
                        "PROFILE must be one of the live parse_profiles")
    a = sub.add_parser("absent", help="fail if the canary collection exists")
    a.add_argument("--config", required=True, help="the canary config")
    p = sub.add_parser("points", help="check the canary collection's chunk count")
    p.add_argument("--config", required=True, help="the canary config")
    d = sub.add_parser("drop", help="delete the canary collection")
    d.add_argument("--config", required=True, help="the canary config")
    g = sub.add_parser("gate", help="pass/fail from retrieval_ab.py's result")
    g.add_argument("result", help="retrieval_ab.py run --out file")
    args = ap.parse_args()
    return {"config": make_config, "absent": absent, "points": points, "drop": drop,
            "gate": gate}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
