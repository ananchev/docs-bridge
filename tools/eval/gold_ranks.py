"""Where do a question's LABELLED answer chunks rank -- retrieval or rerank miss?

retrieval_ab.py says a question missed; this says why. For each question it finds the
gold chunks (the points matching the question's `expect` entries, as retrieval_ab
judges a hit), then reports, per gold chunk:

  dense / sparse   its rank in each first-stage channel alone (to DEPTH)
  fused            its rank in the RRF fusion exactly as search() builds it
                   (prefetch_limit per channel, top_n candidates)
  rerank           its cross-encoder score, next to the best score in the pool

Read it like this:
  fused <= top_n, rerank below the top-k   -> the reranker sees it and prefers others
  fused > top_n (or absent)                -> retrieval never hands it to the reranker
  deep in both dense and sparse            -> the chunk text itself does not match

Unlike diag_channels.py (gold = what the reranker likes) the gold here is the label,
so it also works when the reranker is the suspect. Runs inside the server image:

    sudo docker exec -i docs-bridge python - --questions /tmp/q142.yaml \\
        --subject teamcenter-14.2 --ids tc142-010,tc142-025,tc142-026 \\
        < tools/eval/gold_ranks.py
"""

from __future__ import annotations

import argparse

import yaml
from qdrant_client import models as qm

from docs_bridge import config
from docs_bridge.qdrant_io import DENSE, SPARSE
from docs_bridge.search import Searcher


def _gold(client, collection: str, expect: list[dict]) -> dict:
    """point id -> payload, for every point matching an expect entry."""
    out = {}
    for e in expect:
        offset = None
        while True:
            pts, offset = client.scroll(
                collection, limit=256, offset=offset, with_payload=True,
                scroll_filter=qm.Filter(must=[qm.FieldCondition(
                    key="doc_id", match=qm.MatchValue(value=e["doc"]))]))
            for p in pts:
                pl = p.payload or {}
                if e.get("section") and e["section"] not in (pl.get("section_path") or ""):
                    continue
                if e.get("contains") and e["contains"].lower() not in pl.get("text", "").lower():
                    continue
                out[p.id] = pl
            if offset is None:
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="/config/config.yaml")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--ids", required=True, help="comma-separated question ids")
    ap.add_argument("--depth", type=int, default=200, help="per-channel rank horizon")
    args = ap.parse_args()

    cfg = config.load(args.config)
    s = Searcher(cfg)
    col = cfg.subject(args.subject).collection
    want = args.ids.split(",")
    qs = {q["id"]: q for q in yaml.safe_load(open(args.questions))["questions"]}
    missing = [i for i in want if i not in qs]
    if missing:
        raise SystemExit(f"not in {args.questions}: {', '.join(missing)}")
    top_n, pre, k = cfg.rerank.top_n, cfg.server.prefetch_limit, cfg.server.default_k

    for qid in want:
        q = qs[qid]
        gold = _gold(s.client, col, q["expect"])
        print(f"\n{qid}: {q['question']}")
        if not gold:
            print("  no point matches the label -- fix the label first")
            continue
        dl, sl = s.embedder.encode([q["question"]])
        dense, sparse = dl[0], qm.SparseVector(indices=sl[0].indices, values=sl[0].values)

        def ranks(**kw) -> list:
            return [p.id for p in s.client.query_points(collection_name=col, **kw).points]

        d = ranks(query=dense, using=DENSE, limit=args.depth)
        sp = ranks(query=sparse, using=SPARSE, limit=args.depth)
        fused = s.client.query_points(
            collection_name=col,
            prefetch=[qm.Prefetch(query=dense, using=DENSE, limit=pre),
                      qm.Prefetch(query=sparse, using=SPARSE, limit=pre)],
            query=qm.FusionQuery(fusion=qm.Fusion.RRF), limit=top_n,
            with_payload=True).points
        fid = [p.id for p in fused]
        pool = s.reranker.score(q["question"], [(p.payload or {}).get("text", "") for p in fused])
        kth = sorted(pool, reverse=True)[min(k, len(pool)) - 1]
        print(f"  pool: {len(fused)} candidates, best rerank {max(pool):+.2f}, "
              f"k-th ({k}) {kth:+.2f}")
        for pid, pl in gold.items():
            r = lambda lst: (lst.index(pid) + 1) if pid in lst else f">{len(lst)}"
            g = float(s.reranker.score(q["question"], [pl.get("text", "")])[0])
            print(f"  gold {pl.get('doc_id')}:{pl.get('chunk_index')}  dense {r(d)}  "
                  f"sparse {r(sp)}  fused {r(fid)}  rerank {g:+.2f}  "
                  f"[{(pl.get('section_path') or '')[:60]}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
