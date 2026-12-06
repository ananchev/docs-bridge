"""Re-embed an existing collection's chunks with the ONNX backend into a NEW
collection — the substrate for Gate 2 (retrieval parity) and the embed-speed A/B.

It reads chunk texts straight from a populated source collection's payloads (every
point already carries `text` + the full metadata), re-embeds them with OnnxEmbedder,
and upserts to a target collection using the SAME point ids/payload. So:
  * the FlagEmbedding source collection (e.g. `aig`) is never touched — it stays the
    frozen ground truth;
  * no re-parse and no manifest are involved;
  * point ids line up 1:1 across collections, so retrieval results are directly
    comparable by chunk_id.

    python tools/reembed_to_collection.py --config /config/config.yaml \
        --source aig --target aig_onnx --model-dir /data/cache/bge-m3-onnx \
        --device cpu --precision int8 --fresh

or, on EC2, through an embedder service (embed_service.py) -- e.g. a second one
started at another precision next to the live one:

    python tools/eval/reembed_to_collection.py --source teamcenter-14.2 \
        --target teamcenter_14_2_fp32 --embed-url http://embedder-fp32:8090 --fresh

--heading-prefix measures putting each chunk's headings in front of its text (what
Docling's chunker.contextualize() does) without a re-parse: the copy's `text` -- the
one the embedder and the reranker both see -- becomes the headings, one per line,
then the chunk text.
"""

from __future__ import annotations

import argparse
import time

from docs_bridge import config, qdrant_io
from docs_bridge.embed import ServiceEmbedder
from docs_bridge.embed_onnx import OnnxEmbedder
from docs_bridge.models import Chunk

_FIELDS = (
    "doc_id", "subject", "source_path", "chunk_index",
    "text", "section_path", "content_hash", "last_updated",
)


def _chunk_from_payload(p: dict, heading_prefix: bool) -> Chunk:
    c = Chunk(**{k: p.get(k) for k in _FIELDS})
    if heading_prefix and c.section_path:
        c.text = "\n".join(c.section_path.split(" > ") + [c.text])
    return c


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="/config/config.yaml")
    ap.add_argument("--source", required=True, help="source subject name (e.g. aig)")
    ap.add_argument("--target", required=True, help="target collection (e.g. aig_onnx)")
    ap.add_argument("--embed-url", help="an embedder service; else --model-dir, "
                    "--device and --precision for OnnxEmbedder in-process")
    ap.add_argument("--model-dir")
    ap.add_argument("--device", choices=["cpu", "cuda"])
    ap.add_argument("--precision", choices=["int8", "fp16", "fp32"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--fresh", action="store_true", help="drop target first")
    ap.add_argument("--heading-prefix", action="store_true",
                    help="headings in front of each chunk's text (see above)")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after ~N chunks (speed probe); 0 = whole collection")
    args = ap.parse_args()
    local = (args.model_dir, args.device, args.precision)
    if args.embed_url and any(local):
        ap.error("--embed-url excludes --model-dir/--device/--precision")
    if not args.embed_url and not all(local):
        ap.error("give --embed-url, or all of --model-dir, --device and --precision")

    cfg = config.load(args.config)
    src = cfg.subject(args.source).collection
    client = qdrant_io.connect(cfg)

    if args.fresh and client.collection_exists(args.target):
        print(f"dropping existing target collection {args.target}")
        client.delete_collection(args.target)
    qdrant_io.ensure_collection(client, cfg, args.target)  # same dim/quant as the app

    if args.embed_url:
        emb = ServiceEmbedder(args.embed_url)
        how = f"service {args.embed_url}: {emb.fingerprint}"
    else:
        emb = OnnxEmbedder(args.model_dir, device=args.device, precision=args.precision)
        how = f"{args.precision} on {args.device}"
    print(f"re-embedding {src} -> {args.target} ({how}, batch={args.batch})")

    done = 0
    t0 = time.time()
    offset = None
    buf: list[Chunk] = []

    def flush() -> None:
        nonlocal done
        if not buf:
            return
        dense, sparse = emb.encode([c.text for c in buf])
        qdrant_io.upsert(client, args.target, buf, dense, sparse)
        done += len(buf)
        dt = time.time() - t0
        print(f"  {done}  {dt/done:.3f}s/chunk  elapsed={dt:.0f}s", flush=True)
        buf.clear()

    stop = False
    while not stop:
        points, offset = client.scroll(
            collection_name=src, limit=256, offset=offset,
            with_payload=True, with_vectors=False,
        )
        for p in points:
            if not (p.payload or {}).get("text", "").strip():
                continue
            buf.append(_chunk_from_payload(p.payload, args.heading_prefix))
            if len(buf) >= args.batch:
                flush()
                if args.limit and done >= args.limit:
                    stop = True
                    break
        if offset is None:
            break
    flush()

    dt = time.time() - t0
    print(f"DONE {done} chunks -> {args.target} in {dt:.0f}s "
          f"({dt/max(done,1):.3f}s/chunk)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
