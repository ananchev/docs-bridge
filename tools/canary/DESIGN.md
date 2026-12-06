# tools/canary — design

Why the canary is built the way it is. What it is and how to run it: [README.md](README.md).

## 1. A throwaway manifest, not a cleanup command

The canary needs a subject the live config does not have, and the worker records
every doc it ingests in the manifest. Cleaning rows out of the live manifest
afterwards would need either a new CLI command (there is none: `ingest` has only
`sync`) or direct sqlite writes in the style of `tools/ingest/reingest-docs.py`.
Neither is needed: the canary's config points `manifest_path` at a file in the run's
work dir, so the live manifest is never opened, not even read, and the canary's rows
and embedder stamp disappear with the work dir. Cleanup is dropping one Qdrant
collection.

The same config has the canary as its ONLY subject. The worker is started with
`--subject canary` anyway, but a config without the live subjects cannot touch them
by mistake, and `canary.py points|drop` refuse any config whose subjects are not
exactly `[(canary, canary)]`.

## 2. The live config, not a hand-written one

The canary config is the live config with three keys replaced (`subjects`,
`manifest_path`, `rerank.top_n`). Everything else, embed mode and URL, rerank
device/precision/bucket, parse device, chunking, Qdrant, the global include/exclude
filters, is what the deployment runs. `canary.py config` first loads the live config
with `docs_bridge.config.load`, so a config the stack would refuse fails the canary
before any container does work, and refuses a live config that already has a subject
named `canary` or filling collection `canary`: the run ends by dropping that
collection.

## 3. k = 3 and rerank.top_n = 5, not the live values

The PDF parses into 12 chunks. With the live `rerank.top_n` (30-40) the reranker
would see every chunk of the collection, the first stage (dense + sparse → RRF)
would decide nothing, and a broken embedder could pass. With `top_n` 5 the first
stage has to put the answer among 5 of 12, and with `k` 3 the reranker has to keep
it in the top 3 of those 5. A reranker that ranks at random keeps a given answer in
the top 3 with probability 3/5, all 7 with about 3%; the controls catch a reranker
whose scores are all positive. `points` refuses a collection of `top_n` chunks or
fewer, since then the first stage would not be tested.

This is still a weak test of the embedder. BGE-M3's sparse head alone finds planted
terms like `QLW-E4471`, so a dense head that has gone wrong while the sparse one
works can pass. A model or service that is broken outright fails both.

## 4. Facts that only a working parser can deliver

Every `contains` is checked against the chunk text, which is Docling's output, so a
question can only hit if its text survived the parse. Three answers live only in a
table cell (`Zelkova-9`, `24 GiB`, `Seal digest mismatch`): Docling serializes a
table as `row, column = value` triples, and a dropped cell
(`images/ingest-worker/FINDINGS.md` 2) is text in no chunk. The tables are 4-column
and ruled, the shape Docling handles; the 2-column narrow tables that lost most
cells in 14.2 are not reproduced, because the canary is meant to pass on a healthy
parser. `qlw-05` also matches its section, which comes from Docling's heading
detection: the heading is not in the chunk text, only in its section trail.

## 5. Invented facts

Product, vendor, preferences, codecs, ports, error codes and the command are made
up, so the canary cannot answer a real question in any corpus and no corpus can
answer a canary question. The controls are far out of domain (physics, sport), not
near misses: a near-domain control tests the reranker's calibration, which is
`retrieval_ab.py`'s job on real corpora.

## 6. The images are named, never assumed

`SERVER_IMAGE` and `WORKER_IMAGE` have no defaults. A canary that silently ran
`:latest` while the deployment runs `gpu-<commit>` would prove the wrong image. The
README gives the one-liners that read the deployed names off each target.

## 7. The search runs in a fresh container

`retrieval_ab.py run` runs in a new container from the server image, as the Gate 1
and Gate 2 harnesses do, not by `exec` into the live server: the live server does
not have the canary subject in its config, and the canary should not share a
process with something serving traffic. The cost is that the canary does not test
the MCP/REST surface.
