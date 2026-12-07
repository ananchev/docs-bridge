# tools/canary

A synthetic-PDF canary for a running docs-bridge deployment. After a deploy or an
image upgrade it ingests a small generated PDF of invented facts into a throwaway
subject, asks questions about those facts through the real `Searcher`, and passes
only when every question finds its answer and every out-of-domain control
abstains. Then it drops the throwaway collection. It catches a broken parser
(Docling), embedder or reranker without anyone reading search results.

**It is not a retrieval-quality benchmark.** The planted facts are distinctive on
purpose and easy to find; a pass says the pipeline works end to end, not how well it
ranks real documents. Quality is measured on the labelled corpora
(`questions-<corpus>.yaml`, [`tools/eval/retrieval_ab.py`](../eval/retrieval_ab.py)).

## Files

| File | What it is |
|---|---|
| `docs-bridge-canary.pdf` | The canary document: "Quellwind Ledger Service 3.7", a fictional product. Headings, prose, two ruled tables, a numbered procedure; 3 pages, 12 chunks. Committed, so the host needs no generator. |
| `make_pdf.py` | Writes the PDF. Deterministic (reportlab `invariant` mode: same bytes every run with the pinned reportlab). Tooling only; reportlab is in no image. |
| `questions.yaml` | 7 questions + 2 controls, in the schema `retrieval_ab.py` reads. 3 answers live only in a table cell; one also checks the section trail. |
| `canary.py` | The runner's helpers: `config` (canary config from the live one), `absent`, `points`, `drop` (inside the server image), `gate` (stdlib, pass/fail from the result). |
| `run-canary.sh` | The runner, for the EC2 and the Mac mini deployment. |
| `images/` | A separate image-heavy test PDF for OCR (text inside screenshots, a scan, a diagram, a table image). Not used by the runner; see [`images/README.md`](images/README.md). |

## Regenerating the PDF

Only when the content changes; change `questions.yaml` with it (the facts are marked
`PLANTED` in `make_pdf.py`, each `contains` must stay byte-identical):

```bash
uv run --no-project --python 3.11 --with reportlab==4.4.4 tools/canary/make_pdf.py
pdftotext tools/canary/docs-bridge-canary.pdf - | less     # each `contains` is there
```

Run twice, it writes the same bytes; a different reportlab version may not.

## Running

On the deployment host, from a checkout of this repo, with the stack up (Qdrant, and
on EC2 the embedder). The engine is driven through `sudo`. Both images are required,
and the live parse profile the canary PDF goes through (`parse_profiles` in the live
config; the canary is a digital PDF, so the profile of the live digital documents):

```bash
SERVER_IMAGE=... WORKER_IMAGE=... CANARY_PROFILE=text tools/canary/run-canary.sh ec2   # or macmini
```

Steps: write the canary config → check no `canary` collection is left over → ingest
with the worker image → check the collection has more chunks than the canary's
`rerank.top_n` → `retrieval_ab.py run` in the server image → gate. The collection
is dropped on exit, pass or fail, and the work dir (`/tmp/docs-bridge-canary.*`)
removed. The result JSON is kept in `~/canary-logs/canary_<time>.json`.

A run that was killed before it could clean up leaves the `canary` collection
behind, and the next run refuses to start until it is dropped:

```bash
SERVER_IMAGE=... WORKER_IMAGE=... CANARY_PROFILE=text tools/canary/run-canary.sh ec2 --drop
```

### Which images

The canary tests what is deployed, so it is told which images those are:

```bash
# EC2 (bnl-docs-bridge): the server container's image, and the image in the ingest unit
SERVER_IMAGE=$(sudo docker inspect -f '{{.Config.Image}}' docs-bridge)
WORKER_IMAGE=$(grep -o 'localhost/ingest-worker:[^ ]*' /etc/systemd/system/docs-bridge-ingest.service)

# Mac mini (containers-at-home on vhost2): the server container's image; the worker
# runs only during an ingest, so list the worker images and name the one in use
SERVER_IMAGE=$(sudo podman inspect -f '{{.ImageName}}' docs-bridge)
sudo podman images --format '{{.Repository}}:{{.Tag}}  {{.Created}}' | grep ingest-worker
WORKER_IMAGE=...
```

There is no `:latest` tag to fall back on: `localhost/docs-bridge:latest` does not
exist on vhost2, and podman then tries to pull it from a registry.

To canary a new image before it is deployed, name it instead; nothing else changes.

### Per target

| | `ec2` | `macmini` |
|---|---|---|
| Engine | `sudo docker` | `sudo podman` (rootful), `:z` volume labels |
| Network | `docs-bridge` | `docs-bridge-net` |
| Live config (read only) | `/etc/docs-bridge/config.yaml` | `/data/docker/docs-bridge/config/config.yaml` |
| Worker model cache | `/var/cache/docs-bridge/worker` | `/data/docs-bridge-payload/cache` |
| Worker memory cap | 10g | 7g |
| GPU | `--gpus all` for the worker and the search | none (CPU INT8) |

These come from the bnl-docs-bridge dev inventory (`host.yml`, `worker.yml`, the
ingest unit) and from `tools/ingest/run-ingest.sh` / the Mac mini's Phase A `vars.sh`. If
the deployment moves any of them, change the `case` at the top of `run-canary.sh`.

Assumptions not checkable from this repo:

- On EC2 the server image needs `--gpus all` to search (rerank on CUDA); the canary
  starts its search container with it, beside the live server's, on the same GPU.
- The worker's model cache already holds Docling's models (any earlier ingest
  filled it); an empty cache downloads them, which needs egress.

## Pass and fail

`canary.py gate` exits 0 only when:

- every question hits in the top 3 (`K` in `run-canary.sh`): a chunk of
  `canary/docs-bridge-canary.pdf` whose text contains the question's `contains`
  (and, for `qlw-05`, whose section trail contains the heading), and
- every control abstains: best rerank score below 0.

Anything else exits non-zero, naming each failed question with the chunk that came
first instead. Earlier steps fail loud on their own: a live config the stack would
refuse, a live subject already called `canary` or filling collection `canary`, a
missing image or network, an ingest that raises, a collection with too few chunks.

How to read a failure:

| Symptom | Likely broken |
|---|---|
| `points` fails, or table questions (`qlw-02`, `-06`, `-07`) miss while prose hits | the parser (Docling, its table model) |
| `qlw-05` misses only because of its section | Docling's heading detection |
| most questions miss, rank 1 looks unrelated | the embedder (service, model, precision) |
| hits but controls answer, or the reverse | the reranker (model, precision, provider) |
| the ingest or the search refuses to start | config, GPU runtime, embedder service: the message says |

## What it does not test

- Retrieval quality on real documents (see above), or anything about corpora other
  than the canary's own collection.
- Scanned PDFs and OCR (parse profiles with `ocr` on: `images/`), DOCX/PPTX/HTML
  parsing.
- Multi-subject search (`multi_top_n`, merging identical passages across pools).
- The MCP / REST surface, auth, LibreChat: the canary calls `Searcher` directly in
  a fresh container, not the running server.
- The live collections' embedder stamps: the canary's manifest is its own, so a
  worker whose embedder differs from the live collections' still passes here.
- A dense embedder head gone wrong while the sparse head works: the sparse channel
  alone finds planted terms ([DESIGN.md](DESIGN.md) 3).
- Subtle numeric drift. A reranker a little off still ranks invented facts first;
  that is what `rerank_ab.py` (eval tooling) and `retrieval_ab.py compare` are for.
