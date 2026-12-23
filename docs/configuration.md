# Configuration reference

A single `config.yaml` is **shared by the worker and the server** and mounted at
`/config/config.yaml` (override the path with the `DOCS_BRIDGE_CONFIG` env var).
The ingest-worker ignores the `rerank`/`server` blocks; the server ignores the
`parse`/`ingest` blocks. The embedder service takes no config file — only flags
([images/embedder/README.md](../images/embedder/README.md)).

Keys marked **required** have no default: a config without them refuses to load,
naming the key. Required keys are the ones that decide which model runs where, so a
missing one never silently means "the old behaviour". Start from [`config.example.yaml`](../config.example.yaml);
the loader and defaults live in `config.py`.

Host-varying values (batch size, on-disk vectors, quantization) belong here, not in
the image — that is the whole portability model: change the config, not the code.

## Top-level

| Key | Default | Notes |
|---|---|---|
| `embedding_model` | `BAAI/bge-m3` | The embedding model identity. The stack is built around BGE-M3; changing it implies re-exporting the ONNX dirs. |
| `embedding_dim` | `1024` | Dense vector size. Must match the model and the Qdrant collection. |
| `manifest_path` | `/data/state/manifest.sqlite` | The SQLite manifest + staging DB. |
| `suffixes` | `.pdf .html .htm .md .docx .pptx` | The formats ingested. A file under a subject dir that the filters keep but whose suffix is not listed (an old `.doc`, a `.xlsx`) is **not skipped quietly**: it is a [failed document](ingestion.md#failed-documents) (`unsupported`), logged, counted in the summary and listed by `ingest failures`; the run goes on. Exclude it to say it is meant to stay out. |
| `include` / `exclude` | `[]` | Global glob filters, unioned with each subject's own. See [filters](#file-filters). |

## `embed` (worker and server) — required

Where vectors come from. `embedding_backend`, `embedding_int8` and `onnx_model_dir`
were replaced by this section and are refused by name.

| Key | Default | Notes |
|---|---|---|
| `mode` | **required** | `service`: the embedder service at `url` (EC2) — model, device and precision are the service's own. `local`: `OnnxEmbedder` in-process (the CPU INT8 line). |
| `url` | **required** for `service` | e.g. `http://embedder:8090`. |
| `device` | **required** for `local` | `cpu` \| `cuda`. |
| `precision` | **required** for `local` | `cpu`: `int8` \| `fp32`; `cuda`: `fp16` \| `fp32`. |
| `model_dir` | **required** for `local` | The bge-m3 model dir in the image, e.g. `/opt/bge-m3-onnx`. |

A key that means nothing for the mode (a `precision` with `mode: service`) is
refused too. See [embeddings.md](embeddings.md#where-the-embedder-runs).

## `chunk` (ingest)

| Key | Default | Notes |
|---|---|---|
| `target_tokens` | `400` | Token budget the HybridChunker aims for. |
| `overlap` | `60` | Chunk overlap. |
| `strategy` | `structure_aware` | Heading-aware chunking. |

## `parse` (ingest)

How the host parses, whatever the document. *How* each document is parsed is its
[profile's](#parse_profiles-ingest--required).

| Key | Default | Notes |
|---|---|---|
| `device` | **required** | `cpu` or `cuda`: where Docling's layout and table models run. `cuda` needs the `runtime-gpu` worker image started with `--gpus all`, and the worker refuses to start when torch sees no GPU — Docling's own automatic choice would fall back to the CPU without a word. |
| `ocr_backend` | **required when a profile has `ocr: true`**, refused otherwise | `onnxruntime`: the **CPU**, even with `device: cuda` (the image's onnxruntime has no CUDA provider). `torch`: on `device`. Measured on 14.2's picture-heavy manuals (T4 host, 4 vCPUs): 2.4 s/page on onnxruntime, ~0.35 s/page on torch, against 0.12 s/page without OCR. With `ocr_lang: [ch]` both read the same text; with `[latin]` they use different model generations (worker FINDINGS 7). |
| `table_structure` | `true` | Keep table detection — tables carry real content. |

`ocr`, `ocr_mode`, `ocr_lang` and `picture_text` moved to `parse_profiles` and are
refused here by name.

## `parse_profiles` (ingest) — required

Named ways to ingest, at least one. Each subject's [`parse` rules](#subjects-required)
pick one per file, so one corpus can hold digital manuals, picture-heavy decks and
API docs, each parsed as it needs.

```yaml
parse_profiles:
  text:    { ocr: false, picture_text: false }
  imagery: { ocr: true, picture_text: true, ocr_mode: pdf_aware_layout_regions, ocr_lang: [ch] }
```

| Key | Default | Notes |
|---|---|---|
| `ocr` | **required** | `true` or `false`. PDF: RapidOCR over the regions `ocr_mode` names. DOCX/PPTX: RapidOCR over every embedded picture (Docling reads their text, charts and shapes from the file itself, and has no OCR of its own for them). Markdown and HTML: no effect. |
| `ocr_mode` | **required with `ocr: true`**, refused with `false` | Which PDF regions are OCR'd: `pdf_aware_layout_regions` (the layout regions the PDF's own text does not cover: pictures and scanned pages), `layout_regions`, or `full_page`. Docling's `default` is not accepted: it is an alias whose meaning is the library's to change (in 2.130 it means `pdf_aware_layout_regions`). |
| `ocr_lang` | **required with `ocr: true`**, refused with `false` | RapidOCR recognizers, a list of `latin` (English, Dutch and other Latin script) and `ch` (Chinese plus Latin script; the one bundled in RapidOCR's wheel). Measured 2026-12-07 on the image fixture (Dutch accents included): `ch` reads every planted fact on both backends; `latin` does on onnxruntime but not on torch, whose `latin` recognizer is two generations older (worker FINDINGS 7). Use `[ch]` (decided 2026-12-07; on the GPU `[latin]` loses facts). Only these two are accepted: they are the ones baked into the worker image (images/ingest-worker/prefetch_models.py); any other would be downloaded mid-parse. |
| `picture_text` | **required** | `true` or `false`. Text **inside** a picture (OCR'd words, or the PDF's own text cells in a figure) is appended to the picture's caption as `Picture text: …`. Without it that text is dropped: the chunker serializes a picture as its captions only. On the image test PDF (tools/canary/images) OCR alone found 4/8 planted facts, OCR + `picture_text` 8/8. |

The manifest records each document's profile settings (`docs.parse_key`): a sync
re-parses a document whose file is unchanged when a different profile now covers it,
or its profile's settings changed — that document alone. Renaming a profile changes
nothing. Documents ingested before profiles existed count as
`{ocr: false, picture_text: false}`.

## `qdrant`

| Key | Default | Notes |
|---|---|---|
| `host` | `qdrant` | Service name on the container network. |
| `port` | `6333` | |
| `on_disk_vectors` | `false` | `false` for a small corpus; `true` to keep vectors on disk as the corpus grows. |
| `quantization` | `none` | `none` or `scalar` (INT8 scalar quantization, kept in RAM). |

## `ingest`

| Key | Default | Notes |
|---|---|---|
| `batch_size` | `8` | Chunks per embed batch — the main memory/throughput dial. Raise it on a roomier host. |
| `two_pass` | `true` | Stage chunks to SQLite and release Docling before loading the embedder. |

## `rerank` (server only)

| Key | Default | Notes |
|---|---|---|
| `device` | **required** | `cpu` \| `cuda` (CUDA provider only, never a CPU fallback). |
| `precision` | **required** | `cpu`: `int8` \| `fp32`; `cuda`: `fp16` \| `fp32`. The old `int8` key is refused. |
| `bucket` | **required** | `0` = one batch; `N` = length-sorted sub-batches of N (EC2: 8; CPU INT8: 0 — bucketing moves INT8 scores). |
| `batch_size` | `0` | `0` = one batch; `N` = sub-batches of N in the candidates' original order, each padded to its own longest pair: bounds the reranker's working memory. Refused with `bucket` > 0. Under INT8 the scores, and possibly the ranking, differ from the single batch (activation scales are per batch). CPU INT8 on amd64: `1` measured best (`images/docs-bridge/FINDINGS.md` 4). |
| `cpu_mem_arena` | `true` | `false` switches off onnxruntime's CPU memory arena for the reranker session only, so memory is not held at its peak between searches. Refused with `device: cuda`. |
| `concurrency` | **required** | Reranks allowed at once; further searches queue for a slot instead of oversubscribing the GPU or the cores (one T4: `1`). |
| `enabled` | `true` | Off → results ordered by RRF fusion score. |
| `model_dir` | `/opt/bge-reranker-onnx` | The cross-encoder dir in the image. |
| `max_length` | `512` | Truncation length for each `(query, passage)` pair. |
| `top_n` | `30` | Candidate budget for a **single-subject** search. |
| `multi_top_n` | `60` | Candidate budget when a search **spans multiple** subjects. See [retrieval.md](retrieval.md#multi-subject-search). |

## `server` (server only)

| Key | Default | Notes |
|---|---|---|
| `search_timeout_s` | **required** | Seconds a tool call (MCP or REST) may run before it fails cleanly (MCP tool error, REST 504). Keep it below the MCP client's own timeout. The search is not killed: one already reranking finishes and its result is discarded; one still queued for a rerank slot gives up without reranking. |
| `host` | `0.0.0.0` | Bind address. |
| `port` | `8080` | |
| `default_k` | `6` | Chunks returned when `search` is called without `k`. |
| `prefetch_limit` | `50` | Dense / sparse candidates fetched **each** before RRF fusion. |
| `instructions` | `""` | MCP `instructions` policy string (grounding + citation + language). See [server.md](server.md#steering-the-consuming-llm). |

The static bearer token is **not** in the config — it is the `DOCS_BRIDGE_TOKEN`
environment variable.

## `subjects` (required)

A list of independent corpora. Each is a source directory mapped to a Qdrant
collection. At least one is required.

```yaml
subjects:
  - name: teamcenter            # the subject id used in search(subject=...)
    dir: /data/docs/teamcenter  # source directory (under the mounted /data volume)
    collection: teamcenter      # Qdrant collection name
    description: >              # optional: what this corpus is (surfaced to the LLM)
      Product installation, configuration, and administration guides.
    include: []                 # optional per-subject whitelist globs
    exclude:                    # optional per-subject blacklist globs
      - "api/index.html"
    parse:                      # required: a parse profile per file, first match wins
      - { match: "slides/*", profile: imagery }
      - { match: "*",        profile: text }
```

| Field | Required | Notes |
|---|---|---|
| `name` | yes | The id passed to `search`/`list_subjects`. |
| `dir` | yes | Source directory; scanned recursively. |
| `collection` | yes | Qdrant collection name. |
| `description` | no | Surfaced via `list_subjects` and composed into the MCP catalog so the model can pick the right subject. |
| `include` / `exclude` | no | Per-subject glob filters, unioned with the global ones. |
| `parse` | yes | Rules `{match: <glob>, profile: <name>}`, in order; the first whose glob matches the `doc_id` picks the file's [profile](#parse_profiles-ingest--required). A file no rule matches is a [failed document](ingestion.md#failed-documents) (`no_parse_rule`), the rest is synced: end with `{match: "*", profile: ...}` to cover the rest. Globs as in [file filters](#file-filters). |

### File filters

`include`/`exclude` exist at two levels — global (top-level) and per-subject — and
are **unioned**:

- **`include`** is a whitelist: if any include pattern exists at either level, a
  file must match one.
- **`exclude`** is a blacklist and **wins** over include.

Patterns match the `doc_id` (the file's posix path relative to its subject `dir`)
with `fnmatch`, so `*` spans `/`. Omit both to ingest every suffix-matched file.
See the Doxygen example in [`config.example.yaml`](../config.example.yaml).
