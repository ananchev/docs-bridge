# Ingestion

The ingest-worker is a **one-shot CLI**. Each run performs an incremental,
hash-delta sync of one or more subjects and then exits. Schedule it (systemd timer,
cron, k8s CronJob) for nightly updates.

```bash
ingest sync --subject all          # every configured subject
ingest sync --subject teamcenter   # one subject
ingest sync --subject all -v       # verbose (DEBUG) logging
```

Deployed form:

```bash
docker run --rm \
  -v ./config.yaml:/config/config.yaml:ro -v ./data:/data \
  ingest-worker:latest sync --subject all
```

The printed per-subject summary line is the signal a scheduler reads. The CLI exits
`0`, or `3` when a subject dir holds files in a format no parser reads (see
[scan](#1-scan-and-classify)); an error (a config refused, a file no parse rule
covers, a parse that fails) stops it with a traceback. Source: `cli.py`, `sync.py`.

## The sync algorithm

For each subject, `sync.sync_subject()` runs:

### 1. Scan and classify

`parse.scan()` walks the subject directory recursively and builds a map of
`doc_id → path` for every file whose suffix is supported and that passes the
include/exclude filters (see [below](#file-filters)). The `doc_id` is the file's
path **relative to the subject dir** (posix) — stable across runs and readable in
citations.

`parse.unsupported()` lists the files the filters keep but whose suffix is not in
`suffixes` (an old `.doc`, a `.xlsx`): each is logged as a WARNING and counted in the
summary, and the run exits `3` once everything else is synced. Excluding such a file
is how a subject says it is meant to stay out.

Every file's [parse profile](configuration.md#parse_profiles-ingest--required) is
resolved from its subject's `parse` rules before anything is parsed: a file no rule
covers stops the run there. Each on-disk file is SHA-256 hashed, then compared
against the manifest's known state to classify it:

| Class | Condition |
|---|---|
| **new** | `doc_id` not in the manifest |
| **changed** | hash differs from the manifest, or its profile's settings differ from those it was parsed with (`docs.parse_key`) |
| **deleted** | in the manifest but no longer on disk |
| **unchanged** | hash matches — skipped entirely |

If nothing is new, changed, or deleted, the run is a **no-op**: it logs the summary
and returns without parsing, embedding, or touching Qdrant. That is the idempotency
guarantee — a re-sync of an unchanged corpus reports `0 / 0 / 0`.

### 2. Pass 1 — parse (Docling)

Only **new + changed** documents are parsed. For each one, `parse.Parser`:

- Converts the file with Docling (`DocumentConverter`), one converter per
  [parse profile](configuration.md#parse_profiles-ingest--required), built the first
  time a document needs it. With the profile's `ocr` on, RapidOCR (on
  `parse.ocr_backend`) reads the PDF regions `ocr_mode` names, in the recognizers
  `ocr_lang` names; table-structure detection stays on because tables carry real
  content. DOCX and PPTX get their own registered format options, so future
  enrichment flags reach Office files too.
- **DOCX/PPTX pictures** are OCR'd by the same RapidOCR reader when the profile has
  `ocr` on (`_ocr_office_pictures`): Docling reads their text, tables, charts and
  grouped shapes from the file itself but has no OCR for them, so only the embedded
  pictures (screenshots, scans) are left. The words are filed under the picture,
  where Docling files its own OCR of a PDF picture.
- **Text inside pictures** (OCR'd, or the PDF's own text cells in a figure) is
  appended to the picture's caption as `Picture text: …` when the profile has
  `picture_text` on; Docling files it under the picture, where the chunker never
  looks.
- **Page stats** for every PDF go to the manifest's `doc_stats`: pages, pages with no
  text layer (under 50 characters), the median characters per page, and how much of
  a page Docling's pictures cover, and the profile it was parsed with. A PDF with
  textless pages under a profile without OCR logs a WARNING (their text is not
  indexed: a parse rule with an OCR profile would); `tools/ingest/verify-corpus.py`
  lists them. Data only: nothing gates on it.
- **Office content docling extracts but would drop** is put back into the text:
  PPTX **speaker notes** (docling files them in a `notes` layer the chunker skips —
  a notes-only deck would yield no chunks) are moved into the slide's body as
  `Speaker notes: …`; authored image **alt-text** (`descr` in DOCX/PPTX, ignored by
  docling) becomes the picture's caption `Figure: …`, matched to the picture by its
  pixels, never by position. Placeholder and auto-generated alt-text is skipped.
- Chunks the document with Docling's `HybridChunker`, which merges undersized
  blocks and splits oversized ones toward the configured token budget.
- Emits a `Chunk` per non-empty piece. Its text is the piece **led by its headings**,
  one per line (`chunker.contextualize()`), so an answer named only in a heading — a
  preference name, a button table — is still found by the embedder, the sparse
  channel and the reranker; the chunker already sizes pieces with the headings
  counted, so the budget holds. The chunk also carries its `section_path` (the joined
  heading trail, e.g. `Installation > Prerequisites`, for citation), the document
  content hash, and the file's mtime as `last_updated`.

Each chunk is **staged to SQLite** (`staged_chunks` table) rather than held in
memory. Once every document is parsed, the parser is dropped and `gc.collect()` is
called so **Docling is fully gone before the embedder loads**. This two-pass split
is the whole reason staging to disk exists: it bounds peak memory by the larger of
the two model stacks instead of their sum.

### 3. Pass 2 — embed and upsert

First the embedder is reached (`get_embedder()`, per `embed.mode`) and checked
against the collection's stamp: a collection filled by a different embedder
fingerprint is refused here, **before anything is deleted**. Then stale Qdrant
points are removed:

- **changed** docs: their old points are deleted (by `doc_id` filter) before the
  new ones are inserted — this is also what makes a doc *shrinking* (fewer chunks)
  safe, with no need to track the old per-chunk id set.
- **deleted** docs: their points are deleted and their manifest row is forgotten.

Then the staged chunks are drained in batches of `ingest.batch_size`. Each batch is embedded
to dense + sparse vectors and upserted to the subject's collection. Chunks are
drained ordered by `(doc_id, chunk_index)` so a document's chunks stay together.

Finally the staging table is cleared and a `SyncStats` summary is returned:

```
[teamcenter] 2 new / 1 changed / 0 deleted / 47 unchanged (318 chunks embedded)
```

## The manifest and staging

Both tables live in one SQLite file (`manifest_path`, default
`/data/state/manifest.sqlite`). See [data-model.md](data-model.md#sqlite-manifest)
for the schema.

- **`docs`** — persistent. One row per document with its `content_hash`. This is
  what hash-delta detection compares against across runs.
- **`staged_chunks`** — scratch, per run. Written by pass 1, drained by pass 2,
  cleared at the end. Persisting it on disk is what lets the two passes hand off
  without being co-resident in memory.

## Idempotency and deletes

Point ids in Qdrant are a deterministic UUIDv5 of `"{subject}/{doc_id}:{chunk_index}"`
([data-model.md](data-model.md#point-ids)), so
re-ingesting a document **overwrites** its points rather than duplicating them. A
document's lifecycle:

- **edited** → old points deleted by `doc_id`, then re-inserted (handles growth,
  shrink, and content change uniformly).
- **renamed** → a delete of the old `doc_id` + an add of the new one (correct,
  because the `doc_id` is the path).
- **removed** → points deleted, manifest row dropped.

## File filters

By default every file with a supported suffix (`.pdf .html .htm .md .docx .pptx`)
under a subject dir is ingested. You can narrow this with glob filters at two
levels — **global** (top-level `include`/`exclude` in config) and **per-subject**
(on a subject entry). The two levels are unioned:

- **`include`** is a whitelist: if *any* include pattern exists (at either level),
  a file must match one of them.
- **`exclude`** is a blacklist and always wins.

Patterns are matched against the `doc_id` (the posix path relative to the subject
dir) with `fnmatch`, so `*` spans `/`. This is how, for example, a Doxygen HTML
tree can be dropped in as-is with its navigation/index pages excluded. See the
worked example in [`config.example.yaml`](../config.example.yaml) and
[configuration.md](configuration.md).

## Resume: an interrupted or refused pass 2

Pass 1 records each doc in the manifest before it is embedded, so a run that stops
in pass 2 — killed mid-drain, or refused by the embedder stamp check — leaves chunks
staged while the manifest already holds the docs' new hashes. The next run therefore
starts by draining whatever is still staged, before it classifies anything: it
checks the embedder against the stamp, deletes the staged docs' points (staging holds
each doc's complete new chunk set; Qdrant may hold its old set, or part of the new
one), and embeds the staged chunks. No re-parse. A run refused by the stamp check
deleted nothing, so the collection keeps serving the old chunks until a run with the
right embedder resumes. Treat a clean exit as the unit of work all the same:
`tools/ingest/verify-corpus.py` compares the manifest with Qdrant after a batch.
