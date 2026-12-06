# images/ingest-worker — findings register

What was found building the worker image, and how each item was resolved. Numbering
is stable. The operating manual is [README.md](README.md).

## Findings & peculiarities (and how we resolved them)

### 1. BuildKit refuses a blank `FROM ${ARG}` even in a stage the target skips
With `ARG MODELS_IMAGE` (no default) and a `FROM ${MODELS_IMAGE} AS models` stage that
only `runtime-cpu` uses, building `--target runtime-service` failed on 2026-10-27
(Docker 29.8): "base name (${MODELS_IMAGE}) should not be blank". BuildKit validates
every `FROM` before it prunes the stages the target does not need.
**Resolution:** `MODELS_IMAGE` defaults to a placeholder that cannot exist,
`localhost/runtime-cpu-needs-build-arg-models-image:unset`. `runtime-service` never
resolves it; `runtime-cpu` without the arg fails pulling it, and the name says why.
It is not a default model: no build can produce an image from it.

### 2. Docling drops some table cells, and their text is in no chunk
Teamcenter 14.2 on EC2, 2026-10-28 (docling-ibm-models 4.0.3, Docling's defaults:
TableFormer `accurate`, `do_cell_matching` on): `MatchingPostProcessor: N of M pdf cells matched neither
a row nor a column band of the RxC grid and were dropped from the table`. The
library's own comment calls it "a real content loss": the cell's text is in no
table cell, and the layout cluster that claimed it is not emitted as text either.
Measured over the 78 PDFs: 299 PDF text cells dropped from 61 tables in 29
documents, out of 6,177 cells in those tables; median 4% of an affected table,
3 tables at half or more; one manual, `working_with_3d_models.pdf`, holds 124 of
them, mostly narrow 2-column tables. Identical on CPU and GPU.
**Resolution:** accepted for now: small against ~18,000 pages and 39,649 chunks.
Re-opened if the question set misses an answer that sits in a table. The mode is
already `accurate`. `do_cell_matching=False` was measured on 2026-12-06 and
**rejected**. 27 of the 29 affected manuals were re-parsed with it and compared
with the stored chunks by word coverage: the words of each PDF's own text layer
that are in none of its chunks. That is a relative measure, since Docling drops
page furniture on purpose.
- Words missing went up on every one of the 27, +23% overall (210,342 → 258,038).
- In four manuals the chunks grew by up to 68% (`multi_structure_manager.pdf`,
  546k → 914k characters): repeated text, not recovered text.
- Parsing was up to 3x slower (`working_with_3d_models.pdf` 999 s against 314 s).

Matching on loses less than it saves.

### 3. GPU parse: ~10x the CPU, same chunks; memory follows content
2026-10-27/28, `runtime-gpu` on a T4 (torch 2.14.0+cu130, `parse.device: cuda`):
`access_manager.pdf` 375.7 s on 4 vCPUs → 36.6 s, with identical chunks (769,
203,590 characters); the full 14.2 parse pass ~17,000 pages in 52 min (~0.18 s/page);
GPU memory peak ≤ 1.4 GB. Host memory does not move to the GPU: Docling holds a
whole document while parsing it, and the largest manuals peak at 6.3-7.8 GiB RSS by
content, not by page count (945 pages: 7.83 GiB; 1,319 pages: 6.29 GiB).
**Resolution:** the operator sizes the worker's memory cap above the corpus's
largest peak (bnl-docs-bridge: 10g on the 15 GiB host, after 7g OOM-killed one).
