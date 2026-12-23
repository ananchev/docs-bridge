# notes/cpu-bundle

Raw results behind `images/docs-bridge/FINDINGS.md` 4-5 and `tools/onnx-export/FINDINGS.md` 9,
measured 2026-12-23 on an m7i.2xlarge (8 vCPU, 30 GiB).

- `mem/`: `tools/eval/rerank_memory.py` runs on the Gate 1 fixture (30 candidates,
  max_length 384), one fresh container each. `b<N>` = batch_size N, `k8` = bucket 8,
  `-on`/`-off` = arena; `new-*` = the cpu-2026-12 reranker, the rest frozen-2026-09.
  `fp32.json`, `new-b0.json` and `new-b1.json` ran beside a model build: use their
  scores, not their seconds.
- `compare-*.txt`: those runs compared.
- `live/`: the whole server on the restored `teamcenter_2512` (140,931 points), the 22
  tc-install step 8 questions that name an expected Siemens document, asked twice.
  `rank` = first result from that document whose section or text holds the expected heading.
