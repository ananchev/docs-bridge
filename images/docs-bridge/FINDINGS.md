# images/docs-bridge — findings register

What was found building and running the server image, and how each item was
resolved. Numbering is stable. The operating manual is [README.md](README.md).

## Findings & peculiarities (and how we resolved them)

### 1. Without `--gpus`, onnxruntime-gpu silently runs on CPU
Started without `--gpus all` on 2026-10-27, the `runtime-gpu` image's session asked
for `CUDAExecutionProvider` alone and got `['CPUExecutionProvider']` — onnxruntime
substitutes CPU with a warning, not an error, and would have served every search at
CPU speed with a different (fp16-on-CPU) computation.
**Resolution:** `ort_session.open_session` compares the session's providers with the
one requested and raises; the server runs the reranker before it listens, so the
container exits at start with the reason. Verified: exit 1, "refusing to run on a
fallback".

### 2. Two onnxruntime builds in one environment
`onnxruntime` and `onnxruntime-gpu` install into the same `onnxruntime/` package dir;
with both present the last one installed wins and the other's metadata lies. Until
2026-10-27 `onnxruntime` was a base dependency of the package, so any GPU lock built
from it would have held both.
**Resolution:** onnxruntime moved to the extras `cpu` and `gpu`; each lock takes one
(`images/lock.sh` refuses a GPU lock with the CPU build in it), and
`open_session` refuses an environment with both or neither. The existing CPU locks
came out byte-identical apart from their header.

### 3. A Dockerfile default picked the models by omission
`MODELS_IMAGE` defaulted to `frozen-2026-09` and the last stage was the CPU runtime, so
a GPU build that forgot either flag would have produced an INT8 CPU image without
complaint.
**Resolution:** no default `MODELS_IMAGE`, and the last stage is `choose-a-target`,
which fails with the instruction. The `runtime-gpu` stage also refuses a non-amd64
`TARGETARCH`.

### 4. Scoring all candidates in one INT8 batch costs memory and time; one pair at a time is best
The reranker scored all `top_n` pairs in one onnxruntime run, padded to the longest, and
the CPU arena kept that peak. Measured 2026-12-23 on an m7i.2xlarge (8 vCPU), INT8,
`top_n` 30, `max_length` 384, reranker alone in a fresh container, 8 queries x 3 rounds:

| `batch_size` | arena | held GiB | peak GiB | median s | top-1 same as one batch | top-5 slots changed |
|---|---|---|---|---|---|---|
| 0 (one batch) | on | 2.45 | 2.46 | 5.3 | - | - |
| 0 | off | 1.77 | 2.44 | 5.5 | 7/7 | 0/35 |
| 8 | on | 1.24 | 1.24 | 4.6 | 4/7 | 7/35 |
| 8 | off | 1.47 | 1.64 | 5.5 | 4/7 | 7/35 |
| 4 | on | 1.05 | 1.06 | 3.9 | 5/7 | 7/35 |
| 4 | off | 0.96 | 1.59 | 4.2 | 5/7 | 7/35 |
| **1** | **on** | **0.97** | **0.97** | **1.9** | **7/7** | **4/35** |
| 1 | off | 0.88 | 1.05 | 2.9 | 7/7 | 4/35 |

Batching is not neutral under dynamic INT8: logits move by up to 0.8-1.0 (median 0.16-0.21),
because activation scales are computed per batch. One batch is not the truth either. Against
the fp32 model, one batch and `batch_size` 1 are equally close (top-1 6/7, 4/35 top-5
slots changed each); 8 is further off (5/7, 6/35). At 1 there is no padding, and a
pair's score no longer depends on which other candidates it is scored with.

The whole server on a real collection (140,931 points, 22 labelled questions, asked twice):

| `batch_size` | held GiB | peak GiB | median / max s | right source in top 1 / 3 / 5 |
|---|---|---|---|---|
| 0 | 3.00 | 4.16 | 5.2 / 5.6 | 11 / 16 / 16 |
| 8 | 2.29 | 2.30 | 4.7 / 5.3 | 9 / 15 / 16 |
| **1** | **2.06** | **2.07** | **2.2 / 3.0** | **11 / 15 / 16** |

**Resolution:** `rerank.batch_size` and `rerank.cpu_mem_arena`, optional, defaults unchanged.
`server-config.cpu.yaml` sets `batch_size: 1` and leaves the arena on: off saves about
0.1 GiB and is slower. The question set is small, so it shows no loss rather than a gain
in quality; amd64 only, an arm64 host needs its own measurement.

### 5. A search fails when it reuses a Qdrant connection idle for almost exactly 5 s
Seen once on 2026-12-23: HTTP 500, `ResponseHandlingException: Server disconnected without
sending a response`. Qdrant closes an idle connection after about 5 s, and the client can
send on it at that moment. Reproduced: idle gaps of 4.99 and 4.995 s failed in 3 of 240
calls; gaps of 2-4.98 s and 5-5.5 s in 0 of 1020. It needs searches that follow each other
at that interval, which back-to-back 5 s searches do.
**Resolution:** httpx, under the Qdrant client, also drops idle connections after 5 s by
default, so both ends let go at the same moment. `qdrant_io.connect` now drops them after
2 s. Measured 2026-12-25 against Qdrant 1.18.2 at gaps of 4.986-5.0 s: 12 of 7200 calls
failed before, 0 of 7200 after.
