# images/models-export

`docs-bridge-models-export` — the pinned toolchain that exports, converts and checks
model dirs (`tools/onnx-export/`). A **tool image, never deployed**; it holds no
scripts and no models. `tools/onnx-export/build-gpu-models.sh` and
`build-cpu-models.sh` build it, tagged with the docs-bridge commit, and run it with
the checkout mounted at `/src` (read-only), the work dir at `/run-dir`, the HF cache at
`/work/hf-cache` and the invoking user's uid. The GPU build adds `--gpus all`; the CPU
build runs it on a host with no GPU (podman or docker, no `--gpus`).

| File | |
|---|---|
| `Dockerfile` | `python:3.11-slim-bookworm` + the lock; fails the build if onnxruntime has no CUDA provider compiled in |
| `requirements.in` | the toolchain: torch (+cpu), transformers, tokenizers, numpy (the worker's pins), onnx, onnxconverter-common, onnxruntime-gpu `[cuda,cudnn]` (the server's onnxruntime version) |
| `requirements.lock` | hashed, linux/x86_64, from `images/lock.sh` |

x86_64 only. torch is the CPU wheel — an export needs no GPU; the
CUDA libraries come as `nvidia-*` wheels with onnxruntime-gpu, CUDA 13 / cuDNN 9
(`tools/onnx-export/FINDINGS.md` finding 1). `images/lock.sh` refuses a lock where
the CPU `onnxruntime` sneaks in beside `-gpu`, or where `-gpu`'s version differs from
the server's onnxruntime.

Changing anything in the lock can change the exported bytes, i.e. the model identity
(finding 5): rebuild under a new models tag and compare the sha256s.
