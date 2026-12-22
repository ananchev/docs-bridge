# images/models

`docs-bridge-models` — the model artifacts, as a `FROM scratch` image that the runtime
images copy from (`COPY --from=models`). A model has its own identity (the sha256 of
its files); the runtime images never export one. One tag = one set of model bytes.

| Dockerfile | Tag | What it holds | Built by |
|---|---|---|---|
| `Dockerfile` | `frozen-2026-09` | the Mac mini's **INT8** bge-m3 + reranker, taken out of the images that embedded its vectors — not a re-export. **Cannot be rebuilt** | `podman build` on vhost2 (header), from images that were then deployed |
| `cpu.Dockerfile` | `cpu-<yyyy-mm>` | **INT8** bge-m3 + reranker from pinned HF commits, checked on the CPU provider | `tools/onnx-export/build-cpu-models.sh` only |
| `gpu.Dockerfile` | `gpu-<yyyy-mm>` | the EC2 target's bge-m3 **fp32 + fp16** and reranker **fp16**, from pinned HF commits, checked on the CUDA provider | `tools/onnx-export/build-gpu-models.sh` only |

Paths are the same in all (`/opt/bge-m3-onnx/`, `/opt/bge-reranker-onnx/`); the file
inside picks the precision (`model.int8.onnx`, `model.onnx` + `model.onnx.data`,
`model.fp16.onnx`). The `gpu-` and `cpu-` images add `/opt/docs-bridge-models.json`:
the docs-bridge commit, the HF revisions, every shipped file's sha256 and the checks'
results. Both take the revisions from `tools/onnx-export/revisions.sh`.

Tags are fully qualified (`localhost/docs-bridge-models:<tag>`): a bare name resolves
to `docker.io/library/` and is one pull away from being replaced. A tag is never
rebuilt in place — the build script refuses an existing tag.

The GPU tag lives in the EC2 host's Docker store only (no registry yet). Losing it costs
a ~10-minute rebuild that reproduces the same bytes (`tools/onnx-export/FINDINGS.md`
finding 5), checked against the manifest recorded for that tag when it was built.

## The CPU tags

`frozen-2026-09` was copied out of images that no longer get built, so the only way to
have it again is a saved copy (`podman save`): keep one as long as any collection was
embedded with it. New CPU installs use a `cpu-<yyyy-mm>` tag, built on any x86_64 host
without a GPU, from a clean checkout:

```bash
sudo tools/onnx-export/build-cpu-models.sh --tag cpu-2026-12 \
    --work /var/tmp/models-export
```

What it does and needs: `tools/onnx-export/README.md`. Whether the INT8 bytes come out
the same on a rebuild: `tools/onnx-export/FINDINGS.md` finding 9.

**A tag with different bge-m3 bytes cannot serve a collection embedded with another
one**: moving a collection to it means re-embedding. Compare the sha256s
(`tools/onnx-export/compare_models.py`); the same commit or revision is not proof.
