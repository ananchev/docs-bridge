# notes/models

The reference record of every built `docs-bridge-models` tag, GPU (`gpu-<yyyy-mm>`)
and CPU (`cpu-<yyyy-mm>`): its `/opt/docs-bridge-models.json`, copied out of the image
when it was built. The images are in no registry, so this is what a rebuild is checked
against — same sha256 per file means the same model, and every collection embedded
with it stays valid (`tools/onnx-export/FINDINGS.md` finding 5 for GPU, finding 9 for
CPU). Compare with `tools/onnx-export/compare_models.py`.

One file per tag, `<tag>.json`, never edited after it is committed. Each holds the
tag, the docs-bridge commit and exporter image that built it, the HF revision, the
sha256 and size of every shipped file (CPU tags list `meta.json` too), and both
`check_precision.py` results.

Copy one out of an image (`podman` takes the same commands):

```bash
c=$(docker create localhost/docs-bridge-models:<tag> x)
docker cp $c:/opt/docs-bridge-models.json - | tar -xO > notes/models/<tag>.json
docker rm $c
```
