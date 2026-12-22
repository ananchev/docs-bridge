# tools/bundle

A builder job's two steps: a local folder of PDFs becomes one collection on a fresh
host (no Nextcloud, no deployed stack), and the collection is exported as a bundle
other hosts restore.

| File | Role |
|---|---|
| `ingest-folder.sh` | Own Qdrant + network (`dbb-<subject>-qdrant`, `dbb-<subject>-net`, port on 127.0.0.1 only), worker config (CPU INT8 in-process, profile `text`, PDFs only), then [`../ingest/run-ingest.sh`](../ingest/run-ingest.sh), [`../ingest/verify-corpus.py`](../ingest/verify-corpus.py) and `ingest failures`. |
| `export-collection.py` | Snapshot, the subject's slice of the manifest, `export.json`. Stdlib only, Python 3.9. |

## From a fresh host

Needs: podman (or docker), python3, curl, git; an amd64 host, run as root (rootful
podman, SELinux enforcing is fine). Both images must be in local storage; nothing is
pulled by the scripts. The worker is the `runtime-cpu` target
([`../../images/ingest-worker/`](../../images/ingest-worker/)), built from a models
image ([`../../images/models/`](../../images/models/)).

```bash
git clone <this repo> docs-bridge && cd docs-bridge && git checkout <commit>

podman build -f images/ingest-worker/Dockerfile --target runtime-cpu \
    --build-arg MODELS_IMAGE=localhost/docs-bridge-models:<tag> \
    -t localhost/ingest-worker:<commit> .
QDRANT=docker.io/qdrant/qdrant@sha256:75eab8c4ba42096724fdcfde8b4de0b5713d529dde32f285a1f86fdcb2c9e50c   # v1.18.2
podman pull "$QDRANT"

tools/bundle/ingest-folder.sh --pdfs /srv/pdfs --subject mysubject \
    --collection mysubject --worker-image localhost/ingest-worker:<commit> \
    --qdrant-image "$QDRANT" --work /srv/work --description "What the corpus is"

python3 tools/bundle/export-collection.py --subject mysubject --collection mysubject \
    --manifest /srv/work/state/manifest.sqlite \
    --qdrant-url http://127.0.0.1:6343 --out /srv/work/export

tools/bundle/ingest-folder.sh --down --subject mysubject   # data stays
```

- `--work` holds `docs/`, `state/` (the manifest), `cache/`, `qdrant/`, `config/`,
  `logs/`. It is bound to one subject and collection; another pair is refused.
- The PDF folder is mounted read-only, not copied and not relabelled (the worker
  runs with `--security-opt label=disable`).
- Re-running resumes: unchanged files are skipped, changed ones re-ingested, and a
  PDF removed from the folder is removed from the collection.
- A document that cannot be ingested is listed at the end and the exit status stays
  0. A failed sync or verification exits non-zero.
- `--port` (default 6343) moves Qdrant's host port; `ENGINE=...` picks the engine.

## The export

`<collection>.snapshot`, `manifest.sqlite` (the subject's rows of every table, same
schema and indexes) and `export.json`, written last: a present `export.json` means a
complete export. An `--out` that already has one is refused without `--force`.

The export is refused unless the collection is green, Qdrant's `points_count` and an
exact count both equal the manifest's chunk total for the subject, no chunks are
staged and the collection has an embedder stamp. The snapshot Qdrant made is deleted
again, whether the export succeeds or not.

| `export.json` field | Content |
|---|---|
| `collection`, `subject` | what was exported |
| `exported_at`, `source_host` | when (UTC) and where |
| `qdrant_version` | restore into the same version |
| `points_count` | equals the manifest's chunk total |
| `vectors`, `sparse_vectors` | the collection's vector config |
| `snapshot_file`, `snapshot_sha256` | the snapshot and its checksum |
| `embedder`, `embedder_stamped_at` | the collection's embedder stamp |

`embedder` is the stamp as the worker that filled the collection wrote it. The
worker of this commit writes `model_id`, `revision`, `precision`, `files` (full
sha256 per model file), `provider`, `onnxruntime` and `tokenizers`. Exports of
collections built by older workers have a stamp of a different shape, so compare
stamps only between the same worker generation.

## Restore

On a Qdrant of `qdrant_version`, check the file against `snapshot_sha256`, then
upload it:

```bash
curl -sf -X POST \
    "http://127.0.0.1:6333/collections/<collection>/snapshots/upload?priority=snapshot&wait=true&checksum=<snapshot_sha256>" \
    -F "snapshot=@<collection>.snapshot"
```

Then check `points_count`, `vectors` and `sparse_vectors` of
`GET /collections/<collection>` against `export.json`. `manifest.sqlite` goes where
the restoring stack's `manifest_path` points.
