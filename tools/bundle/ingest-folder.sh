#!/usr/bin/env bash
# ingest-folder.sh — a local folder of PDFs into one subject / collection, on a
# fresh host: its own Qdrant, no Nextcloud, no deployed stack. README.md.
#
#     ./ingest-folder.sh --pdfs DIR --subject NAME --collection NAME \
#         --worker-image REF --qdrant-image REF --work DIR \
#         [--description TEXT] [--port 6343]
#     ./ingest-folder.sh --down --subject NAME    # stop + remove Qdrant; data stays
#
# Re-running resumes (sync is hash-delta) on the running Qdrant. The PDF folder is
# mounted read-only, never copied or relabelled. Qdrant is left running for
# export-collection.py. ENGINE overrides the engine (default: podman, else docker;
# no sudo -- run as root for rootful podman).
#
# Exit status: non-zero when the sync or the verification fails. Single documents
# that could not be ingested are listed, and do not fail the run.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
INGEST="$HERE/../ingest"

die() { echo "ingest-folder: $*" >&2; exit 2; }
say() { printf '\n== %s\n' "$*"; }
usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; }

PDFS="" SUBJECT="" COLLECTION="" WORKER_IMAGE="" QDRANT_IMAGE="" WORK=""
DESCRIPTION="" PORT=6343 DOWN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --down) DOWN=1; shift; continue ;;
    -h|--help) usage; exit 0 ;;
    --pdfs|--subject|--collection|--worker-image|--qdrant-image|--work|--description|--port)
      [ $# -ge 2 ] || die "$1 needs a value" ;;
    *) die "unknown argument: $1 (--help)" ;;
  esac
  case "$1" in
    --pdfs) PDFS="$2" ;;
    --subject) SUBJECT="$2" ;;
    --collection) COLLECTION="$2" ;;
    --worker-image) WORKER_IMAGE="$2" ;;
    --qdrant-image) QDRANT_IMAGE="$2" ;;
    --work) WORK="$2" ;;
    --description) DESCRIPTION="$2" ;;
    --port) PORT="$2" ;;
  esac
  shift 2
done

name_ok() { [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; }
[ -n "$SUBJECT" ] || die "--subject is required"
name_ok "$SUBJECT" || die "--subject $SUBJECT: letters, digits, _ . - only"
QNAME="dbb-$SUBJECT-qdrant"
NET="dbb-$SUBJECT-net"

if [ -z "${ENGINE:-}" ]; then
  if command -v podman >/dev/null; then ENGINE=podman
  elif command -v docker >/dev/null; then ENGINE=docker
  else die "neither podman nor docker found (ENGINE=... to name one)"; fi
fi
read -ra engine <<<"$ENGINE"

has_container() { "${engine[@]}" container inspect "$QNAME" >/dev/null 2>&1; }
has_network() { "${engine[@]}" network inspect "$NET" >/dev/null 2>&1; }

if [ "$DOWN" = 1 ]; then
  if has_container; then
    "${engine[@]}" rm -f "$QNAME" >/dev/null || die "could not remove container $QNAME"
    echo "removed container $QNAME"
  fi
  if has_network; then
    "${engine[@]}" network rm "$NET" >/dev/null || die "could not remove network $NET"
    echo "removed network $NET"
  fi
  echo "down: $SUBJECT (the work dir is untouched)"
  exit 0
fi

# --- refusals, before anything is created ----------------------------------------
[ -n "$PDFS" ] || die "--pdfs is required"
[ -n "$COLLECTION" ] || die "--collection is required"
[ -n "$WORKER_IMAGE" ] || die "--worker-image is required"
[ -n "$QDRANT_IMAGE" ] || die "--qdrant-image is required"
[ -n "$WORK" ] || die "--work is required"
name_ok "$COLLECTION" || die "--collection $COLLECTION: letters, digits, _ . - only"
[[ "$PORT" =~ ^[0-9]+$ ]] || die "--port $PORT: a number"
for c in curl python3; do command -v "$c" >/dev/null || die "$c not found"; done

[ -d "$PDFS" ] || die "--pdfs $PDFS is not a directory"
PDFS="$(cd "$PDFS" && pwd -P)"
WORK="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$WORK")"
case "$PDFS$WORK" in *:*) die "paths with ':' cannot be mounted: $PDFS, $WORK" ;; esac
case "$PDFS/" in "$WORK"/*) die "the PDF folder must not be inside the work dir" ;; esac
case "$WORK/" in "$PDFS"/*) die "the work dir must not be inside the PDF folder" ;; esac
n_pdfs=$(find "$PDFS" -type f -iname '*.pdf' | wc -l)
n_pdfs=$((n_pdfs))
[ "$n_pdfs" -gt 0 ] || die "no PDFs found under $PDFS"

CONFIG="$WORK/config/config.yaml"
if [ -e "$CONFIG" ]; then
  have_s=$(sed -n 's/^# bundle-subject: //p' "$CONFIG")
  have_c=$(sed -n 's/^# bundle-collection: //p' "$CONFIG")
  [ "$have_s" = "$SUBJECT" ] && [ "$have_c" = "$COLLECTION" ] \
    || die "work dir $WORK belongs to subject '$have_s' / collection '$have_c', not '$SUBJECT' / '$COLLECTION'"
fi
for img in "$WORKER_IMAGE" "$QDRANT_IMAGE"; do
  "${engine[@]}" image inspect "$img" >/dev/null 2>&1 \
    || die "image $img not found locally (pull or load it first)"
done
if has_container; then
  mounted=$("${engine[@]}" inspect -f '{{range .Mounts}}{{if eq .Destination "/qdrant/storage"}}{{.Source}}{{end}}{{end}}' "$QNAME")
  [ "$mounted" = "$WORK/qdrant" ] \
    || die "container $QNAME stores in '$mounted', not $WORK/qdrant: --down --subject $SUBJECT first"
  run_id=$("${engine[@]}" inspect -f '{{.Image}}' "$QNAME")
  want_id=$("${engine[@]}" image inspect -f '{{.Id}}' "$QDRANT_IMAGE")
  [ "${run_id#sha256:}" = "${want_id#sha256:}" ] \
    || die "container $QNAME runs another image than $QDRANT_IMAGE: --down --subject $SUBJECT first"
fi

# --- work dir + worker config ----------------------------------------------------
mkdir -p "$WORK/docs/$SUBJECT" "$WORK/state" "$WORK/cache" "$WORK/qdrant" "$WORK/config"
if command -v flock >/dev/null; then
  exec 9>"$WORK/.lock"
  flock -n 9 || die "another run is using $WORK"
fi

q() { python3 -c 'import json,sys; print(json.dumps(sys.argv[1], ensure_ascii=False))' "$1"; }
cat > "$CONFIG.tmp" <<CFG
# Written by tools/bundle/ingest-folder.sh on every run; do not edit.
# bundle-subject: $SUBJECT
# bundle-collection: $COLLECTION
embedding_model: BAAI/bge-m3
embedding_dim: 1024
embed:
  mode: local
  device: cpu
  precision: int8
  model_dir: /opt/bge-m3-onnx
chunk:
  target_tokens: 400
  overlap: 60
  strategy: structure_aware
parse:
  device: cpu
  table_structure: true
parse_profiles:
  text: { ocr: false, picture_text: false }
qdrant:
  host: qdrant
  port: 6333
  on_disk_vectors: true
  quantization: scalar
ingest:
  batch_size: 64
  two_pass: true
manifest_path: /data/state/manifest.sqlite
include: ["*.[Pp][Dd][Ff]"]
# The worker reads neither section below; the shared loader requires both.
rerank:
  enabled: false
  device: cpu
  precision: int8
  bucket: 0
  concurrency: 1
server:
  search_timeout_s: 30
subjects:
  - name: $(q "$SUBJECT")
    dir: $(q "/data/docs/$SUBJECT")
    collection: $(q "$COLLECTION")
    description: $(q "$DESCRIPTION")
    parse: [{ match: "*", profile: text }]
CFG
mv "$CONFIG.tmp" "$CONFIG"

# --- Qdrant ----------------------------------------------------------------------
say "Qdrant $QNAME on 127.0.0.1:$PORT"
# 9>&-: the container's monitor process outlives this script; holding the lock's
# descriptor it would keep the work dir locked, and refuse every re-run.
has_network || "${engine[@]}" network create "$NET" >/dev/null || die "could not create network $NET"
if has_container; then
  "${engine[@]}" start "$QNAME" >/dev/null 9>&- || die "could not start $QNAME"
  echo "reusing the existing container"
  bound=$("${engine[@]}" port "$QNAME" 6333/tcp)
  [ "$bound" = "127.0.0.1:$PORT" ] \
    || die "$QNAME is published on '$bound', not 127.0.0.1:$PORT: pass its --port, or --down first"
else
  "${engine[@]}" run -d --pull=never --name "$QNAME" --network "$NET" \
    --network-alias qdrant -p "127.0.0.1:$PORT:6333" \
    -v "$WORK/qdrant:/qdrant/storage:z" "$QDRANT_IMAGE" >/dev/null 9>&- \
    || die "could not start Qdrant"
fi
QURL="http://127.0.0.1:$PORT"
i=0
until curl -sf -m 5 "$QURL/readyz" >/dev/null; do
  i=$((i + 1))
  [ "$i" -lt "${READY_TRIES:-120}" ] || die "Qdrant not ready ($ENGINE logs $QNAME)"
  sleep 1
done

# --- sync, failures, verification ------------------------------------------------
say "ingest: $n_pdfs PDF(s) from $PDFS"
sync_status=0
# label=disable: the worker reads the PDF folder under its own SELinux label, so
# the folder is not relabelled.
ENGINE="$ENGINE" DATA_ROOT="$WORK" CONFIG="$CONFIG" NET="$NET" LOG_DIR="$WORK/logs" \
  IMAGE="$WORKER_IMAGE" "$INGEST/run-ingest.sh" "$SUBJECT" --pull=never \
  --security-opt label=disable -v "$PDFS:/data/docs/$SUBJECT:ro" || sync_status=$?

verify_status=0
if [ "$sync_status" = 0 ]; then
  say "verify: manifest against Qdrant"
  python3 "$INGEST/verify-corpus.py" --subject "$SUBJECT" --collection "$COLLECTION" \
    --manifest "$WORK/state/manifest.sqlite" --qdrant "$QURL" || verify_status=$?
fi

say "documents that could not be ingested"
failures_status=0
failed=$("${engine[@]}" run --rm --pull=never --network "$NET" \
  -v "$WORK/state:/data/state:z" -v "$CONFIG:/config/config.yaml:ro,z" \
  "$WORKER_IMAGE" failures --subject "$SUBJECT") || failures_status=$?
if [ "$failures_status" != 0 ]; then
  echo "could not list them (exit $failures_status)"
elif [ -n "$failed" ]; then
  printf '%s\n' "$failed"
  echo "!! $(printf '%s\n' "$failed" | wc -l) document(s) NOT in the collection"
else
  echo "none"
fi

[ "$sync_status" = 0 ] || { echo "ingest-folder: the sync FAILED (exit $sync_status)" >&2; exit "$sync_status"; }
[ "$verify_status" = 0 ] || { echo "ingest-folder: verification FAILED (exit $verify_status)" >&2; exit "$verify_status"; }
[ "$failures_status" = 0 ] || { echo "ingest-folder: 'ingest failures' FAILED" >&2; exit 1; }

# The exporter refuses a collection that is still optimising.
i=0
until curl -sf -m 10 "$QURL/collections/$COLLECTION" | grep -q '"status": *"green"'; do
  i=$((i + 1))
  [ "$i" -lt "${GREEN_TRIES:-600}" ] || { echo "ingest-folder: collection $COLLECTION not green" >&2; exit 1; }
  sleep 1
done

say "done -- Qdrant is left running. Export:"
printf 'python3 %q --subject %q --collection %q --manifest %q --qdrant-url %q --out %q\n' \
  "$HERE/export-collection.py" "$SUBJECT" "$COLLECTION" \
  "$WORK/state/manifest.sqlite" "$QURL" "$WORK/export"
echo "then: $(printf '%q' "$HERE/ingest-folder.sh") --down --subject $SUBJECT"
