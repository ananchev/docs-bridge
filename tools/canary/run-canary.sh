#!/usr/bin/env bash
# run-canary.sh — end-to-end canary for a running docs-bridge deployment.
#
# Ingests docs-bridge-canary.pdf (invented facts, make_pdf.py) into a throwaway
# subject `canary` with the deployed worker image, asks questions.yaml through the
# real Searcher in the deployed server image (tools/eval/retrieval_ab.py `run`), and
# exits 0 only when every question hits and every control abstains. The `canary`
# collection is dropped on the way out, pass or fail; the live config and the live
# manifest are only ever read (the canary's manifest is a file in its work dir).
#
#     SERVER_IMAGE=... WORKER_IMAGE=... CANARY_PROFILE=... ./run-canary.sh ec2|macmini
#     SERVER_IMAGE=... WORKER_IMAGE=... CANARY_PROFILE=... ./run-canary.sh ec2|macmini --drop
#
# --drop only removes a `canary` collection left behind by a run that could not
# clean up (killed, host lost). Both images are REQUIRED: the canary tests what is
# deployed, so it is told which images those are (README.md, "Which images").
# CANARY_PROFILE is REQUIRED too: the live parse profile the canary PDF goes through.
# Run it from a checkout of this repo on the host; the container engine is driven
# through sudo (rootful on both targets). Results: ~/canary-logs/.
set -uo pipefail

TARGET="${1:-}"; MODE="${2:-run}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

# The canary's knobs (DESIGN.md 3). k: a question hits only in the top K; TOP_N:
# rerank candidates, fewer than the PDF's chunks (12 with the pinned Docling), so the
# first stage has to rank.
K=3
TOP_N=5

case "$TARGET" in
  ec2)      # bnl-docs-bridge inventory (dev): Docker, GPU worker + server
    ENGINE="sudo docker"
    NET="docs-bridge"
    LIVE_CONFIG="/etc/docs-bridge/config.yaml"
    WORKER_CACHE="/var/cache/docs-bridge/worker"
    WORKER_MEM="10g"
    GPU="--gpus all"
    RO=":ro"; RW=""
    ;;
  macmini)  # containers-at-home on vhost2: rootful podman, SELinux labels, CPU
    ENGINE="sudo podman"
    NET="docs-bridge-net"
    LIVE_CONFIG="/data/docker/docs-bridge/config/config.yaml"
    WORKER_CACHE="/data/docs-bridge-payload/cache"
    WORKER_MEM="7g"
    GPU=""
    RO=":ro,z"; RW=":z"
    ;;
  *) echo "usage: SERVER_IMAGE=... WORKER_IMAGE=... CANARY_PROFILE=... $0 ec2|macmini [--drop]" >&2; exit 2 ;;
esac
case "$MODE" in run|--drop) ;; *) echo "unknown option: $MODE (only --drop)" >&2; exit 2 ;; esac

: "${SERVER_IMAGE:?set SERVER_IMAGE to the deployed server image (README.md, Which images)}"
: "${WORKER_IMAGE:?set WORKER_IMAGE to the deployed worker image (README.md, Which images)}"
: "${CANARY_PROFILE:?set CANARY_PROFILE to the live parse profile the canary PDF goes through}"

say() { printf '\n== %s\n' "$*"; }
die() { printf '!! %s\n' "$*" >&2; exit 1; }

for f in "$HERE/docs-bridge-canary.pdf" "$HERE/questions.yaml" "$HERE/canary.py" \
         "$REPO/tools/eval/retrieval_ab.py"; do
  [ -f "$f" ] || die "missing $f"
done
sudo test -r "$LIVE_CONFIG" || die "live config $LIVE_CONFIG not readable"
sudo test -d "$WORKER_CACHE" || die "worker model cache $WORKER_CACHE missing"
for img in "$SERVER_IMAGE" "$WORKER_IMAGE"; do
  $ENGINE image inspect "$img" >/dev/null 2>&1 || die "image $img not found locally"
done
$ENGINE network inspect "$NET" >/dev/null 2>&1 || die "network $NET not found"

# --- the work dir: the canary's docs, config, manifest and result ---------------
# The subject dir is /canary/docs and the PDF sits at canary/<file>.pdf under it, so
# the doc_id (path relative to the subject dir) is canary/docs-bridge-canary.pdf --
# the `doc` of every question in questions.yaml.
W="$(mktemp -d /tmp/docs-bridge-canary.XXXXXX)" || die "mktemp failed"
chmod 755 "$W"
mkdir -p "$W/docs/canary"
cp "$HERE/docs-bridge-canary.pdf" "$W/docs/canary/"
cp "$HERE/questions.yaml" "$W/"
CFG_READY=0

# A container from the server image on the stack's network, with the work dir.
# No GPU unless asked (WITH_GPU="$GPU" in_server ...): absent, points and drop need
# Qdrant only, so a broken GPU runtime cannot stop the cleanup.
in_server() {  # args: what `python -` runs; stdin: the script
  $ENGINE run --rm -i --network "$NET" ${WITH_GPU:-} -v "$W:/canary$RW" \
    --entrypoint python "$SERVER_IMAGE" - "$@"
}

cleanup() {
  status=$?
  trap - EXIT
  if [ "$CFG_READY" = 1 ]; then
    say "cleanup: drop the canary collection"
    in_server drop --config /canary/config.yaml < "$HERE/canary.py" \
      || { echo "!! the drop FAILED: run $0 $TARGET --drop" >&2; status=1; }
  fi
  sudo rm -rf "$W"
  exit "$status"
}
trap cleanup EXIT

say "canary config from $LIVE_CONFIG"
$ENGINE run --rm -i --network none -v "$W:/canary$RW" \
  -v "$LIVE_CONFIG:/config/live.yaml$RO" \
  --entrypoint python "$SERVER_IMAGE" - config --live /config/live.yaml \
  --out /canary/config.yaml --dir /canary/docs --manifest /canary/manifest.sqlite \
  --top-n "$TOP_N" --rule "*=$CANARY_PROFILE" < "$HERE/canary.py" \
  || die "could not write the canary config"
CFG_READY=1

if [ "$MODE" = "--drop" ]; then
  exit 0                                       # cleanup() drops the collection
fi

say "no canary collection left from an earlier run"
CFG_READY=0                                    # not ours: never drop it unasked
in_server absent --config /canary/config.yaml < "$HERE/canary.py" || exit 1
CFG_READY=1

say "ingest with $WORKER_IMAGE"
start=$(date +%s)
$ENGINE run --rm --init --network "$NET" $GPU \
  --memory "$WORKER_MEM" --memory-swap "$WORKER_MEM" \
  -v "$W:/canary$RW" -v "$W/config.yaml:/config/config.yaml$RO" \
  -v "$WORKER_CACHE:/data/cache$RW" \
  "$WORKER_IMAGE" sync --subject canary || die "the ingest failed"
echo "   ingest took $(( $(date +%s) - start )) s"

say "the canary collection"
in_server points --config /canary/config.yaml < "$HERE/canary.py" || exit 1

say "questions through the Searcher in $SERVER_IMAGE"
WITH_GPU="$GPU" in_server run --config /canary/config.yaml --questions /canary/questions.yaml \
  --subject canary --k "$K" --label "canary-$TARGET" --out /canary/result.json \
  < "$REPO/tools/eval/retrieval_ab.py" || die "retrieval_ab.py run failed"

logdir="$HOME/canary-logs"; mkdir -p "$logdir"
log="$logdir/canary_$(date +%Y%m%dT%H%M%S%z).json"
cp "$W/result.json" "$log"
echo "   result: $log"

python3 "$HERE/canary.py" gate "$log"           # its exit status is the canary's
