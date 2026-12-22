#!/usr/bin/env bash
# Build the CPU line's models image: export -> INT8 -> check on CPU -> image.
#
# Runs on any x86_64 host, NO GPU needed, with podman (rootful) or docker, from a
# clean docs-bridge checkout; HF and PyPI are reached through the host's egress.
# ENGINE=podman|docker overrides the choice (default: podman if present).
#
#   sudo tools/onnx-export/build-cpu-models.sh --tag cpu-2026-12 \
#       --work /var/tmp/models-export [--fixture FILE] [--no-cache]
#
# Produces localhost/docs-bridge-models:<tag> (images/models/cpu.Dockerfile). Every
# step fails the build:
#   1. the exporter image (images/models-export/), tagged with the checkout's commit;
#      --no-cache rebuilds it from nothing
#   2. bge-m3 and bge-reranker-v2-m3 at the commits in revisions.sh -> fp32, then
#      INT8 in a SEPARATE process (torch's copy of the model is then gone: peak RAM)
#   3. check_precision.py --device cpu on each -- a FAIL stops before the image. Texts:
#      check-fixture.json beside this script (chunks of this repo's docs, so a builder
#      needs no corpus), or --fixture
#   4. the image from exactly the shipped files, plus /opt/docs-bridge-models.json
#
# The two models run one after the other (about 7-10 GB of RAM each).
#
# --work holds the HF cache, the export dirs and the check results; it may be scratch:
# the image is the artifact. A new --work re-downloads ~4.5 GB.
#
# Shipped: INT8 only, for both models. The fp32 exports stay in --work:
# check_precision.py's reference, not served.
set -euo pipefail

# shellcheck source=revisions.sh
. "$(dirname "$0")/revisions.sh"

die() { echo "build-cpu-models.sh: $*" >&2; exit 1; }

TAG='' WORK='' FIXTURE='' NO_CACHE=''
while [ $# -gt 0 ]; do
    case "$1" in
        --tag) TAG="${2:?}"; shift 2 ;;
        --work) WORK="${2:?}"; shift 2 ;;
        --fixture) FIXTURE="${2:?}"; shift 2 ;;
        --no-cache) NO_CACHE=1; shift ;;
        *) die "unknown argument '$1' (--tag, --work, both required; --fixture, --no-cache)" ;;
    esac
done
[ -n "$TAG" ] || die "--tag is required (e.g. cpu-2026-12)"
[ -n "$WORK" ] || die "--work is required (a dir with ~15 GB free)"
[ -n "$FIXTURE" ] || FIXTURE="$(dirname "$0")/check-fixture.json"
[[ "$TAG" =~ ^cpu-[a-z0-9._-]+$ ]] || die "--tag '$TAG' is not a CPU models tag (cpu-<yyyy-mm>)"
[ -f "$FIXTURE" ] || die "no fixture at $FIXTURE"
FIXTURE="$(cd "$(dirname "$FIXTURE")" && pwd)/$(basename "$FIXTURE")"
[ "$(uname -m)" = x86_64 ] || die "x86_64 only (the exporter lock is linux/x86_64)"

if [ -z "${ENGINE:-}" ]; then
    if command -v podman >/dev/null 2>&1; then ENGINE=podman; else ENGINE=docker; fi
fi
case "$ENGINE" in
    podman|docker) ;;
    *) die "ENGINE='$ENGINE' (podman or docker)" ;;
esac
command -v "$ENGINE" >/dev/null 2>&1 || die "$ENGINE not found"
"$ENGINE" info >/dev/null 2>&1 || die "'$ENGINE info' failed -- is it running, and may this user use it?"

SRC="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$SRC"
STATUS=$(git status --porcelain) || die "git status failed in $SRC"
[ -z "$STATUS" ] || die "$SRC has uncommitted changes -- the image records the commit, so build from a clean checkout"
COMMIT=$(git rev-parse HEAD)
IMAGE="localhost/docs-bridge-models:$TAG"
EXPORTER="localhost/docs-bridge-models-export:${COMMIT:0:12}"
"$ENGINE" image inspect "$IMAGE" >/dev/null 2>&1 && die "$IMAGE already exists -- a tag names one build; pick a new one or remove it deliberately"

mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
RUN="$WORK/$TAG"
[ -e "$RUN" ] && die "$RUN exists -- remove it, or use a new --tag"
mkdir -p "$RUN" "$WORK/hf-cache"
cp "$FIXTURE" "$RUN/fixture.json"
exec > >(tee "$RUN/build.log") 2>&1
echo "== $IMAGE from $COMMIT with $ENGINE ($(date -u +%FT%TZ))"

echo "== 1/4 exporter image $EXPORTER"
"$ENGINE" build -q ${NO_CACHE:+--no-cache} -f images/models-export/Dockerfile -t "$EXPORTER" .

# podman on an SELinux host needs the mounts relabelled (:z). As the invoking user, so
# the work dir stays theirs (rootless podman: keep-id maps that uid into the container).
RO=ro RW=() USERNS=()
if [ "$ENGINE" = podman ]; then
    RO=ro,z
    RW=(:z)
    [ "$(id -u)" = 0 ] || USERNS=(--userns=keep-id)
fi
exporter() {
    "$ENGINE" run --rm ${USERNS[@]+"${USERNS[@]}"} --user "$(id -u):$(id -g)" -e HOME=/tmp \
        -v "$SRC:/src:$RO" -v "$WORK/hf-cache:/work/hf-cache${RW[0]-}" \
        -v "$RUN:/run-dir${RW[0]-}" \
        "$EXPORTER" "$@"
}

echo "== 2/4 exports"
# export_model <script> <revision> <dir>: fp32, then INT8 in its own process.
export_model() {
    exporter python "tools/onnx-export/$1" --revision "$2" --out "/run-dir/$3"
    exporter python "tools/onnx-export/$1" --revision "$2" --out "/run-dir/$3" --quantize-only
}
export_model export_bge_m3_onnx.py "$BGE_M3_REV" bge-m3-onnx
export_model export_bge_reranker_onnx.py "$RERANKER_REV" bge-reranker-onnx

echo "== 3/4 INT8 vs fp32 on CPU"
exporter python tools/onnx-export/check_precision.py --device cpu --kind embed \
    --model-dir /run-dir/bge-m3-onnx --fixture /run-dir/fixture.json --json /run-dir/check-embed.json
exporter python tools/onnx-export/check_precision.py --device cpu --kind rerank \
    --model-dir /run-dir/bge-reranker-onnx --fixture /run-dir/fixture.json --json /run-dir/check-rerank.json

echo "== 4/4 image $IMAGE"
CTX="$RUN/context"
mkdir -p "$CTX/bge-m3-onnx" "$CTX/bge-reranker-onnx"
for f in model.int8.onnx sparse_linear.npz tokenizer.json meta.json; do
    ln "$RUN/bge-m3-onnx/$f" "$CTX/bge-m3-onnx/$f"
done
for f in model.int8.onnx tokenizer.json meta.json; do
    ln "$RUN/bge-reranker-onnx/$f" "$CTX/bge-reranker-onnx/$f"
done
python3 - "$CTX" "$RUN" "$TAG" "$COMMIT" "$EXPORTER" <<'PY'
import hashlib, json, os, sys
ctx, run, tag, commit, exporter = sys.argv[1:]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return {"sha256": h.hexdigest(), "bytes": os.path.getsize(path)}


out = {"tag": tag, "docs_bridge_commit": commit, "exporter_image": exporter, "models": {}}
for d in ("bge-m3-onnx", "bge-reranker-onnx"):
    meta = json.load(open(os.path.join(run, d, "meta.json")))
    files = {}
    for f in sorted(os.listdir(os.path.join(ctx, d))):
        files[f] = digest(os.path.join(ctx, d, f))
        if f != "meta.json" and files[f] != meta["files"][f]:
            raise SystemExit(f"{d}/{f} differs from its meta.json record")
    out["models"][d] = {"model_id": meta["model_id"], "revision": meta["revision"],
                        "files": files, "toolchain": meta["exported_with"]}
for kind in ("embed", "rerank"):
    c = json.load(open(os.path.join(run, f"check-{kind}.json")))
    out[f"check_{kind}"] = {k: v for k, v in c.items() if k != "queries"}
with open(os.path.join(ctx, "docs-bridge-models.json"), "w") as fh:
    json.dump(out, fh, indent=2)
PY
# Readable by a non-root container user whatever this host's umask is (FINDINGS 3).
chmod 0755 "$CTX" "$CTX/bge-m3-onnx" "$CTX/bge-reranker-onnx"
chmod 0644 "$CTX"/*/* "$CTX/docs-bridge-models.json"
"$ENGINE" build -q -f "$SRC/images/models/cpu.Dockerfile" -t "$IMAGE" "$CTX"
"$ENGINE" image ls "$IMAGE"
echo "== done: $IMAGE   (record: $RUN)"
