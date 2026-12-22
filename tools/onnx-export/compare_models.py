"""Compare models builds file by file, by sha256. Stdlib only (host python 3.9).

    python3 tools/onnx-export/compare_models.py A B [C ...]

Each argument is a docs-bridge-models.json, or a dir holding bge-*-onnx/ model dirs
(a build's run dir), whose files are hashed on disk. With a json among the
arguments, only the files the json(s) list are compared (a run dir also holds the
unshipped fp32 files); between dirs, every file is. A file absent from one side
counts as DIFFERENT.

Exit status: 0 all same, 1 any difference, 2 an argument could not be read.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def from_manifest(path: str) -> dict:
    with open(path) as fh:
        models = json.load(fh)["models"]
    return {f"{d}/{f}": v["sha256"] for d, m in models.items() for f, v in m["files"].items()}


def from_dir(path: str, only: set | None) -> dict:
    out = {}
    for d in sorted(glob.glob(os.path.join(glob.escape(path), "bge-*-onnx"))):
        for f in sorted(os.listdir(d)):
            p, name = os.path.join(d, f), f"{os.path.basename(d)}/{f}"
            if os.path.isfile(p) and (only is None or name in only):
                out[name] = sha256(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("builds", nargs="+", help="docs-bridge-models.json or run dir")
    args = ap.parse_args()
    if len(args.builds) < 2:
        ap.error("give at least two builds")

    sets: list = [None] * len(args.builds)
    try:
        for i, b in enumerate(args.builds):
            if not os.path.isdir(b):
                sets[i] = from_manifest(b)
        listed = {n for s in sets if s is not None for n in s} or None
        for i, b in enumerate(args.builds):
            if sets[i] is None:
                sets[i] = from_dir(b, listed)
            if not sets[i]:
                raise ValueError(f"no model files in {b}")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        print(f"compare_models.py: {type(e).__name__}: {e}", file=sys.stderr)
        return 2

    names = sorted({n for s in sets for n in s})
    width = max(len(n) for n in names)
    for i, b in enumerate(args.builds):
        print(f"[{i + 1}] {b}")
    differ = 0
    for n in names:
        got = [s.get(n) for s in sets]
        same = len(set(got)) == 1
        differ += not same
        shas = "  ".join(g[:12] if g else "-" * 12 for g in (got[:1] if same else got))
        print(f"{n:<{width}}  {'same' if same else 'DIFFERENT':<9}  {shas}")
    print(f"{differ} of {len(names)} files differ")
    return 1 if differ else 0


if __name__ == "__main__":
    raise SystemExit(main())
