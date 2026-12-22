#!/usr/bin/env python3
"""export-collection.py — one collection as a bundle another host can restore.

Writes to --out:
    <collection>.snapshot   the Qdrant collection snapshot
    manifest.sqlite         the subject's rows of the manifest, same schema
    export.json             what a restore is checked against (README.md)

Refuses unless the collection is green, Qdrant holds exactly the manifest's chunks
for the subject, nothing is staged and the collection has an embedder stamp.
export.json is written last: if it is there, the export is complete.

Stdlib only, Python 3.9. The source manifest is opened read-only.

    ./export-collection.py --subject mysubject --collection mysubject \\
        --manifest /srv/work/state/manifest.sqlite \\
        --qdrant-url http://127.0.0.1:6343 --out /srv/work/export
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import signal
import sqlite3
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

# Seconds without progress on a request: a snapshot of a large collection is
# created (wait=true) before Qdrant answers at all.
API_TIMEOUT = 120
SNAPSHOT_TIMEOUT = 1800
CHUNK = 1 << 20


class ExportError(RuntimeError):
    pass


def api(url: str, method: str = "GET", body: dict | None = None,
        timeout: int = API_TIMEOUT) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except (OSError, ValueError) as e:      # URLError, HTTPError, timeout, bad JSON
        raise ExportError(f"Qdrant {method} {url}: {e}") from e


def check_counts(base: str, collection: str, chunks: int) -> dict:
    """The collection's info, once it is green and holds exactly `chunks` points."""
    info = api(f"{base}/collections/{collection}")["result"]
    if info["status"] != "green":
        raise ExportError(f"collection {collection} is {info['status']}, not green -- "
                          f"an ingest or optimisation may be running; try later")
    exact = api(f"{base}/collections/{collection}/points/count", "POST",
                {"exact": True})["result"]["count"]
    for what, got in (("points_count", info["points_count"]), ("exact count", exact)):
        if got != chunks:
            raise ExportError(f"Qdrant {what} is {got}, the manifest records {chunks} "
                              f"chunks: not exporting (tools/ingest/verify-corpus.py)")
    return info


def slice_manifest(src: str, dst: str, subject: str) -> dict:
    """The subject's rows of every manifest table into `dst`, read in one
    transaction. Returns {table: rows}."""
    if not os.path.isfile(src):
        raise ExportError(f"manifest {src} not found")
    db = sqlite3.connect(Path(dst).resolve().as_uri(), uri=True, timeout=30,
                         isolation_level=None)
    try:
        db.execute("ATTACH DATABASE ? AS src", (Path(src).resolve().as_uri() + "?mode=ro",))
        db.execute("BEGIN")
        schema = db.execute(
            "SELECT type, name, sql FROM src.sqlite_master WHERE sql IS NOT NULL "
            "AND type IN ('table', 'index') AND name NOT LIKE 'sqlite_%' "
            "ORDER BY type DESC, name").fetchall()         # tables before indexes
        counts = {}
        for kind, name, ddl in schema:
            db.execute(ddl)
            if kind != "table":
                continue
            cols = [r[1] for r in db.execute(f'PRAGMA src.table_info("{name}")')]
            if "subject" not in cols:
                raise ExportError(f"manifest table {name} has no subject column -- the "
                                  f"schema changed, update this script")
            counts[name] = db.execute(
                f'INSERT INTO main."{name}" SELECT * FROM src."{name}" WHERE subject = ?',
                (subject,)).rowcount
        db.execute("COMMIT")
        return counts
    except sqlite3.Error as e:
        raise ExportError(f"manifest {src}: {e}") from e
    finally:
        db.close()


def check_slice(path: str, subject: str, collection: str):
    """(chunks, embedder stamp, stamped_at) of the sliced manifest, or refuse."""
    db = sqlite3.connect(path)
    try:
        docs, chunks = db.execute(
            "SELECT COUNT(*), COALESCE(SUM(chunk_count), 0) FROM docs "
            "WHERE subject = ?", (subject,)).fetchone()
        if not chunks:
            raise ExportError(f"the manifest has {docs} document(s) and no chunks for "
                              f"subject {subject}: nothing to export")
        staged = db.execute("SELECT COUNT(*) FROM staged_chunks WHERE subject = ?",
                            (subject,)).fetchone()[0]
        if staged:
            raise ExportError(f"{staged} staged chunks left for subject {subject}: an "
                              f"ingest is running or was interrupted; re-run it first")
        stamp = db.execute(
            "SELECT embedder, stamped_at FROM collections "
            "WHERE collection = ? AND subject = ?", (collection, subject)).fetchone()
        if not stamp:
            raise ExportError(f"no embedder stamp for collection {collection} of "
                              f"subject {subject} in the manifest")
        return chunks, json.loads(stamp[0]), stamp[1]
    except sqlite3.Error as e:
        raise ExportError(f"manifest slice: {e}") from e
    finally:
        db.close()


def download(url: str, dst: str) -> str:
    """Stream `url` into `dst`; returns its sha256."""
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=API_TIMEOUT) as resp, open(dst, "wb") as fh:
            while True:
                block = resp.read(CHUNK)
                if not block:
                    break
                digest.update(block)
                fh.write(block)
            fh.flush()
            os.fsync(fh.fileno())
    except OSError as e:
        raise ExportError(f"snapshot download {url}: {e}") from e
    return digest.hexdigest()


def fetch_snapshot(base: str, collection: str, dst: str, chunks: int) -> str:
    """Create a snapshot, download and check it, and delete Qdrant's copy however
    that ends. Returns the sha256."""
    url = f"{base}/collections/{collection}/snapshots"
    try:
        snap = api(f"{url}?wait=true", "POST", timeout=SNAPSHOT_TIMEOUT)["result"]
    except ExportError as e:
        raise ExportError(f"{e} (look for a leftover snapshot: GET {url})") from e
    one = f"{url}/{urllib.parse.quote(snap['name'])}"
    try:
        if not snap.get("checksum"):
            raise ExportError("Qdrant gave no checksum for the snapshot")
        got = download(one, dst)
        if got != snap["checksum"]:
            raise ExportError(f"snapshot checksum mismatch: Qdrant said "
                              f"{snap['checksum']}, the download is {got}")
        check_counts(base, collection, chunks)      # nothing wrote meanwhile
        return got
    finally:
        try:
            api(f"{one}?wait=true", "DELETE")
        except ExportError as e:
            print(f"WARNING: delete snapshot {snap['name']} by hand: {e}", file=sys.stderr)


def export(args: argparse.Namespace) -> dict:
    out = Path(args.out)
    record = out / "export.json"
    if record.exists() and not args.force:
        raise ExportError(f"{record} exists: {out} holds an export (--force replaces it)")
    out.mkdir(parents=True, exist_ok=True)

    base = args.qdrant_url.rstrip("/")
    collection = urllib.parse.quote(args.collection, safe="")
    snapshot_file = f"{args.collection}.snapshot"
    if os.path.basename(snapshot_file) != snapshot_file:
        raise ExportError(f"collection name {args.collection!r} is not a file name")

    with tempfile.TemporaryDirectory(prefix=".tmp-", dir=out) as tmp:
        t_manifest, t_snapshot, t_record = (
            os.path.join(tmp, n) for n in ("manifest.sqlite", snapshot_file, "export.json"))
        counts = slice_manifest(args.manifest, t_manifest, args.subject)
        chunks, embedder, stamped_at = check_slice(t_manifest, args.subject, args.collection)
        version = api(f"{base}/")["version"]
        info = check_counts(base, collection, chunks)
        sha = fetch_snapshot(base, collection, t_snapshot, chunks)
        rec = {
            "collection": args.collection,
            "subject": args.subject,
            "exported_at": datetime.datetime.now(datetime.timezone.utc)
                           .isoformat(timespec="seconds"),
            "source_host": os.uname().nodename,
            "qdrant_version": version,
            "points_count": info["points_count"],
            "vectors": info["config"]["params"]["vectors"],
            "sparse_vectors": info["config"]["params"].get("sparse_vectors", {}),
            "snapshot_file": snapshot_file,
            "snapshot_sha256": sha,
            "embedder": embedder,
            "embedder_stamped_at": stamped_at,
        }
        with open(t_record, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=2)
            fh.write("\n")
        # Everything checked; only now touch what the dir already holds.
        if record.exists():
            record.unlink()
        os.replace(t_snapshot, out / snapshot_file)
        os.replace(t_manifest, out / "manifest.sqlite")
        os.replace(t_record, record)        # last: its presence means complete

    print("manifest rows: " + ", ".join(f"{t}: {n}" for t, n in sorted(counts.items())))
    return rec


def _terminate(signum, _frame):
    raise ExportError(f"stopped by signal {signum}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export one collection as a bundle.")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--collection", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--qdrant-url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true",
                    help="replace an export already in --out")
    args = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, _terminate)       # so the snapshot is deleted
    signal.signal(signal.SIGHUP, _terminate)
    try:
        rec = export(args)
    except KeyboardInterrupt:
        print("export-collection: FAILED: interrupted", file=sys.stderr)
        return 1
    except Exception as e:                          # one clear line, whatever it is
        what = str(e) if isinstance(e, ExportError) else f"{type(e).__name__}: {e}"
        print("export-collection: FAILED: " + " ".join(what.split()), file=sys.stderr)
        return 1
    print(json.dumps(rec, indent=2))
    print(f"done: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
