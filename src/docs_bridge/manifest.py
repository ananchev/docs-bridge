"""SQLite manifest + staging.

Two roles (design §8):
  1. `docs`  - the persistent manifest: one row per document, carrying the
     content_hash that drives hash-delta change detection across runs.
  2. `staged_chunks` - scratch space written by the parse pass and drained by the
     embed pass. Staging to disk is what keeps Docling and BGE-M3 from being
     co-resident: the parser is fully released before the embedder loads.

Shrink-safety (a doc losing chunks on edit) is handled at upsert time by deleting
all of a doc's Qdrant points by `doc_id` filter before re-inserting, so we do not
need to track the per-chunk id set here.

Every key is SUBJECT-QUALIFIED: a doc_id is only a path relative to its subject dir,
so two subjects with the same layout (Teamcenter 2512 and 2606) produce the same
doc_ids. With doc_id alone as the key (the schema before 2026-10) such subjects
silently overwrote each other's rows and re-embedded every night. A third table,
`collections`, stamps each collection with the embedder that filled it, so a later
embedder change can never mix two models' vectors in one collection unnoticed.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timezone

from .config import LEGACY_PARSE_KEY
from .models import Chunk, DocState, PageStats

_SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (
    subject      TEXT NOT NULL,
    doc_id       TEXT NOT NULL,
    source_path  TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    last_updated TEXT NOT NULL,
    chunk_count  INTEGER NOT NULL DEFAULT 0,
    parse_key    TEXT,            -- ParseProfile.key; NULL = before profiles (LEGACY)
    PRIMARY KEY (subject, doc_id)
);

CREATE TABLE IF NOT EXISTS staged_chunks (
    subject      TEXT NOT NULL,
    chunk_id     TEXT NOT NULL,
    doc_id       TEXT NOT NULL,
    source_path  TEXT NOT NULL,
    chunk_index  INTEGER NOT NULL,
    section_path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    last_updated TEXT NOT NULL,
    text         TEXT NOT NULL,
    PRIMARY KEY (subject, chunk_id)
);

CREATE TABLE IF NOT EXISTS doc_stats (
    subject              TEXT NOT NULL,
    doc_id               TEXT NOT NULL,
    pages                INTEGER NOT NULL,
    pages_without_text   INTEGER NOT NULL,
    chars_per_page_median REAL NOT NULL,
    picture_cover        REAL NOT NULL,
    profile              TEXT NOT NULL,      -- the parse profile it was parsed with
    recorded_at          TEXT NOT NULL,
    PRIMARY KEY (subject, doc_id)
);

CREATE TABLE IF NOT EXISTS doc_failures (
    subject      TEXT NOT NULL,
    doc_id       TEXT NOT NULL,
    reason       TEXT NOT NULL,   -- models.FAILURE_REASONS
    detail       TEXT NOT NULL,   -- the suffix, the rules, or the exception
    first_seen   TEXT NOT NULL,   -- the first run that failed on it (in a row)
    last_seen    TEXT NOT NULL,   -- the latest run, which failed on it again
    PRIMARY KEY (subject, doc_id)
);

CREATE TABLE IF NOT EXISTS collections (
    collection   TEXT PRIMARY KEY,
    subject      TEXT NOT NULL,
    embedder     TEXT NOT NULL,   -- JSON fingerprint, see OnnxEmbedder.fingerprint
    stamped_at   TEXT NOT NULL
);
"""


class LegacyManifestError(RuntimeError):
    """The file has the pre-2026-10 schema (doc_id alone as the key)."""


class EmbedderMismatchError(RuntimeError):
    """A collection is about to receive vectors from a different embedder."""


class Manifest:
    def __init__(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self._refuse_legacy(path)
        self.db.executescript(_SCHEMA)
        self._add_parse_key()
        self.db.commit()

    def _add_parse_key(self) -> None:
        """docs.parse_key arrived with parse profiles (2026-12). Added in place, unlike
        the legacy key change: a nullable column the older worker never reads or
        writes, and NULL means what those rows were parsed with (LEGACY_PARSE_KEY)."""
        cols = [r["name"] for r in self.db.execute("PRAGMA table_info(docs)")]
        if "parse_key" not in cols:
            self.db.execute("ALTER TABLE docs ADD COLUMN parse_key TEXT")

    def _refuse_legacy(self, path: str) -> None:
        """Fail loudly on an old-schema file instead of migrating it in place. The
        Mac mini rebuild ingests into a NEW manifest + new collections, and the old
        stack keeps reading the old file — touching it would break the rollback."""
        pk = [r["name"] for r in self.db.execute("PRAGMA table_info(docs)") if r["pk"]]
        if pk == ["doc_id"]:
            self.db.close()
            raise LegacyManifestError(
                f"{path} is a legacy manifest (docs keyed by doc_id alone). Point "
                f"manifest_path at a new file; this one belongs to the old stack."
            )

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "Manifest":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # --- manifest (persistent) -------------------------------------------------

    def docs_for_subject(self, subject: str) -> dict[str, DocState]:
        rows = self.db.execute(
            "SELECT doc_id, subject, source_path, content_hash, last_updated, "
            "chunk_count, parse_key FROM docs WHERE subject = ?",
            (subject,),
        ).fetchall()
        return {
            r["doc_id"]: DocState(
                doc_id=r["doc_id"],
                subject=r["subject"],
                source_path=r["source_path"],
                content_hash=r["content_hash"],
                last_updated=r["last_updated"],
                chunk_count=r["chunk_count"],
                parse_key=r["parse_key"] or LEGACY_PARSE_KEY,
            )
            for r in rows
        }

    def upsert_doc(self, doc: DocState) -> None:
        self.db.execute(
            "INSERT INTO docs (doc_id, subject, source_path, content_hash, "
            "last_updated, chunk_count, parse_key) VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(subject, doc_id) DO UPDATE SET "
            "source_path=excluded.source_path, content_hash=excluded.content_hash, "
            "last_updated=excluded.last_updated, chunk_count=excluded.chunk_count, "
            "parse_key=excluded.parse_key",
            (
                doc.doc_id,
                doc.subject,
                doc.source_path,
                doc.content_hash,
                doc.last_updated,
                doc.chunk_count,
                doc.parse_key,
            ),
        )
        self.db.commit()

    def delete_doc(self, subject: str, doc_id: str) -> None:
        for table in ("docs", "doc_stats"):
            self.db.execute(
                f"DELETE FROM {table} WHERE subject = ? AND doc_id = ?", (subject, doc_id)
            )
        self.db.commit()

    def record_page_stats(self, subject: str, doc_id: str, st: PageStats | None,
                          profile: str) -> None:
        """A PDF's page stats (Parser.last_stats); None (not a PDF) clears the row."""
        if st is None:
            self.db.execute("DELETE FROM doc_stats WHERE subject = ? AND doc_id = ?",
                            (subject, doc_id))
        else:
            self.db.execute(
                "INSERT OR REPLACE INTO doc_stats (subject, doc_id, pages, "
                "pages_without_text, chars_per_page_median, picture_cover, profile, "
                "recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (subject, doc_id, st.pages, st.pages_without_text,
                 st.chars_per_page_median, st.picture_cover, profile,
                 datetime.now(timezone.utc).isoformat()),
            )
        self.db.commit()

    # --- per-document failures (persistent) -------------------------------------

    def record_failures(self, subject: str,
                        failed: dict[str, tuple[str, str]]) -> None:
        """Replace the subject's failures with this run's: a document that now
        ingests, or is gone, drops out; one that fails again keeps its first_seen.
        Every run re-checks every failed document (none is in `docs` in its failed
        state), so the table is always the latest run's view."""
        now = datetime.now(timezone.utc).isoformat()
        # Row by row, not one `NOT IN (?, ...)`: a subject can fail more documents
        # than SQLite takes variables in one statement (32766).
        gone = [(subject, r["doc_id"]) for r in self.db.execute(
            "SELECT doc_id FROM doc_failures WHERE subject = ?", (subject,))
            if r["doc_id"] not in failed]
        self.db.executemany(
            "DELETE FROM doc_failures WHERE subject = ? AND doc_id = ?", gone)
        for doc_id, (reason, detail) in failed.items():
            self.db.execute(
                "INSERT INTO doc_failures (subject, doc_id, reason, detail, first_seen, "
                "last_seen) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(subject, doc_id) DO "
                "UPDATE SET reason=excluded.reason, detail=excluded.detail, "
                "last_seen=excluded.last_seen",
                (subject, doc_id, reason, detail, now, now))
        self.db.commit()

    def failures(self, subject: str | None = None) -> list[sqlite3.Row]:
        """doc_failures rows, of one subject or all, by subject and doc_id."""
        where, args = ("WHERE subject = ?", (subject,)) if subject else ("", ())
        return self.db.execute(
            f"SELECT subject, doc_id, reason, detail, first_seen, last_seen "
            f"FROM doc_failures {where} ORDER BY subject, doc_id", args).fetchall()

    # --- embedder stamp (persistent) --------------------------------------------

    def stamp_collection(
        self, collection: str, subject: str, fingerprint: dict
    ) -> None:
        """Record which embedder fills `collection` on first use; afterwards refuse
        a different one. Exact match: any change (model bytes, onnxruntime or
        tokenizers version, int8 flag) means a deliberate re-embed into a NEW
        collection, never a silent mix — the drift Phase A step 4 measured."""
        want = json.dumps(fingerprint, sort_keys=True)
        row = self.db.execute(
            "SELECT subject, embedder FROM collections WHERE collection = ?",
            (collection,),
        ).fetchone()
        if row is None:
            self.db.execute(
                "INSERT INTO collections (collection, subject, embedder, stamped_at) "
                "VALUES (?, ?, ?, ?)",
                (collection, subject, want,
                 datetime.now(timezone.utc).isoformat(timespec="seconds")),
            )
            self.db.commit()
            return
        if row["embedder"] != want:
            raise EmbedderMismatchError(
                f"collection {collection!r} was filled by embedder {row['embedder']}; "
                f"this worker runs {want}. Re-embed into a new collection instead."
            )

    def collection_stamp(self, collection: str) -> dict | None:
        row = self.db.execute(
            "SELECT embedder FROM collections WHERE collection = ?", (collection,)
        ).fetchone()
        return json.loads(row["embedder"]) if row else None

    # --- staging (scratch, per run) -------------------------------------------

    def clear_staged(self, subject: str) -> None:
        self.db.execute("DELETE FROM staged_chunks WHERE subject = ?", (subject,))
        self.db.commit()

    def stage_chunks(self, chunks: list[Chunk]) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO staged_chunks (chunk_id, doc_id, subject, "
            "source_path, chunk_index, section_path, content_hash, last_updated, "
            "text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    c.chunk_id,
                    c.doc_id,
                    c.subject,
                    c.source_path,
                    c.chunk_index,
                    c.section_path,
                    c.content_hash,
                    c.last_updated,
                    c.text,
                )
                for c in chunks
            ],
        )
        self.db.commit()

    def count_staged(self, subject: str) -> int:
        row = self.db.execute(
            "SELECT COUNT(*) AS n FROM staged_chunks WHERE subject = ?", (subject,)
        ).fetchone()
        return int(row["n"])

    def staged_doc_ids(self, subject: str) -> list[str]:
        return [r["doc_id"] for r in self.db.execute(
            "SELECT DISTINCT doc_id FROM staged_chunks WHERE subject = ? ORDER BY doc_id",
            (subject,),
        )]

    def iter_staged_batches(
        self, subject: str, batch_size: int
    ) -> Iterator[list[Chunk]]:
        """Yield staged chunks in batches, ordered so a doc's chunks stay together."""
        cur = self.db.execute(
            "SELECT * FROM staged_chunks WHERE subject = ? "
            "ORDER BY doc_id, chunk_index",
            (subject,),
        )
        batch: list[Chunk] = []
        for r in cur:
            batch.append(
                Chunk(
                    doc_id=r["doc_id"],
                    subject=r["subject"],
                    source_path=r["source_path"],
                    chunk_index=r["chunk_index"],
                    text=r["text"],
                    section_path=r["section_path"],
                    content_hash=r["content_hash"],
                    last_updated=r["last_updated"],
                )
            )
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
