"""Plain data structures shared across the two passes.

These mirror the metadata contract in design §8: every chunk carries
doc_id, source_path, subject, section_path, content_hash, last_updated.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Subject:
    """One independent corpus: a source dir mapped to a Qdrant collection."""

    name: str
    dir: str
    collection: str
    # Human description of what this corpus contains (e.g. "Siemens Active
    # Integration ..."). The single source of truth surfaced via list_subjects() and
    # composed into the MCP server instructions so the model picks the right subject.
    description: str = ""
    # Per-subject file filters (globs matched against the doc_id = path relative to
    # the subject dir, posix). These ADD to the global include/exclude on Config.
    # include = whitelist (if any include pattern exists at either level, a file must
    # match one); exclude = blacklist (exclude wins). See scan() in parse.py.
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    # How each file is ingested: ((glob, parse profile name), ...), first match wins
    # (Config.profile_for). Required in config; empty only for a Subject built in code.
    parse: tuple[tuple[str, str], ...] = ()


@dataclass
class Chunk:
    """A structure-aware chunk staged in pass 1, embedded in pass 2.

    `content_hash` is the *document's* hash (not the chunk's): it is what the
    hash-delta logic compares against the manifest, and what ties every chunk of
    a doc together for shrink-safe deletes.
    """

    doc_id: str
    subject: str
    source_path: str
    chunk_index: int
    text: str
    section_path: str
    content_hash: str
    last_updated: str

    @property
    def chunk_id(self) -> str:
        # Stable, human-readable id. design §8: "{doc_id}:{chunk_index}".
        return f"{self.doc_id}:{self.chunk_index}"


@dataclass
class DocState:
    """A document as the manifest knows it (one row in `docs`)."""

    doc_id: str
    subject: str
    source_path: str
    content_hash: str
    last_updated: str
    chunk_count: int
    parse_key: str               # ParseProfile.key it was parsed with


@dataclass
class PageStats:
    """How much of a PDF's text exists only as pixels (one row in `doc_stats`).
    Recorded at parse time, data only: nothing gates on it yet (plan §8 3b)."""

    pages: int
    pages_without_text: int      # text layer under TEXTLESS_PAGE_CHARS characters
    chars_per_page_median: float
    picture_cover: float         # mean share of a page under Docling's pictures


# Why a document is in `doc_failures`:
#   unsupported    its suffix is not in `suffixes` (an old .doc, a .xlsx)
#   no_parse_rule  none of its subject's `parse` rules matches it
#   parse_error    Docling (or the OCR on its pictures) raised on it
FAILURE_REASONS = ("unsupported", "no_parse_rule", "parse_error")


@dataclass
class SyncStats:
    """Per-subject outcome. Powers the idempotency check (design §15):
    a no-change re-sync must report 0 new / 0 changed / 0 deleted."""

    subject: str
    new: int = 0
    changed: int = 0
    deleted: int = 0
    unchanged: int = 0
    chunks_embedded: int = 0
    # Documents this run could not ingest: doc_id -> (reason, detail), reason one of
    # FAILURE_REASONS. Each is logged and kept in the manifest (`doc_failures`);
    # the run goes on with the next document and does not fail for them.
    failed: dict[str, tuple[str, str]] = field(default_factory=dict)
    parsed: int = 0              # documents Docling parsed this run
    # Set when the subject could not be synced at all (its dir is missing); the
    # run goes on with the next subject, then fails (cli).
    error: str | None = None

    @property
    def is_noop(self) -> bool:
        return self.new == 0 and self.changed == 0 and self.deleted == 0

    def __str__(self) -> str:
        if self.error:
            return f"[{self.subject}] NOT SYNCED: {self.error}"
        return (
            f"[{self.subject}] {self.new} new / {self.changed} changed / "
            f"{self.deleted} deleted / {self.unchanged} unchanged "
            f"({self.chunks_embedded} chunks embedded)"
            + (f" -- {len(self.failed)} FAILED, not ingested (ingest failures)"
               if self.failed else "")
        )
