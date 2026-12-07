"""The sync orchestrator: hash-delta detection + the two-pass run for one subject.

Flow (design §8):
  scan disk -> diff against manifest -> classify each doc as
    new (hash unseen) | changed (hash or parse profile differs) | deleted (gone from
    disk) | unchanged
  A document that cannot be ingested (format, no parse rule, parse error) FAILS ALONE:
  logged, recorded in the manifest's doc_failures, left as it was, and the run goes
  on with the next one -- one bad file never fails a nightly.
  PASS 1 (parse):  parse new+changed docs with Docling, stage chunks to SQLite,
                   then release Docling.
  PASS 2 (embed):  load BGE-M3, drain staged chunks in batches, upsert to Qdrant;
                   delete Qdrant points for changed (before re-insert) and deleted
                   docs; update the manifest.

Keeping Docling and BGE-M3 from being co-resident (the 8GB Pi budget) is the whole
point of staging to disk between the passes.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path

from . import qdrant_io
from .config import Config, ParseProfile
from .embed import get_embedder
from .manifest import Manifest
from .models import DocState, Subject, SyncStats
from .parse import Parser, file_hash, scan, unsupported

log = logging.getLogger(__name__)


def _classify(
    on_disk: dict[str, Path],
    hashes: dict[str, str],
    profiles: dict[str, ParseProfile],
    known: dict[str, DocState],
    failed: set[str],
) -> tuple[list[str], list[str], list[str]]:
    """A doc whose file is unchanged but whose profile now parses it differently
    (another rule matches, or the profile's settings changed) is `changed`: it is
    re-parsed alone, the rest of its subject untouched. `on_disk` holds only the
    docs that can be tried; a `failed` one is never `deleted` -- a known doc that
    fails keeps its row and its points, the last version that ingested."""
    new, changed = [], []
    for doc_id in on_disk:
        if doc_id not in known:
            new.append(doc_id)
        elif (hashes[doc_id] != known[doc_id].content_hash
              or profiles[doc_id].key != known[doc_id].parse_key):
            changed.append(doc_id)
    deleted = [doc_id for doc_id in known if doc_id not in on_disk and doc_id not in failed]
    return new, changed, deleted


def _stamped_embedder(cfg: Config, subject: Subject, manifest: Manifest):
    """The configured embedder, once the collection's stamp accepts it: stamped on
    first use, refused (manifest.EmbedderMismatchError) if a different embedder
    filled the collection. Called BEFORE PASS 2 deletes anything, so a refused
    embedder leaves the old points of changed docs in place."""
    embedder = get_embedder(cfg)
    manifest.stamp_collection(subject.collection, subject.name, embedder.fingerprint)
    return embedder


def _drain_staged(cfg: Config, subject: Subject, manifest: Manifest, client,
                  embedder) -> int:
    """Embed every staged chunk for the subject and upsert it to Qdrant, then clear
    staging. This is PASS 2 *and* the resume path: point ids are deterministic, so
    re-running overwrites any partial points from an interrupted run rather than
    duplicating them (idempotent, design §8). `embedder` comes from
    _stamped_embedder. Returns the number of chunks embedded.
    """
    staged = manifest.count_staged(subject.name)
    done = 0
    for batch in manifest.iter_staged_batches(subject.name, cfg.ingest.batch_size):
        dense, sparse = embedder.encode([c.text for c in batch])
        qdrant_io.upsert(client, subject.collection, batch, dense, sparse)
        done += len(batch)
        log.debug("embedded %d / %d", done, staged)
    manifest.clear_staged(subject.name)
    return done


class SubjectDirMissing(RuntimeError):
    """The subject's dir is not there (an unmounted volume, a typo). Not an empty
    corpus: synced as one, every document of the subject would be deleted."""


def sync_subject(
    cfg: Config, subject: Subject, manifest: Manifest, client
) -> SyncStats:
    if not Path(subject.dir).is_dir():
        raise SubjectDirMissing(f"dir {subject.dir} does not exist -- nothing was "
                                f"deleted; mount or create it")
    stats = SyncStats(subject=subject.name)

    # RESUME (closes the resume gap): a previous run may have been interrupted during
    # PASS 2, leaving chunks staged while the manifest already records their docs
    # (PASS 1 records each doc provisionally, before embed). A plain classify would then
    # see those docs as unchanged and skip them, never draining the staged chunks. So
    # before classifying, drain whatever is still staged from an earlier run —
    # idempotent and with no re-parse. A clean run finds nothing staged here.
    # The staged docs' points are deleted first: staging holds each doc's complete
    # new chunk set, while Qdrant may still hold its old one -- a run refused by the
    # stamp check stops before PASS 2's deletes, and one interrupted mid-drain left
    # a part. Shrink-safe either way, and a no-op for new docs.
    if manifest.count_staged(subject.name):
        qdrant_io.ensure_collection(client, cfg, subject.collection)
        embedder = _stamped_embedder(cfg, subject, manifest)
        for doc_id in manifest.staged_doc_ids(subject.name):
            qdrant_io.delete_doc(client, subject.collection, doc_id)
        resumed = _drain_staged(cfg, subject, manifest, client, embedder)
        del embedder
        gc.collect()
        stats.chunks_embedded += resumed
        log.info("%s: resumed %d staged chunks from an interrupted run",
                 subject.name, resumed)

    on_disk = scan(subject, cfg)
    failed = stats.failed
    for doc_id in unsupported(subject, cfg):
        failed[doc_id] = ("unsupported", f"suffix {Path(doc_id).suffix or '(none)'} "
                          f"not in suffixes; exclude the file to say it stays out")
    # Every file's profile before anything is parsed; a file no rule covers fails
    # alone, the rest of the subject is synced.
    profiles = {}
    for doc_id in on_disk:
        try:
            profiles[doc_id] = cfg.profile_for(subject, doc_id)
        except ValueError as e:
            failed[doc_id] = ("no_parse_rule", str(e))
    for doc_id, (reason, detail) in failed.items():
        log.error("%s: %s FAILED (%s), not ingested: %s", subject.name, doc_id,
                  reason, detail)
    on_disk = {d: p for d, p in on_disk.items() if d in profiles}
    known = manifest.docs_for_subject(subject.name)
    hashes = {doc_id: file_hash(p) for doc_id, p in on_disk.items()}

    new, changed, deleted = _classify(on_disk, hashes, profiles, known, set(failed))
    stats.new = len(new)
    stats.changed = len(changed)
    stats.deleted = len(deleted)
    stats.unchanged = len(on_disk) - len(new) - len(changed)

    log.info("%s: to parse %d new + %d changed, %d to delete, %d unchanged, %d failed "
             "already", subject.name, stats.new, stats.changed, stats.deleted,
             stats.unchanged, len(failed))
    if stats.is_noop:
        manifest.record_failures(subject.name, failed)
        return stats  # nothing to parse, embed, or delete

    qdrant_io.ensure_collection(client, cfg, subject.collection)

    # --- PASS 1: parse new + changed -> stage to SQLite ----------------------
    manifest.clear_staged(subject.name)
    to_parse = new + changed
    if to_parse:
        parser = Parser(cfg)
        # Outside the per-document try: a converter that cannot be built fails the
        # run, it is not recorded as every document's parse_error.
        for profile in {profiles[d].name: profiles[d] for d in to_parse}.values():
            parser.prepare(profile)
        for doc_id in to_parse:
            path = on_disk[doc_id]
            profile = profiles[doc_id]
            log.debug("parsing %s (profile %s)", doc_id, profile.name)
            try:
                chunks = parser.parse(subject, doc_id, path, hashes[doc_id], profile)
            except Exception as e:
                # One document's failure is its own: record it, leave the doc as it
                # was (a changed one keeps its old points), go on with the next.
                log.exception("%s: %s FAILED (parse_error, profile %s), not ingested",
                              subject.name, doc_id, profile.name)
                failed[doc_id] = ("parse_error", f"{type(e).__name__}: {e}"[:2000])
                continue
            stats.parsed += 1
            manifest.stage_chunks(chunks)
            manifest.record_page_stats(subject.name, doc_id, parser.last_stats,
                                       profile.name)
            # Provisionally record the doc; chunk_count is finalised after embed.
            manifest.upsert_doc(
                DocState(
                    doc_id=doc_id,
                    subject=subject.name,
                    source_path=str(path),
                    content_hash=hashes[doc_id],
                    last_updated=chunks[0].last_updated if chunks else "",
                    chunk_count=len(chunks),
                    parse_key=profile.key,
                )
            )
        del parser
        gc.collect()  # ensure Docling is gone before BGE-M3 loads (two-pass)
        stats.new -= sum(d in failed for d in new)
        stats.changed -= sum(d in failed for d in changed)
        changed = [d for d in changed if d not in failed]
    manifest.record_failures(subject.name, failed)

    # --- PASS 2: check the embedder, delete stale points, then embed staged ----
    # The stamp check comes first: a refused embedder must not leave changed docs
    # with their old points deleted and nothing embedded in their place.
    embedder = (_stamped_embedder(cfg, subject, manifest)
                if manifest.count_staged(subject.name) else None)
    # Changed docs: drop old points before re-inserting. Deleted docs: drop + forget.
    for doc_id in changed:
        qdrant_io.delete_doc(client, subject.collection, doc_id)
    for doc_id in deleted:
        qdrant_io.delete_doc(client, subject.collection, doc_id)
        manifest.delete_doc(subject.name, doc_id)

    if embedder is not None:
        stats.chunks_embedded += _drain_staged(cfg, subject, manifest, client, embedder)
        del embedder
        gc.collect()
    return stats


def sync(cfg: Config, subject_names: list[str]) -> list[SyncStats]:
    client = qdrant_io.connect(cfg)
    results: list[SyncStats] = []
    with Manifest(cfg.manifest_path) as manifest:
        for name in subject_names:
            try:
                results.append(sync_subject(cfg, cfg.subject(name), manifest, client))
            except SubjectDirMissing as e:
                log.error("subject %s NOT SYNCED: %s", name, e)
                results.append(SyncStats(subject=name, error=str(e)))
    return results
