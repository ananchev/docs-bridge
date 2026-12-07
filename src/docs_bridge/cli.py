"""CLI entrypoint.

Usage (design §8 / §15):
    ingest sync --subject aig
    ingest sync --subject all --verbose
    ingest failures [--subject aig]

Deployed as:
    docker run --rm ingest-worker sync --subject all
"""

from __future__ import annotations

import argparse
import logging
import sys

from . import config


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ingest", description=__doc__)
    parser.add_argument("--config", default=None, help="path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="hash-delta sync one or all subjects")
    p_sync.add_argument(
        "--subject",
        required=True,
        help="subject name, or 'all' for every configured subject",
    )
    p_sync.add_argument("-v", "--verbose", action="store_true")

    p_fail = sub.add_parser(
        "failures", help="the documents the latest sync could not ingest, and why")
    p_fail.add_argument("--subject", default=None, help="one subject (default: all)")

    args = parser.parse_args(argv)

    if args.command == "sync":
        _setup_logging(args.verbose)
        # import here so --help stays fast and config errors surface first
        from . import sync as sync_mod

        cfg = config.load(args.config)
        names = (
            [s.name for s in cfg.subjects]
            if args.subject == "all"
            else [cfg.subject(args.subject).name]
        )
        results = sync_mod.sync(cfg, names)

        print("\n".join(str(r) for r in results))
        # The no-op line is the idempotency signal for §15. A document that failed
        # does not fail the run: it is in the summary, the log and `ingest failures`.
        # The run fails for what no document did: a subject not synced at all, or
        # a worker that parsed nothing it tried (2+ attempts, every one an error).
        if any(r.error for r in results):
            return 1
        errors = sum(v[0] == "parse_error" for r in results for v in r.failed.values())
        if errors >= 2 and not any(r.parsed for r in results):
            print(f"every parse failed ({errors} documents) -- the worker, not the "
                  f"documents: see the log", file=sys.stderr)
            return 4
        return 0

    if args.command == "failures":
        from .manifest import Manifest

        cfg = config.load(args.config)
        if args.subject:
            cfg.subject(args.subject)   # an unknown name is an error, not "none"
        with Manifest(cfg.manifest_path) as manifest:
            rows = manifest.failures(args.subject)
        for r in rows:
            print(f"{r['subject']}\t{r['doc_id']}\t{r['reason']}\t"
                  f"since {r['first_seen'][:19]}Z\t{r['detail']}")
        print(f"{len(rows)} failed document(s)", file=sys.stderr)
        return 0

    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
