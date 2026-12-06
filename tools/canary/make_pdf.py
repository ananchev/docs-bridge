"""Write the canary PDF: a small manual for a product that does not exist.

Every fact the canary asks about (questions.yaml) is planted here, and every one is
invented — the product, its preferences, values, ports, codes and commands — so no
real corpus can answer a canary question and no canary chunk can answer a real one.
The document exercises the parser paths the corpora depend on: headings (Docling's
section trail), prose, two real tables (the table path dropped cells before,
images/ingest-worker/FINDINGS.md 2) with facts that live ONLY in a table cell, and a
numbered procedure. The sections that answer nothing are distractors in the same
invented vocabulary, so the first stage has to rank rather than return everything.

Deterministic: reportlab's `invariant` mode fixes the creation date and document ID,
so the same reportlab version writes the same bytes on every run. The PDF is
committed next to this script (docs-bridge-canary.pdf); regenerate only when the
content changes, and keep questions.yaml in step:

    uv run --no-project --python 3.11 --with reportlab==4.4.4 tools/canary/make_pdf.py

Tooling only: reportlab is in no image and no extra of pyproject.toml.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from reportlab import rl_config

rl_config.invariant = 1          # fixed dates + ID: same bytes every run

from reportlab.lib import colors                                        # noqa: E402
from reportlab.lib.pagesizes import A4                                  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet    # noqa: E402
from reportlab.lib.units import mm                                      # noqa: E402
from reportlab.platypus import (                                        # noqa: E402
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT = Path(__file__).with_name("docs-bridge-canary.pdf")
TITLE = "Quellwind Ledger Service 3.7 Operations Guide"

# --- the content ----------------------------------------------------------------
# Each section: (heading level, heading, [blocks]); a block is a paragraph string,
# ("table", caption, rows) or ("steps", [step strings]). Facts the questions ask for
# are marked PLANTED; keep them byte-identical to questions.yaml's `contains`.
SECTIONS = [
    (1, "1 About Quellwind", [
        "Quellwind Ledger Service is the append-only journal that Brannoch Systems "
        "ships with its Tarnveld fulfilment suite. Every booking that leaves a "
        "Tarnveld warehouse is written to a Quellwind ledger before the courier "
        "label is printed, and the ledger is the record auditors read when a "
        "shipment is disputed.",
        "This guide covers release 3.7 for operators: how the spool drains, how "
        "ledger data ages through its retention tiers, how the arbiter keeps "
        "replicas consistent, and how to rotate the seal key that signs every page "
        "of the ledger. Developer topics such as the booking API are in the "
        "separate Quellwind Integration Guide.",
    ]),
    (1, "2 Architecture", [
        "A Quellwind installation has three roles. Intake nodes accept bookings "
        "and write them to a local spool. Ledger nodes drain the spools, seal the "
        "bookings into pages and replicate the pages. One arbiter per site decides "
        "which ledger node is the writer at any moment.",
        "Intake nodes are stateless apart from the spool and can be added or "
        "removed at any time. Ledger nodes hold the sealed pages on local disks; "
        "they are sized by the retention tiers described in section 4.",
    ]),
    (2, "2.1 The relay", [
        # PLANTED (qlw-03): the relay port
        "Intake nodes reach the ledger nodes through the Quellwind relay, a small "
        "forwarding process that runs on every ledger node. The relay listens on "
        "TCP port 18734 and accepts only connections that present a certificate "
        "from the site's Brannoch issuing authority. The port is fixed in release "
        "3.7 and cannot be changed in the configuration file.",
    ]),
    (1, "3 Spool behaviour", [
        "The spool is a directory of numbered segment files on each intake node. "
        "A segment is closed when it reaches its size limit or when the drain "
        "timer fires, whichever comes first, and a closed segment is handed to a "
        "ledger node.",
        # PLANTED (qlw-01): the drain interval preference and its default
        "The drain timer is set by the preference QLW_spool_drain_interval. When "
        "the preference is not set, Quellwind drains the spool every 47 seconds. "
        "Lower values shorten the delay before a booking is sealed but produce "
        "more, smaller pages; values below 10 seconds are rejected at startup.",
        "Spool segments are never deleted by the intake node itself. The ledger "
        "node acknowledges each segment after sealing it, and only then does the "
        "intake node remove the file.",
    ]),
    (1, "4 Retention tiers", [
        "Sealed pages move through retention tiers as they age. Each tier has its "
        "own retention period, compression codec and maximum shard size, listed "
        "in the table below. Pages move to the next tier automatically during the "
        "nightly compaction run.",
        # PLANTED (qlw-02, qlw-06): the codec and shard size live ONLY in this table
        ("table", "Table 1. Retention tiers", [
            ["Tier", "Retention (days)", "Compression codec", "Max shard size"],
            ["Brisk", "14", "none", "2 GiB"],
            ["Settled", "120", "Larkspur-2", "24 GiB"],
            ["Ferrous", "730", "Zelkova-9", "32 GiB"],
            ["Glacial", "3650", "Zelkova-9 with dictionary", "128 GiB"],
        ]),
        "Compaction never changes the content of a page, only its encoding, so a "
        "page keeps its seal signature in every tier.",
    ]),
    (1, "5 The arbiter", [
        "The arbiter holds a lease for the writer role and grants it to one ledger "
        "node at a time. Ledger nodes renew their membership with the arbiter every "
        "few seconds; a node that misses three renewals is removed from the voting "
        "set.",
        # PLANTED (qlw-04): what happens on quorum loss
        "When the arbiter loses quorum, the ledger enters amber hold: intake nodes "
        "keep spooling bookings locally, but no new pages are sealed until a "
        "majority of ledger nodes is reachable again. Amber hold ends on its own; "
        "no operator action is needed unless the spools approach their disk limit.",
    ]),
    (1, "6 Rotating the ledger seal key", [
        "Every page is signed with the site's seal key. Rotate the key once a year, "
        "or at once if the key may have been exposed. Rotation is online: the old "
        "key stays valid for verification during a grace period.",
        # PLANTED (qlw-05): the procedure and its command (also checks the heading)
        ("steps", [
            "Log on to the arbiter host as the quellwind service user.",
            "Confirm that every ledger node is in the voting set with qlwctl "
            "members list.",
            "Start the rotation with qlwctl seal rotate --grace 90m and note the "
            "new key fingerprint it prints.",
            "Wait until qlwctl seal status reports the new fingerprint on every "
            "ledger node.",
            "Archive the old public key with the site's audit records.",
        ]),
    ]),
    (1, "7 Error codes", [
        "Quellwind writes an error code with every rejected operation. The codes "
        "an operator meets most often are listed below; the full list is in the "
        "Integration Guide.",
        # PLANTED (qlw-07): an error meaning that lives ONLY in a table cell
        ("table", "Table 2. Common error codes", [
            ["Code", "Meaning", "Raised by", "Operator action"],
            ["QLW-E2210", "Spool segment checksum invalid", "Ledger node",
             "Re-send the segment from the intake node"],
            ["QLW-E3302", "Writer lease expired", "Arbiter",
             "None; a new writer is elected"],
            ["QLW-E4471", "Seal digest mismatch", "Ledger node",
             "Stop intake and open a support case"],
            ["QLW-E5016", "Relay certificate rejected", "Relay",
             "Renew the node certificate"],
        ]),
    ]),
    (1, "8 Monitoring", [
        "Each node exposes its health on the local status endpoint. Operators "
        "usually watch three figures: the spool depth on intake nodes, the seal "
        "lag on ledger nodes, and the size of the voting set on the arbiter.",
        "A growing spool depth with a steady seal lag means intake is outpacing "
        "the drain; a growing seal lag means the ledger nodes are short of disk "
        "throughput. Neither condition by itself loses bookings.",
    ]),
    (1, "9 Backup and restore", [
        "Sealed pages are self-verifying, so a backup is a plain copy of the page "
        "directories of one ledger node per site. Restore by copying the pages "
        "back to a stopped ledger node and starting it; the node verifies every "
        "page signature before it rejoins the voting set.",
        "Spools are not backed up. A booking still in a spool when an intake node "
        "is lost is re-sent by the Tarnveld warehouse system, which keeps its own "
        "outbox until the ledger acknowledges the booking.",
    ]),
    (1, "10 Licensing", [
        "Quellwind is licensed per site, not per node. A site licence covers any "
        "number of intake and ledger nodes and one arbiter. Licence files are "
        "read at startup; a node with an expired licence keeps running but "
        "refuses to seal new pages after a fourteen-day warning period.",
    ]),
]


# --- rendering -------------------------------------------------------------------
def _styles():
    base = getSampleStyleSheet()
    return {
        "title": base["Title"],
        1: ParagraphStyle("H1", parent=base["Heading1"], spaceBefore=8 * mm),
        2: ParagraphStyle("H2", parent=base["Heading2"], spaceBefore=4 * mm),
        "body": ParagraphStyle("Body", parent=base["BodyText"], fontSize=10.5,
                               leading=14, spaceAfter=3 * mm),
        "cell": ParagraphStyle("Cell", parent=base["BodyText"], fontSize=9.5,
                               leading=12),
        "caption": ParagraphStyle("Caption", parent=base["Italic"], fontSize=9.5,
                                  spaceBefore=2 * mm, spaceAfter=2 * mm),
    }


def _table(rows: list[list[str]], st) -> Table:
    # Cells as Paragraphs so long text wraps inside the column instead of
    # overflowing it; a real grid, so the layout model sees a table, not columns.
    data = [[Paragraph(c, st["cell"]) for c in r] for r in rows]
    t = Table(data, colWidths=[28 * mm, 50 * mm, 40 * mm, 52 * mm], repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def build(out: Path) -> None:
    st = _styles()
    story = [Paragraph(TITLE, st["title"]),
             Paragraph("Brannoch Systems. A fictional product, written as a test "
                       "document for docs-bridge; nothing in it describes real "
                       "software.", st["body"])]
    for level, heading, blocks in SECTIONS:
        # Sections 4 and 7 start a page: a table never splits across pages.
        if heading.startswith(("4 ", "7 ")):
            story.append(PageBreak())
        story.append(Paragraph(heading, st[level]))
        for b in blocks:
            if isinstance(b, str):
                story.append(Paragraph(b, st["body"]))
            elif b[0] == "table":
                story += [Paragraph(b[1], st["caption"]), _table(b[2], st),
                          Spacer(1, 4 * mm)]
            elif b[0] == "steps":
                story.append(ListFlowable(
                    [ListItem(Paragraph(s, st["body"])) for s in b[1]],
                    bulletType="1", bulletFormat="%s.", leftIndent=8 * mm))
            else:
                raise ValueError(f"unknown block {b[0]!r} in section {heading!r}")
    doc = SimpleDocTemplate(str(out), pagesize=A4, title=TITLE,
                            author="Brannoch Systems (fictional)",
                            subject="docs-bridge canary",
                            leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=20 * mm, bottomMargin=20 * mm)
    doc.build(story)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT,
                    help=f"where to write the PDF (default: {OUT.name} next to this script)")
    args = ap.parse_args()
    build(args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
