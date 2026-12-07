"""Write the Office half of the image canary: a PPTX and a DOCX in the same invented
vocabulary as docs-bridge-images.pdf (Vardelune / Ostrakon).

It measures what the Docling ingest gets out of Office files: their text, native
charts and grouped shapes come from the file itself (questions with needs_ocr:
false, which must hit under any parse profile); their embedded screenshots hold
words only OCR can read (needs_ocr: true, which need a profile with ocr and
picture_text on).

  docs-bridge-office.pptx
    1  title slide (text)
    2  a native column chart; the winning category is planted         (vdl-11)
    3  a flow drawn as grouped shapes; the middle box is planted        (vdl-12)
    4  a settings-dialog screenshot (2x HiDPI raster)                   (vdl-13)
  docs-bridge-office.docx
       heading + text; a settings-dialog screenshot                     (vdl-14);
       a Dutch dialog screenshot whose planted name carries a ë         (vdl-15)

SmartArt, Word charts and Word text boxes are not here: python-pptx and
python-docx cannot write them (README.md, "Not generated").

Deterministic: fixed core properties, and the zip is rewritten with a fixed date on
every entry. Same pins -> same bytes:

    uv run --no-project --python 3.11 \\
        --with python-pptx==1.0.2 --with python-docx==1.2.0 \\
        --with pillow==11.3.0 --with numpy==2.2.6 --with matplotlib==3.10.3 \\
        --with reportlab==4.4.4 \\
        tools/canary/images/make_office.py

reportlab and numpy only because make_images_pdf.py (whose dialog drawing this
reuses) imports them. Tooling only: none of these is in an image or pyproject.toml.
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from make_images_pdf import settings_dialog  # noqa: E402

from docx import Document  # noqa: E402
from docx.shared import Cm  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.chart.data import CategoryChartData  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE  # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

PPTX = HERE / "docs-bridge-office.pptx"
DOCX = HERE / "docs-bridge-office.docx"
FIXED = datetime(2026, 12, 7, 12, 0, 0)

CHART_SITES = [("Kestrelmoor", 7), ("Bravik", 3), ("Tullagh", 2)]   # PLANTED (vdl-11)
FLOW = ["Probes", "Tamsquill relay", "Uplink"]                       # PLANTED (vdl-12)
PAIRING_FIELDS = [
    ("Probe group", "North yard", "combo"),
    ("Pairing realm", "Thavermark", "text"),                         # PLANTED (vdl-13)
    ("Pairing timeout", "45 s", "spin"),
    ("Channel mask", "0x00FF", "text"),
    ("Encryption", "AES-128", "combo"),
]
SERVICE_FIELDS = [
    ("Service mode", "Scheduled", "combo"),
    ("Maintenance window", "Wrackenmere", "combo"),                  # PLANTED (vdl-14)
    ("Start time", "02:30", "spin"),
    ("Notify", "ops@vardelune.example", "text"),
    ("Auto-resume", "After 3 sweeps", "combo"),
]
DUTCH_FIELDS = [
    ("Contactpersoon", "Noëlle Brandsëma", "text"),                  # PLANTED (vdl-15)
    ("Afdeling", "Meettechniek", "text"),
    ("Kalibratie", "Elk kwartaal", "combo"),
    ("Herinnering", "14 dagen vooraf", "spin"),
    ("Taal", "Nederlands", "combo"),
]


def _png(img) -> io.BytesIO:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _fix_zip(path: Path) -> None:
    """Rewrite the package with a fixed timestamp on every entry, same order."""
    with zipfile.ZipFile(path) as zin:
        entries = [(i.filename, zin.read(i.filename)) for i in zin.infolist()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=FIXED.timetuple()[:6])
            info.compress_type = zipfile.ZIP_DEFLATED
            zout.writestr(info, data)


def _core(props, title: str) -> None:
    props.title = title
    props.author = "Ostrakon Instruments (fictional)"
    props.last_modified_by = "docs-bridge"
    props.created = FIXED
    props.modified = FIXED
    props.revision = 1


def build_pptx(out: Path) -> None:
    prs = Presentation()
    _core(prs.core_properties, "Vardelune rollout review")
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "Vardelune rollout review"
    s.placeholders[1].text = ("Ostrakon Instruments. A fictional product, written as a "
                              "test document for docs-bridge.")

    blank = prs.slide_layouts[5]   # title only
    s = prs.slides.add_slide(blank)
    s.shapes.title.text = "Uplink retries per site"
    data = CategoryChartData()
    data.categories = [c for c, _ in CHART_SITES]
    data.add_series("Uplink retries", [v for _, v in CHART_SITES])
    chart = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(1.8),
                               Inches(8), Inches(5), data).chart
    chart.has_title = True
    chart.chart_title.text_frame.text = "Uplink retries during the first rollout week"

    s = prs.slides.add_slide(blank)
    s.shapes.title.text = "How readings reach the uplink"
    group = s.shapes.add_group_shape()
    boxes = []
    for i, label in enumerate(FLOW):
        b = group.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6 + 3.1 * i),
                                   Inches(3.2), Inches(2.6), Inches(1.1))
        b.text_frame.text = label
        b.text_frame.paragraphs[0].runs[0].font.size = Pt(20)
        boxes.append(b)
    for a, b in zip(boxes, boxes[1:]):
        group.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, a.left + a.width, Inches(3.75),
                                   b.left, Inches(3.75))

    s = prs.slides.add_slide(blank)
    s.shapes.title.text = "Pairing a probe group"
    img = settings_dialog("Probe Pairing", ("General", "Pairing", "Probes", "Service"),
                          PAIRING_FIELDS)
    s.shapes.add_picture(_png(img), Inches(1.5), Inches(1.7), width=Inches(7))
    prs.save(out)
    _fix_zip(out)


def build_docx(out: Path) -> None:
    doc = Document()
    _core(doc.core_properties, "Vardelune service note")
    doc.add_heading("Vardelune service note", 1)
    doc.add_paragraph("Ostrakon Instruments. A fictional product, written as a test "
                      "document for docs-bridge.")
    doc.add_heading("Service mode", 2)
    doc.add_paragraph("Hubs can be put into a scheduled service mode. The dialog below "
                      "shows the settings of a hub in the field; the window it names "
                      "is set per site.")
    doc.add_picture(_png(settings_dialog(
        "Hub Settings - Service", ("General", "Uplink", "Probes", "Service"),
        SERVICE_FIELDS)), width=Cm(15))
    doc.add_paragraph("Figure 1. The service mode settings of a hub.")
    doc.add_heading("Kalibratie", 2)
    doc.add_paragraph("De kalibratie van de sensoren wordt per afdeling gepland. Het "
                      "venster hieronder toont wie daarvoor het aanspreekpunt is.")
    doc.add_picture(_png(settings_dialog(
        "Hub-instellingen - Kalibratie", ("Algemeen", "Kalibratie", "Sensoren", "Service"),
        DUTCH_FIELDS, ("Annuleren", "Toepassen", "OK"))), width=Cm(15))
    doc.add_paragraph("Figuur 2. Het kalibratievenster van de hub.")
    doc.save(out)
    _fix_zip(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=HERE,
                    help="where to write both files (default: next to this script)")
    args = ap.parse_args()
    for build, name in ((build_pptx, PPTX.name), (build_docx, DOCX.name)):
        out = args.out_dir / name
        build(out)
        print(f"wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
