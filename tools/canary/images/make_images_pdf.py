"""Write the image-heavy canary PDF: facts that exist ONLY inside pictures.

It measures whether OCR in the Docling ingest (a parse profile with ocr, RapidOCR) recovers text
that has no PDF text layer. Every planted fact (questions.yaml, needs_ocr: true) is
drawn into a raster image; the PDF text layer carries headings, intros and captions
in the same invented vocabulary but none of those answers. One fact (needs_ocr:
false) is ALSO stated in a caption: the positive control, which must hit with OCR
off. The product, "Vardelune Sensor Hub 2.4" by Ostrakon Instruments, is invented
and shares no vocabulary with the text canary (Quellwind / Brannoch, ../make_pdf.py).

Pages (A4):
  1  born-digital heading + intro; a settings-dialog screenshot (2x HiDPI raster)
  2  a fully "scanned" page: one 200 dpi greyscale JPEG covering the page, slight
     rotation, grey paper, noise; prose + numbered list; no text layer at all
  3  heading + intro; a labelled architecture diagram (raster)
  4  heading + intro; a 4-column table rendered as a raster
  5  heading + intro; a badge image whose text the caption repeats (control)
  6  heading + intro; a small, low-contrast 1x status-bar screenshot (stretch)
  7  Dutch heading + intro; a Dutch export dialog (2x HiDPI raster) whose planted
     name carries a diaeresis (ë): the OCR recognizer must keep accents

Deterministic: reportlab `invariant` mode fixes dates and the document ID; the
rasters are drawn with Pillow from fixed coordinates and fonts, the scan noise comes
from numpy's PCG64 with a fixed seed, and the scan is JPEG-encoded by Pillow's
bundled libjpeg. Same pins -> same bytes:

    uv run --no-project --python 3.11 \\
        --with reportlab==4.4.4 --with pillow==11.3.0 \\
        --with numpy==2.2.6 --with matplotlib==3.10.3 \\
        tools/canary/images/make_images_pdf.py [--pages-dir DIR]

matplotlib is there only for its bundled DejaVu TTF fonts. Tooling only: none of
these is in an image or in pyproject.toml.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab import rl_config

rl_config.invariant = 1          # fixed dates + ID: same bytes every run

from reportlab.lib.pagesizes import A4                     # noqa: E402
from reportlab.lib.units import mm                         # noqa: E402
from reportlab.lib.utils import ImageReader                # noqa: E402
from reportlab.pdfgen import canvas                        # noqa: E402

OUT = Path(__file__).with_name("docs-bridge-images.pdf")
TITLE = "Vardelune Sensor Hub 2.4 Field Guide"
SEED = 2412                       # scan noise
PAGE_W, PAGE_H = A4               # points

_FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def font(size: int, bold: bool = False, serif: bool = False) -> ImageFont.FreeTypeFont:
    name = ("DejaVuSerif" if serif else "DejaVuSans") + ("-Bold" if bold else "") + ".ttf"
    return ImageFont.truetype(str(_FONTS / name), size)


# --- the planted facts ---------------------------------------------------------
# Each is drawn ONLY into a raster (except CAPTION_FACT, the control). Keep the
# strings byte-identical to questions.yaml's `contains`.
SCAN_PROSE = [
    "Drift sweeps",
    "The Vardelune hub keeps a drift baseline for every attached probe and "
    "compares each new reading against it. A probe that wanders outside its "
    "baseline is flagged amber on the front panel and in the uplink feed, but "
    "its readings are still forwarded, so no data is lost while an operator "
    "decides what to do.",
    # PLANTED (vdl-01)
    "The baseline is refreshed by a drift sweep. When no operator is logged on, "
    "the hub repeats the drift sweep every 4862 seconds; an operator can "
    "start one at any time from the service menu. A sweep takes a few minutes per probe "
    "and pauses sampling on that probe only.",
    "Resetting a probe",
    "A probe that stays amber after two sweeps should be reset at the hub. The "
    "reset clears the probe's baseline and its error counters; it does not "
    "change the channel limits.",
]
SCAN_STEPS = [
    "Open the hub enclosure with the hex key from the accessory pouch.",
    "Find the probe's socket on the lower rail and note its channel number.",
    # PLANTED (vdl-02)
    "Press and hold the Kestrel button until the ring turns magenta.",
    "Release the button and wait for the ring to go dark again.",
    "Close the enclosure and start a drift sweep from the service menu.",
]
DIALOG_FIELDS = [                 # (label, value, widget)
    ("Uplink host", "uplink.vardelune.example", "text"),
    ("Uplink port", "27645", "text"),
    ("Heartbeat profile", "Marrowgate", "combo"),          # PLANTED (vdl-03)
    ("Retry budget", "9 attempts", "spin"),
    ("Buffer mode", "Spill to SD card", "combo"),
]
DIAGRAM_BROKER = "Corvantis Broker"                        # PLANTED (vdl-04)
DIAGRAM_BROKER_PORT = "port 29563"
TABLE_ROWS = [
    ["Channel", "Sample rate", "Range", "Alarm code"],
    ["Thermal", "50 Hz", "-40 to 125 C", "VDN-T2286"],
    ["Barometric", "625 Hz", "300 to 1100 hPa", "VDN-A7385"],   # PLANTED (vdl-05)
    ["Humidity", "20 Hz", "0 to 100 %RH", "VDN-H4452"],
    ["Vibration", "3200 Hz", "+/- 16 g", "VDN-V6624"],
]
DUTCH_FIELDS = [                  # (label, value, widget)
    ("Beheerder", "Daniëlle Vennëkamp", "text"),              # PLANTED (vdl-09)
    ("Exportsleutel", "VX-58274", "text"),                    # PLANTED (vdl-10)
    ("Bestandsformaat", "CSV (puntkomma)", "combo"),
    ("Tijdzone", "Europa/Amsterdam", "combo"),
    ("Bewaartermijn", "90 dagen", "spin"),
]
CAPTION_FACT = "Saffron Ridge"                             # PLANTED (vdl-c-pos)
STRETCH_FACT = "Hawksbeard"                                # PLANTED (vdl-06, stretch)


# --- rasters -------------------------------------------------------------------
def _wrap(draw, text, fnt, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = f"{cur} {w}".strip()
        if draw.textlength(t, font=fnt) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def scanned_page() -> bytes:
    """A4 at 200 dpi, serif 11 pt body, grey paper, noise, 0.6 deg skew; JPEG."""
    dpi = 200
    w, h = round(210 / 25.4 * dpi), round(297 / 25.4 * dpi)
    pt = dpi / 72
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    body, head = font(round(11 * pt), serif=True), font(round(14 * pt), bold=True, serif=True)
    left, top, width = round(25 / 25.4 * dpi), round(28 / 25.4 * dpi), w - 2 * round(25 / 25.4 * dpi)
    y = top
    d.text((left, y), "2 Probe maintenance", font=font(round(18 * pt), bold=True, serif=True), fill=20)
    y += round(18 * pt * 2.2)
    for para in SCAN_PROSE:
        is_head = len(para) < 30
        f = head if is_head else body
        if is_head:
            y += round(6 * pt)
        for line in _wrap(d, para, f, width):
            d.text((left, y), line, font=f, fill=25)
            y += round((14 if is_head else 11) * pt * 1.45)
        y += round(6 * pt)
    for i, step in enumerate(SCAN_STEPS, 1):
        d.text((left + round(4 * pt), y), f"{i}.", font=body, fill=25)
        for line in _wrap(d, step, body, width - round(22 * pt)):
            d.text((left + round(22 * pt), y), line, font=body, fill=25)
            y += round(11 * pt * 1.45)
        y += round(3 * pt)
    d.text((w // 2 - 40, h - round(20 / 25.4 * dpi)), "- 2 -", font=body, fill=60)

    img = img.rotate(0.6, resample=Image.Resampling.BICUBIC, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    a = np.asarray(img, dtype=np.float32)
    rng = np.random.Generator(np.random.PCG64(SEED))
    paper = 236 + rng.normal(0, 6, size=a.shape)            # grey, uneven paper
    ink = a / 255.0                                          # 1 = paper, 0 = ink
    a = paper * ink + rng.normal(0, 4, size=a.shape)
    specks = rng.random(a.shape) < 0.0004                    # dust
    a[specks] = 90
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))   # 2-D uint8: mode L
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=72, optimize=False, progressive=False, subsampling=0)
    return buf.getvalue()


def settings_dialog(title: str = "Hub Settings - Uplink",
                    tabs=("General", "Uplink", "Probes", "Service"),
                    fields=None, buttons=("Cancel", "Apply", "OK")) -> Image.Image:
    """A settings dialog, 2x HiDPI: 13 px labels at 100 % are 26 px here."""
    fields = DIALOG_FIELDS if fields is None else fields
    s = 2
    w, h = 520 * s, 330 * s
    img = Image.new("RGB", (w, h), (236, 236, 236))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], outline=(150, 150, 150), width=s)
    d.rectangle([0, 0, w - 1, 30 * s], fill=(52, 84, 132))
    d.text((12 * s, 7 * s), title, font=font(14 * s, bold=True), fill="white")
    for i, c in enumerate([(230, 90, 80), (230, 190, 70), (110, 190, 90)]):
        d.ellipse([w - (22 + 18 * i) * s, 10 * s, w - (12 + 18 * i) * s, 20 * s], fill=c)
    # tabs
    tx = 12 * s
    for i, t in enumerate(tabs):
        tw = d.textlength(t, font=font(12 * s)) + 20 * s
        fill = (250, 250, 250) if i == 1 else (215, 215, 215)
        d.rectangle([tx, 40 * s, tx + tw, 62 * s], fill=fill, outline=(170, 170, 170))
        d.text((tx + 10 * s, 44 * s), t, font=font(12 * s, bold=i == 1), fill=(30, 30, 30))
        tx += tw + 2 * s
    d.rectangle([12 * s, 62 * s, w - 12 * s, 280 * s], fill=(250, 250, 250), outline=(170, 170, 170))
    lab, val = font(13 * s), font(13 * s)
    y = 78 * s
    for label, value, widget in fields:
        d.text((28 * s, y + 4 * s), label + ":", font=lab, fill=(40, 40, 40))
        x0, x1 = 190 * s, 480 * s
        d.rectangle([x0, y, x1, y + 24 * s], fill="white", outline=(160, 160, 160), width=s)
        d.text((x0 + 8 * s, y + 4 * s), value, font=val, fill=(10, 10, 10))
        if widget == "combo":
            d.rectangle([x1 - 22 * s, y, x1, y + 24 * s], fill=(225, 225, 225), outline=(160, 160, 160))
            d.polygon([(x1 - 16 * s, y + 9 * s), (x1 - 6 * s, y + 9 * s), (x1 - 11 * s, y + 15 * s)], fill=(60, 60, 60))
        elif widget == "spin":
            d.rectangle([x1 - 18 * s, y, x1, y + 24 * s], fill=(225, 225, 225), outline=(160, 160, 160))
            d.line([(x1 - 18 * s, y + 12 * s), (x1, y + 12 * s)], fill=(160, 160, 160), width=s)
        y += 38 * s
    # buttons
    for i, t in enumerate(buttons):
        bx = w - (12 + 88 * (3 - i)) * s
        prim = i == 2
        d.rounded_rectangle([bx, 290 * s, bx + 80 * s, 316 * s], radius=4 * s,
                            fill=(52, 120, 220) if prim else (248, 248, 248), outline=(140, 140, 140))
        tw = d.textlength(t, font=font(13 * s))
        d.text((bx + (80 * s - tw) / 2, 295 * s), t, font=font(13 * s), fill="white" if prim else (20, 20, 20))
    return img


def _arrow(d, p, q, s, label=None, fnt=None):
    d.line([p, q], fill=(40, 40, 40), width=2 * s)
    v = np.subtract(q, p).astype(float)
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    tip = np.array(q, float)
    base = tip - v * 12 * s
    d.polygon([tuple(tip), tuple(base + n * 6 * s), tuple(base - n * 6 * s)], fill=(40, 40, 40))
    if label:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        tw = d.textlength(label, font=fnt)
        d.rectangle([mx - tw / 2 - 4 * s, my - 18 * s, mx + tw / 2 + 4 * s, my - 2 * s], fill="white")
        d.text((mx - tw / 2, my - 18 * s), label, font=fnt, fill=(60, 60, 60))


def diagram() -> Image.Image:
    """Boxes, arrows, labels; drawn at 2x, placed at 2.4 px/pt (labels ~11 px at 100 %)."""
    s = 2
    w, h = 600 * s, 330 * s
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    bf, sf, af = font(13 * s, bold=True), font(11 * s), font(11 * s)

    def box(x, y, bw, bh, title, sub, fill):
        d.rounded_rectangle([x * s, y * s, (x + bw) * s, (y + bh) * s], radius=8 * s,
                            fill=fill, outline=(60, 60, 60), width=2 * s)
        tw = d.textlength(title, font=bf)
        d.text(((x + bw / 2) * s - tw / 2, (y + 14) * s), title, font=bf, fill=(20, 20, 20))
        if sub:
            tw = d.textlength(sub, font=sf)
            d.text(((x + bw / 2) * s - tw / 2, (y + 36) * s), sub, font=sf, fill=(70, 70, 70))
        return x, y, bw, bh

    box(20, 30, 150, 64, "Probe array", "up to 12 probes", (232, 240, 252))
    box(225, 30, 150, 64, "Vardelune Hub", "edge firmware", (232, 248, 236))
    box(430, 30, 150, 64, DIAGRAM_BROKER, DIAGRAM_BROKER_PORT, (253, 240, 222))
    box(430, 220, 150, 64, "Archive store", "90-day hot tier", (240, 236, 250))
    box(225, 220, 150, 64, "Operator console", "browser, TLS", (245, 245, 245))
    _arrow(d, (170 * s, 62 * s), (225 * s, 62 * s), s)
    _arrow(d, (375 * s, 62 * s), (430 * s, 62 * s), s, "MQTT", af)
    _arrow(d, (505 * s, 94 * s), (505 * s, 220 * s), s, "batches", af)
    _arrow(d, (430 * s, 252 * s), (375 * s, 252 * s), s)
    _arrow(d, (300 * s, 220 * s), (300 * s, 94 * s), s, "config", af)
    d.text((20 * s, 300 * s), "Figure source: site survey template v3", font=font(10 * s), fill=(120, 120, 120))
    return img


def table_image() -> Image.Image:
    """A ruled 4-column table as a picture, 2x HiDPI, 13 px cells at 100 %."""
    s = 2
    cols = [130, 120, 160, 130]
    rh = 30
    w, h = (sum(cols) + 2) * s, (rh * len(TABLE_ROWS) + 2) * s
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    y = s
    for r, row in enumerate(TABLE_ROWS):
        x = s
        if r == 0:
            d.rectangle([x, y, w - s, y + rh * s], fill=(220, 226, 236))
        elif r % 2 == 0:
            d.rectangle([x, y, w - s, y + rh * s], fill=(246, 246, 246))
        for c, cell in enumerate(row):
            f = font(13 * s, bold=r == 0)
            d.text((x + 8 * s, y + 8 * s), cell, font=f, fill=(20, 20, 20))
            x += cols[c] * s
        y += rh * s
    x = s
    for c in [0, *cols]:
        x += c * s if c else 0
        d.line([(x, s), (x, h - s)], fill=(90, 90, 90), width=s)
    for r in range(len(TABLE_ROWS) + 1):
        yy = s + r * rh * s
        d.line([(s, yy), (w - s, yy)], fill=(90, 90, 90), width=s)
    return img


def badge() -> Image.Image:
    """The control picture: its text is also in the caption."""
    s = 2
    w, h = 360 * s, 110 * s
    img = Image.new("RGB", (w, h), (250, 246, 236))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([4 * s, 4 * s, w - 4 * s, h - 4 * s], radius=12 * s,
                        outline=(196, 120, 40), width=3 * s)
    d.text((24 * s, 20 * s), "Firmware channel", font=font(13 * s), fill=(90, 70, 40))
    d.text((24 * s, 44 * s), CAPTION_FACT, font=font(26 * s, bold=True), fill=(150, 80, 20))
    return img


def status_bar() -> Image.Image:
    """STRETCH: 1x (no HiDPI), 9 px text, light grey on white: an OCR limit probe."""
    w, h = 560, 64
    img = Image.new("RGB", (w, h), (252, 252, 252))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], outline=(225, 225, 225))
    d.text((8, 6), "Diagnostics", font=font(11, bold=True), fill=(150, 150, 150))
    f, fg = font(9), (184, 184, 184)
    d.text((8, 26), "Probes online 11/12    Uplink queue 0    Uptime 41 d", font=f, fill=fg)
    d.text((8, 42), f"Fallback codec {STRETCH_FACT}    Last sweep 06:14", font=f, fill=fg)
    return img


# --- the PDF -------------------------------------------------------------------
INTROS = {
    1: ("1 Configuring the uplink",
        ["The Vardelune hub sends its readings to the site broker over the uplink. "
         "All uplink settings live on the Uplink tab of the hub settings dialog, "
         "shown below as it appears on a freshly installed hub. Change them only "
         "during a maintenance window: the hub reconnects as soon as you press Apply.",
         "Figure 1 shows the factory values. Write down any value you change in "
         "the site logbook."],
        "Figure 1. The Uplink tab of the hub settings dialog."),
    3: ("3 System architecture",
        ["A Vardelune site has a probe array, one hub per enclosure, a broker that "
         "forwards telemetry, an archive store and a browser-based operator console. "
         "Figure 2 shows how they connect; the arrows point in the direction data "
         "flows.",
         "The hub never writes to the archive itself. Everything it sends passes "
         "through the broker, which batches readings before storing them."],
        "Figure 2. Components of a Vardelune site."),
    4: ("4 Channel limits",
        ["Every probe channel has a fixed sample rate and measuring range. A reading "
         "outside the range raises the channel's alarm code on the front panel and in "
         "the uplink feed. Table 1 lists the limits for the four standard channels."],
        "Table 1. Standard channel limits."),
    5: ("5 Firmware channels",
        ["Hubs fetch firmware updates from a release channel. The channel is set at "
         "the factory and printed on the badge inside the enclosure door."],
        # PLANTED (vdl-c-pos): the control; the caption repeats the badge text
        f"Figure 3. The enclosure badge. This hub follows the {CAPTION_FACT} "
        "firmware channel."),
    6: ("6 Diagnostics bar",
        ["The bottom of the operator console shows a diagnostics bar with live "
         "figures for the hub that is selected. The text is deliberately faint so "
         "that it does not distract from the readings above it."],
        "Figure 4. The diagnostics bar of the operator console."),
    7: ("7 Exportvenster",
        ["Metingen worden vanuit de hub naar een bestand geëxporteerd. Het "
         "exportvenster toont wie de export beheert en met welke sleutel het bestand "
         "wordt ondertekend; die gegevens staan alleen in het venster zelf."],
        "Figuur 5. Het exportvenster van de hub."),
}


def _text_page(c, heading, paras, y_top):
    c.setFont("Helvetica-Bold", 15)
    c.drawString(20 * mm, y_top, heading)
    y = y_top - 9 * mm
    c.setFont("Helvetica", 10.5)
    for p in paras:
        line = ""
        for wd in p.split():
            t = f"{line} {wd}".strip()
            if c.stringWidth(t, "Helvetica", 10.5) > PAGE_W - 40 * mm:
                c.drawString(20 * mm, y, line)
                y -= 14
                line = wd
            else:
                line = t
        c.drawString(20 * mm, y, line)
        y -= 14 + 3 * mm
    return y


def _place(c, img: Image.Image, y_top, scale_px_per_pt, caption):
    w_pt, h_pt = img.width / scale_px_per_pt, img.height / scale_px_per_pt
    x = (PAGE_W - w_pt) / 2
    y = y_top - h_pt
    c.drawImage(ImageReader(img), x, y, w_pt, h_pt)
    c.setFont("Helvetica-Oblique", 9.5)
    c.drawString(x, y - 8 * mm, caption)
    return y - 8 * mm


def build(out: Path, pages_dir: Path | None = None) -> None:
    # (image, pixels per point); the 1200 px diagram at 2.4 so it fits the A4 width
    rasters = {1: (settings_dialog(), 2), 3: (diagram(), 2.4), 4: (table_image(), 2),
               5: (badge(), 2), 6: (status_bar(), 1),
               7: (settings_dialog("Hub-instellingen - Export",
                                   ("Algemeen", "Export", "Sensoren", "Service"),
                                   DUTCH_FIELDS, ("Annuleren", "Toepassen", "OK")), 2)}
    scan = scanned_page()
    if pages_dir:
        pages_dir.mkdir(parents=True, exist_ok=True)
        for n, (img, _) in rasters.items():
            img.save(pages_dir / f"raster-p{n}.png")
        (pages_dir / "raster-p2.jpg").write_bytes(scan)

    c = canvas.Canvas(str(out), pagesize=A4, invariant=1)
    c.setTitle(TITLE)
    c.setAuthor("Ostrakon Instruments (fictional)")
    c.setSubject("docs-bridge image canary")
    for page in range(1, 8):
        if page == 2:
            # The scanned page: one image, edge to edge, no text layer.
            c.drawImage(ImageReader(io.BytesIO(scan)), 0, 0, PAGE_W, PAGE_H)
        else:
            y = PAGE_H - 22 * mm
            if page == 1:
                c.setFont("Helvetica-Bold", 20)
                c.drawString(20 * mm, y, TITLE)
                c.setFont("Helvetica", 10)
                c.drawString(20 * mm, y - 7 * mm, "Ostrakon Instruments. A fictional "
                             "product, written as a test document for docs-bridge.")
                y -= 20 * mm
            heading, paras, caption = INTROS[page]
            y = _text_page(c, heading, paras, y)
            img, scale = rasters[page]
            _place(c, img, y - 4 * mm, scale, caption)
        c.showPage()
    c.save()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT,
                    help=f"where to write the PDF (default: {OUT.name} next to this script)")
    ap.add_argument("--pages-dir", type=Path, help="also save the rasters here")
    args = ap.parse_args()
    build(args.out, args.pages_dir)
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
