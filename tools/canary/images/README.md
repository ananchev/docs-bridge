# tools/canary/images

An image-heavy test PDF, used to check whether OCR in the Docling ingest
(`parse.ocr`, RapidOCR) recovers text that exists only inside pictures. It is not
the deploy canary (`../run-canary.sh` does not use it). With `parse.ocr: false`
every `needs_ocr` question is expected to miss.

The product is "Vardelune Sensor Hub 2.4" by Ostrakon Instruments. It is invented,
and none of its words appear in the text canary (Quellwind / Brannoch).

## Files

| File | What it is |
|---|---|
| `docs-bridge-images.pdf` | 6 A4 pages. Every planted fact is drawn into a raster and is absent from the text layer, except the caption control. |
| `make_images_pdf.py` | Writes the PDF. Deterministic: same bytes every run with the pins below. Facts are marked `PLANTED`. |
| `questions.yaml` | 8 questions + 2 controls in the schema `../questions.yaml` uses, plus `needs_ocr` and `stretch`. Doc id `canary-images/docs-bridge-images.pdf`. |

## Pages

| Page | What is on it | Planted (`contains`) | Question |
|---|---|---|---|
| 1 | heading + intro (text layer); settings-dialog screenshot, 2x HiDPI, 13 px | `Marrowgate` | vdl-03 |
| 2 | full-page "scan": 200 dpi grey JPEG, 0.6 deg skew, noise, no text layer | `4862`, `magenta` | vdl-01, -02 |
| 3 | heading + intro; architecture diagram (boxes, arrows, labels) | `Corvantis`, `29563` | vdl-04, -05 |
| 4 | heading + intro; a ruled 4-column table drawn as a picture | `A7385` | vdl-06 (table) |
| 5 | badge picture whose text the caption repeats: **positive control** | `Saffron Ridge` | vdl-07 (`needs_ocr: false`) |
| 6 | faint 9 px, 1x status bar: **stretch**, a miss means an OCR limit | `Hawksbeard` | vdl-08 |

The `contains` strings avoid O/0 and l/1/I, and contain no spaces except the
control's: RapidOCR drops some spaces between words ("every38hours").

## Regenerating

```bash
uv run --no-project --python 3.11 \
    --with reportlab==4.4.4 --with pillow==11.3.0 \
    --with numpy==2.2.6 --with matplotlib==3.10.3 \
    tools/canary/images/make_images_pdf.py
pdftotext tools/canary/images/docs-bridge-images.pdf - | grep -ci marrowgate   # 0
```

matplotlib is used only for its bundled DejaVu fonts. Other versions of these
packages may write different bytes.
