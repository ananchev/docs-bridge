# tools/canary/images

An image-heavy test PDF and an Office deck and document, used to check whether the
Docling ingest recovers text that exists only inside pictures: OCR (RapidOCR) plus
picture text, a parse profile with `ocr` and `picture_text` on. It is not the deploy
canary (`../run-canary.sh` does not use it). Under a profile without OCR every
`needs_ocr` question is expected to miss.

The product is "Vardelune Sensor Hub 2.4" by Ostrakon Instruments. It is invented,
and none of its words appear in the text canary (Quellwind / Brannoch).

## Files

| File | What it is |
|---|---|
| `docs-bridge-images.pdf` | 7 A4 pages. Every planted fact is drawn into a raster and is absent from the text layer, except the caption control. |
| `make_images_pdf.py` | Writes the PDF. Deterministic: same bytes every run with the pins below. Facts are marked `PLANTED`. |
| `docs-bridge-office.pptx`, `docs-bridge-office.docx` | The Office half: a native chart, grouped shapes and screenshots (below). |
| `make_office.py` | Writes both Office files. Deterministic, like the PDF. |
| `questions.yaml` | 15 questions + 2 controls in the schema `../questions.yaml` uses, plus `needs_ocr`, `stretch` and `lang`. Doc id `canary-images/docs-bridge-images.pdf`. |

## Pages

| Page | What is on it | Planted (`contains`) | Question |
|---|---|---|---|
| 1 | heading + intro (text layer); settings-dialog screenshot, 2x HiDPI, 13 px | `Marrowgate` | vdl-03 |
| 2 | full-page "scan": 200 dpi grey JPEG, 0.6 deg skew, noise, no text layer | `4862`, `magenta` | vdl-01, -02 |
| 3 | heading + intro; architecture diagram (boxes, arrows, labels) | `Corvantis`, `29563` | vdl-04, -05 |
| 4 | heading + intro; a ruled 4-column table drawn as a picture | `A7385` | vdl-06 (table) |
| 5 | badge picture whose text the caption repeats: **positive control** | `Saffron Ridge` | vdl-07 (`needs_ocr: false`) |
| 6 | faint 9 px, 1x status bar: **stretch**, a miss means an OCR limit | `Hawksbeard` | vdl-08 |
| 7 | Dutch heading + intro; a Dutch export dialog, 2x HiDPI | `Vennëkamp` (asked in Dutch), `58274` | vdl-09, -10 |

The `contains` strings avoid O/0 and l/1/I, and contain no spaces except the
control's: RapidOCR drops some spaces between words ("every38hours"). `Vennëkamp`
keeps its diaeresis on purpose: a recognizer that drops accents misses it.

## Office files

| File | What is on it | Planted (`contains`) | Question | Needs OCR |
|---|---|---|---|---|
| `.pptx` slide 2 | a native column chart | `Kestrelmoor` | vdl-11 | no |
| `.pptx` slide 3 | a flow drawn as grouped shapes | `Tamsquill` | vdl-12 | no |
| `.pptx` slide 4 | a settings-dialog screenshot | `Thavermark` | vdl-13 | yes |
| `.docx` figure 1 | a settings-dialog screenshot | `Wrackenmere` | vdl-14 | yes |
| `.docx` figure 2 | a Dutch dialog screenshot | `Brandsëma` (asked in Dutch) | vdl-15 | yes |

Docling reads an Office file's text, native charts (as a table) and grouped shapes
from the file itself, so vdl-11 and -12 hit under any parse profile; the
screenshots need a profile with `ocr` and `picture_text` on.

### Not generated

python-pptx and python-docx cannot write SmartArt, Word charts or Word text boxes,
so these are not covered here. SmartArt was checked on a DOCX and a PPTX saved by
Office (2026-12-07, not committed: personal metadata): Docling read nothing from
either, `_inline_smartart` (parse.py) recovers every node's text in order. Word
charts and text boxes Docling reads itself (its DOCX backend); not checked on an
Office-made file.

## Regenerating

```bash
uv run --no-project --python 3.11 \
    --with reportlab==4.4.4 --with pillow==11.3.0 \
    --with numpy==2.2.6 --with matplotlib==3.10.3 \
    tools/canary/images/make_images_pdf.py
uv run --no-project --python 3.11 \
    --with python-pptx==1.0.2 --with python-docx==1.2.0 \
    --with reportlab==4.4.4 --with pillow==11.3.0 \
    --with numpy==2.2.6 --with matplotlib==3.10.3 \
    tools/canary/images/make_office.py
pdftotext tools/canary/images/docs-bridge-images.pdf - | grep -ci marrowgate   # 0
```

matplotlib is used only for its bundled DejaVu fonts. Other versions of these
packages may write different bytes.
