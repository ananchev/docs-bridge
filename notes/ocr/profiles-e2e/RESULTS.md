# Parse profiles end to end, 2026-12-07

One subject, `canary`, two profiles: `canary/*` (the text canary PDF) under `text`
(OCR off), `canary-images/*` (the image PDF with its Dutch page, the PPTX and the
DOCX) under `imagery` (OCR + picture text, `pdf_aware_layout_regions`). Worker:
`ingest-worker:gpu-988a636a3257` plus rapidocr 3.9.2 and the `ocr-draft` prefetch,
with the `ocr-draft` src at e3b8b4f overlaid; server `docs-bridge:gpu-988a636a3257`,
same src. Throwaway collection, dropped after each run.

| `ocr_backend` | `ocr_lang` | ingest | text canary | image fixture | misses |
|---|---|---|---|---|---|
| torch (T4) | latin | 24 s | 7/7 | **12/15**, MRR 0.77 | vdl-01 (scan line lost), vdl-09, vdl-15 ("Vennëkamp" read "Vennékamp") |
| torch (T4) | ch | 23 s | 7/7 | 15/15, MRR 0.97 | — |
| onnxruntime (CPU) | latin | 41 s | 7/7 | 15/15, MRR 0.97 | — |
| onnxruntime (CPU) | ch | 39 s | 7/7 | 15/15, MRR 0.97 | — |

Controls abstain 2/2 in every run. Each document's manifest row carried its own
profile's `parse_key`; `doc_stats` recorded the profile. The PPTX chart and grouped
shapes (vdl-11, -12) hit as native content; every screenshot question needs OCR.
The worker downloaded nothing from modelscope (every RapidOCR file "exists and is
valid").

torch's `latin` recognizer is PP-OCRv3 (rapidocr 3.9.2 publishes no newer one for
torch); onnxruntime's is PP-OCRv5; `ch` is PP-OCRv6 on both.
