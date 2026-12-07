# notes/ocr

Measurements for text that exists only as pixels in PDFs: scans, screenshots, diagrams,
tables drawn as images. What `parse.ocr` and `parse.picture_text` do is in
[docs/configuration.md](../../docs/configuration.md#parse-ingest); the test PDF is
[tools/canary/images](../../tools/canary/images/).

| File | What it is |
|---|---|
| `survey-14.2.json` | Per PDF of `teamcenter-14.2`: pages, median text-layer characters per page, embedded images, mean image cover, pages without text (< 50 characters), pages more than half image. pypdfium2 over the files, no Docling. |
| `2026-12-07-overnight-report.md` | The first OCR session: the test PDF end to end per parse setting, OCR cost on five 14.2 manuals (CPU and GPU), modes and languages, the offline worker, picture description, and the decisions they feed. |
| `profiles-e2e/` | Parse profiles end to end on the T4 (`ocr-draft` src): one throwaway subject with the text canary PDF under `text` and the image fixture (PDF + PPTX + DOCX) under `imagery`; per OCR backend × language, `retrieval_ab.py` results for both question sets (`e2e_<backend>-<lang>_<set>.json`). |
