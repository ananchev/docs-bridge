# Overnight report, 2026-12-07: images in PDFs (OCR), the pieces that need no decision

**Where it stands.** The plan agreed last night is done:
- the image fixture;
- pieces 1–4;
- host session 1;
- this report.

Nothing deployed changed. The pipeline values are still yours to decide: OCR is still
off, and Gate 3 is not merged. The host ran from 00:01 to 00:38 UTC with the 4 h timer
set, and is **stopped**. Its collections are untouched (`teamcenter_14_2`,
`teamcenter_14_2_headings`, `docs_bridge`), and no throwaway collection is left.

**The short version.** OCR alone does not get text out of pictures. Docling reads the
words, then the chunker drops them. I fixed that behind a switch, `parse.picture_text`
(off by default). With OCR **and** picture text, the image test PDF goes from 1/8
planted facts found to **8/8**, with the controls still abstaining.

There are two costs:
1. **OCR time.** OCR runs on the CPU at about 2.4 s/page, against 0.12 s/page without
   it: roughly 10 h for all of 14.2. On the GPU it takes about 0.35 s/page, but
   OCR-on-GPU needs one more change.
2. **The deploy order.** The new config keys must reach the inventory together with
   the new images.

## What was done

| Item | State | Where |
|---|---|---|
| Image test PDF (your approval) | committed, pushed | `ec2-gpu` 1647877, `tools/canary/images/` |
| rapidocr crash | **confirmed** in the real GPU worker image; fix ready | `ocr-draft` 488e520 (local) |
| Piece 1: OCR keys required + picture text | done, tested locally and on the host | `ocr-draft` c1ab8c4 (local) |
| Piece 2: page stats (data only) | done, tested locally and on the host | `ocr-draft` c1ab8c4 |
| Piece 3: worker offline (models baked in) | done; verified with no network at all | `ocr-draft` c1ab8c4 |
| Piece 4: Gate 3 load test | done (yesterday); results below | `gate3-draft` (local) |
| Inventory key `parse.picture_text: false` | prepared, **not run, not pushed** | bnl-docs-bridge branch `ocr-config-keys` e7d87e2 |
| Host session 1 | done; measurements below | this file |

**Why `ocr-draft` is not on `ec2-gpu`.** It adds required config keys: `ocr` and
`picture_text` must be stated, and `ocr_mode`/`ocr_lang` must be stated whenever OCR
is on.
- Today's images reject a config that has `picture_text`, because the old loader
  refuses unknown keys.
- The new images reject a config without it.

So `ocr-draft`, the inventory branch and the image rebuild have to land together.
That is the same situation as `gate3-draft`.

## Measurements

**14.2 corpus survey** (`survey-14.2.json`, pypdfium2, 32 s):
- 78 PDFs, 17,988 pages, 19,062 embedded images;
- **28 pages with no text layer**, and no image-only document;
- 43 pages more than half picture.

14.2 is a digital corpus with a lot of screenshots: in the most picture-heavy
documents, pictures cover 8–21 % of the page.

**Image test PDF, end to end** (worker sync → `retrieval_ab.py` through the real
`Searcher`, throwaway `canary` collection, new code overlaid on the deployed images):

| parse settings | planted facts found | controls abstain | ingest |
|---|---|---|---|
| today (OCR off) | 1/8 (the caption control) | 2/2 | 13 s |
| OCR on | 4/8 (scan ×2, table image, control) | 2/2 | 30 s |
| **OCR + picture_text** | **8/8, MRR 0.94** (the faint 9 px stretch included) | 2/2 | 29 s |
| picture_text alone | 1/8 | 2/2 | 12 s |

The text canary still passes 7/7, MRR 1.00 with the new code, both with OCR and
picture text off and with both on.

**OCR cost on real manuals.** The probe used the 5 most picture-heavy 14.2 documents:
odata_api_framework, ecad_quick_tour, managing_vendor_data, managing_preferences and
project_program, 276 pages with 320 pictures in all.

| | s/page | 276 pages |
|---|---|---|
| OCR off | 0.115 | 32 s |
| OCR on (RapidOCR, onnxruntime, **CPU**) | 2.4 (1.3–3.2 per doc) | 658 s |
| OCR on (RapidOCR, **torch on the T4**) | 0.33–0.40 (2 docs measured) | — |

- **The two backends read the same text.** The character counts are identical, and so
  are the facts found on the test PDF.
- **OCR on the CPU, even when `parse.device` is cuda.** That is today's code, but it is
  silent: RapidOCR only logs "CUDAExecutionProvider is not in available providers",
  because the image's onnxruntime is CPU-only.
- **Whole-14.2 estimate:** about 9–12 h on the CPU, about 2 h on the GPU, plus the
  52 min parse and the embed.
- **What picture text adds.** OCR read 57k characters inside those 5 documents' pictures,
  on top of 239k characters of chunk text, so about +24 %. Examples from
  managing_preferences:
  - `Picture text: Query Name Favorite General... Preference name: QRYColumnsShownPref
    ... Protection scope: User`;
  - `... Manager role: "DocRevSumMgr Site: "DefaultDocRevSum'`.

  That is real identifiers and UI labels, with some noise. RapidOCR also joins some
  words ("Last sweep06:14").

**OCR modes and languages** (test PDF):
- **Modes.** `pdf_aware_layout_regions` (Docling's default), `full_page` and
  `layout_regions` read the same 8 facts. `layout_regions` is 2.3× slower.
- **Languages.** `[en]` gives the same result as the default `[ch]`, which is bundled in
  the wheel and reads Latin script. `[latin]` is no better, and it downloads its model
  from **modelscope.cn** at run time.

**Offline worker.** The prefetch script filled a fresh model cache: 507 MB, holding the
layout model, TableFormer and the chunker tokenizer. With `--network none` and
`HF_HUB_OFFLINE=1`, the test PDF then parses exactly as it does online. In the end to
end runs above, the worker logged no Hugging Face contact.

**Picture description (SmolVLM-256M), a quick look.**
- **Image.** It did not run in the image as built: torch 2.14 compiles a GPU kernel
  at run time and the image has no C compiler. Installing gcc in a throwaway container
  got it running.
- **Output.** The descriptions are generic ("In this image, we can see a diagram") and
  carry none of the planted facts.
- **Memory.** On a real manual it ran out of GPU memory: the T4 is shared with the
  embedder and the server.

Granite-vision (2B) was not tried, being 8× larger.

**Gate 3 draft, load test** (local, stub models, 4 concurrent searches of 1 s rerank
each):

| | today | draft |
|---|---|---|
| `/healthz` during the queue | 4 polls in 4 s, worst 1.92 s | 39 polls, worst 0.02 s |
| `list_subjects` while searches queue | 3.62 s | 0.03 s |
| the 4 searches | all finish together at 4.1 s | one at a time: 1.0 / 2.1 / 3.1 / 4.1 s |
| `search_timeout_s: 2.5` | — | calls 3 and 4 get a clean "busy, try again" error at 2.5 s |

The draft is on `gate3-draft` and is unreviewed.

## Found along the way

1. **rapidocr 3.10.0 breaks Docling's OCR**
   (`ImportError ... does not expose PP_OCRV6_LANGS`), confirmed in
   `ingest-worker:gpu-988a636a3257`. Both amd64 worker locks had 3.10.0. The fix pins
   3.9.2 in pyproject and changes only the rapidocr lines of the locks: a full
   re-resolve would have moved dozens of unrelated packages. A fresh `uv pip compile`
   confirms 3.9.2 resolves. Worker FINDINGS 4.
2. **The chunker drops text inside pictures**, and a docling-core quirk:
   - a picture with **two** captions loses both, because HybridChunker re-serializes
     them one by one and a caption alone serializes to nothing;
   - so `picture_text` appends to the one caption rather than adding a second;
   - pictures that Docling itself gives two captions lose them today, whatever the
     settings. Not counted.

   Worker FINDINGS 5.
3. **The worker fetched its models on every run** ("unauthenticated requests"). Fixed
   by piece 3. Worker FINDINGS 6.
4. **The old "75 % bitmap" description of OCR** in parse.py and docs/configuration.md
   was outdated. Rewritten.
5. **My slip.** I deleted the host's scratch directory in the same command as a failed
   copy, so the raw JSON of the OCR probes is gone. Every number in this file is from
   their logged output. The survey JSON was re-run and is committed.

## Decisions for you

Each comes with my recommendation.

1. **OCR + picture text for 14.2?** *Recommend yes, both,* in the one re-ingest the
   heading prefix already needs:
   - **Upside:** the screenshots carry real identifiers (preference names, dialog
     fields).
   - **Risk:** the noise could crowd out answers. The 14.2 question set and both
     canaries judge that after the re-ingest, and nothing may be lost.
2. **OCR on the GPU?** *Recommend yes if 1 is yes:* about 2 h instead of about 10 h for
   14.2, and the bulk ingest scales the same way. It needs one more required key,
   `parse.ocr_backend: onnxruntime | torch`, and the torch models (PP-OCRv6 rec, about
   20 MB, plus cls and the dictionary) baked in by `prefetch_models.py`. Today they come from
   modelscope.cn at first use. It's a small change; I'd make it and re-run the test PDF.
3. **Mode and language:** *recommend `pdf_aware_layout_regions` and `[ch]`.* `[ch]`
   reads Latin script and is the only language that needs no download.
4. **Picture description:** *recommend dropping it.* Its output was generic, it needs a
   C compiler in the image, and it ran out of GPU memory on the shared T4.
5. **Image-only threshold:** *recommend no gate for now.* 14.2 has 28 textless pages and
   no image-only document. The page stats, the warning and the verify-corpus listing
   collect the data, and a gate can follow once the work archive is surveyed.
6. **Review `ocr-draft`:**
   - the diff: `git diff 1647877..ocr-draft`;
   - the inventory branch `ocr-config-keys`.

   Then decide how they land together with the image rebuild.
7. **Still open from before:** Gate 3 (keys, timeout, and LibreChat's MCP timeout to
   match). The tc142-002 label is not open: it was widened in c3b243c.

## Suggested next steps

1. You review `ocr-draft` and answer decisions 1–5. I make decision 2's change, if it's
   a yes.
2. `ocr-draft` and `ocr-config-keys` merge and push together, with your values in the
   inventory. You rebuild the worker and server images: the lock and the Dockerfile
   changed.
3. One re-ingest of `teamcenter_14_2` with the heading prefix (already on `ec2-gpu`)
   and the chosen OCR settings. Then:
   - the 14.2 question set (28/29 to hold);
   - both canaries, including the image test PDF at 8/8;
   - §5.3 and §5.4;
   - `verify-corpus.py`, which now lists the textless pages;
   - drop `teamcenter_14_2_headings`.
4. Gate 3: review `gate3-draft`, merge it, then the load test on the host.
5. Bulk ingest, then the backlog: doc-title prefix for tc142-026, noise filtering, the
   c03 threshold, a bigger question set.
