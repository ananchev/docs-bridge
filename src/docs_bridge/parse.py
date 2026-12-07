"""Pass 1 - parse.

Docling converts each source file (PDF/HTML/DOCX/...) and a structure-aware
chunker splits it into chunks that carry their heading path. This module owns the
Docling import so the converter is created and released entirely within the parse
pass (the embedder never sees it).

API notes, re-verified on docling==2.130.0 / docling-core==2.99.0 (2026-09-28);
re-check all of them on the next bump:
  * `HybridChunker` lives at `docling.chunking.HybridChunker`; chunk heading
    metadata is `chunk.meta.headings`.
  * `chunker.contextualize(chunk)` = the headings, one per line, then the chunk text
    -- and HybridChunker already sizes chunks by that contextualized form
    (`_count_chunk_tokens`), so storing it keeps every chunk within the budget.
  * `HybridChunker(max_tokens=...)` still works but is deprecated: the budget now
    rides on an explicit tokenizer object. We pass the SAME tokenizer the old
    default used (sentence-transformers/all-MiniLM-L6-v2), so a 400-token chunk
    means what it meant when `teamcenter` was built.
  * PPTX speaker notes are extracted, but into `ContentLayer.NOTES`, which the
    chunker skips — so a notes-only deck yields ZERO chunks unless we move them
    into the body (`_promote_speaker_notes`). Reviewer comments share that layer
    inside `COMMENT_SECTION` groups and are deliberately left out.
  * Authored image alt-text (`descr` in DOCX/PPTX) is still ignored by docling:
    the `PictureItem` arrives with no caption and serializes to nothing
    (`_attach_alt_text`).
  * Text inside a picture (OCR'd, or the PDF's own cells in a figure) is filed as
    the `PictureItem`'s children, which the chunker never visits: a picture
    serializes as its captions only (`_promote_picture_text`, parse.picture_text).
  * `RapidOcrOptions(mode=OcrMode...)`; Docling's OcrMode.DEFAULT means
    pdf_aware_layout_regions. rapidocr 3.10.0 breaks it (no PP_OCRV6_LANGS, an
    ImportError when OCR loads); 3.9.2 works.
  * SmartArt is not read at all: a PPTX diagram is skipped, a DOCX one only
    rasterised when LibreOffice is installed (it is not). Its text is typed, in
    diagrams/dataN.xml, so `_inline_smartart` writes it into the package as plain
    paragraphs / a text box before Docling converts it.
  * DOCX/PPTX: the simple pipeline has no OCR. Their text, tables, native charts
    (as a table) and grouped shapes come from the file; pictures arrive as
    `PictureItem`s with pixels (`item.image.pil_image`). `_ocr_office_pictures`
    reads them with `RapidOcrModel(...).reader` -- Docling's own engine class, built
    from the same RapidOcrOptions as the PDF pipeline; `reader(ndarray).txts` is the
    lines.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
import zipfile
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path
from xml.etree import ElementTree

from .config import Config, ParseProfile
from .models import Chunk, PageStats, Subject

log = logging.getLogger(__name__)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def doc_id_for(subject_dir: Path, path: Path) -> str:
    """Stable id = path relative to the subject dir (posix). Survives re-runs and
    is readable in citations; renaming a file is a delete + add, which is correct."""
    return path.relative_to(subject_dir).as_posix()


def _included(doc_id: str, include: tuple[str, ...], exclude: tuple[str, ...]) -> bool:
    """Apply the whitelist/blacklist globs to a doc_id (posix path relative to the
    subject dir). include is a whitelist — if any pattern is present a file must
    match one; exclude is a blacklist and wins over include. Patterns use fnmatch,
    so `*` spans `/`."""
    if include and not any(fnmatch(doc_id, pat) for pat in include):
        return False
    if any(fnmatch(doc_id, pat) for pat in exclude):
        return False
    return True


def scan(subject: Subject, cfg: Config) -> dict[str, Path]:
    """Map doc_id -> path for every supported, non-filtered file under the subject
    dir. Global (cfg) and per-subject include/exclude globs are unioned."""
    root = Path(subject.dir)
    if not root.is_dir():
        log.warning("subject %s: dir %s does not exist", subject.name, root)
        return {}
    include = tuple(cfg.include) + subject.include
    exclude = tuple(cfg.exclude) + subject.exclude
    found: dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in cfg.suffixes):
            continue
        doc_id = doc_id_for(root, p)
        if not _included(doc_id, include, exclude):
            continue
        found[doc_id] = p
    return found


def unsupported(subject: Subject, cfg: Config) -> list[str]:
    """doc_ids of the files under the subject dir that the include/exclude globs
    keep but no parser reads (suffix not in cfg.suffixes): an old .doc, a .xlsx, a
    stray .txt. sync records each one as a failed document (doc_failures); an
    exclude glob is how a subject says a file is meant to stay out."""
    root = Path(subject.dir)
    if not root.is_dir():
        return []
    include = tuple(cfg.include) + subject.include
    exclude = tuple(cfg.exclude) + subject.exclude
    return [
        doc_id_for(root, p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() not in cfg.suffixes
        and _included(doc_id_for(root, p), include, exclude)
    ]


# The tokenizer HybridChunker counted chunk budgets with before docling-core made it
# explicit. Kept deliberately: chunk sizes stay comparable with the existing corpus.
CHUNK_TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"

# Alt-text that says nothing: Office placeholders ("Picture 3", "image1.png") and
# Office's own auto-captions, which describe pixels, not meaning.
_JUNK_ALT = re.compile(
    r"^\s*((picture|image|grafik|bild|graphic|chart|diagram)\s*\d*"
    r"|.*\.(png|jpe?g|gif|bmp|emf|wmf|tiff?|svg))\s*$"
    r"|automatically generated",
    re.IGNORECASE,
)
_NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
_NS_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"


def _pixel_key(img) -> str:
    """Identity of an image by its decoded pixels, so an OOXML media part and the
    docling PictureItem built from it match regardless of re-encoding."""
    rgb = img.convert("RGB")
    return hashlib.sha1(f"{rgb.size}".encode() + rgb.tobytes()).hexdigest()


def _ooxml_alt_texts(path: Path) -> dict[str, str]:
    """Pixel-key -> authored alt-text for every captioned image in a DOCX/PPTX.

    Matching by pixels rather than by position means a picture docling skipped or
    reordered can never inherit a neighbour's description. Images whose bytes PIL
    cannot decode (EMF/WMF) are skipped — docling cannot render those either."""
    from PIL import Image

    out: dict[str, str] = {}
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError):
        return out
    with zf:
        names = set(zf.namelist())
        parts = [n for n in names if re.match(r"(word/document|ppt/slides/slide\d+)\.xml$", n)]
        for part in parts:
            rels_name = f"{part.rsplit('/', 1)[0]}/_rels/{part.rsplit('/', 1)[1]}.rels"
            if rels_name not in names:
                continue
            rels = {
                r.get("Id"): r.get("Target")
                for r in ElementTree.fromstring(zf.read(rels_name))
                if r.tag == f"{{{_NS_PKG_REL}}}Relationship"
            }
            root = ElementTree.fromstring(zf.read(part))
            parent = {c: p for p in root.iter() for c in p}
            for el in root.iter():
                alt = (el.get("descr") or "").strip()
                if not alt or _JUNK_ALT.search(alt):
                    continue
                # climb from docPr / cNvPr to the element that holds the a:blip
                node, blip = el, None
                for _ in range(4):
                    node = parent.get(node)
                    if node is None:
                        break
                    blip = node.find(f".//{{{_NS_A}}}blip")
                    if blip is not None:
                        break
                rid = blip.get(f"{{{_NS_R}}}embed") if blip is not None else None
                target = rels.get(rid or "")
                if not target:
                    continue
                media = (Path(part).parent / target).as_posix()
                media = re.sub(r"[^/]+/\.\./", "", media)
                if media not in names:
                    continue
                try:
                    key = _pixel_key(Image.open(io.BytesIO(zf.read(media))))
                except Exception:  # noqa: BLE001 — undecodable vector formats
                    continue
                out.setdefault(key, alt)
    return out


def _promote_speaker_notes(doc) -> int:
    """Move PPTX speaker notes from the NOTES layer into the body, so the chunker
    indexes them under their slide. Comments (inside COMMENT_SECTION groups) stay
    where they are. Returns how many notes were promoted."""
    from docling_core.types.doc import ContentLayer, DocItemLabel, GroupLabel

    promoted = 0
    for item, _ in doc.iterate_items(included_content_layers={ContentLayer.NOTES}):
        if getattr(item, "label", None) != DocItemLabel.TEXT:
            continue
        par = item.parent.resolve(doc) if item.parent else None
        if getattr(par, "label", None) == GroupLabel.COMMENT_SECTION:
            continue
        item.content_layer = ContentLayer.BODY
        item.text = f"Speaker notes: {item.text}"
        promoted += 1
    return promoted


def _attach_alt_text(doc, path: Path) -> int:
    """Give every picture that has authored alt-text a caption carrying it, so the
    chunk that holds the picture carries its description. Returns how many."""
    from docling_core.types.doc import DocItemLabel, PictureItem

    if path.suffix.lower() not in (".docx", ".pptx"):
        return 0
    alts = _ooxml_alt_texts(path)
    if not alts:
        return 0
    attached = 0
    for item, _ in doc.iterate_items():
        if not isinstance(item, PictureItem) or item.captions or item.image is None:
            continue
        pil = item.image.pil_image
        alt = alts.get(_pixel_key(pil)) if pil is not None else None
        if not alt:
            continue
        cap = doc.add_text(label=DocItemLabel.CAPTION, text=f"Figure: {alt}", parent=item)
        item.captions.append(cap.get_ref())
        attached += 1
    return attached


def _promote_picture_text(doc) -> int:
    """Text Docling files inside a picture -- OCR'd words, or the PDF's own text cells
    in a figure region -- is appended to the picture's caption as
    `Picture text: ...` (a new caption when it has none); returns how many pictures
    got it.

    Docling keeps that text as the PictureItem's children, and the chunker walks the
    document without entering pictures (`iterate_items(traverse_pictures=False)`), so
    it serializes a picture as its captions alone and the text is dropped. Measured on
    tools/canary/images: OCR read the screenshot, the diagram labels and the status
    bar, and none of it reached a chunk. Captions are children too; they are skipped
    here because they are already serialized.

    Appended, never a second caption: HybridChunker re-serializes a multi-item chunk
    item by item (`_make_chunk_from_doc_items`), and a caption alone serializes to
    nothing -- a picture with two captions loses both (docling-core 2.99)."""
    from docling_core.types.doc import DocItemLabel, PictureItem, TextItem

    pictures = [it for it, _ in doc.iterate_items() if isinstance(it, PictureItem)]
    promoted = 0
    for item in pictures:
        caps = {c.cref for c in item.captions}
        words = []
        for ref in item.children:
            if ref.cref in caps:
                continue
            kid = ref.resolve(doc)
            if isinstance(kid, TextItem) and kid.text.strip():
                words.append(kid.text.strip())
        if not words:
            continue
        text = "Picture text: " + " ".join(words)
        if item.captions:
            cap = item.captions[-1].resolve(doc)
            cap.text = f"{cap.text} {text}"
            cap.orig = cap.text
        else:
            cap = doc.add_text(label=DocItemLabel.CAPTION, text=text, parent=item)
            item.captions.append(cap.get_ref())
        promoted += 1
    return promoted


# A page whose PDF text layer holds fewer characters than this counts as having no
# text: a scan, or a page that is one big picture. Only its OCR'd words can reach
# the index (PageStats; data only, nothing gates on it).
TEXTLESS_PAGE_CHARS = 50


def _page_stats(doc, path: Path) -> PageStats | None:
    """PageStats for a PDF, None for any other format. The text layer is read with
    pypdfium2 (Docling's own PDF backend dependency), so OCR'd text never counts as
    text layer; picture cover comes from Docling's layout (its PictureItems)."""
    if path.suffix.lower() != ".pdf":
        return None
    import statistics

    import pypdfium2
    from docling_core.types.doc import PictureItem

    pdf = pypdfium2.PdfDocument(str(path))
    try:
        chars = [len(page.get_textpage().get_text_range().strip()) for page in pdf]
    finally:
        pdf.close()
    covered: dict[int, float] = {}
    for item, _ in doc.iterate_items():
        if not isinstance(item, PictureItem):
            continue
        for prov in item.prov:
            page = doc.pages.get(prov.page_no)
            if page is None or not page.size.width or not page.size.height:
                continue
            share = prov.bbox.area() / (page.size.width * page.size.height)
            covered[prov.page_no] = min(1.0, covered.get(prov.page_no, 0.0) + share)
    n = len(chars)
    return PageStats(
        pages=n,
        pages_without_text=sum(c < TEXTLESS_PAGE_CHARS for c in chars),
        chars_per_page_median=float(statistics.median(chars)) if chars else 0.0,
        picture_cover=round(sum(covered.values()) / n, 4) if n else 0.0,
    )


_NS_DGM = "http://schemas.openxmlformats.org/drawingml/2006/diagram"
_NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_NS_P = "http://schemas.openxmlformats.org/presentationml/2006/main"


def _smartart_lines(data: bytes) -> list[str]:
    """The text of a SmartArt data part (diagrams/dataN.xml), one line per node, in
    the diagram's own order: a walk of the parent-of connections from the `doc`
    point, children by srcOrd. Transition and presentation points carry no text of
    the author's; a node's paragraphs are joined by spaces."""
    from lxml import etree

    root = etree.fromstring(data)
    ns = {"dgm": _NS_DGM, "a": _NS_A}
    text, doc_id = {}, None
    for pt in root.iterfind("dgm:ptLst/dgm:pt", ns):
        kind = pt.get("type", "node")
        if kind == "doc":
            doc_id = pt.get("modelId")
        elif kind in ("node", "asst"):
            paras = [" ".join("".join(p.itertext()).split())
                     for p in pt.iterfind("dgm:t/a:p", ns)]
            text[pt.get("modelId")] = " ".join(p for p in paras if p)
    children: dict[str, list[tuple[int, str]]] = {}
    for cxn in root.iterfind("dgm:cxnLst/dgm:cxn", ns):
        if cxn.get("type", "parOf") == "parOf":
            children.setdefault(cxn.get("srcId"), []).append(
                (int(cxn.get("srcOrd", "0")), cxn.get("destId")))
    lines, stack = [], [doc_id]
    while stack:
        node = stack.pop()
        if text.get(node):
            lines.append(text[node])
        stack.extend(d for _, d in sorted(children.get(node, []), reverse=True))
    return lines


def _inline_smartart(path: Path) -> tuple[bytes | None, int]:
    """The DOCX/PPTX with every SmartArt replaced by its text, or (None, 0) if it has
    none. Docling reads no SmartArt at all (2.130: a PPTX diagram is skipped, a DOCX
    one only rasterised with LibreOffice), yet its words are typed, not drawn. So the
    text goes back where the diagram stood, as content Docling does read: in a DOCX
    a paragraph per node after the diagram's paragraph, in a PPTX a text box in the
    diagram's frame on its slide. Returns the rewritten package and how many."""
    from lxml import etree

    try:
        zin = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError):
        return None, 0
    with zin:
        names = zin.namelist()
        parts = [n for n in names if re.match(r"(word/document|ppt/slides/slide\d+)\.xml$", n)]
        changed: dict[str, bytes] = {}
        count = 0
        for part in parts:
            raw = zin.read(part)
            if _NS_DGM.encode() not in raw:
                continue
            folder, name = part.rsplit("/", 1)
            rels_name = f"{folder}/_rels/{name}.rels"
            rels = {r.get("Id"): r.get("Target")
                    for r in etree.fromstring(zin.read(rels_name))} if rels_name in names else {}
            root = etree.fromstring(raw)
            for ids in list(root.iter(f"{{{_NS_DGM}}}relIds")):
                target = rels.get(ids.get(f"{{{_NS_R}}}dm"))
                data = re.sub(r"[^/]+/\.\./", "", f"{folder}/{target}") if target else None
                if data not in names:
                    continue
                lines = _smartart_lines(zin.read(data))
                if part.startswith("word/"):
                    _docx_replace(ids, lines)
                else:
                    _pptx_replace(ids, lines)
                count += 1
            changed[part] = etree.tostring(root, xml_declaration=True,
                                           encoding="UTF-8", standalone=True)
        if not count:
            return None, 0
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                zout.writestr(info, changed.get(info.filename) or zin.read(info.filename))
        return out.getvalue(), count


def _ancestor(el, tag: str):
    while el is not None and el.tag != tag:
        el = el.getparent()
    return el


def _docx_replace(ids, lines: list[str]) -> None:
    """Drop the run holding the diagram; one paragraph per line after its paragraph,
    which goes too if the diagram was all it held."""
    from lxml import etree

    run, para = _ancestor(ids, f"{{{_NS_W}}}r"), _ancestor(ids, f"{{{_NS_W}}}p")
    if run is None or para is None:
        return
    run.getparent().remove(run)
    for line in reversed(lines):
        p = etree.Element(f"{{{_NS_W}}}p")
        t = etree.SubElement(etree.SubElement(p, f"{{{_NS_W}}}r"), f"{{{_NS_W}}}t")
        t.text = line
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        para.addnext(p)
    if para.find(f".//{{{_NS_W}}}t") is None:
        para.getparent().remove(para)


def _pptx_replace(ids, lines: list[str]) -> None:
    """Swap the diagram's graphicFrame for a text box with the same id, name and
    position, one paragraph per line."""
    from lxml import etree

    frame = _ancestor(ids, f"{{{_NS_P}}}graphicFrame")
    if frame is None:
        return
    P, A = f"{{{_NS_P}}}", f"{{{_NS_A}}}"
    sp = etree.Element(f"{P}sp")
    nv = etree.SubElement(sp, f"{P}nvSpPr")
    old = frame.find(f"{P}nvGraphicFramePr/{P}cNvPr")
    etree.SubElement(nv, f"{P}cNvPr", id=old.get("id"), name=old.get("name"))
    etree.SubElement(nv, f"{P}cNvSpPr", txBox="1")
    etree.SubElement(nv, f"{P}nvPr")
    sppr = etree.SubElement(sp, f"{P}spPr")
    xfrm = frame.find(f"{P}xfrm")
    if xfrm is not None:
        a_xfrm = etree.SubElement(sppr, f"{A}xfrm")
        a_xfrm.extend(list(xfrm))
    body = etree.SubElement(sp, f"{P}txBody")
    etree.SubElement(body, f"{A}bodyPr")
    for line in lines:
        etree.SubElement(etree.SubElement(etree.SubElement(body, f"{A}p"), f"{A}r"),
                         f"{A}t").text = line
    frame.addprevious(sp)
    frame.getparent().remove(frame)


def _ocr_office_pictures(doc, reader) -> int:
    """OCR every picture of a DOCX/PPTX and file the words as the picture's children,
    where Docling files its own OCR of a PDF picture -- so _promote_picture_text treats
    both alike. Docling has no OCR for office formats: their text is read from the
    file itself, and only the embedded pictures (screenshots, scans) hold words it
    cannot see. `reader` is the RapidOCR engine Docling builds for the PDF pipeline,
    from the same options, so both formats read with one set of models. Pictures
    with no decodable pixels (EMF/WMF) are skipped -- Docling has no image for them
    either. Returns how many pictures yielded text."""
    import numpy
    from docling_core.types.doc import DocItemLabel, PictureItem

    read = 0
    for item, _ in doc.iterate_items():
        if not isinstance(item, PictureItem) or item.image is None:
            continue
        pil = item.image.pil_image
        if pil is None or min(pil.size) < OCR_MIN_PICTURE_PX:
            continue
        result = reader(numpy.array(pil.convert("RGB")))
        txts = [t.strip() for t in (getattr(result, "txts", None) or ()) if t.strip()]
        for t in txts:
            doc.add_text(label=DocItemLabel.TEXT, text=t, parent=item)
        read += bool(txts)
    return read


# A DOCX/PPTX picture narrower or lower than this many pixels (a bullet, an icon)
# is not OCR'd.
OCR_MIN_PICTURE_PX = 16
OFFICE_SUFFIXES = (".docx", ".pptx")


class Parser:
    """Holds the Docling converters + chunker for the duration of the parse pass: one
    converter per parse profile, built the first time a document needs it. After
    each parse(), `last_stats` holds that document's PageStats (None when it is not
    a PDF)."""

    def __init__(self, cfg: Config) -> None:
        from docling.chunking import HybridChunker
        from docling_core.transforms.chunker.tokenizer.huggingface import (
            HuggingFaceTokenizer,
        )

        self.cfg = cfg
        self.last_stats: PageStats | None = None
        self._converters: dict[str, tuple] = {}   # profile name -> (convert, reader)
        # The layout and table models on parse.device. Docling's own choice (AUTO)
        # takes the CPU without a word when CUDA is missing -- a cuda config refuses
        # to start instead.
        if cfg.parse.device == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"parse.device is cuda, but torch {torch.__version__} sees no GPU "
                    f"(CUDA build: {torch.version.cuda}) -- the worker image is not "
                    f"runtime-gpu, or the container was started without --gpus"
                )
            log.info("parse on %s (torch %s, CUDA %s)", torch.cuda.get_device_name(0),
                     torch.__version__, torch.version.cuda)
        # Structure-aware chunking with the configured token budget. HybridChunker
        # merges undersized peers and splits oversized blocks to ~max_tokens.
        self._chunker = HybridChunker(
            tokenizer=HuggingFaceTokenizer.from_pretrained(
                model_name=CHUNK_TOKENIZER, max_tokens=cfg.chunk.target_tokens
            )
        )

    def _converter(self, profile: ParseProfile) -> tuple:
        """(convert, OCR reader or None) for a profile, built on first use."""
        if profile.name in self._converters:
            return self._converters[profile.name]
        from docling.datamodel.accelerator_options import (
            AcceleratorDevice,
            AcceleratorOptions,
        )
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            ConvertPipelineOptions,
            OcrMode,
            PdfPipelineOptions,
            RapidOcrOptions,
        )
        from docling.document_converter import (
            DocumentConverter,
            PdfFormatOption,
            PowerpointFormatOption,
            WordFormatOption,
        )

        accel = AcceleratorOptions(device=AcceleratorDevice(self.cfg.parse.device))
        # OCR, when the profile has it, names its mode and languages (ParseProfile):
        # pdf_aware_layout_regions OCRs only the layout regions the PDF's text does
        # not cover, i.e. pictures and scanned pages, so a digital PDF pays for its
        # figures, not its pages. The engine is RapidOCR on parse.ocr_backend:
        # onnxruntime (the CPU, ~2.4 s/page on 14.2's picture-heavy manuals) or torch
        # (on parse.device, ~0.35 s/page on the T4). Table-structure detection stays
        # on (tables carry content).
        pdf_opts = PdfPipelineOptions()
        pdf_opts.accelerator_options = accel
        pdf_opts.do_ocr = profile.ocr
        reader = None
        if profile.ocr:
            from docling.models.stages.ocr.rapid_ocr_model import RapidOcrModel

            pdf_opts.ocr_options = RapidOcrOptions(
                backend=self.cfg.parse.ocr_backend, mode=OcrMode(profile.ocr_mode),
                lang=list(profile.ocr_lang),
            )
            reader = RapidOcrModel(
                enabled=True, artifacts_path=None, options=pdf_opts.ocr_options,
                accelerator_options=accel,
            ).reader
        pdf_opts.do_table_structure = self.cfg.parse.table_structure
        # Office formats get their own registered options. Without an entry here
        # every future enrichment flag (picture description, Tier 3) silently
        # no-ops on DOCX/PPTX (docling-jobkit #145) — the PDF-only map was that bug.
        office_opts = ConvertPipelineOptions()
        convert = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts),
                InputFormat.DOCX: WordFormatOption(pipeline_options=office_opts),
                InputFormat.PPTX: PowerpointFormatOption(pipeline_options=office_opts),
            }
        ).convert
        log.info("parse profile %s: %s%s", profile.name, profile.key,
                 f" on {self.cfg.parse.ocr_backend}" if profile.ocr else "")
        self._converters[profile.name] = (convert, reader)
        return convert, reader

    def prepare(self, profile: ParseProfile) -> None:
        """Build the profile's converter (and OCR reader) now. sync calls it before
        its per-document loop: a converter that cannot be built (an import, a model
        missing offline, CUDA) is the worker's failure, not every document's."""
        self._converter(profile)

    def parse(
        self, subject: Subject, doc_id: str, path: Path, content_hash: str,
        profile: ParseProfile,
    ) -> list[Chunk]:
        convert, reader = self._converter(profile)
        inlined, smartart = None, 0
        if path.suffix.lower() in OFFICE_SUFFIXES:
            # An extra, not the parse: if it raises, Docling still reads the file
            # as it is -- the document loses its SmartArt text, not its place.
            try:
                inlined, smartart = _inline_smartart(path)
            except Exception:
                log.warning("%s: SmartArt not read, the file is parsed without it",
                            doc_id, exc_info=True)
        if inlined is None:
            doc = convert(str(path)).document
        else:
            from docling.datamodel.base_models import DocumentStream

            doc = convert(DocumentStream(name=path.name, stream=io.BytesIO(inlined))).document
        notes = _promote_speaker_notes(doc)
        alts = _attach_alt_text(doc, path)
        ocrd = (_ocr_office_pictures(doc, reader)
                if reader is not None and path.suffix.lower() in OFFICE_SUFFIXES else 0)
        pics = _promote_picture_text(doc) if profile.picture_text else 0
        if smartart or notes or alts or ocrd or pics:
            log.debug("%s: %d SmartArt, %d speaker notes, %d alt-texts, %d office "
                      "pictures OCR'd, %d picture texts", doc_id, smartart, notes, alts,
                      ocrd, pics)
        try:
            self.last_stats = _page_stats(doc, path)
        except Exception:   # data only (doc_stats): never fails the document
            log.warning("%s: page stats not recorded", doc_id, exc_info=True)
            self.last_stats = None
        st = self.last_stats
        if st is not None and st.pages_without_text and not profile.ocr:
            log.warning("%s: %d of %d pages have no text layer and its profile %s has "
                        "no OCR -- their text is not indexed", doc_id,
                        st.pages_without_text, st.pages, profile.name)
        last_updated = datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc
        ).isoformat()

        chunks: list[Chunk] = []
        for i, ch in enumerate(self._chunker.chunk(doc)):
            if not (ch.text or "").strip():
                continue
            # The text that is embedded, reranked and returned carries its headings:
            # an answer named only in a heading (a preference, a button table) is
            # otherwise invisible to both channels and the reranker. Measured
            # 2026-12-07 on teamcenter-14.2: 28/29 vs 26/29, none lost (plan §8 3b).
            text = self._chunker.contextualize(ch).strip()
            headings = getattr(ch.meta, "headings", None) or []
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    subject=subject.name,
                    source_path=str(path),
                    chunk_index=i,
                    text=text,
                    section_path=" > ".join(headings),
                    content_hash=content_hash,
                    last_updated=last_updated,
                )
            )
        return chunks
