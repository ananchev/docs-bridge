"""Fetch every model the worker loads into the image, at build time.

Run by the Dockerfile with HF_HUB_CACHE pointing into the image; the runtime then
sets HF_HUB_OFFLINE=1, so a parse never contacts the Hugging Face Hub and a model
missing from this list fails the run by its name instead of being fetched.

What a parse loads, as parse.Parser builds it:
  * Docling's PDF pipeline: the layout model (docling-layout-heron) and TableFormer
    (docling-models), at the revisions docling pins. The device does not change the
    files, so the CPU builds them here (no GPU at build time).
  * The chunker's tokenizer (parse.CHUNK_TOKENIZER).
  * RapidOCR's [ch] models ship inside its wheel -- nothing to fetch. Any other
    parse.ocr_lang is downloaded by RapidOCR itself from modelscope.cn at first use,
    which HF_HUB_OFFLINE does not stop: add it here before configuring it.
DOCX/PPTX go through Docling's simple pipeline, which loads no model.

Kept beside the Dockerfile, not imported from docs_bridge: this layer is keyed on
the lock and this file, so an app-code change does not re-download the models.
Change it with parse.py.
"""

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

CHUNK_TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"   # = parse.CHUNK_TOKENIZER

opts = PdfPipelineOptions()
opts.do_ocr = False
opts.do_table_structure = True
opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
).initialize_pipeline(InputFormat.PDF)
HuggingFaceTokenizer.from_pretrained(model_name=CHUNK_TOKENIZER, max_tokens=400)
print("prefetched: Docling layout + TableFormer, chunk tokenizer", CHUNK_TOKENIZER)
