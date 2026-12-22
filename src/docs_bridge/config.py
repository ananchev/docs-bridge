"""Config loading. The whole Pi->M2 portability model is config-only (design §6):
host-variable values live in containers-at-home group_vars, get templated into
this file, and mounted at /config/config.yaml. Nothing host-specific is baked
into the image.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from fnmatch import fnmatch

import yaml

from .models import Subject
from .ort_session import check_precision

DEFAULT_CONFIG_PATH = os.environ.get("DOCS_BRIDGE_CONFIG", "/config/config.yaml")

# BGE-M3 dense dimension. Overridable in config for a different embedding model,
# but the full-fidelity stack pins BAAI/bge-m3 (design §1).
DEFAULT_EMBED_DIM = 1024

SUPPORTED_SUFFIXES = {".pdf", ".html", ".htm", ".md", ".docx", ".pptx"}


@dataclass
class ChunkCfg:
    target_tokens: int = 400
    overlap: int = 60
    strategy: str = "structure_aware"


@dataclass
class QdrantCfg:
    host: str = "qdrant"
    port: int = 6333
    on_disk_vectors: bool = False  # pi5: false (tiny corpus); macmini: true
    quantization: str = "none"     # "none" | "scalar"


@dataclass
class ParseCfg:
    """The `parse:` section: how the host parses, whatever the document. device is
    REQUIRED, and ocr_backend whenever a profile has ocr on (plan §8 3b: no silent
    defaults); _parse() checks them. HOW a document is parsed is its profile's
    (ParseProfile), chosen per file by its subject's `parse:` rules.
      device       cpu | cuda: Docling's layout and table models
      ocr_backend  onnxruntime (the CPU: the image's onnxruntime has no CUDA) |
                   torch (on `device`)"""
    device: str
    table_structure: bool = True   # keep: tables carry real content
    ocr_backend: str | None = None


@dataclass(frozen=True)
class ParseProfile:
    """One named way to ingest (`parse_profiles:`). ocr and picture_text are REQUIRED,
    ocr_mode + ocr_lang with ocr on; _profiles() checks them.
      ocr           RapidOCR over the regions Docling hands it (PDF), and over every
                    picture of a DOCX/PPTX (Docling has no OCR for those)
      ocr_mode      which PDF regions: pdf_aware_layout_regions (layout regions the
                    PDF's own text does not cover -- pictures, scanned pages) |
                    layout_regions | full_page. Docling's `default` is not accepted:
                    an alias whose meaning is the library's to change.
      ocr_lang      RapidOCR recognizers, from OCR_LANGS (the ones baked into the
                    worker image)
      picture_text  text INSIDE a picture (OCR'd, or the PDF's own text cells in a
                    figure) joins the picture's caption -- otherwise the chunker
                    drops it"""
    name: str
    ocr: bool
    picture_text: bool
    ocr_mode: str | None = None
    ocr_lang: tuple[str, ...] | None = None

    @property
    def key(self) -> str:
        """What the manifest records per document (docs.parse_key): the settings that
        change the chunks, not the name -- renaming a profile re-parses nothing,
        changing what it does re-parses every document under it. The OCR backend is
        not in it: both read the same text (2026-12-07, [ch])."""
        d = {"ocr": self.ocr, "picture_text": self.picture_text}
        if self.ocr:
            d.update(ocr_mode=self.ocr_mode, ocr_lang=list(self.ocr_lang or ()))
        return json.dumps(d, sort_keys=True)


# What every document was parsed with before profiles existed (OCR off, no picture
# text): the manifest's NULL parse_key means this.
LEGACY_PARSE_KEY = ParseProfile("legacy", ocr=False, picture_text=False).key


@dataclass
class IngestCfg:
    batch_size: int = 8            # pi5: 8 (peak RAM < 8GB); macmini: 64
    two_pass: bool = True          # release Docling before loading BGE-M3


@dataclass
class EmbedCfg:
    """Where vectors come from -- worker and server alike. REQUIRED (plan §8 3b: no
    silent defaults); _embed() checks it.
      mode: service   the embedder service (embed_service.py) at `url` -- EC2. The
                      service owns the model, the runtime and the precision; this
                      process holds no embedder at all.
      mode: local     OnnxEmbedder in-process from `model_dir` on `device` at
                      `precision` -- the CPU INT8 line (runtime-cpu images)."""
    mode: str
    url: str | None = None
    device: str | None = None
    precision: str | None = None
    model_dir: str | None = None


@dataclass
class RerankCfg:
    """docs-bridge server only. BGE-reranker-v2-m3 as ONNX, from the models image.

    device / precision / bucket are REQUIRED (plan §8 3b: no silent defaults) -- a
    config without them refuses to start, naming the key; _rerank() checks them.
      device     cpu | cuda    (cuda = CUDA provider only, never a CPU fallback)
      precision  int8 | fp32 | fp16   (int8 is CPU only, fp16 CUDA only)
      bucket     0 = one batch; N = length-sorted sub-batches of N (rerank.py)
      concurrency  reranks allowed to run at once (a semaphore in search.py): the
                 searches in the threadpool queue for it instead of oversubscribing
                 the GPU or the cores (plan §6.1; one T4: 1)
    OPTIONAL, both there to bound the reranker's memory on the CPU (rerank.py):
      batch_size     0 (default) = one batch; N = sub-batches of N in the candidates'
                     original order. Refused together with bucket > 0.
      cpu_mem_arena  true (default, onnxruntime's own) | false: no CPU memory arena
                     for the reranker session. Refused with device: cuda."""
    device: str
    precision: str
    bucket: int
    concurrency: int
    enabled: bool = True
    model_dir: str = "/opt/bge-reranker-onnx"
    max_length: int = 512          # cross-encoder truncates (query, passage) pairs
    top_n: int = 30                # rerank this many fused candidates, then cut to k
    # Total candidate budget when a search spans MULTIPLE pools (subject=list|"all").
    # Candidates are gathered across the named collections and capped at this many
    # before rerank, so latency stays bounded regardless of pool count (rerank is the
    # cost). Bigger than top_n so cross-pool hits aren't squeezed out; single-pool
    # search still uses top_n unchanged.
    multi_top_n: int = 60
    batch_size: int = 0            # 0 = one batch; N = original-order sub-batches
    cpu_mem_arena: bool = True     # device cpu only


@dataclass
class ServerCfg:
    """docs-bridge server only (ignored by the ingest-worker).

    search_timeout_s is REQUIRED (no silent defaults): a tool call still running
    after it fails with a clean MCP error (REST: 504) instead of hanging past the
    client's own timeout -- set it below LibreChat's MCP timeout. The abandoned search
    is not killed: one already reranking finishes, one still queued for a rerank slot
    gives up (Searcher.search's deadline)."""
    search_timeout_s: float
    host: str = "0.0.0.0"
    port: int = 8080
    default_k: int = 6             # design §9: search(..., k=6)
    prefetch_limit: int = 50       # per branch (dense / sparse) before RRF fusion
    # MCP server `instructions` (returned in the initialize handshake). Clients (e.g.
    # LibreChat) inject this into the model's context to steer how the tools' results
    # are used — citation + answer-language policy. Config-driven so it's tunable via
    # the mounted config.yaml (re-render + restart) without rebuilding the image.
    instructions: str = ""


@dataclass
class Config:
    embedding_model: str
    embedding_dim: int
    chunk: ChunkCfg
    parse: ParseCfg
    parse_profiles: dict[str, ParseProfile]
    qdrant: QdrantCfg
    ingest: IngestCfg
    subjects: list[Subject]
    manifest_path: str
    embed: EmbedCfg
    rerank: RerankCfg                                       # server only
    server: ServerCfg                                       # server only
    suffixes: set[str] = field(default_factory=lambda: set(SUPPORTED_SUFFIXES))
    # Global file filters (globs matched against the doc_id = path relative to the
    # subject dir, posix). Apply to EVERY subject and are unioned with each subject's
    # own include/exclude. include = whitelist (any include pattern at either level
    # means a file must match one); exclude = blacklist (exclude wins). See scan().
    include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)

    def subject(self, name: str) -> Subject:
        for s in self.subjects:
            if s.name == name:
                return s
        known = ", ".join(s.name for s in self.subjects) or "<none>"
        raise KeyError(f"unknown subject {name!r}; configured subjects: {known}")

    def profile_for(self, subject: Subject, doc_id: str) -> ParseProfile:
        """The profile of the subject's first `parse:` rule whose glob matches the
        doc_id (fnmatch, so `*` spans `/`). A file no rule matches is an error: the
        subject has not said how to ingest it."""
        for pattern, profile in subject.parse:
            if fnmatch(doc_id, pattern):
                return self.parse_profiles[profile]
        raise ValueError(f"subject {subject.name}: no parse rule matches {doc_id!r} "
                         f"(rules: {', '.join(p for p, _ in subject.parse)}) -- add one, "
                         f"e.g. {{match: '*', profile: <name>}} last")


def _check_unique(subjects: list[Subject], path: str) -> None:
    """One name and one collection per subject. Two subjects MAY share a dir (each
    picks its files with include/exclude), but never a collection: a collection is
    the unit stamped with one embedder fingerprint (manifest `collections`), and a
    doc-scoped delete in a shared collection would hit the other subject's points."""
    for attr in ("name", "collection"):
        seen: dict[str, str] = {}
        for s in subjects:
            v = getattr(s, attr)
            if v in seen:
                raise ValueError(
                    f"subjects {seen[v]!r} and {s.name!r} share {attr} {v!r} in {path}; "
                    f"each subject needs its own {attr}"
                )
            seen[v] = s.name


# Docling's OcrMode values, less `default` (ParseCfg). Spelled out here: the server
# image has no docling to import them from.
OCR_MODES = ("pdf_aware_layout_regions", "layout_regions", "full_page")
OCR_BACKENDS = ("onnxruntime", "torch")
# The RapidOCR recognizers images/ingest-worker/prefetch_models.py bakes in, for both
# backends: any other would be downloaded from modelscope.cn mid-parse, which the
# offline worker must not do. latin: English, Dutch and other Latin script; ch:
# Chinese + Latin script (the one bundled in the wheel).
OCR_LANGS = ("latin", "ch")
# Keys `parse:` held before profiles; refused by name, never ignored.
PARSE_MOVED = ("ocr", "picture_text", "ocr_mode", "ocr_lang")

RERANK_REQUIRED = ("device", "precision", "bucket", "concurrency")
PARSE_DEVICES = ("cpu", "cuda")
EMBED_REQUIRED = {"service": ("url",), "local": ("device", "precision", "model_dir")}
# Top-level keys the `embed:` section replaced; refused by name, never ignored.
EMBED_REPLACED = ("embedding_backend", "embedding_int8", "onnx_model_dir")


def _embed(raw: dict, top: dict, path: str) -> EmbedCfg:
    """EmbedCfg from the `embed:` section, refusing anything missing or impossible."""
    old = [k for k in EMBED_REPLACED if k in top]
    if old:
        raise ValueError(f"{', '.join(old)} in {path} replaced by the `embed:` section "
                         f"(mode: service + url, or mode: local + device, precision, "
                         f"model_dir)")
    mode = raw.get("mode")
    if mode not in EMBED_REQUIRED:
        got = "not set" if mode is None else repr(mode)
        raise ValueError(f"embed.mode {got} in {path}: service (the embedder service "
                         f"at embed.url) or local (in-process) -- required, no default")
    missing = [k for k in EMBED_REQUIRED[mode] if raw.get(k) is None]
    if missing:
        raise ValueError(f"embed.{', embed.'.join(missing)} not set in {path} -- "
                         f"required for embed.mode {mode}, no default")
    stray = [k for k in raw if k != "mode" and k not in EMBED_REQUIRED[mode]]
    if stray:
        raise ValueError(f"embed.{', embed.'.join(stray)} in {path} means nothing with "
                         f"embed.mode {mode} -- the "
                         + ("service owns its model, device and precision"
                            if mode == "service" else "local embedder has no url"))
    cfg = EmbedCfg(**raw)
    if mode == "local":
        check_precision("embed", cfg.device, cfg.precision, path)
    return cfg


def _profiles(raw, path: str) -> dict[str, ParseProfile]:
    """The `parse_profiles:` section: name -> ParseProfile, at least one, each
    refusing anything missing or meaningless."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"parse_profiles not set in {path} -- required: named ways to "
                         f"ingest, e.g. text: {{ocr: false, picture_text: false}}; each "
                         f"subject's `parse:` rules pick one per file")
    out: dict[str, ParseProfile] = {}
    for name, p in raw.items():
        where = f"parse_profiles.{name}"
        if not isinstance(p, dict):
            raise ValueError(f"{where} in {path}: a mapping of ocr, picture_text, ...")
        unknown = set(p) - {"ocr", "picture_text", "ocr_mode", "ocr_lang"}
        if unknown:
            raise ValueError(f"{where}.{', '.join(sorted(unknown))} in {path}: unknown")
        for k in ("ocr", "picture_text"):
            if not isinstance(p.get(k), bool):
                raise ValueError(f"{where}.{k} {p.get(k)!r} in {path}: true or false -- "
                                 f"required, no default")
        if not p["ocr"]:
            stray = [k for k in ("ocr_mode", "ocr_lang") if k in p]
            if stray:
                raise ValueError(f"{where}.{', '.join(stray)} in {path}: meaningless "
                                 f"with ocr: false -- remove")
        else:
            if p.get("ocr_mode") not in OCR_MODES:
                raise ValueError(f"{where}.ocr_mode {p.get('ocr_mode')!r} in {path}: "
                                 f"{' | '.join(OCR_MODES)} -- required with ocr: true")
            lang = p.get("ocr_lang")
            if (not isinstance(lang, list) or not lang
                    or not all(x in OCR_LANGS for x in lang)):
                raise ValueError(f"{where}.ocr_lang {lang!r} in {path}: a list of "
                                 f"{' | '.join(OCR_LANGS)} (the recognizers baked into "
                                 f"the worker image) -- required with ocr: true")
        out[name] = ParseProfile(name=name, ocr=p["ocr"], picture_text=p["picture_text"],
                                 ocr_mode=p.get("ocr_mode"),
                                 ocr_lang=tuple(p["ocr_lang"]) if p["ocr"] else None)
    return out


def _parse(raw: dict, profiles: dict[str, ParseProfile], path: str) -> ParseCfg:
    """ParseCfg from the `parse:` section. device is required: Docling's own AUTO
    falls back to the CPU without a word when CUDA is missing, and a parse pass on the
    wrong device is not a thing to find out from the clock."""
    moved = [k for k in PARSE_MOVED if k in raw]
    if moved:
        raise ValueError(f"parse.{', parse.'.join(moved)} in {path} moved to "
                         f"parse_profiles (one per way to ingest, chosen per file by each "
                         f"subject's `parse:` rules)")
    if raw.get("device") not in PARSE_DEVICES:
        raise ValueError(f"parse.device {raw.get('device')!r} in {path}: cpu or cuda -- "
                         f"required, no default (the device Docling's layout and table "
                         f"models run on)")
    if any(p.ocr for p in profiles.values()):
        if raw.get("ocr_backend") not in OCR_BACKENDS:
            raise ValueError(f"parse.ocr_backend {raw.get('ocr_backend')!r} in {path}: "
                             f"{' | '.join(OCR_BACKENDS)} -- required when a profile has "
                             f"ocr: true")
    elif "ocr_backend" in raw:
        raise ValueError(f"parse.ocr_backend in {path}: meaningless with no profile "
                         f"that has ocr: true -- remove")
    return ParseCfg(**raw)


def _rules(s: dict, profiles: dict[str, ParseProfile], path: str) -> tuple:
    """A subject's `parse:` rules as ((glob, profile name), ...), in order."""
    rules = s.get("parse")
    if not isinstance(rules, list) or not rules:
        raise ValueError(f"subject {s.get('name')!r} in {path}: `parse:` rules required "
                         f"-- a list of {{match: <glob>, profile: <name>}}, first match "
                         f"wins, e.g. {{match: '*', profile: text}}")
    out = []
    for r in rules:
        if not isinstance(r, dict) or set(r) != {"match", "profile"}:
            raise ValueError(f"subject {s.get('name')!r} in {path}: parse rule {r!r} -- "
                             f"needs exactly match and profile")
        if r["profile"] not in profiles:
            raise ValueError(f"subject {s.get('name')!r} in {path}: parse rule profile "
                             f"{r['profile']!r} is not in parse_profiles "
                             f"({', '.join(profiles)})")
        out.append((str(r["match"]), r["profile"]))
    return tuple(out)


def _rerank(raw: dict, path: str) -> RerankCfg:
    """RerankCfg from the `rerank:` section, refusing anything missing or impossible."""
    if "int8" in raw:
        raise ValueError(f"rerank.int8 in {path} was replaced by rerank.device + "
                         f"rerank.precision (int8 on CPU: device: cpu, precision: int8)")
    missing = [k for k in RERANK_REQUIRED if raw.get(k) is None]
    if missing:
        raise ValueError(f"rerank.{', rerank.'.join(missing)} not set in {path} -- "
                         f"required, no default (device: cpu|cuda, precision: "
                         f"int8|fp32|fp16, bucket: 0 or a sub-batch size, "
                         f"concurrency: reranks at once)")
    cfg = RerankCfg(**raw)
    check_precision("rerank", cfg.device, cfg.precision, path)
    if not isinstance(cfg.bucket, int) or isinstance(cfg.bucket, bool) or cfg.bucket < 0:
        raise ValueError(f"rerank.bucket {cfg.bucket!r} in {path}: 0 or a positive int")
    if not isinstance(cfg.concurrency, int) or isinstance(cfg.concurrency, bool) \
            or cfg.concurrency < 1:
        raise ValueError(f"rerank.concurrency {cfg.concurrency!r} in {path}: a positive int")
    if not isinstance(cfg.batch_size, int) or isinstance(cfg.batch_size, bool) \
            or cfg.batch_size < 0:
        raise ValueError(f"rerank.batch_size {cfg.batch_size!r} in {path}: 0 or a "
                         f"positive int")
    if cfg.batch_size and cfg.bucket:
        raise ValueError(f"rerank.batch_size {cfg.batch_size} with rerank.bucket "
                         f"{cfg.bucket} in {path}: one or the other -- set one to 0")
    if "cpu_mem_arena" in raw:
        if not isinstance(cfg.cpu_mem_arena, bool):
            raise ValueError(f"rerank.cpu_mem_arena {cfg.cpu_mem_arena!r} in {path}: "
                             f"true or false")
        if cfg.device == "cuda":
            raise ValueError(f"rerank.cpu_mem_arena in {path}: meaningless with "
                             f"rerank.device cuda -- remove")
    return cfg


def _server(raw: dict, path: str) -> ServerCfg:
    """ServerCfg from the `server:` section; search_timeout_s is required."""
    t = raw.get("search_timeout_s")
    if t is None:
        raise ValueError(f"server.search_timeout_s not set in {path} -- required, no "
                         f"default (seconds a search may run before the tool call "
                         f"fails; below the MCP client's own timeout)")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or t <= 0:
        raise ValueError(f"server.search_timeout_s {t!r} in {path}: positive seconds")
    return ServerCfg(**raw)


def load(path: str | None = None) -> Config:
    path = path or DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    chunk = ChunkCfg(**(raw.get("chunk") or {}))
    profiles = _profiles(raw.get("parse_profiles"), path)
    parse = _parse(raw.get("parse") or {}, profiles, path)
    qdrant = QdrantCfg(**(raw.get("qdrant") or {}))
    ingest = IngestCfg(**(raw.get("ingest") or {}))
    embed = _embed(raw.get("embed") or {}, raw, path)
    rerank = _rerank(raw.get("rerank") or {}, path)
    server = _server(raw.get("server") or {}, path)

    subjects = [
        Subject(
            name=s["name"],
            dir=s["dir"],
            collection=s["collection"],
            description=(s.get("description") or "").strip(),
            include=tuple(s.get("include") or ()),
            exclude=tuple(s.get("exclude") or ()),
            parse=_rules(s, profiles, path),
        )
        for s in (raw.get("subjects") or [])
    ]
    if not subjects:
        raise ValueError(f"no subjects configured in {path}")
    _check_unique(subjects, path)

    suffixes = raw.get("suffixes")
    suffixes = {s.lower() for s in suffixes} if suffixes else set(SUPPORTED_SUFFIXES)

    return Config(
        embedding_model=raw.get("embedding_model", "BAAI/bge-m3"),
        embedding_dim=int(raw.get("embedding_dim", DEFAULT_EMBED_DIM)),
        chunk=chunk,
        parse=parse,
        parse_profiles=profiles,
        qdrant=qdrant,
        ingest=ingest,
        subjects=subjects,
        manifest_path=raw.get("manifest_path", "/data/state/manifest.sqlite"),
        suffixes=suffixes,
        include=list(raw.get("include") or []),
        exclude=list(raw.get("exclude") or []),
        embed=embed,
        rerank=rerank,
        server=server,
    )
