"""docs-bridge server: FastMCP tools + REST mirror on one ASGI app (design §9/§15).

Surface (all behind a static bearer token, except /healthz):
  - MCP (streamable-http) at /mcp   ->  tools: list_subjects(), search()
  - REST mirror                     ->  GET /healthz, GET /v1/subjects, POST /v1/search

Auth is static bearer tokens (DOCS_BRIDGE_TOKENS / DOCS_BRIDGE_TOKEN) — the design's
chosen model: the data-compliant clients send a static header (§14). A SET of tokens
is accepted, one per client (LibreChat, a local Claude Code / opencode, ...), each
independently revocable. It is kept as a clean ASGI middleware seam so that IF a
consumer MCP client (claude.ai) is ever required, only this layer swaps to the OAuth
`mcp-auth` AS — nothing else changes.

NOTE (verify on the Pi): the FastMCP integration points used here are `mcp.http_app(
path=...)` returning a Starlette app and `.lifespan`. Pin fastmcp exactly once these
are confirmed against the installed version.
"""

from __future__ import annotations

import hmac
import logging
import os
import time

from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Mount

from . import config
from .config import Config
from .rest import build_rest_routes, run_bounded
from .search import Searcher

log = logging.getLogger(__name__)

# How long a starting server waits for the embedder service to accept connections.
# Both containers start together at boot and the service needs ~10-20 s to load its
# model; without the wait the server crashed and was restarted until it came up.
EMBEDDER_WAIT_S = 120


def _wait_for_embedder(searcher: Searcher, cfg: Config) -> None:
    """Retry ONLY "connection failed" (the service is not listening yet) until
    EMBEDDER_WAIT_S; any other error -- an HTTP error, a fingerprint mismatch -- and
    a service still down at the deadline fail at once."""
    import httpx

    if cfg.embed.mode != "service":
        return
    deadline = time.monotonic() + EMBEDDER_WAIT_S
    while True:
        try:
            searcher.embedder  # fetches the service's fingerprint
            return
        except RuntimeError as e:
            if not isinstance(e.__cause__, httpx.TransportError):
                raise
            if time.monotonic() > deadline:
                raise RuntimeError(f"embedder service {cfg.embed.url} still unreachable "
                                   f"after {EMBEDDER_WAIT_S} s") from e
            log.info("embedder service %s not up yet (%s); retrying in 2 s",
                     cfg.embed.url, type(e.__cause__).__name__)
            time.sleep(2)


def build_mcp(searcher: Searcher, cfg: Config):
    """The MCP tool surface (design §9). Thin wrappers over the shared Searcher so
    the MCP tools and the REST mirror are the identical retrieve->rerank path."""
    from fastmcp import FastMCP
    from fastmcp.exceptions import ToolError

    # The MCP `instructions` steer the consuming LLM. Composed from the operator's
    # generic policy (cfg.server.instructions: grounding + citation + language) PLUS an
    # auto-generated catalog of corpora built from the subject descriptions — so the
    # policy text stays corpus-agnostic and a new subject appears here automatically
    # (single source of truth = Subject.description). See ServerCfg.instructions.
    catalog = "\n".join(
        f"- {s.name}: {s.description}" for s in cfg.subjects if s.description
    )
    parts = [cfg.server.instructions.strip()]
    if catalog:
        parts.append(
            "Choose the `subject` whose description best matches the question. "
            "Available corpora:\n" + catalog
        )
    instructions = "\n\n".join(p for p in parts if p) or None
    mcp = FastMCP(name="docs-bridge", instructions=instructions)
    timeout_s = cfg.server.search_timeout_s

    async def bounded(fn, *args, **kwargs):
        # async tools + the threadpool: a search never blocks the event loop, so
        # /healthz and other sessions stay live (plan §6.1); the timeout turns a
        # search stuck in the queue into a clean tool error.
        try:
            return await run_bounded(timeout_s, fn, *args, **kwargs)
        except TimeoutError:
            log.warning("%s timed out after %s s", fn.__name__, timeout_s)
            raise ToolError(f"docs-bridge is busy: the call did not finish within "
                            f"{timeout_s} s, try again") from None

    @mcp.tool
    async def list_subjects() -> list[dict]:
        """List the available documentation corpora (subjects) and whether each has
        a populated vector collection."""
        return await bounded(searcher.list_subjects)

    @mcp.tool
    async def search(
        subject: str | list[str], query: str, k: int = cfg.server.default_k
    ) -> list[dict]:
        """Hybrid-retrieve (dense+sparse) then rerank the most relevant chunks for
        `query`. `subject` selects the corpus/corpora: a single subject name, a LIST of
        names to span related pools, or "all" to search every pool. Call list_subjects
        first to see the available subjects and their descriptions (incl. which relate);
        for a cross-cutting question, pass the several relevant subjects. Results are
        reranked GLOBALLY across the chosen pools and each chunk is tagged with its
        `subject`; cited (source_path, section, last_updated) — retrieval only, no
        LLM synthesis. Across several pools, a passage whose text is identical in more
        than one is returned ONCE: `subjects` lists every pool it was found in and
        `also_in` their citations — e.g. text unchanged between two product versions.
        A pool missing from `subjects` does NOT mean the text differs there."""
        return await bounded(searcher.search, subject, query, k,
                             deadline=time.monotonic() + timeout_s)

    return mcp


def _load_tokens() -> set[str]:
    """Valid bearer tokens, unioned from DOCS_BRIDGE_TOKENS (plural: comma- or
    whitespace-separated, one secret per client) and DOCS_BRIDGE_TOKEN (singular,
    kept for back-compat with the original single-token deployment). Per-client
    tokens let each consumer (LibreChat, a local Claude Code / opencode, a teammate)
    be revoked independently instead of sharing one secret."""
    raw = " ".join(
        os.environ.get(k, "") for k in ("DOCS_BRIDGE_TOKENS", "DOCS_BRIDGE_TOKEN")
    )
    return {t for t in raw.replace(",", " ").split() if t}


class BearerAuth:
    """Pure-ASGI bearer-token gate. Pure ASGI (not BaseHTTPMiddleware) so it never
    buffers the MCP SSE stream. Fails CLOSED: a protected path whose Authorization
    header matches none of the configured tokens -> 401; /healthz (and any
    open_paths) pass through. Accepts a SET of tokens (one per client); the match is
    constant-time (hmac.compare_digest) so response timing can't leak token bytes."""

    def __init__(self, app, tokens: set[str], open_paths: set[str]) -> None:
        self.app = app
        self.expected = [f"Bearer {t}" for t in tokens]
        self.open_paths = open_paths

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope.get("path", "") not in self.open_paths:
            headers = dict(scope.get("headers") or [])
            auth = headers.get(b"authorization", b"").decode()
            if not any(hmac.compare_digest(auth, e) for e in self.expected):
                await JSONResponse({"error": "unauthorized"}, status_code=401)(
                    scope, receive, send
                )
                return
        await self.app(scope, receive, send)


def build_app(cfg: Config):
    """Assemble the combined ASGI app: REST routes + the MCP app mounted at /mcp,
    wrapped in the bearer gate. One Searcher instance -> models loaded once."""
    searcher = Searcher(cfg)
    _wait_for_embedder(searcher, cfg)
    # Reach the embedder NOW (embed.mode service: fetch the service's fingerprint;
    # local: load the model) and embed once: an unreachable service, a missing model
    # or a failed provider stops the server here, not at the first search.
    searcher.embedder.encode(["startup check"])
    if cfg.rerank.enabled:
        # Load and run the reranker NOW: a missing model file, a second onnxruntime
        # build or a CUDA provider that did not load stops the server here, not at
        # the first search. The run also pays CUDA's one-off initialisation (~1 s).
        searcher.reranker.score("startup check", ["startup check"])
    # Create the Qdrant client now too: the lazy properties are unguarded, and the
    # first concurrent searches must not race to build them.
    searcher.client
    mcp = build_mcp(searcher, cfg)
    # stateless_http: no MCP session state lives in this process, so any member of a
    # pool behind a round-robin balancer can serve any request (plan §6.1) -- the
    # tools are pure functions, nothing is kept between calls.
    mcp_app = mcp.http_app(path="/mcp", stateless_http=True)

    # REST routes are matched first; the Mount is the catch-all that carries /mcp.
    # The MCP app owns the lifespan (its streamable-http session manager), so the
    # parent must run it.
    app = Starlette(
        routes=[*build_rest_routes(searcher, cfg.server.search_timeout_s),
                Mount("/", app=mcp_app)],
        lifespan=mcp_app.lifespan,
    )

    tokens = _load_tokens()
    if not tokens:
        log.warning(
            "no bearer tokens set (DOCS_BRIDGE_TOKENS / DOCS_BRIDGE_TOKEN) — "
            "all non-health requests will 401"
        )
    else:
        log.info("bearer auth: %d token(s) loaded", len(tokens))
    return BearerAuth(app, tokens=tokens, open_paths={"/healthz"})


def serve() -> None:
    """Console-script entrypoint (`docs-bridge-server`)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = config.load()
    app = build_app(cfg)

    import uvicorn

    log.info("docs-bridge server on %s:%s", cfg.server.host, cfg.server.port)
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port)


if __name__ == "__main__":
    serve()
