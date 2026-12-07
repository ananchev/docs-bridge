"""Thin, bearer-authed REST mirror of the MCP surface (design §15).

The Pi has no chat UI, so validation is curl against these routes — they wrap the
exact same Searcher path as the MCP `search()` tool, so a green REST smoke test
means the MCP tool is green too. Auth is enforced by the ASGI middleware in
server.py (these handlers assume the request already passed it), except /healthz
which the middleware leaves open.

Searcher calls are synchronous (qdrant-client + onnxruntime), so they run in a
threadpool to avoid blocking the event loop / the MCP SSE stream -- through
run_bounded, which the MCP tools share, so both surfaces time out alike.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Callable, TypeVar

import anyio
import anyio.to_thread
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .search import Searcher

log = logging.getLogger(__name__)

T = TypeVar("T")


async def run_bounded(timeout_s: float, fn: Callable[..., T], *args, **kwargs) -> T:
    """fn(*args, **kwargs) in the threadpool, off the event loop (so /healthz and the MCP
    stream stay live during a search), failing with TimeoutError after timeout_s.
    The thread cannot be killed: on timeout it is abandoned and finishes on its own
    (abandon_on_cancel), its result discarded -- Searcher.search's `deadline` keeps
    an abandoned search from still taking a rerank slot. A call cancelled while it
    waits for a free thread never starts."""
    with anyio.fail_after(timeout_s):
        return await anyio.to_thread.run_sync(
            functools.partial(fn, *args, **kwargs), abandon_on_cancel=True)


def build_rest_routes(searcher: Searcher, timeout_s: float) -> list[Route]:
    async def healthz(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def subjects(_: Request) -> JSONResponse:
        try:
            data = await run_bounded(timeout_s, searcher.list_subjects)
        except TimeoutError:
            return JSONResponse({"error": f"timed out after {timeout_s} s"}, status_code=504)
        return JSONResponse({"subjects": data})

    async def search(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        subject, query = body.get("subject"), body.get("query")
        if not subject or not query:
            return JSONResponse(
                {"error": "both 'subject' and 'query' are required"}, status_code=400
            )
        try:
            results = await run_bounded(
                timeout_s, searcher.search, subject, query, body.get("k"),
                deadline=time.monotonic() + timeout_s,
            )
        except TimeoutError:
            log.warning("search timed out after %s s: %r", timeout_s, query[:80])
            return JSONResponse({"error": f"timed out after {timeout_s} s"}, status_code=504)
        except KeyError as e:  # unknown subject
            return JSONResponse({"error": str(e)}, status_code=404)
        except Exception:
            log.exception("search failed")
            return JSONResponse({"error": "internal error"}, status_code=500)
        return JSONResponse({"results": results})

    return [
        Route("/healthz", healthz, methods=["GET"]),
        Route("/v1/subjects", subjects, methods=["GET"]),
        Route("/v1/search", search, methods=["POST"]),
    ]
