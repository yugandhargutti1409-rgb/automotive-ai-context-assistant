"""FastAPI service.

No authentication is built in: the service holds no user data beyond short-lived in-memory
sessions and is meant to run locally or behind a gateway. Inputs are validated with Pydantic,
requests are rate limited per client, and errors return generic messages (details go to the log).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from autocontext import __version__
from autocontext.assistant import Assistant, InvalidQuestion
from autocontext.memory.sessions import SessionNotFound
from autocontext.serialize import response_to_dict, retrieval_to_dict, turn_to_dict

log = logging.getLogger("autocontext.api")
SESSION_ID = r"^[0-9a-f]{32}$"


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, pattern=SESSION_ID)
    method: Literal["bm25", "dense", "hybrid"] = "hybrid"
    use_memory: bool = True
    top_k: int = Field(default=5, ge=1, le=10)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    method: Literal["bm25", "dense", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


class RateLimiter:
    """Sliding-window limit per client key (in memory, per process)."""

    def __init__(self, max_requests: int, window_seconds: float, clock: Callable[[], float] = time.monotonic):
        self.max_requests, self.window, self.clock = max_requests, window_seconds, clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.max_requests:
                return False
            hits.append(now)
            return True


def create_app(assistant: Assistant, max_requests_per_minute: int = 60) -> FastAPI:
    app = FastAPI(
        title="AutoContext API",
        version=__version__,
        description="Grounded automotive explanations with hybrid retrieval and session memory. "
        "Not diagnostic or repair software.",
    )
    limiter = RateLimiter(max_requests_per_minute, 60.0)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path.startswith("/v1/"):
            client = request.client.host if request.client else "unknown"
            if not limiter.allow(client):
                return JSONResponse({"detail": "Too many requests. Please slow down."}, status_code=429)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        fields = sorted({".".join(str(p) for p in e["loc"][1:]) or "body" for e in exc.errors()})
        return JSONResponse({"detail": "Invalid request.", "fields": fields}, status_code=422)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        log.exception("unhandled error on %s", request.url.path)
        return JSONResponse({"detail": "Internal error."}, status_code=500)

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "version": __version__,
            "documents": len(assistant.index.documents),
            "chunks": len(assistant.index.chunks),
            "embedding_model": assistant.index.manifest["embedding_model"],
            "generator": assistant.llm.name if assistant.llm else "extractive (no language model)",
        }

    @app.post("/v1/chat")
    def chat(body: ChatRequest):
        try:
            result = assistant.ask(body.question, body.session_id, body.method, body.use_memory, body.top_k)
        except InvalidQuestion as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        payload = response_to_dict(result)
        payload["session_renewed"] = bool(body.session_id) and body.session_id != result.session_id
        return payload

    @app.post("/v1/search")
    def search(body: SearchRequest):
        query = " ".join(body.query.split())
        if not query:
            raise HTTPException(status_code=422, detail="The query is empty.")
        return retrieval_to_dict(assistant.retriever.search(query, body.method, body.top_k))

    @app.get("/v1/sessions/{session_id}")
    def get_session(session_id: str):
        try:
            session = assistant.sessions.get(session_id)
        except SessionNotFound as exc:
            raise HTTPException(status_code=404, detail="Session not found or expired.") from exc
        return {
            "session_id": session.id,
            "max_turns": session.max_turns,
            "turns": [turn_to_dict(t) for t in session.turns],
        }

    @app.post("/v1/sessions/{session_id}/reset")
    def reset_session(session_id: str):
        try:
            assistant.sessions.reset(session_id)
        except SessionNotFound as exc:
            raise HTTPException(status_code=404, detail="Session not found or expired.") from exc
        return {"session_id": session_id, "turns": []}

    @app.delete("/v1/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str):
        if not assistant.sessions.delete(session_id):
            raise HTTPException(status_code=404, detail="Session not found or expired.")

    @app.get("/v1/documents")
    def documents():
        counts: dict[str, int] = {}
        for c in assistant.index.chunks:
            counts[c.doc_id] = counts.get(c.doc_id, 0) + 1
        return [
            {**{k: v for k, v in meta.items() if k != "sha256"}, "chunks": counts.get(doc_id, 0)}
            for doc_id, meta in sorted(assistant.index.documents.items())
        ]

    return app


def create_default_app() -> FastAPI:
    from autocontext.config import load_settings
    from autocontext.runtime import build_assistant

    logging.basicConfig(level=logging.INFO)
    return create_app(build_assistant(load_settings()))
