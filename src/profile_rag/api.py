"""FastAPI surface.  uv run uvicorn profile_rag.api:app

Guards: CORS allowlist, per-IP rate limit, question length cap. There is no LLM
and no tool behind /ask, so input hardening is about CPU abuse, not injection.
"""
import hashlib
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from . import config
from .retrieve import answer, indexed_count, suggestions, warm

PAGE = Path(__file__).with_name("static") / "index.html"
RATE_PER_MINUTE = int(os.getenv("PROFILE_RAG_RATE_PER_MINUTE", "30"))
# How many proxies of the host stand in front of the service. 0 means none is trusted.
TRUSTED_PROXY_HOPS = int(os.getenv("PROFILE_RAG_TRUSTED_PROXY_HOPS", "0"))
MAX_QUESTION = 500
ALLOWED_ORIGINS = [
    "https://chunduri-aditya.github.io",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    # Comma separated extras for previews and local drives, e.g. a static server.
    *[o.strip() for o in os.getenv("PROFILE_RAG_EXTRA_ORIGINS", "").split(",") if o.strip()],
]


def client_key(request: Request) -> str:
    """Whose requests to count together.

    Behind a proxy every visitor has the proxy's address, so they would share one limit. Each
    proxy adds the address it saw to the end of X-Forwarded-For. Only the entries added by our
    own proxies are true; a visitor can write anything before them.
    """
    if TRUSTED_PROXY_HOPS > 0:
        header = ",".join(request.headers.getlist("x-forwarded-for"))
        seen = [entry.strip() for entry in header.split(",") if entry.strip()]
        if len(seen) >= TRUSTED_PROXY_HOPS:
            return seen[-TRUSTED_PROXY_HOPS]
    return get_remote_address(request)


limiter = Limiter(key_func=client_key)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load both ONNX models and the indexes before serving, so the host's
    # health check passes only once the first real answer would be fast.
    warm()
    yield


app = FastAPI(title="profile-rag", docs_url=None, redoc_url=None, lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["content-type"],
)


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION)


def _corpus_sha() -> str:
    return hashlib.sha256(config.CORPUS.read_bytes()).hexdigest()


def _chunk_count() -> int:
    with config.CORPUS.open() as f:
        return sum(1 for line in f if line.strip())


@app.get("/")
def page():
    return FileResponse(PAGE)


@app.get("/health")
def health():
    chunks, indexed = _chunk_count(), indexed_count()
    return {"ok": indexed == chunks, "chunks": chunks, "indexed": indexed,
            "corpus_sha256": _corpus_sha()}


@app.get("/suggestions")
def suggest():
    return {"suggestions": suggestions()}


@app.post("/ask")
@limiter.limit(f"{RATE_PER_MINUTE}/minute")
def ask(request: Request, body: Ask):
    t0 = time.perf_counter()
    out = answer(body.question)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000)
    return out
