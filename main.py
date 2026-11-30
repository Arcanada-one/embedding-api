"""OpenAI-compatible embedding API server with sparse + ColBERT support."""

import logging
import os
import time
from collections import defaultdict

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from config import MAX_BATCH_SIZE, MAX_COLBERT_BATCH, MAX_INPUT_LENGTH, MODEL_ID, USE_FP16
from model import (
    encode_colbert,
    encode_dense,
    encode_dense_sparse,
    encode_hybrid,
    encode_sparse,
    get_dimension,
    get_model,
)
from revision import read_release_revision

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("embedding-api")

app = FastAPI(title="Embedding API", version="2.2.1")
_release_revision: str | None = None

# ── Per-worker metrics (reset on restart) ───────────────────────────
_metrics: dict[str, list[float] | int] = defaultdict(lambda: 0)
_latencies: dict[str, list[float]] = defaultdict(list)
MAX_LATENCY_SAMPLES = 1000


def _record(endpoint: str, duration: float) -> None:
    _metrics[f"{endpoint}_count"] += 1
    bucket = _latencies[endpoint]
    bucket.append(duration)
    if len(bucket) > MAX_LATENCY_SAMPLES:
        del bucket[: len(bucket) - MAX_LATENCY_SAMPLES]


# ── Models ──────────────────────────────────────────────────────────


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str = "local-embedding"
    encoding_format: str = "float"


class EmbeddingData(BaseModel):
    object: str = "embedding"
    embedding: list[float]
    index: int


class SparseData(BaseModel):
    sparse_weights: dict[str, float]
    index: int


class DenseSparseData(BaseModel):
    dense: list[float]
    sparse_weights: dict[str, float]
    index: int


class HybridData(BaseModel):
    dense: list[float]
    sparse_weights: dict[str, float]
    colbert: list[list[float]]
    index: int


class Usage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: list[EmbeddingData]
    model: str
    usage: Usage


class SparseResponse(BaseModel):
    object: str = "list"
    data: list[SparseData]
    model: str
    usage: Usage


class DenseSparseResponse(BaseModel):
    object: str = "list"
    data: list[DenseSparseData]
    model: str
    usage: Usage


class HybridResponse(BaseModel):
    object: str = "list"
    data: list[HybridData]
    model: str
    usage: Usage


# ── Helpers ─────────────────────────────────────────────────────────


def _parse_input(req: EmbeddingRequest, max_batch: int = MAX_BATCH_SIZE) -> list[str]:
    texts = [req.input] if isinstance(req.input, str) else req.input
    if len(texts) == 0:
        raise HTTPException(400, "input must not be empty")
    if len(texts) > max_batch:
        raise HTTPException(400, f"batch size {len(texts)} exceeds max {max_batch}")
    for i, t in enumerate(texts):
        if len(t) > MAX_INPUT_LENGTH:
            raise HTTPException(400, f"input[{i}] length {len(t)} exceeds max {MAX_INPUT_LENGTH}")
        if len(t) == 0:
            raise HTTPException(400, f"input[{i}] must not be empty")
    return texts


def _usage(texts: list[str]) -> Usage:
    total_tokens = sum(len(t.split()) for t in texts)
    return Usage(prompt_tokens=total_tokens, total_tokens=total_tokens)


# ── Lifecycle ───────────────────────────────────────────────────────


@app.on_event("startup")
def startup():
    global _release_revision
    _release_revision = read_release_revision(required=os.getenv("EMBEDDING_REQUIRE_REVISION") == "1")
    logger.info(f"Loading model: {MODEL_ID} (fp16={USE_FP16})")
    t0 = time.time()
    get_model()
    logger.info(f"Model loaded in {time.time() - t0:.1f}s, dim={get_dimension()}")


# ── Health & Ops ────────────────────────────────────────────────────


@app.get("/health")
def health():
    import psutil

    proc = psutil.Process(os.getpid())
    ram_mb = round(proc.memory_info().rss / 1024 / 1024)
    return {
        "status": "ok",
        "model": MODEL_ID,
        "dimension": get_dimension(),
        "fp16": USE_FP16,
        "ram_mb": ram_mb,
        "revision": _release_revision,
    }


@app.post("/v1/warmup")
def warmup():
    """Encode a dummy text to warm CPU caches after cold start."""
    t0 = time.time()
    encode_dense(["warmup"])
    duration = time.time() - t0
    return {"status": "warm", "warmup_ms": round(duration * 1000)}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    """Prometheus-compatible metrics."""
    lines = []
    lines.append("# HELP embedding_requests_total Total embedding requests per endpoint")
    lines.append("# TYPE embedding_requests_total counter")
    for endpoint in ["dense", "dense_sparse", "sparse", "colbert", "hybrid"]:
        count = _metrics.get(f"{endpoint}_count", 0)
        lines.append(f'embedding_requests_total{{endpoint="{endpoint}"}} {count}')

    lines.append("# HELP embedding_latency_seconds Embedding latency percentiles")
    lines.append("# TYPE embedding_latency_seconds gauge")
    for endpoint in ["dense", "dense_sparse", "sparse", "colbert", "hybrid"]:
        bucket = _latencies.get(endpoint, [])
        if bucket:
            s = sorted(bucket)
            n = len(s)
            p50 = s[int(n * 0.5)] if n > 0 else 0
            p95 = s[int(n * 0.95)] if n > 0 else 0
            p99 = s[min(int(n * 0.99), n - 1)] if n > 0 else 0
            lines.append(f'embedding_latency_seconds{{endpoint="{endpoint}",quantile="0.5"}} {p50:.4f}')
            lines.append(f'embedding_latency_seconds{{endpoint="{endpoint}",quantile="0.95"}} {p95:.4f}')
            lines.append(f'embedding_latency_seconds{{endpoint="{endpoint}",quantile="0.99"}} {p99:.4f}')

    lines.append("# HELP embedding_errors_total Total errors")
    lines.append("# TYPE embedding_errors_total counter")
    lines.append(f"embedding_errors_total {_metrics.get('errors', 0)}")
    return "\n".join(lines) + "\n"


# ── Embedding endpoints ─────────────────────────────────────────────


@app.post("/v1/embeddings", response_model=EmbeddingResponse)
def create_embeddings(req: EmbeddingRequest):
    texts = _parse_input(req)
    t0 = time.time()
    embeddings = encode_dense(texts)
    duration = time.time() - t0
    _record("dense", duration)
    logger.info(f"Dense: {len(texts)} texts in {duration:.3f}s")
    return EmbeddingResponse(
        data=[EmbeddingData(embedding=emb, index=i) for i, emb in enumerate(embeddings)],
        model=MODEL_ID,
        usage=_usage(texts),
    )


@app.post("/v1/embeddings/dense-sparse", response_model=DenseSparseResponse)
def create_dense_sparse_embeddings(req: EmbeddingRequest):
    texts = _parse_input(req)
    t0 = time.time()
    result = encode_dense_sparse(texts)
    duration = time.time() - t0
    _record("dense_sparse", duration)
    logger.info(f"Dense+sparse: {len(texts)} texts in {duration:.3f}s")
    return DenseSparseResponse(
        data=[
            DenseSparseData(
                dense=result["dense"][index],
                sparse_weights={str(token): float(weight) for token, weight in result["sparse"][index].items()},
                index=index,
            )
            for index in range(len(texts))
        ],
        model=MODEL_ID,
        usage=_usage(texts),
    )


@app.post("/v1/embeddings/sparse", response_model=SparseResponse)
def create_sparse_embeddings(req: EmbeddingRequest):
    texts = _parse_input(req)
    t0 = time.time()
    sparse = encode_sparse(texts)
    duration = time.time() - t0
    _record("sparse", duration)
    logger.info(f"Sparse: {len(texts)} texts in {duration:.3f}s")
    return SparseResponse(
        data=[
            SparseData(sparse_weights={str(k): float(v) for k, v in s.items()}, index=i) for i, s in enumerate(sparse)
        ],
        model=MODEL_ID,
        usage=_usage(texts),
    )


@app.post("/v1/embeddings/colbert")
def create_colbert_embeddings(req: EmbeddingRequest):
    texts = _parse_input(req, max_batch=MAX_COLBERT_BATCH)
    t0 = time.time()
    colbert = encode_colbert(texts)
    duration = time.time() - t0
    _record("colbert", duration)
    logger.info(f"ColBERT: {len(texts)} texts in {duration:.3f}s")
    return {
        "object": "list",
        "data": [{"colbert_vecs": vecs, "index": i} for i, vecs in enumerate(colbert)],
        "model": MODEL_ID,
        "usage": _usage(texts).model_dump(),
    }


@app.post("/v1/embeddings/hybrid", response_model=HybridResponse)
def create_hybrid_embeddings(req: EmbeddingRequest):
    texts = _parse_input(req, max_batch=MAX_COLBERT_BATCH)
    t0 = time.time()
    result = encode_hybrid(texts)
    duration = time.time() - t0
    _record("hybrid", duration)
    logger.info(f"Hybrid: {len(texts)} texts in {duration:.3f}s")
    return HybridResponse(
        data=[
            HybridData(
                dense=result["dense"][i],
                sparse_weights={str(k): float(v) for k, v in result["sparse"][i].items()},
                colbert=result["colbert"][i],
                index=i,
            )
            for i in range(len(texts))
        ],
        model=MODEL_ID,
        usage=_usage(texts),
    )


if __name__ == "__main__":
    import uvicorn

    from config import BIND_HOST, BIND_PORT

    uvicorn.run(app, host=BIND_HOST, port=BIND_PORT)
