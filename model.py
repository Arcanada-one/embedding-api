"""Model loader — BGE-M3 with dense + sparse + ColBERT support."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from threading import Condition, Lock
from typing import Any

from FlagEmbedding import BGEM3FlagModel

from config import INFERENCE_BATCH_SIZE, MODEL_ID, USE_FP16

# One-text requests that may pass between two parts before a waiting batch gets its next part.
URGENT_BURST = 4


class _PartGate:
    """One encode call at a time; a waiting one-text request goes before the next batch part.

    threading.Lock is not fair: a batch that releases and re-acquires it between parts
    can overtake a query that was already waiting. The counts below make the order explicit.
    """

    def __init__(self) -> None:
        # Requests with more than one text still run one after another, as whole requests.
        self._batch_lock = Lock()
        self._changed = Condition()
        self._busy = False
        self._batch_open = False
        self._urgent_waiting = 0
        self._passed = 0

    def _urgent_may_start(self) -> bool:
        return not self._busy and not (self._batch_open and self._passed >= URGENT_BURST)

    def _batch_may_start(self) -> bool:
        return not self._busy and (not self._urgent_waiting or self._passed >= URGENT_BURST)

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Held for a whole multi-text request."""
        with self._batch_lock:
            with self._changed:
                self._batch_open = True
                self._passed = 0
            try:
                yield
            finally:
                with self._changed:
                    self._batch_open = False
                    self._changed.notify_all()

    @contextmanager
    def part(self, urgent: bool) -> Iterator[None]:
        """Held for one encode call."""
        with self._changed:
            if urgent:
                self._urgent_waiting += 1
                try:
                    self._changed.wait_for(self._urgent_may_start)
                finally:
                    self._urgent_waiting -= 1
                if self._batch_open:
                    self._passed += 1
            else:
                self._changed.wait_for(self._batch_may_start)
                self._passed = 0
            self._busy = True
        try:
            yield
        finally:
            with self._changed:
                self._busy = False
                self._changed.notify_all()


_model: BGEM3FlagModel | None = None
_gate = _PartGate()


def get_model() -> BGEM3FlagModel:
    global _model
    if _model is None:
        _model = BGEM3FlagModel(MODEL_ID, use_fp16=USE_FP16)
    return _model


def _same_inputs(first: Any, second: Any) -> bool:
    return first.keys() == second.keys() and all(
        first[name].shape == second[name].shape and bool((first[name] == second[name]).all()) for name in first
    )


@contextmanager
def _one_pass_per_input(model: Any) -> Iterator[None]:
    """Compute a sub-batch once although FlagEmbedding asks for its first one twice.

    FlagEmbedding 1.4.2, encode_single_device, runs a forward pass over the first sub-batch only to
    find a batch size that fits in memory, drops the result and then encodes the same tensors again.
    Within one encode call the result of that first pass is kept and handed to the identical second
    request. Nothing is kept between calls. A request that differs in any tensor or flag is computed.
    """
    module = getattr(model, "model", None)
    if module is None:
        yield
        return
    compute = module.forward
    kept: list[tuple[Any, dict[str, Any], Any]] = []
    calls = 0

    def forward(inputs: Any, **flags: Any) -> Any:
        nonlocal calls
        calls += 1
        wanted = {name: value for name, value in flags.items() if value is not None}
        if kept:
            seen_inputs, seen_flags, output = kept.pop()
            if seen_flags == wanted and _same_inputs(seen_inputs, inputs):
                return output
        output = compute(inputs, **flags)
        if calls == 1:  # only the probe is kept
            kept.append((inputs, wanted, output))
        return output

    module.forward = forward
    try:
        yield
    finally:
        del module.forward
        kept.clear()


def _encode(model: Any, texts: list[str], **wanted: bool) -> dict[str, Any]:
    with _one_pass_per_input(model):
        return model.encode(texts, **wanted)


def _microbatch(texts: list[str], encode_batch: Callable[[list[str]], list[Any]]) -> list[Any]:
    """Serialize singleton-model access and cap each inference allocation.

    FastAPI runs sync handlers in a thread pool, so requests overlap even with one Uvicorn
    worker. The gate is taken per part, so BGE-M3 never receives overlapping encode calls and
    a one-text request (a search query) waits for one part, not for the whole batch.
    """
    results: list[Any] = []
    urgent = len(texts) == 1
    with nullcontext() if urgent else _gate.batch():
        for offset in range(0, len(texts), INFERENCE_BATCH_SIZE):
            with _gate.part(urgent):
                results.extend(encode_batch(texts[offset : offset + INFERENCE_BATCH_SIZE]))
    return results


def encode_dense(texts: list[str]) -> list[list[float]]:
    model = get_model()

    def encode_batch(batch: list[str]) -> list[list[float]]:
        output = _encode(model, batch, return_dense=True, return_sparse=False, return_colbert_vecs=False)
        return output["dense_vecs"].tolist()

    return _microbatch(texts, encode_batch)


def encode_dense_sparse(texts: list[str]) -> dict[str, list[Any]]:
    """Return paired dense and sparse vectors from one model pass."""
    model = get_model()

    def encode_batch(batch: list[str]) -> list[dict[str, Any]]:
        output = _encode(
            model,
            batch,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        return [
            {
                "dense": output["dense_vecs"][index].tolist(),
                "sparse": output["lexical_weights"][index],
            }
            for index in range(len(batch))
        ]

    items = _microbatch(texts, encode_batch)
    return {
        "dense": [item["dense"] for item in items],
        "sparse": [item["sparse"] for item in items],
    }


def encode_sparse(texts: list[str]) -> list[dict]:
    model = get_model()

    def encode_batch(batch: list[str]) -> list[dict]:
        output = _encode(model, batch, return_dense=False, return_sparse=True, return_colbert_vecs=False)
        return output["lexical_weights"]

    return _microbatch(texts, encode_batch)


def encode_colbert(texts: list[str]) -> list[list[list[float]]]:
    model = get_model()

    def encode_batch(batch: list[str]) -> list[list[list[float]]]:
        output = _encode(model, batch, return_dense=False, return_sparse=False, return_colbert_vecs=True)
        return [v.tolist() for v in output["colbert_vecs"]]

    return _microbatch(texts, encode_batch)


def encode_hybrid(texts: list[str]) -> dict:
    model = get_model()

    def encode_batch(batch: list[str]) -> list[dict[str, Any]]:
        output = _encode(model, batch, return_dense=True, return_sparse=True, return_colbert_vecs=True)
        return [
            {
                "dense": output["dense_vecs"][i].tolist(),
                "sparse": output["lexical_weights"][i],
                "colbert": output["colbert_vecs"][i].tolist(),
            }
            for i in range(len(batch))
        ]

    items = _microbatch(texts, encode_batch)
    return {
        "dense": [item["dense"] for item in items],
        "sparse": [item["sparse"] for item in items],
        "colbert": [item["colbert"] for item in items],
    }


def get_dimension() -> int:
    return 1024  # BGE-M3 fixed
