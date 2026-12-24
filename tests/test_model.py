"""Regression tests for bounded embedding-worker concurrency (SRCH-0051)."""

from __future__ import annotations

import importlib
import sys
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class _Array(list):
    def tolist(self):
        return list(self)


class _InstrumentedModel:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.batch_sizes = []
        self._guard = threading.Lock()

    def encode(self, texts, **kwargs):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.batch_sizes.append(len(texts))
        time.sleep(0.05)
        with self._guard:
            self.active -= 1
        output = {}
        if kwargs.get("return_dense"):
            output["dense_vecs"] = _Array([_Array([float(index)]) for index, _ in enumerate(texts)])
        if kwargs.get("return_sparse"):
            output["lexical_weights"] = [{str(index): float(index)} for index, _ in enumerate(texts)]
        return output


class _SteppedModel:
    """Stand-in model: every encode call stays inside until the test lets it go."""

    def __init__(self) -> None:
        self.calls = []
        self.active = 0
        self.max_active = 0
        self.fail_on = None
        self.free = False
        self._changed = threading.Condition()
        self._allowed = 0

    def encode(self, texts, **kwargs):
        with self._changed:
            self.calls.append(list(texts))
            number = len(self.calls)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self._changed.notify_all()
            self._changed.wait_for(lambda: self.free or self._allowed >= number, timeout=10)
            self.active -= 1
        if self.fail_on in texts:
            raise ValueError("stand-in failure")
        output = {}
        if kwargs.get("return_dense"):
            output["dense_vecs"] = _Array([_Array([text]) for text in texts])
        if kwargs.get("return_sparse"):
            output["lexical_weights"] = [{text: 1.0} for text in texts]
        return output

    def wait_calls(self, count) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: len(self.calls) >= count, timeout=5)

    def step(self) -> None:
        with self._changed:
            self._allowed += 1
            self._changed.notify_all()

    def run_free(self) -> None:
        with self._changed:
            self.free = True
            self._changed.notify_all()


class _Ids(list):
    """Just enough of a tensor for comparing two requests."""

    @property
    def shape(self):
        return (len(self),)

    def __eq__(self, other):
        return _Ids(a == b for a, b in zip(self, other, strict=True))

    def all(self):
        return all(bool(item) for item in self)


class _TorchModule:
    def __init__(self) -> None:
        self.computed = []
        self.fail = False

    def __call__(self, inputs, **flags):
        return self.forward(inputs, **flags)

    def forward(self, inputs, return_dense=True, return_sparse=False, return_colbert_vecs=False, truncate_dim=None):
        if self.fail:
            raise ValueError("stand-in failure")
        texts = list(inputs["input_ids"])
        self.computed.append(texts)
        return {"dense": [f"dense:{text}" for text in texts], "sparse": [{text: 1.0} for text in texts]}


class _ProbingModel:
    """Calls its torch module the way FlagEmbedding 1.4.2 encode_single_device does."""

    def __init__(self, batch_size=256) -> None:
        self.model = _TorchModule()
        self.batch_size = batch_size

    def encode(self, texts, **flags):
        ordered = sorted(texts, key=len, reverse=True)
        size = self.batch_size
        self.model({"input_ids": _Ids(ordered[:size])}, **flags)  # probe, result dropped
        dense, sparse = {}, {}
        for start in range(0, len(ordered), size):
            part = ordered[start : start + size]
            output = self.model({"input_ids": _Ids(part)}, **flags, truncate_dim=None)
            dense.update(zip(part, output["dense"], strict=True))
            sparse.update(zip(part, output["sparse"], strict=True))
        return {
            "dense_vecs": _Array([_Array([dense[text]]) for text in texts]),
            "lexical_weights": [sparse[text] for text in texts],
        }


# Used where the code under test gives no sign that a started thread is waiting.
_SETTLE_SECONDS = 0.5


class ModelConcurrencyTest(unittest.TestCase):
    def setUp(self) -> None:
        source_dir = Path(__file__).parent
        sys.path.insert(0, str(source_dir))
        fake_package = types.ModuleType("FlagEmbedding")
        fake_package.BGEM3FlagModel = object
        sys.modules["FlagEmbedding"] = fake_package
        sys.modules.pop("model", None)
        self.model_module = importlib.import_module("model")
        self.fake_model = _InstrumentedModel()
        self.model_module._model = self.fake_model

    def tearDown(self) -> None:
        sys.path.pop(0)
        sys.modules.pop("model", None)
        sys.modules.pop("FlagEmbedding", None)

    def test_dense_encodes_are_single_flight(self) -> None:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(self.model_module.encode_dense, [f"doc-{i}"]) for i in range(2)]
            outputs = [future.result() for future in futures]

        self.assertEqual(outputs, [[[0.0]], [[0.0]]])
        self.assertEqual(self.fake_model.max_active, 1)

    def test_dense_encode_splits_large_requests_into_microbatches(self) -> None:
        self.model_module.INFERENCE_BATCH_SIZE = 2

        output = self.model_module.encode_dense(["a", "b", "c", "d", "e"])

        self.assertEqual(len(output), 5)
        self.assertEqual(self.fake_model.batch_sizes, [2, 2, 1])

    def test_dense_sparse_encodes_each_microbatch_once(self) -> None:
        self.model_module.INFERENCE_BATCH_SIZE = 2

        output = self.model_module.encode_dense_sparse(["a", "b", "c"])

        self.assertEqual(self.fake_model.batch_sizes, [2, 1])
        self.assertEqual(output["dense"], [[0.0], [1.0], [0.0]])
        self.assertEqual(
            output["sparse"],
            [{"0": 0.0}, {"1": 1.0}, {"0": 0.0}],
        )

    def _stepped(self, part_size=2):
        model = _SteppedModel()
        self.model_module._model = model
        self.model_module.INFERENCE_BATCH_SIZE = part_size
        pool = ThreadPoolExecutor(max_workers=16)
        self.addCleanup(pool.shutdown)
        self.addCleanup(model.run_free)  # cleanups run last-in first-out
        return model, pool

    def _wait_queued(self, count) -> None:
        """Return when `count` one-text requests are waiting for the model."""
        gate = getattr(self.model_module, "_gate", None)
        if gate is None:  # code without the gate: nothing to ask
            time.sleep(_SETTLE_SECONDS)
            return
        deadline = time.monotonic() + 5
        while gate._urgent_waiting < count:
            self.assertLess(time.monotonic(), deadline, "one-text requests did not reach the gate")
            time.sleep(0.005)

    def test_one_text_request_waits_for_at_most_one_part_of_a_batch(self) -> None:
        batch = ["b0", "b1", "b2", "b3", "b4", "b5"]
        for name in ("encode_dense", "encode_sparse", "encode_dense_sparse"):
            with self.subTest(query_call=name):
                model, pool = self._stepped()
                try:
                    long = pool.submit(self.model_module.encode_dense_sparse, batch)
                    self.assertTrue(model.wait_calls(1))
                    query = pool.submit(getattr(self.model_module, name), ["q"])
                    self._wait_queued(1)
                    self.assertEqual(len(model.calls), 1, "the query must not overlap the running part")
                    model.step()
                    self.assertTrue(model.wait_calls(2))
                    self.assertEqual(model.calls[1], ["q"])
                    model.step()
                    query.result(timeout=5)
                    self.assertFalse(long.done())
                    self.assertTrue(model.wait_calls(3))
                    model.run_free()
                    long.result(timeout=5)
                    self.assertEqual(model.calls, [["b0", "b1"], ["q"], ["b2", "b3"], ["b4", "b5"]])
                    self.assertEqual(long.result(timeout=5)["dense"], [[text] for text in batch])
                    self.assertEqual(long.result()["sparse"], [{text: 1.0} for text in batch])
                    self.assertEqual(model.max_active, 1)
                finally:
                    model.run_free()

    def test_stream_of_one_text_requests_does_not_stop_a_batch(self) -> None:
        model, pool = self._stepped()
        long = pool.submit(self.model_module.encode_dense, ["b0", "b1", "b2", "b3"])
        self.assertTrue(model.wait_calls(1))
        queries = [pool.submit(self.model_module.encode_dense, [f"q{i}"]) for i in range(6)]
        self._wait_queued(6)
        model.run_free()
        for future in [long, *queries]:
            future.result(timeout=5)
        kinds = ["batch" if len(call) > 1 else "query" for call in model.calls]
        self.assertEqual(kinds, ["batch"] + ["query"] * 4 + ["batch"] + ["query"] * 2)

    def test_two_batches_do_not_mix_their_parts(self) -> None:
        model, pool = self._stepped()
        first = pool.submit(self.model_module.encode_dense, ["a0", "a1", "a2"])
        self.assertTrue(model.wait_calls(1))
        second = pool.submit(self.model_module.encode_dense, ["c0", "c1", "c2"])
        time.sleep(_SETTLE_SECONDS)
        model.run_free()
        first.result(timeout=5)
        second.result(timeout=5)
        self.assertEqual(model.calls, [["a0", "a1"], ["a2"], ["c0", "c1"], ["c2"]])

    def test_failed_part_does_not_keep_the_model_taken(self) -> None:
        model, pool = self._stepped()
        model.run_free()
        model.fail_on = "b2"
        long = pool.submit(self.model_module.encode_dense, ["b0", "b1", "b2", "b3"])
        with self.assertRaises(ValueError):
            long.result(timeout=5)
        after = pool.submit(self.model_module.encode_dense, ["c0", "c1"])
        query = pool.submit(self.model_module.encode_dense, ["q"])
        self.assertEqual(after.result(timeout=5), [["c0"], ["c1"]])
        self.assertEqual(query.result(timeout=5), [["q"]])

    def _probing(self, batch_size=256):
        model = _ProbingModel(batch_size)
        self.model_module._model = model
        return model

    def test_each_part_is_computed_once(self) -> None:
        model = self._probing()
        self.model_module.INFERENCE_BATCH_SIZE = 2
        output = self.model_module.encode_dense_sparse(["a", "bbb", "cc"])
        self.assertEqual(model.model.computed, [["bbb", "a"], ["cc"]])
        self.assertEqual(output["dense"], [["dense:a"], ["dense:bbb"], ["dense:cc"]])
        self.assertEqual(output["sparse"], [{"a": 1.0}, {"bbb": 1.0}, {"cc": 1.0}])

    def test_nothing_is_reused_between_calls_and_other_sub_batches_are_computed(self) -> None:
        model = self._probing(batch_size=2)
        self.model_module.encode_dense(["aaaa", "bbb", "cc"])
        self.model_module.encode_dense(["aaaa", "bbb", "cc"])
        self.assertEqual(model.model.computed, [["aaaa", "bbb"], ["cc"]] * 2)
        self.assertNotIn("forward", vars(model.model))

    def test_model_is_left_as_found_after_a_failed_call(self) -> None:
        model = self._probing()
        model.model.fail = True
        with self.assertRaises(ValueError):
            self.model_module.encode_dense(["a"])
        self.assertNotIn("forward", vars(model.model))


if __name__ == "__main__":
    unittest.main()
