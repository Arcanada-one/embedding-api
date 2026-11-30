import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from revision import read_release_revision

A = "a" * 40
B = "b" * 40
ROOT = Path(__file__).resolve().parents[1]


class FakeApp:
    def __init__(self, **_kwargs):
        pass

    def route(self, *_args, **_kwargs):
        return lambda function: function

    get = post = on_event = route


class RevisionTest(unittest.TestCase):
    def test_optional_marker_and_required_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "revision.py"
            self.assertIsNone(read_release_revision(path))
            with self.assertRaisesRegex(RuntimeError, "missing"):
                read_release_revision(path, required=True)

    def test_exact_full_marker_rejects_ambiguous_or_invalid_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "revision.py"
            marker = path.with_name("REVISION")
            marker.write_text(A + "\n")
            self.assertEqual(read_release_revision(path, required=True), A)
            for content in (A[:12], A + "\n" + B, A.upper() + "\n", A + " \n"):
                with self.subTest(content=content):
                    marker.write_text(content)
                    with self.assertRaisesRegex(RuntimeError, "full Git SHA"):
                        read_release_revision(path)

    def test_health_keeps_startup_revision_after_current_link_changes(self):
        model = types.ModuleType("model")
        for name in ("encode_colbert", "encode_dense", "encode_dense_sparse", "encode_hybrid", "encode_sparse"):
            setattr(model, name, None)
        model.get_dimension = lambda: 1024
        model.get_model = lambda: None
        modules = {
            "fastapi": types.SimpleNamespace(FastAPI=FakeApp, HTTPException=Exception),
            "fastapi.responses": types.SimpleNamespace(PlainTextResponse=object),
            "pydantic": types.SimpleNamespace(BaseModel=object),
            "model": model,
            "psutil": types.SimpleNamespace(
                Process=lambda _pid: types.SimpleNamespace(memory_info=lambda: types.SimpleNamespace(rss=1048576))
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sha in (A, B):
                (root / sha).mkdir()
                (root / sha / "REVISION").write_text(sha + "\n")
            current = root / "current"
            current.symlink_to(root / A)
            with (
                patch.dict(sys.modules, modules),
                patch.dict("os.environ", {"EMBEDDING_REQUIRE_REVISION": "1"}),
                patch(
                    "revision.read_release_revision",
                    side_effect=lambda **kw: read_release_revision(current / "revision.py", **kw),
                ) as read_marker,
            ):
                app = runpy.run_path(str(ROOT / "main.py"))
                app["startup"]()
                current.unlink()
                current.symlink_to(root / B)
                self.assertEqual(app["health"]()["revision"], A)
                self.assertEqual(app["health"]()["dimension"], 1024)
                read_marker.assert_called_once_with(required=True)
