"""Downloading the model and calling the runtime, without the multi-gigabyte file."""
import hashlib
import os
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.services import model_store
from app.services.sql_generator import ModelAnswer
from app.services.trained_model import MAX_OUTPUT_TOKENS, ModelError, TrainedModel
from app.services.usage_tracker import UsageTracker
from tests.conftest import make_settings

WEIGHTS = bytes(range(256)) * 9000


@pytest.fixture
def registry(monkeypatch, tmp_path):
    """A local registry that serves WEIGHTS and supports resuming."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
            seen.append((self.path, start))
            self.send_response(206 if start else 200)
            self.end_headers()
            self.wfile.write(b'{"token": "anonymous"}' if "token" in self.path else WEIGHTS[start:])
    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    base, real = f"http://127.0.0.1:{http.server_port}", model_store.urllib.request.urlopen

    def local(request, **kw):
        if isinstance(request, str):
            request = base + "/token"
        else:
            request.full_url = base + "/blob"
        return real(request, **kw)
    monkeypatch.setattr(model_store.urllib.request, "urlopen", local)
    monkeypatch.setattr(model_store, "DATA_DIR", tmp_path)
    file = model_store.ModelFile("Test 1B", "x/y", "sha256:" + hashlib.sha256(WEIGHTS).hexdigest(), len(WEIGHTS), "1 GB")
    monkeypatch.setitem(model_store.MODELS, "test", file)
    yield file, seen
    http.shutdown()


def test_download_verifies_and_reports_progress(registry):
    file, _ = registry
    steps = []
    assert model_store.download("test", lambda a, b: steps.append(a)).read_bytes() == WEIGHTS
    assert steps[-1] == len(WEIGHTS) and not file.path.with_suffix(".part").exists()


def test_download_resumes(registry):
    file, seen = registry
    file.path.parent.mkdir(parents=True)
    file.path.with_suffix(".part").write_bytes(WEIGHTS[:5000])
    assert model_store.download("test").read_bytes() == WEIGHTS and seen[-1] == ("/blob", 5000)


def test_corrupt_download_is_rejected(registry):
    file, _ = registry
    file.path.parent.mkdir(parents=True)
    file.path.with_suffix(".part").write_bytes(b"x" * 5000)
    with pytest.raises(RuntimeError, match="integrity"):
        model_store.download("test")
    assert not file.path.exists() and not file.path.with_suffix(".part").exists()


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    """Replace the llama.cpp runtime with one that streams the given tokens."""
    def build(tokens):
        class Chat:
            def __init__(self, model, **kw):
                self.kw = kw

            def reset_history(self): pass
            def stop_generation(self): pass
            def tokenize(self, text): return text.split()

            def ask(self, prompt):
                if isinstance(tokens, Exception):
                    raise tokens
                return iter(tokens)

        class SamplerBuilder:
            def constrain_with_json_schema(self, schema): return self
            def greedy(self): return "greedy"
        monkeypatch.setitem(sys.modules, "nobodywho", types.SimpleNamespace(Model=lambda *a, **k: object(), Chat=Chat, SamplerBuilder=SamplerBuilder))
        return TrainedModel(tmp_path / "m.gguf", make_settings(tmp_path), UsageTracker())
    return build


def test_structured_answer_and_usage(runtime):
    model = runtime(['{"status": "answerable", ', '"sql": "SELECT 1", "note": "x"}'])
    with model.usage.request() as usage:
        assert model.structured("a b", " c", ModelAnswer, "t").sql == "SELECT 1"
    assert (usage.model_calls, usage.input_tokens, usage.output_tokens) == (1, 3, 2)


@pytest.mark.parametrize("tokens, text", [(["x"] * (MAX_OUTPUT_TOKENS + 5), "did not finish"), (["{}"], "wrong format"), (MemoryError("no memory"), "no memory")])
def test_runtime_problems_become_clear_messages(runtime, tokens, text):
    with pytest.raises(ModelError, match=text):
        runtime(tokens).structured("s", "u", ModelAnswer, "t")


def test_library_telemetry_is_switched_off():
    import app.config  # noqa: F401
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
