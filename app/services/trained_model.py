"""Run a trained language model inside this process. Nothing leaves the computer and no API key exists."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.services.usage_tracker import UsageTracker
from app.utils.logging import get_logger

log = get_logger("trained_model")
T = TypeVar("T", bound=BaseModel)
MAX_OUTPUT_TOKENS = 1200


class ModelError(RuntimeError):
    """A user-presentable model failure."""


class TrainedModel:
    """One loaded model. Calls are serialised because a chat holds a single context."""

    def __init__(self, path: Path, settings: Settings, usage: UsageTracker):
        self.path, self.settings, self.usage = path, settings, usage
        self.label = path.stem
        self._lock = threading.Lock()
        self._model = None
        self._chats: dict[tuple[str, str], object] = {}

    def structured(self, system: str, user: str, schema: type[T], purpose: str) -> T:
        """Generate JSON that is constrained, token by token, to the given schema."""
        with self._lock:
            try:
                chat = self._chat(system, schema)
                chat.reset_history()
                parts = []
                for token in chat.ask(user):
                    parts.append(token)
                    if len(parts) >= MAX_OUTPUT_TOKENS:
                        chat.stop_generation()
                        raise ModelError("The trained model did not finish its answer. Try a simpler question.")
                self.usage.record(self.label, len(chat.tokenize(system + user)), len(parts), purpose)
            except ModelError:
                raise
            except Exception as exc:
                log.error("model failure", extra={"error": str(exc)})
                raise ModelError(f"The trained model could not answer ({type(exc).__name__}: {str(exc)[:200]}).") from exc
        try:
            return schema.model_validate_json("".join(parts))
        except ValidationError as exc:
            raise ModelError("The trained model returned an answer in the wrong format.") from exc

    def _chat(self, system: str, schema: type[BaseModel]):
        import nobodywho
        if self._model is None:
            self._model = nobodywho.Model(str(self.path), use_gpu_if_available=self.settings.model_use_gpu)
        key = (system, schema.__name__)
        if key not in self._chats:
            self._chats.clear()     # one context at a time keeps memory use flat
            sampler = nobodywho.SamplerBuilder().constrain_with_json_schema(schema.model_json_schema()).greedy()
            self._chats[key] = nobodywho.Chat(self._model, n_ctx=self.settings.model_context, system_prompt=system, sampler=sampler,
                                              template_variables={"enable_thinking": False}, n_threads=self.settings.model_threads or None)
        return self._chats[key]
