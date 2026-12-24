"""Counts the work done by the trained model. It runs locally, so there is no cost to track."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

from app.schemas.response_schemas import Usage
from app.utils.logging import get_logger

log = get_logger("usage")
_current: ContextVar[Usage | None] = ContextVar("usage", default=None)


class UsageTracker:
    def record(self, model: str, input_tokens: int, output_tokens: int, purpose: str) -> None:
        log.info("model usage", extra={"model": model, "purpose": purpose, "in": input_tokens, "out": output_tokens})
        if usage := _current.get():
            usage.model_calls += 1
            usage.input_tokens += input_tokens
            usage.output_tokens += output_tokens

    @contextmanager
    def request(self):
        """Collect the usage of every model call made while answering one question."""
        usage = Usage()
        token = _current.set(usage)
        try:
            yield usage
        finally:
            _current.reset(token)
