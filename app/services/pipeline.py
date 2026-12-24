"""The single entry point: question in, FinalResponse out. UI-agnostic, so FastAPI could sit on top."""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Any

from app.config import Settings, get_settings
from app.database.connection import readonly_engine, verify_least_privilege
from app.retrieval.embeddings import get_embedder
from app.retrieval.indexing import index_all
from app.retrieval.vector_store import VectorStore
from app.schemas.response_schemas import Answerability, Classification, FinalResponse, UserQuestion
from app.schemas.sql_schemas import GeneratedSQL, QueryAttempt, QueryParam, SchemaSnapshot, ValidationResult
from app.services.conversation_manager import ConversationManager
from app.services.example_retrieval import ExampleRetrieval
from app.services.local_engine import follow_up_state
from app.services.model_store import model_path
from app.services.question_classifier import READ_ONLY, RuleClassifier, Understanding, is_follow_up, unsafe_request
from app.services.result_explainer import ResultExplainer
from app.services.schema_discovery import SchemaDiscovery
from app.services.schema_retrieval import SchemaRetrieval
from app.services.sql_executor import SQLExecutor
from app.services.sql_generator import ModelGenerator, RuleGenerator
from app.services.sql_repair import SQLRepairService
from app.services.sql_validator import SQLValidator
from app.services.state_store import StateStore
from app.services.trained_model import ModelError, TrainedModel
from app.services.usage_tracker import UsageTracker
from app.utils.logging import configure_logging, get_logger

log = get_logger("pipeline")
RULES = "built-in rules"


class ChatWithDatabase:
    def __init__(self, settings: Settings, *, model: TrainedModel | None = None, embedder=None):
        configure_logging(settings.log_level)
        self.settings = settings
        self.engine = readonly_engine(settings.query_url, settings.query_timeout_seconds)
        if problems := verify_least_privilege(self.engine):
            raise PermissionError("Refusing to start: the query connection is not read-only. " + "; ".join(problems))
        self.usage = UsageTracker()
        self.store = StateStore(settings.app_state_url)
        self.conversations = ConversationManager(self.store)
        self.discovery = SchemaDiscovery(self.engine, settings)
        self.vectors = VectorStore(settings.vector_store_path, embedder or get_embedder(settings))
        self.retrieval = SchemaRetrieval(self.vectors, ExampleRetrieval(self.vectors, settings), settings)
        self.validator = SQLValidator(settings)
        self.executor = SQLExecutor(self.engine, self.validator, settings)
        self.repair = SQLRepairService(self.validator, self.executor, settings, self._on_blocked)
        self.explainer = ResultExplainer(settings.currency_symbol)
        self.classifier, self.rules = RuleClassifier(), RuleGenerator()
        self.model = self.writer = None
        self.load_model(model)
        self._indexed: str | None = None

    # ------------------------------------------------------------------ engines
    def load_model(self, model: TrainedModel | None = None) -> None:
        """Attach the trained model if it is installed. Its weights are read on first use."""
        if self.settings.sql_engine == "rules":
            return
        if model is None and (path := model_path(self.settings)):
            model = TrainedModel(path, self.settings, self.usage)
        if model is None and self.settings.sql_engine == "model":
            raise RuntimeError("SQL_ENGINE=model needs the trained model. Download it with: python -m app.services.model_store")
        self.model = model
        self.writer = ModelGenerator(model) if model else None

    @property
    def engine_name(self) -> str:
        if self.model is None:
            return RULES
        return self.model.label if self.settings.sql_engine == "model" else f"{RULES} + {self.model.label}"

    # ------------------------------------------------------------------ schema
    def snapshot(self) -> SchemaSnapshot:
        snapshot = self.discovery.snapshot()
        if self._indexed != snapshot.fingerprint:
            try:
                index_all(self.vectors, snapshot)
                self._indexed = snapshot.fingerprint
            except Exception as exc:  # retrieval falls back to the full schema
                log.error("indexing failed", extra={"error": str(exc)})
        return snapshot

    def refresh_schema(self) -> bool:
        changed = self.discovery.refresh()
        self.snapshot()
        return changed

    # ------------------------------------------------------------------ asking
    def ask(self, question: str, conversation_id: str | None = None, *, record: bool = True) -> FinalResponse:
        text = UserQuestion(text=question.strip(), conversation_id=conversation_id).text
        started = time.perf_counter()
        with self.usage.request() as usage:
            try:
                response = self._answer(text, conversation_id, record)
            except ModelError as exc:
                log.error("model failure", extra={"error": str(exc)})
                response = FinalResponse(question=text, status="failed", answer=f"{exc} No SQL was run.",
                                         classification=Classification(label=Answerability.ANSWERABLE, reason="Not classified: the trained model failed."))
        response.usage = usage
        response.engine = self.model.label if usage.model_calls and self.model else RULES
        response.total_time_ms = round((time.perf_counter() - started) * 1000, 1)
        if record:
            self.store.log_query(response)
            if conversation_id:
                self.conversations.record(conversation_id, response)
        return response

    def _answer(self, question: str, conversation_id: str | None, record: bool) -> FinalResponse:
        snapshot = self.snapshot()
        if unsafe := unsafe_request(question):
            return self._blocked(question, unsafe, record)
        state, history = self.conversations.context(conversation_id)
        understanding = self.classifier.understand(question, snapshot, state, history)
        use_model = self.writer is not None and (understanding.hand_over or (self.settings.sql_engine == "model" and understanding.classification.label.can_query))
        if use_model:
            follow_up = bool(history) and is_follow_up(question)
            search = f"{history[-1]['question']} {question}" if follow_up else question
            context = self.retrieval.retrieve(search, snapshot)
            c, generated = self.writer.answer(question, context, snapshot, history if follow_up else [])
            if c.label == Answerability.UNSAFE:
                return self._blocked(question, READ_ONLY, record)
            understanding = Understanding(c, question, follow_up)
        else:
            c, context = understanding.classification, None
        base: dict[str, Any] = {"question": question, "classification": c,
                                "resolved_question": understanding.standalone_question if understanding.is_follow_up and not use_model else None}
        if not c.label.can_query:
            status = "clarification" if c.label == Answerability.AMBIGUOUS else "unanswerable"
            return FinalResponse(status=status, answer=_refusal(c), context=context, **base)
        if not use_model:
            context = self.retrieval.retrieve(understanding.standalone_question, snapshot)
            generated = self.rules.generate(understanding, context, snapshot)

        repair = self.repair if record else SQLRepairService(self.validator, self.executor, self.settings)
        attempts, final = repair.run(understanding.standalone_question, context, snapshot, generated, self.writer if use_model else self.rules)
        last = attempts[-1]
        common = dict(generated=final, attempts=attempts, context=context, params=last.params, result=last.execution, **base)
        if last.error:
            blocked = last.validation.failure_kind in ("security", "complexity")
            return FinalResponse(status="blocked" if blocked else "failed", answer=_failure(last, len(attempts)), **common)

        answer = self.explainer.explain(understanding.standalone_question, generated, last.execution, context)
        if c.label == Answerability.PARTIAL:
            answer = f"{c.reason}\n\n{answer}"
        state = follow_up_state(understanding.spec, last.execution.columns, last.execution.rows) if understanding.spec else {}
        return FinalResponse(status="answered", answer=answer, final_sql=last.validation.sql, state=state, **common)

    def _blocked(self, question: str, c: Classification, record: bool) -> FinalResponse:
        if record:
            self.store.log_security_event("request", question, None, c.reason)
        return FinalResponse(question=question, status="blocked", answer=c.reason, classification=c)

    def _on_blocked(self, question: str, sql: str, validation: ValidationResult) -> None:
        self.store.log_security_event("validator", question, sql, " ".join(validation.safety_errors))

    # ------------------------------------------------------------------ SQL lab
    def run_sql(self, sql: str, params: dict[str, Any] | None = None) -> list[QueryAttempt]:
        """Send hand-written SQL through the same validate / execute / repair path as generated SQL."""
        snapshot = self.snapshot()
        generated = GeneratedSQL(sql=sql, params=[QueryParam(name=k, value=v) for k, v in (params or {}).items()], explanation="Hand-written SQL")
        with self.usage.request():
            context = self.retrieval.retrieve(sql[:500] or "sql", snapshot)
            attempts, _ = self.repair.run("Fix this SQL while keeping its intent", context, snapshot, generated, self.writer or self.rules)
        return attempts


def _refusal(c: Classification) -> str:
    if c.label == Answerability.AMBIGUOUS:
        return c.clarification_question or c.reason
    text = c.reason
    if c.suggested_data:
        text += "\n\nTo answer this, the database would need: " + "; ".join(c.suggested_data) + "."
    return text


def _failure(last: QueryAttempt, attempts: int) -> str:
    error = last.error
    if last.validation.failure_kind in ("security", "complexity"):
        return f"The generated SQL was blocked before it reached the database. {error.message}"
    tried = f" after {attempts} attempts" if attempts > 1 else ""
    hints = {"query_timeout": " Try a narrower question, such as a shorter period.", "database_unavailable": " Check that the database is running."}
    return f"The query could not be completed{tried}, so there is no answer to show. {error.category.replace('_', ' ').capitalize()}: {error.message}{hints.get(error.category, '')}"


@lru_cache
def get_service() -> ChatWithDatabase:
    return ChatWithDatabase(get_settings())
