"""Typed contracts for questions, retrieval, final answers and evaluation."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.sql_schemas import ExecutionResult, GeneratedSQL, QueryAttempt, TableInfo


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UserQuestion(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    conversation_id: str | None = None


# --------------------------------------------------------------------------- retrieval
class RetrievedDoc(BaseModel):
    id: str
    kind: Literal["table", "column", "relationship", "term", "example"]
    text: str
    score: float
    metadata: dict[str, Any] = {}


class RetrievedExample(BaseModel):
    question: str
    sql: str
    explanation: str
    tables: list[str]
    score: float


class RetrievedContext(BaseModel):
    tables: list[TableInfo] = []           # trimmed to the relevant columns
    table_scores: dict[str, float] = {}    # tables joined in only as bridges score 0
    relationships: list[str] = []
    terms: list[RetrievedDoc] = []
    examples: list[RetrievedExample] = []
    hits: list[RetrievedDoc] = []
    fallback_used: bool = False
    fallback_reason: str | None = None
    embedding_backend: str = ""


# --------------------------------------------------------------------------- answerability
class Answerability(StrEnum):
    ANSWERABLE = "answerable"
    PARTIAL = "partially_answerable"
    AMBIGUOUS = "ambiguous"
    MISSING_DATA = "missing_data"
    UNSUPPORTED = "unsupported_analysis"
    UNSAFE = "unsafe_request"

    @property
    def can_query(self) -> bool:
        return self in {self.ANSWERABLE, self.PARTIAL}


class Classification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Answerability
    reason: str
    missing_information: list[str] = []
    suggested_data: list[str] = Field([], description="Data that would be needed to answer")
    clarification_question: str | None = None


# --------------------------------------------------------------------------- usage + answer
class Usage(BaseModel):
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class FinalResponse(BaseModel):
    question: str
    resolved_question: str | None = None   # follow-up with references filled in
    status: Literal["answered", "clarification", "unanswerable", "blocked", "failed"]
    answer: str
    classification: Classification
    generated: GeneratedSQL | None = None
    final_sql: str | None = None
    params: dict[str, Any] = {}
    result: ExecutionResult | None = None
    attempts: list[QueryAttempt] = []
    context: RetrievedContext | None = None
    engine: str = "rules"
    usage: Usage = Usage()
    total_time_ms: float = 0
    state: dict[str, Any] = {}             # follow-up state for the conversation manager
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def retries(self) -> int:
        return max(0, len(self.attempts) - 1)


# --------------------------------------------------------------------------- evaluation
class EvaluationQuestion(BaseModel):
    id: str
    question: str
    category: str
    difficulty: Literal["easy", "medium", "hard"]
    answerability: Answerability
    ground_truth_sql: str | None = None    # PostgreSQL dialect
    ordered: bool = False                  # row order is part of the answer
    expected_columns: list[str] = []
    expected_result: list[list[Any]] | None = None


class EvaluationRecord(BaseModel):
    question_id: str
    question: str
    category: str
    difficulty: str
    expected_answerability: str
    predicted_answerability: str
    answerability_correct: bool
    generated_sql: str | None = None
    valid_sql: bool | None = None
    execution_match: bool | None = None    # None for questions with no ground-truth SQL
    result_accuracy: float | None = None
    mismatch_reason: str | None = None
    retries: int = 0
    db_time_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_time_ms: float = 0
    engine: str = ""


class EvaluationReport(BaseModel):
    run_id: str
    created_at: datetime = Field(default_factory=utcnow)
    engine: str
    dialect: str
    dataset: str
    embedding_backend: str
    metrics: dict[str, Any]
    records: list[EvaluationRecord]
