"""Application state (conversations, logs, evaluation runs) in its own database.

It is separate from the business database so the assistant never needs write access there."""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, delete, event, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from app.schemas.response_schemas import EvaluationReport, FinalResponse, utcnow


class StateBase(DeclarativeBase):
    pass


class Conversation(StateBase):
    __tablename__ = "conversations"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class Turn(StateBase):
    __tablename__ = "turns"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id"), index=True)
    response: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class QueryLog(StateBase):
    __tablename__ = "query_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    question: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20))
    label: Mapped[str] = mapped_column(String(30))
    sql: Mapped[str | None] = mapped_column(Text)
    generated_sql: Mapped[bool] = mapped_column(Boolean, default=False)
    valid_sql: Mapped[bool] = mapped_column(Boolean, default=False)
    row_count: Mapped[int | None] = mapped_column(Integer)
    db_time_ms: Mapped[float | None] = mapped_column(Float)
    total_time_ms: Mapped[float] = mapped_column(Float, default=0)
    retries: Mapped[int] = mapped_column(Integer, default=0)
    engine: Mapped[str] = mapped_column(String(60))
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)


class SecurityEvent(StateBase):
    __tablename__ = "security_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    source: Mapped[str] = mapped_column(String(20))       # request | validator
    question: Mapped[str] = mapped_column(Text)
    sql: Mapped[str | None] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)


class EvaluationRun(StateBase):
    __tablename__ = "evaluation_runs"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    report: Mapped[dict[str, Any]] = mapped_column(JSON)


def _dict(row) -> dict[str, Any]:
    return {c.name: getattr(row, c.name) for c in row.__table__.columns}


def log_fields(r: FinalResponse) -> dict[str, Any]:
    """What the query history shows about one answered question."""
    final = r.attempts[-1] if r.attempts else None
    return dict(
        question=r.question, status=r.status, label=r.classification.label, sql=r.final_sql or (final.sql if final else None),
        generated_sql=bool(final), valid_sql=bool(final and final.validation.is_valid),
        row_count=r.result.row_count if r.result and r.result.status == "success" else None,
        db_time_ms=r.result.execution_time_ms if r.result and r.result.status != "blocked" else None,
        total_time_ms=r.total_time_ms, retries=r.retries, engine=r.engine, input_tokens=r.usage.input_tokens,
        output_tokens=r.usage.output_tokens, error=final.error.message if final and final.error else None)


class StateStore:
    def __init__(self, url: str):
        parsed = make_url(url)
        sqlite = parsed.get_backend_name() == "sqlite"
        if sqlite and parsed.database and parsed.database != ":memory:":
            Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 15} if sqlite else {})
        if sqlite:
            event.listen(self.engine, "connect", lambda c, _: c.execute("PRAGMA journal_mode = WAL"))
        StateBase.metadata.create_all(self.engine)

    # ------------------------------------------------------------------ conversations
    def create_conversation(self, title: str) -> str:
        cid = uuid.uuid4().hex
        with Session(self.engine) as s, s.begin():
            s.add(Conversation(id=cid, title=title.strip()[:80] or "New conversation"))
        return cid

    def conversation_exists(self, cid: str) -> bool:
        with Session(self.engine) as s:
            return s.get(Conversation, cid) is not None

    def list_conversations(self, limit: int = 30) -> list[dict]:
        with Session(self.engine) as s:
            return [_dict(c) for c in s.scalars(select(Conversation).order_by(Conversation.updated_at.desc()).limit(limit))]

    def delete_conversation(self, cid: str) -> None:
        with Session(self.engine) as s, s.begin():
            s.execute(delete(Turn).where(Turn.conversation_id == cid))
            s.execute(delete(Conversation).where(Conversation.id == cid))

    def add_turn(self, cid: str, response: FinalResponse) -> None:
        with Session(self.engine) as s, s.begin():
            s.add(Turn(conversation_id=cid, response=response.model_dump(mode="json")))
            if conversation := s.get(Conversation, cid):
                conversation.updated_at = utcnow()

    def turns(self, cid: str) -> list[FinalResponse]:
        with Session(self.engine) as s:
            return [FinalResponse.model_validate(t.response) for t in s.scalars(select(Turn).where(Turn.conversation_id == cid).order_by(Turn.id))]

    # ------------------------------------------------------------------ logs
    def log_query(self, r: FinalResponse) -> None:
        with Session(self.engine) as s, s.begin():
            s.add(QueryLog(**log_fields(r)))

    def log_security_event(self, source: str, question: str, sql: str | None, reason: str) -> None:
        with Session(self.engine) as s, s.begin():
            s.add(SecurityEvent(source=source, question=question, sql=sql, reason=reason))

    def query_logs(self, limit: int = 5000) -> list[dict]:
        with Session(self.engine) as s:
            return [_dict(q) for q in s.scalars(select(QueryLog).order_by(QueryLog.id.desc()).limit(limit))]

    def security_events(self, limit: int = 1000) -> list[dict]:
        with Session(self.engine) as s:
            return [_dict(e) for e in s.scalars(select(SecurityEvent).order_by(SecurityEvent.id.desc()).limit(limit))]

    def count_security_events(self) -> int:
        with Session(self.engine) as s:
            return s.scalar(select(func.count()).select_from(SecurityEvent)) or 0

    # ------------------------------------------------------------------ evaluation
    def save_evaluation(self, report: EvaluationReport) -> None:
        with Session(self.engine) as s, s.begin():
            s.merge(EvaluationRun(id=report.run_id, report=report.model_dump(mode="json")))

    def evaluations(self, limit: int = 20) -> list[EvaluationReport]:
        with Session(self.engine) as s:
            return [EvaluationReport.model_validate(r.report) for r in s.scalars(select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(limit))]
