"""Execute approved SQL in a read-only, time-limited and row-limited session."""
from __future__ import annotations

import time
from typing import Any

from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from app.config import Settings
from app.schemas.sql_schemas import ErrorCategory, ExecutionResult, QueryError, SchemaSnapshot
from app.services.sql_validator import SQLValidator
from app.utils.helpers import jsonable, map_sql
from app.utils.logging import get_logger

log = get_logger("sql_executor")

_SQLSTATE = {
    "42703": ErrorCategory.UNDEFINED_COLUMN, "42P01": ErrorCategory.UNDEFINED_TABLE, "42702": ErrorCategory.AMBIGUOUS_COLUMN,
    "42803": ErrorCategory.INVALID_AGGREGATION, "42P20": ErrorCategory.INVALID_AGGREGATION, "42601": ErrorCategory.SYNTAX,
    "42P10": ErrorCategory.SYNTAX, "42712": ErrorCategory.SYNTAX, "42804": ErrorCategory.TYPE_MISMATCH,
    "42883": ErrorCategory.TYPE_MISMATCH, "42846": ErrorCategory.TYPE_MISMATCH, "22P02": ErrorCategory.TYPE_MISMATCH,
    "22007": ErrorCategory.TYPE_MISMATCH, "22008": ErrorCategory.TYPE_MISMATCH, "42725": ErrorCategory.TYPE_MISMATCH,
    "42501": ErrorCategory.PERMISSION_DENIED, "25006": ErrorCategory.PERMISSION_DENIED, "28P01": ErrorCategory.UNAVAILABLE,
    "57014": ErrorCategory.TIMEOUT,
}
_SQLITE = [
    ("no such column", ErrorCategory.UNDEFINED_COLUMN), ("no such table", ErrorCategory.UNDEFINED_TABLE),
    ("ambiguous column", ErrorCategory.AMBIGUOUS_COLUMN), ("misuse of", ErrorCategory.INVALID_AGGREGATION),
    ("aggregate", ErrorCategory.INVALID_AGGREGATION), ("syntax error", ErrorCategory.SYNTAX),
    ("wrong number of arguments", ErrorCategory.TYPE_MISMATCH), ("no such function", ErrorCategory.SYNTAX),
    ("interrupted", ErrorCategory.TIMEOUT), ("not authorized", ErrorCategory.PERMISSION_DENIED),
    ("prohibited", ErrorCategory.PERMISSION_DENIED), ("readonly", ErrorCategory.PERMISSION_DENIED),
    ("unable to open", ErrorCategory.UNAVAILABLE),
]


def classify_error(exc: Exception) -> QueryError:
    original = getattr(exc, "orig", None) or exc
    message = str(original).strip().split("\n")[0]
    state = getattr(original, "sqlstate", None)
    if state:
        category = _SQLSTATE.get(state) or {
            "08": ErrorCategory.UNAVAILABLE, "57": ErrorCategory.UNAVAILABLE, "53": ErrorCategory.RESOURCE_LIMIT,
            "54": ErrorCategory.RESOURCE_LIMIT}.get(state[:2], ErrorCategory.OTHER)
    elif type(original).__module__.startswith("sqlite3"):
        category = next((c for needle, c in _SQLITE if needle in message.lower()), ErrorCategory.OTHER)
    elif isinstance(exc, DBAPIError):
        category = ErrorCategory.UNAVAILABLE  # driver error with no SQLSTATE: connection failure
    else:
        category = ErrorCategory.OTHER
    return QueryError(category=category, message=message, recoverable=category.recoverable, source="database")


class SQLExecutor:
    """The final gate. SQL is validated again here, so no caller can skip validation."""

    def __init__(self, engine: Engine, validator: SQLValidator, settings: Settings):
        self.engine, self.validator, self.settings = engine, validator, settings

    def execute(self, sql: str, snapshot: SchemaSnapshot, params: dict[str, Any] | None = None) -> ExecutionResult:
        check = self.validator.validate(sql, snapshot)
        if not check.is_valid:
            return ExecutionResult(status="blocked", error=QueryError(
                category=check.error_category or ErrorCategory.UNSAFE_SQL, message=" ".join(check.safety_errors),
                recoverable=False, source="validator"))
        # A colon inside a string literal must not be read as a bind parameter.
        statement = text(map_sql(check.sql, quoted=lambda s: s.replace("\\", "\\\\").replace(":", "\\:") if self.engine.dialect.name != "postgresql" else s.replace(":", "\\:")))
        started = time.perf_counter()
        try:
            columns, rows = self._run(statement, params or {})
        except SQLAlchemyError as exc:
            error = classify_error(exc)
            elapsed = (time.perf_counter() - started) * 1000
            log.warning("query failed", extra={"category": error.category, "error": error.message, "ms": round(elapsed, 1)})
            return ExecutionResult(status="error", error=error, execution_time_ms=round(elapsed, 2))
        elapsed = (time.perf_counter() - started) * 1000
        log.info("query executed", extra={"rows": len(rows), "ms": round(elapsed, 1)})
        return ExecutionResult(
            status="success", columns=columns, rows=[[jsonable(v) for v in r] for r in rows], row_count=len(rows),
            truncated=check.limit_applied and len(rows) >= self.settings.max_rows, execution_time_ms=round(elapsed, 2))

    def _run(self, statement, params: dict[str, Any]):
        timeout = self.settings.query_timeout_seconds
        with self.engine.connect() as conn:
            raw = None
            if self.engine.dialect.name == "sqlite":
                raw = conn.connection.driver_connection
                deadline = time.monotonic() + timeout
                raw.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 2000)
            else:
                conn.exec_driver_sql("SET TRANSACTION READ ONLY")
                conn.exec_driver_sql(f"SET LOCAL statement_timeout = {int(timeout * 1000)}")
            try:
                cursor = conn.execute(statement, params)
                return list(cursor.keys()), cursor.fetchmany(self.settings.max_rows)
            finally:
                if raw is not None:
                    raw.set_progress_handler(None, 0)
                conn.rollback()
