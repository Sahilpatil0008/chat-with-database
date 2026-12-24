"""Generate -> validate -> execute loop with a bounded number of repairs."""
from __future__ import annotations

from typing import Callable, Protocol

import sqlglot
from sqlglot import exp

from app.config import Settings
from app.schemas.response_schemas import RetrievedContext
from app.schemas.sql_schemas import (ErrorCategory, ExecutionResult, GeneratedSQL, QueryAttempt, QueryError, SchemaSnapshot,
                                     ValidationResult)
from app.services.sql_executor import SQLExecutor
from app.services.sql_validator import SQLValidator
from app.utils.logging import get_logger

log = get_logger("sql_repair")


class Repairer(Protocol):
    def repair(self, question: str, context: RetrievedContext, snapshot: SchemaSnapshot, previous: GeneratedSQL,
               error: QueryError) -> GeneratedSQL | None: ...


class SQLRepairService:
    def __init__(self, validator: SQLValidator, executor: SQLExecutor, settings: Settings,
                 on_blocked: Callable[[str, str, ValidationResult], None] | None = None):
        self.validator, self.executor, self.settings = validator, executor, settings
        self.on_blocked = on_blocked

    def run(self, question: str, context: RetrievedContext, snapshot: SchemaSnapshot, generated: GeneratedSQL,
            repairer: Repairer) -> tuple[list[QueryAttempt], GeneratedSQL]:
        attempts: list[QueryAttempt] = []
        tried: set[str] = set()
        current = generated
        for number in range(1, self.settings.max_retries + 2):
            attempt = self._attempt(number, question, current, snapshot)
            attempt.repair_note = current.explanation if number > 1 else None
            attempts.append(attempt)
            tried.add(" ".join(current.sql.split()))
            if attempt.error is None or not attempt.error.recoverable or number > self.settings.max_retries:
                break
            log.info("repairing", extra={"attempt": number, "category": attempt.error.category})
            fixed = repairer.repair(question, context, snapshot, current, attempt.error)
            if fixed is None or not fixed.sql.strip() or " ".join(fixed.sql.split()) in tried:
                break  # nothing new to try
            current = fixed
        return attempts, current

    def _attempt(self, number: int, question: str, generated: GeneratedSQL, snapshot: SchemaSnapshot) -> QueryAttempt:
        params = {p.name: p.value for p in generated.params}
        validation = self.validator.validate(generated.sql, snapshot)
        attempt = QueryAttempt(attempt=number, sql=generated.sql, params=params, validation=validation)
        if not validation.is_valid:
            category = validation.error_category or ErrorCategory.OTHER
            attempt.error = QueryError(category=category, message=" ".join(validation.safety_errors),
                                       recoverable=category.recoverable, source="validator")
            attempt.execution = ExecutionResult(status="blocked", error=attempt.error)
            if validation.failure_kind in ("security", "complexity") and self.on_blocked:
                self.on_blocked(question, generated.sql, validation)
            return attempt
        attempt.execution = self.executor.execute(validation.sql, snapshot, params)
        attempt.error = attempt.execution.error or self._unlabelled_groups(validation.sql, attempt.execution, snapshot)
        return attempt

    @staticmethod
    def _unlabelled_groups(sql: str, result: ExecutionResult, snapshot: SchemaSnapshot) -> QueryError | None:
        """Many rows of bare numbers mean the query counted inside each group instead of counting the groups."""
        tree = sqlglot.parse_one(sql, read=snapshot.dialect)
        if not isinstance(tree, exp.Select) or not tree.args.get("group") or result.row_count < 2:
            return None
        if all(e.unalias().find(exp.AggFunc) for e in tree.expressions):
            return QueryError(category=ErrorCategory.INVALID_AGGREGATION, recoverable=True, source="validator", message=(
                f"The query returned {result.row_count} rows of numbers with no label. To get one total, put this grouping in a subquery and "
                "aggregate over it. To get one row per group, also select the group's name."))
        return None
