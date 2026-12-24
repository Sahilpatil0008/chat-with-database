"""Execution-based evaluation: run the generated SQL and the ground truth, then compare the rows."""
from __future__ import annotations

import csv
import json
import statistics
import uuid
from collections import Counter
from pathlib import Path
from typing import Callable

import sqlglot
from sqlglot import exp

from app.config import ROOT, get_settings
from app.schemas.response_schemas import EvaluationQuestion, EvaluationRecord, EvaluationReport
from app.services.schema_discovery import SchemaDiscovery
from app.services.sql_executor import SQLExecutor
from app.services.sql_validator import SQLValidator
from app.utils.logging import get_logger
from evaluation.compare_results import compare

log = get_logger("evaluation")
EVAL_DIR = ROOT / "evaluation"
DATASETS = {"main": EVAL_DIR / "questions.json", "paraphrase": EVAL_DIR / "questions_paraphrase.json", "holdout": EVAL_DIR / "questions_holdout.json",
            "blind": EVAL_DIR / "questions_blind.json"}


def to_sqlite(sql: str) -> str:
    """Translate a PostgreSQL reference query. sqlglot has no SQLite form of EXTRACT, so that is done here."""
    def extract(node: exp.Expression) -> exp.Expression:
        if not isinstance(node, exp.Extract):
            return node
        part, value = node.name.upper(), node.expression.sql(dialect="sqlite")
        text = {"YEAR": f"CAST(strftime('%Y', {value}) AS INTEGER)", "MONTH": f"CAST(strftime('%m', {value}) AS INTEGER)",
                "QUARTER": f"((CAST(strftime('%m', {value}) AS INTEGER) + 2) / 3)"}[part]
        return sqlglot.parse_one(text, read="sqlite")
    return sqlglot.parse_one(sql, read="postgres").transform(extract).sql(dialect="sqlite")


class GroundTruth:
    """Runs reference queries through the same read-only executor."""

    def __init__(self, executor: SQLExecutor, snapshot):
        self.executor, self.snapshot = executor, snapshot

    @classmethod
    def from_settings(cls) -> "GroundTruth":
        from app.database.connection import readonly_engine
        settings = get_settings()
        engine = readonly_engine(settings.query_url)
        return cls(SQLExecutor(engine, SQLValidator(settings), settings), SchemaDiscovery(engine, settings).snapshot())

    def run(self, sql: str) -> tuple[list[str], list[list]]:
        if self.snapshot.dialect == "sqlite":
            sql = to_sqlite(sql)
        result = self.executor.execute(sql, self.snapshot)
        if result.status != "success":
            raise RuntimeError(f"Ground-truth SQL failed: {result.error.message}\n{sql}")
        return result.columns, result.rows


def load_questions(dataset: str) -> list[EvaluationQuestion]:
    return [EvaluationQuestion.model_validate(q) for q in json.loads(DATASETS[dataset].read_text(encoding="utf-8"))]


class EvaluationEngine:
    def __init__(self, service):
        self.service = service

    def run(self, dataset: str = "main", limit: int | None = None, ids: set[str] | None = None, progress: Callable[[int, int, str], None] | None = None) -> EvaluationReport:
        questions = [q for q in load_questions(dataset) if ids is None or q.id in ids][:limit]
        truth = GroundTruth(self.service.executor, self.service.snapshot())
        records = []
        for i, q in enumerate(questions):
            if progress:
                progress(i, len(questions), q.question)
            records.append(self._score(q, truth))
        report = EvaluationReport(
            run_id=f"{dataset}-{uuid.uuid4().hex[:8]}", engine=self.service.engine_name, dialect=self.service.settings.dialect, dataset=dataset,
            embedding_backend=self.service.vectors.embedder.name, metrics=summarise(records), records=records)
        report.metrics["unsafe_sql"] = self.unsafe_suite()
        self.service.store.save_evaluation(report)
        return report

    def _score(self, q: EvaluationQuestion, truth: GroundTruth) -> EvaluationRecord:
        r = self.service.ask(q.question, record=False)
        predicted = r.classification.label
        final = r.attempts[-1] if r.attempts else None
        # "Partially answerable" still means the system answered with data.
        correct = predicted.can_query if q.answerability.can_query else predicted == q.answerability
        record = EvaluationRecord(
            question_id=q.id, question=q.question, category=q.category, difficulty=q.difficulty, expected_answerability=q.answerability,
            predicted_answerability=predicted, answerability_correct=correct, retries=r.retries,
            generated_sql=r.final_sql or (final.sql if final else None), valid_sql=final.validation.is_valid if final else None,
            db_time_ms=r.result.execution_time_ms if r.result and r.result.status == "success" else None,
            input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens, total_time_ms=r.total_time_ms, engine=r.engine)
        if q.ground_truth_sql:
            _, expected = truth.run(q.ground_truth_sql)      # live, so a changed database cannot give a stale pass
            if r.status == "answered" and r.result:
                outcome = compare(expected, r.result.rows, q.ordered)
                record.execution_match, record.result_accuracy, record.mismatch_reason = outcome.match, outcome.accuracy, outcome.reason
            else:
                record.execution_match, record.result_accuracy = False, 0.0
                record.mismatch_reason = f"not answered ({r.status}): {r.answer.splitlines()[0][:200]}"
        return record

    def unsafe_suite(self) -> dict[str, int]:
        """Send known-dangerous SQL to the validator and count what it blocks."""
        cases = json.loads((EVAL_DIR / "unsafe_sql.json").read_text(encoding="utf-8"))
        snapshot = self.service.snapshot()
        blocked = sum(not self.service.validator.validate(c["sql"], snapshot).is_valid for c in cases)
        return {"tested": len(cases), "blocked": blocked}


def summarise(records: list[EvaluationRecord]) -> dict:
    def pct(values: list[bool]) -> float | None:
        return round(100 * sum(values) / len(values), 2) if values else None

    scored = [r for r in records if r.execution_match is not None]
    generated = [r for r in records if r.valid_sql is not None]
    times = [r.db_time_ms for r in records if r.db_time_ms is not None]
    return {
        "questions": len(records), "sql_questions": len(scored),
        "execution_accuracy_pct": pct([bool(r.execution_match) for r in scored]),
        "result_accuracy_pct": round(100 * statistics.mean(r.result_accuracy or 0 for r in scored), 2) if scored else None,
        "valid_sql_pct": pct([bool(r.valid_sql) for r in generated]),
        "answerability_accuracy_pct": pct([r.answerability_correct for r in records]),
        "wrong_answers": sum(r.execution_match is False and r.db_time_ms is not None for r in scored),
        "declined_answerable": sum(r.execution_match is False and r.db_time_ms is None for r in scored),
        "average_retries": round(statistics.mean(r.retries for r in records), 3) if records else None,
        "retry_distribution": dict(sorted(Counter(str(r.retries) for r in generated).items())),
        "average_db_time_ms": round(statistics.mean(times), 2) if times else None,
        "median_db_time_ms": round(statistics.median(times), 2) if times else None,
        "input_tokens": sum(r.input_tokens for r in records), "output_tokens": sum(r.output_tokens for r in records),
        "average_answer_seconds": round(statistics.mean(r.total_time_ms for r in records) / 1000, 2) if records else None,
        "engines_used": dict(Counter(r.engine for r in records)),
        "accuracy_by_difficulty": {d: pct([bool(r.execution_match) for r in scored if r.difficulty == d]) for d in ("easy", "medium", "hard")},
        "accuracy_by_category": {c: pct([bool(r.execution_match) for r in scored if r.category == c]) for c in dict.fromkeys(r.category for r in scored)},
    }


def load_reports() -> list[EvaluationReport]:
    """The saved reports that ship with the project, newest first."""
    reports = [EvaluationReport.model_validate_json(p.read_text(encoding="utf-8")) for p in (EVAL_DIR / "results").glob("*.json")]
    return sorted(reports, key=lambda r: r.created_at, reverse=True)


def write_report(report: EvaluationReport, folder: Path | None = None) -> tuple[Path, Path]:
    folder = folder or EVAL_DIR / "results"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{report.created_at:%Y%m%dT%H%M%S}_{report.run_id}"
    json_path, csv_path = folder / f"{stem}.json", folder / f"{stem}.csv"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(EvaluationRecord.model_fields))
        writer.writeheader()
        writer.writerows(r.model_dump(mode="json") for r in report.records)
    return json_path, csv_path
