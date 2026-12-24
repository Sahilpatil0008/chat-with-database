"""Aggregate collected query logs into dashboard metrics. Returns None where nothing was measured."""
from __future__ import annotations

import statistics
from typing import Any


def usage_metrics(logs: list[dict[str, Any]]) -> dict[str, Any]:
    generated = [q for q in logs if q["generated_sql"]]
    timed = [q["db_time_ms"] for q in logs if q["status"] == "answered" and q["db_time_ms"] is not None]
    return {
        "total": len(logs),
        "successful": sum(q["status"] == "answered" for q in logs),
        "failed": sum(q["status"] == "failed" for q in logs),
        "unsupported": sum(q["status"] == "unanswerable" for q in logs),
        "valid_sql_pct": round(100 * sum(q["valid_sql"] for q in generated) / len(generated), 1) if generated else None,
        "average_db_ms": round(statistics.mean(timed), 1) if timed else None,
        "average_retries": round(statistics.mean(q["retries"] for q in generated), 2) if generated else None,
        "model_answers": sum(q["output_tokens"] > 0 for q in logs),
        "average_answer_s": round(statistics.mean(q["total_time_ms"] for q in logs) / 1000, 1) if logs else None,
        "tokens": sum(q["input_tokens"] + q["output_tokens"] for q in logs),
    }
