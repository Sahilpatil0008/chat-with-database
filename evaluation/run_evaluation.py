"""Run the benchmark and write JSON and CSV reports.

    python -m evaluation.run_evaluation                    # main question set
    python -m evaluation.run_evaluation --dataset holdout  # late question set; see README for its blind score
"""
from __future__ import annotations

import argparse
import sys

from app.config import get_settings
from app.services.evaluation_engine import DATASETS, EvaluationEngine, write_report
from app.services.pipeline import ChatWithDatabase


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="main")
    ap.add_argument("--engine", choices=["auto", "model", "rules"], help="override SQL_ENGINE")
    ap.add_argument("--ids", help="comma separated question ids")
    ap.add_argument("--limit", type=int, help="only run the first N questions")
    ap.add_argument("--min-accuracy", type=float, help="exit with an error below this execution accuracy (for CI)")
    args = ap.parse_args()
    settings = get_settings().model_copy(update={"log_level": "ERROR"} | ({"sql_engine": args.engine} if args.engine else {}))
    report = EvaluationEngine(ChatWithDatabase(settings)).run(
        args.dataset, args.limit, ids=set(args.ids.split(",")) if args.ids else None, progress=lambda i, n, q: print(f"[{i + 1}/{n}] {q}", file=sys.stderr))

    m = report.metrics
    print(f"\nEngine: {report.engine}   Database: {report.dialect}   Dataset: {report.dataset}   Embeddings: {report.embedding_backend}\n")
    for r in report.records:
        ok = r.answerability_correct and r.execution_match is not False
        print(f"  {'PASS' if ok else 'FAIL'}  {r.question_id}  {r.question}" + ("" if ok else f"\n        {r.mismatch_reason or f'expected {r.expected_answerability}, got {r.predicted_answerability}'}"))
    print(f"""
Execution accuracy      {m['execution_accuracy_pct']}%  ({m['sql_questions']} questions with SQL)
Result accuracy         {m['result_accuracy_pct']}%  (row-level F1)
Valid SQL rate          {m['valid_sql_pct']}%
Answerability accuracy  {m['answerability_accuracy_pct']}%
Wrong answers given     {m['wrong_answers']}
Answerable but declined {m['declined_answerable']}
Average retries         {m['average_retries']}
Average query time      {m['average_db_time_ms']} ms
Unsafe SQL blocked      {m['unsafe_sql']['blocked']}/{m['unsafe_sql']['tested']}
Average time to answer  {m['average_answer_seconds']} s
Answered by             {', '.join(f'{k}: {v}' for k, v in m['engines_used'].items())}""")
    for path in write_report(report):
        print(f"Report: {path}")
    return int(args.min_accuracy is not None and (m["execution_accuracy_pct"] or 0) < args.min_accuracy)


if __name__ == "__main__":
    sys.exit(main())
