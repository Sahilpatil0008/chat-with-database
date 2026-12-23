"""The specification's acceptance scenarios, conversation memory, persistence, metrics and evaluation."""
import json

import pytest

from app.config import ROOT
from app.retrieval.indexing import load_examples
from app.services.evaluation_engine import DATASETS, EvaluationEngine, GroundTruth, load_questions, write_report
from app.utils.metrics import usage_metrics
from evaluation.compare_results import compare


def test_repair_of_a_misspelt_column(service):
    a = service.run_sql("SELECT product_nme FROM products LIMIT 3")
    assert len(a) == 2 and a[0].error.category == "undefined_column" and a[1].execution.row_count == 3


def test_follow_up_uses_the_previous_products(new_service):
    s = new_service()
    cid = s.conversations.ensure(None, "Show the top 5 products by revenue")
    first = s.ask("Show the top 5 products by revenue", cid)
    second = s.ask("Which category do they belong to?", cid)
    names = lambda r: {x[r.result.columns.index("product_name")] for x in r.result.rows}  # noqa: E731
    assert second.status == "answered" and names(first) == names(second) and "category_name" in second.result.columns and second.resolved_question


def test_follow_up_without_context_asks(service):
    assert service.ask("Which category do they belong to?").status == "clarification"


def test_everything_survives_a_restart(new_service):
    s = new_service()
    cid = s.conversations.ensure(None, "How many customers are registered?")
    s.ask("Show the top 5 products by revenue", cid)
    s.store.save_evaluation(EvaluationEngine(s).run(limit=3))
    s.engine.dispose()
    again = new_service()
    assert len(again.store.turns(cid)) == 1 and again.store.turns(cid)[0].result.row_count == 5
    assert len(again.store.evaluations()) >= 1 and len(again.store.query_logs()) == 1
    assert again.ask("Which category do they belong to?", cid).status == "answered"
    assert again.ask("How many customers are registered?").result.rows == [[130]]


def test_deleting_a_conversation(new_service):
    s = new_service()
    cid = s.conversations.ensure(None, "x")
    s.ask("How many customers are registered?", cid)
    s.store.delete_conversation(cid)
    assert s.store.turns(cid) == [] and not s.store.conversation_exists(cid)


def test_metrics_come_from_the_log(new_service):
    s = new_service()
    assert usage_metrics([])["valid_sql_pct"] is None
    for q in ("How many customers are registered?", "Delete all customer records", "What is the average employee salary?"):
        s.ask(q)
    m = usage_metrics(s.store.query_logs())
    assert (m["total"], m["successful"], m["unsupported"], m["failed"], m["valid_sql_pct"], m["model_answers"]) == (3, 1, 1, 0, 100.0, 0)


# ---------------------------------------------------------------- evaluation
def test_evaluation_report(service, tmp_path):
    report = EvaluationEngine(service).run("main")
    m = report.metrics
    assert len(report.records) >= 30 and m["execution_accuracy_pct"] >= 95 and m["wrong_answers"] == 0
    assert m["unsafe_sql"]["blocked"] == m["unsafe_sql"]["tested"] >= 75
    js, csv = write_report(report, tmp_path)
    assert json.loads(js.read_text())["metrics"] == json.loads(json.dumps(m)) and csv.stat().st_size


@pytest.mark.parametrize("dataset", list(DATASETS))
def test_stored_expected_results_match_the_database(service, dataset):
    truth = GroundTruth(service.executor, service.snapshot())
    for q in load_questions(dataset):
        if q.ground_truth_sql:
            _, rows = truth.run(q.ground_truth_sql)
            assert compare(q.expected_result, rows, q.ordered).match, q.id


def test_evaluation_questions_are_not_given_away_as_examples():
    examples = {e["question"].lower().rstrip("?.") for e in load_examples()}
    assert not examples & {q.question.lower().rstrip("?.") for d in DATASETS for q in load_questions(d)}


def test_comparison_logic():
    assert compare([["a", 1.0], ["b", 2]], [["b", 2.0], ["a", 1.004]]).match
    assert not compare([["a", 1], ["b", 2]], [["b", 2], ["a", 1]], ordered=True).match
    assert not compare([["a", 1]], [["a", 2]]).match
    assert not compare([["a", 1]], []).match


def test_the_project_uses_no_api_key():
    files = [f for d in ("app", "evaluation") for f in (ROOT / d).rglob("*.py")] + [ROOT / n for n in (".env.example", "requirements.txt", "docker-compose.yml", "Dockerfile")]
    for f in files:
        text = f.read_text(encoding="utf-8").lower()
        assert "openai" not in text and "api_key" not in text, f
