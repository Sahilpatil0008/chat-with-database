"""SQL generation: the built-in rules, and the trained model path with scripted model output."""
import os

import pytest

from app.services.sql_generator import align_values
from app.services.trained_model import ModelError
from tests.fake_model import FakeModel


def one(r):
    return r.result.rows[0][0]


# ---------------------------------------------------------------- built-in rules
def test_simple_count(service):
    r = service.ask("How many customers are registered?")
    assert r.status == "answered" and one(r) == 130 and "130" in r.answer


def test_revenue_counts_completed_orders_only(service):
    r = service.ask("What is the total revenue from completed orders?")
    assert one(r) == pytest.approx(5125478.70)


def test_top_products_do_not_double_count(service):
    r = service.ask("Which 5 products generated the highest revenue?")
    truth = service.run_sql("""SELECT p.product_name, SUM(oi.quantity * oi.unit_price * (1 - oi.discount / 100.0)) AS revenue FROM order_items oi
        JOIN orders o ON o.order_id = oi.order_id JOIN products p ON p.product_id = oi.product_id WHERE o.order_status = 'completed'
        GROUP BY p.product_id, p.product_name ORDER BY revenue DESC LIMIT 5""")[-1].execution
    revenue = r.result.columns.index("revenue")
    name = r.result.columns.index("product_name")
    assert [x[name] for x in r.result.rows] == [x[0] for x in truth.rows]
    assert [x[revenue] for x in r.result.rows] == pytest.approx([x[1] for x in truth.rows], abs=0.01)


def test_category_revenue_adds_up_to_the_total(service):
    r = service.ask("Show revenue by category")
    revenue = r.result.columns.index("revenue")
    assert sum(x[revenue] for x in r.result.rows) == pytest.approx(5125478.70, abs=0.1)


@pytest.mark.parametrize("question", ["What is the average employee salary?", "Which customer has the highest income?", "What is our profit after tax?",
                                      "Predict next year's revenue."])
def test_unanswerable_questions_produce_no_sql(service, question):
    r = service.ask(question)
    assert r.status == "unanswerable" and r.attempts == [] and r.result is None


def test_words_it_does_not_understand_are_never_ignored(service):
    r = service.ask("Show revenue from left-handed customers")
    assert r.status in ("clarification", "unanswerable") and r.result is None


# ---------------------------------------------------------------- trained model path
def reply(sql="", status="answerable", note="Counts customers."):
    return {"status": status, "sql": sql, "note": note}


ODD = "Might you enlighten me on the customer tally?"      # wording the rules do not understand


def test_rules_answer_first_and_the_model_takes_over(new_service):
    model = FakeModel(reply("SELECT COUNT(*) AS n FROM customers"))
    s = new_service(model=model, sql_engine="auto")
    known, odd = s.ask("How many customers are registered?"), s.ask(ODD)
    assert known.engine == "built-in rules" and known.usage.model_calls == 0
    assert odd.status == "answered" and one(odd) == 130 and odd.engine == "fake-model" and odd.usage.model_calls == 1
    assert len(model.prompts) == 1


def test_model_only_sees_relevant_unrestricted_schema(new_service):
    model = FakeModel(reply("SELECT COUNT(*) AS n FROM payments"))
    new_service(model=model, sql_engine="model").ask("What percentage of payments failed?")
    assert "payment_status" in model.prompts[0] and "review_text" not in model.prompts[0]
    model = FakeModel(reply("SELECT COUNT(*) AS n FROM customers"))
    new_service(model=model, sql_engine="model").ask("How many customers are registered?")
    assert "email" not in model.prompts[0]


def test_model_error_is_repaired_with_feedback(new_service):
    model = FakeModel(reply("SELECT COUNT(zzz) AS n FROM customers"), reply("SELECT COUNT(customer_id) AS n FROM customers"))
    r = new_service(model=model, sql_engine="model").ask("How many customers?")
    assert r.status == "answered" and r.retries == 1 and one(r) == 130
    assert "zzz" in model.prompts[1] and "This SQL failed" in model.prompts[1]


def test_simple_slips_are_repaired_without_the_model(new_service):
    model = FakeModel(reply("SELECT COUNT(customer_idd) AS n FROM customers"))
    r = new_service(model=model, sql_engine="model").ask("How many customers?")
    assert r.status == "answered" and r.retries == 1 and len(model.prompts) == 1


def test_unsafe_model_sql_is_blocked_and_not_retried(new_service):
    model = FakeModel(reply("DELETE FROM customers"))
    s = new_service(model=model, sql_engine="model")
    r = s.ask("How many customers?")
    assert r.status == "blocked" and len(r.attempts) == 1 and r.result.status == "blocked" and len(model.prompts) == 1
    assert s.store.security_events()[0]["sql"] == "DELETE FROM customers"


def test_model_retries_are_bounded(new_service):
    model = FakeModel(*[reply(f"SELECT zz{i}zz FROM customers") for i in range(9)])
    r = new_service(model=model, sql_engine="model", max_retries=2).ask("How many customers?")
    assert r.status == "failed" and len(r.attempts) == 3 and r.result.rows == []


@pytest.mark.parametrize("status, expected", [("ambiguous", "clarification"), ("missing_data", "unanswerable"), ("unsupported_analysis", "unanswerable"), ("unsafe_request", "blocked")])
def test_model_refusals_run_no_sql(new_service, status, expected):
    r = new_service(model=FakeModel(reply("SELECT 1", status)), sql_engine="model").ask("How many customers?")
    assert r.status == expected and r.attempts == [] and r.result is None


def test_model_failure_is_reported_honestly(new_service):
    r = new_service(model=FakeModel(ModelError("The trained model could not answer.")), sql_engine="model").ask("How many customers?")
    assert r.status == "failed" and "could not answer" in r.answer and r.result is None


def test_model_follow_up_sees_the_previous_answer(new_service):
    model = FakeModel(reply("SELECT product_name FROM products ORDER BY price DESC LIMIT 1"), reply("SELECT category_name FROM categories LIMIT 1"))
    s = new_service(model=model, sql_engine="model")
    cid = s.conversations.ensure(None, "x")
    s.ask("Priciest product", cid)
    s.ask("Which category does it belong to?", cid)
    assert "<earlier>" not in model.prompts[0] and "Priciest product" in model.prompts[1] and "Aurora Laptop 14" in model.prompts[1]


def test_filter_values_are_matched_to_stored_values(service):
    s = service.snapshot()
    assert "'Beauty'" in align_values("SELECT category_id FROM categories WHERE category_name = 'beauty products'", s)
    unknown = "SELECT category_id FROM categories WHERE category_name = 'Cars'"
    assert align_values(unknown, s) == unknown


def test_model_mode_without_a_model_says_how_to_get_it(new_service):
    with pytest.raises(RuntimeError, match="model_store"):
        new_service(sql_engine="model", model_path="/does/not/exist.gguf")


@pytest.mark.skipif(not os.getenv("TEST_TRAINED_MODEL"), reason="set TEST_TRAINED_MODEL=1 to run the real model (slow)")
def test_real_model_end_to_end(new_service):
    s = new_service(sql_engine="auto")
    assert s.model, "download it first: python -m app.services.model_store"
    r = s.ask("How does revenue split between India and other countries?")
    assert r.status == "answered" and r.usage.model_calls >= 1 and r.engine == s.model.label
    assert sum(v for row in r.result.rows for v in row if isinstance(v, (int, float)) and v > 100) == pytest.approx(5125478.70, abs=1)


def test_unlabelled_group_counts_are_sent_back(new_service):
    model = FakeModel(reply("SELECT COUNT(*) AS n FROM order_items GROUP BY order_id HAVING COUNT(DISTINCT product_id) > 3"),
                      reply("SELECT COUNT(*) AS n FROM (SELECT order_id FROM order_items GROUP BY order_id HAVING COUNT(DISTINCT product_id) > 3) x"))
    r = new_service(model=model, sql_engine="model").ask("How many orders contain more than three products?")
    assert r.status == "answered" and r.retries == 1 and r.result.row_count == 1 and "no label" in model.prompts[1]


def test_how_many_with_a_limit_returns_a_count(service):
    r = service.ask("How many products have been sold in more than 40 orders?")
    assert r.status == "answered" and r.result.row_count == 1 and one(r) == 11
