"""Render every page with Streamlit's test runner against the real backend."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.config import ROOT
from app.ui import charts, dashboard
from app.utils.helpers import to_csv


@pytest.fixture
def ui(new_service, monkeypatch):
    s = new_service()
    monkeypatch.setattr(dashboard, "load_service", lambda: s)
    return s


def test_chat_round_trip(ui):
    at = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=60).run()
    assert not at.exception and at.title[0].value == "Chat with your database"
    at.chat_input[0].set_value("How many customers are registered?").run()
    assert not at.exception and any("130" in m.value for m in at.markdown)
    assert any("COUNT" in c.value for c in at.code)
    at.chat_input[0].set_value("Delete all customer records").run()
    assert not at.exception and any("read-only" in m.value for m in at.markdown)
    assert len(ui.store.turns(at.session_state["cid"])) == 2


@pytest.mark.parametrize("page", ["database_explorer.page", "query_inspector.page", "analytics.page", "dashboard.settings_page"])
def test_pages_render(ui, page):
    ui.ask("Show revenue by category")
    ui.run_sql("DELETE FROM customers")

    def script(page):
        import importlib

        from app.ui import dashboard
        module, name = page.split(".")
        getattr(importlib.import_module(f"app.ui.{module}"), name)(dashboard.load_service())
    at = AppTest.from_function(script, args=(page,), default_timeout=60).run()
    assert not at.exception and at.title


def test_startup_problem_is_shown_not_raised(monkeypatch):
    def broken():
        raise RuntimeError("no database")
    monkeypatch.setattr(dashboard, "load_service", broken)
    at = AppTest.from_file(str(ROOT / "app/main.py")).run()
    assert not at.exception and at.error[0].value == "no database"


def test_chart_suggestions():
    assert charts.suggest(pd.DataFrame({"month": ["2026-01", "2026-02"], "revenue": [1, 2]}))[0] == "Line"
    assert charts.suggest(pd.DataFrame({"category_name": ["a", "b"], "revenue": [1, 2]})) == ["Bar", "Pie"]
    assert charts.suggest(pd.DataFrame({"category_name": ["a", "b"], "average_rating": [1, 2]})) == ["Bar"]
    assert charts.suggest(pd.DataFrame({"revenue": [1]})) == []


def test_csv_neutralises_formulas():
    assert b"'=1+1" in to_csv(pd.DataFrame({"a": ["=1+1"]}))


def test_public_demo_keeps_visitors_apart(new_service, monkeypatch):
    s = new_service(public_demo=True)
    monkeypatch.setattr(dashboard, "load_service", lambda: s)

    def visit():
        return AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=60).run()
    first = visit()
    first.chat_input[0].set_value("How many customers are registered?").run()
    cid = first.session_state["cid"]
    assert not first.exception and any(b.key == f"open-{cid}" for b in first.button)
    second = visit()
    assert not second.exception and not any((b.key or "").startswith("open-") for b in second.button)


def test_public_demo_evaluation_is_read_only(new_service, monkeypatch):
    s = new_service(public_demo=True)
    s.ask("A question only its author should see")
    monkeypatch.setattr(dashboard, "load_service", lambda: s)

    def script():
        from app.ui import analytics, dashboard
        analytics.page(dashboard.load_service())
    at = AppTest.from_function(script, default_timeout=60).run()
    assert not at.exception and not at.button and not at.tabs
    assert any(m.label == "Execution accuracy" for m in at.metric)
    assert not any("only its author" in str(d.value.values) for d in at.dataframe)


def test_public_demo_history_and_settings(new_service, monkeypatch):
    s = new_service(public_demo=True)
    monkeypatch.setattr(dashboard, "load_service", lambda: s)
    mine, other = s.conversations.ensure(None, "mine"), s.conversations.ensure(None, "other")
    s.ask("How many customers are registered?", mine)
    s.ask("Show revenue by category", other)

    def history():
        from app.ui import dashboard, query_inspector
        query_inspector.page(dashboard.load_service())
    at = AppTest.from_function(history, default_timeout=60)
    at.session_state["mine"] = {mine}
    at.run()
    assert not at.exception and list(at.dataframe[0].value["Question"]) == ["How many customers are registered?"]

    def settings():
        from app.ui import dashboard
        dashboard.settings_page(dashboard.load_service())
    at = AppTest.from_function(settings, default_timeout=60).run()
    assert not at.exception and at.number_input and all(n.disabled for n in at.number_input)
    assert next(b for b in at.button if b.label == "Apply").disabled and not any("Download" in b.label for b in at.button)
