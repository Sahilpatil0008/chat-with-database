import pytest

from app.config import ROOT
from app.database.seed import emit_schema
from app.retrieval.embeddings import get_embedder
from app.retrieval.indexing import example_sql, load_examples
from app.services.pipeline import ChatWithDatabase
from app.services.schema_discovery import SchemaDiscovery
from tests.conftest import make_settings


def retrieve(service, question):
    return service.retrieval.retrieve(question, service.snapshot())


def test_discovery_reads_the_live_schema(service):
    s = service.snapshot()
    assert set(s.table_names) == {"customers", "categories", "products", "orders", "order_items", "payments", "reviews"}
    assert len(s.relationships) == 7
    orders = s.table("orders")
    assert orders.row_count == 641 and orders.column("order_id").primary_key and orders.column("customer_id").references == "customers.customer_id"
    assert s.table("customers").column("email").restricted and not s.table("customers").column("email").sample_values


def test_checked_in_schema_matches_the_models():
    assert (ROOT / "app/database/schema.sql").read_text(encoding="utf-8") == emit_schema()


@pytest.mark.parametrize("question, tables", [
    ("Which customers have the highest spending?", {"customers", "orders"}),
    ("Which categories generate the most revenue?", {"categories", "products", "order_items", "orders"}),
    ("What is the average product rating?", {"products", "reviews"}),
    ("What percentage of payments failed?", {"payments"}),
])
def test_retrieves_the_tables_a_question_needs(service, question, tables):
    c = retrieve(service, question)
    assert tables <= {t.table for t in c.tables}


def test_unrelated_tables_are_left_out(service):
    assert "reviews" not in {t.table for t in retrieve(service, "What percentage of payments failed?").tables}


def test_examples_and_business_terms_are_retrieved(service):
    c = retrieve(service, "What is the total revenue?")
    assert 0 < len(c.examples) <= 3 and any("COMPLETED" in t.metadata["definition"].upper() for t in c.terms)


def test_falls_back_to_the_full_schema(service):
    c = retrieve(service, "zxqv blorp")
    assert c.fallback_used and c.fallback_reason and len(c.tables) == 7


@pytest.mark.parametrize("question", ["Show me the best ones", "gross margin", "average", "?"])
def test_thin_questions_do_not_break_retrieval(service, question):
    assert retrieve(service, question).tables


def test_every_example_query_runs(service):
    s = service.snapshot()
    for e in load_examples():
        r = service.executor.execute(example_sql(e, s.dialect, s.reference_date), s)
        assert r.status == "success", (e["question"], r.error)


def test_index_is_reused_until_the_schema_changes(service):
    assert service.refresh_schema() is False
    assert isinstance(service.discovery, SchemaDiscovery)


def test_semantic_retrieval_with_the_local_model(tmp_path, db):
    """The real embedding model, if it can be downloaded or is cached."""
    settings = make_settings(tmp_path, db[1], embedding_provider="local")
    try:
        embedder = get_embedder(settings)
        embedder.embed(["warm up"])
    except Exception as exc:
        pytest.skip(f"embedding model unavailable: {exc}")
    c = ChatWithDatabase(settings, embedder=embedder)
    context = retrieve(c, "Who are our biggest spenders?")
    assert {"customers", "orders"} <= {t.table for t in context.tables} and "MiniLM" in context.embedding_backend
