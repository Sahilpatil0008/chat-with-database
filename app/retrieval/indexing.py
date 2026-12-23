"""Turn schema metadata, business terms and example queries into searchable documents."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import sqlglot

from app.retrieval.vector_store import EXAMPLES, SCHEMA, VectorStore
from app.schemas.response_schemas import RetrievedDoc
from app.schemas.sql_schemas import SchemaSnapshot
from app.utils.helpers import humanize

KNOWLEDGE = Path(__file__).parent / "knowledge"


@lru_cache
def load_terms() -> list[dict]:
    return json.loads((KNOWLEDGE / "business_terms.json").read_text(encoding="utf-8"))


@lru_cache
def load_examples() -> list[dict]:
    return json.loads((KNOWLEDGE / "sql_examples.json").read_text(encoding="utf-8"))


def example_sql(example: dict, dialect: str, today: str) -> str:
    """Examples are written for PostgreSQL and translated for SQLite."""
    if dialect == "sqlite":
        sql = example.get("sql_sqlite") or sqlglot.transpile(example["sql"], read="postgres", write="sqlite")[0]
    else:
        sql = example["sql"]
    return sql.replace("{{today}}", today)


def schema_documents(snapshot: SchemaSnapshot) -> list[RetrievedDoc]:
    docs = []
    known = {f"{t.table}.{c.name}" for t in snapshot.tables for c in t.columns if not c.restricted}
    for t in snapshot.tables:
        visible = [c for c in t.columns if not c.restricted]
        docs.append(RetrievedDoc(
            id=f"table:{t.table}", kind="table", score=0, metadata={"tables": [t.table]},
            text=f"{humanize(t.table)}: {t.description} Contains {', '.join(humanize(c.name) for c in visible)}."))
        for c in visible:
            if c.primary_key or c.references:
                continue  # keys are always added through the join graph
            values = f" Values: {', '.join(c.distinct_values)}." if 0 < len(c.distinct_values) <= 15 else ""
            docs.append(RetrievedDoc(
                id=f"column:{t.table}.{c.name}", kind="column", score=0,
                metadata={"tables": [t.table], "columns": [f"{t.table}.{c.name}"]},
                text=f"{humanize(c.name)} of {humanize(t.table)}: {c.description}{values}"))
    for r in snapshot.relationships:
        docs.append(RetrievedDoc(
            id=f"relationship:{r}", kind="relationship", score=0,
            metadata={"tables": [r.from_table, r.to_table], "relationship": str(r)},
            text=f"Each row of {humanize(r.from_table)} belongs to one row of {humanize(r.to_table)} ({r})."))
    for term in load_terms():
        if set(term["columns"]) <= known:  # skip definitions the current schema cannot support
            docs.append(RetrievedDoc(
                id=f"term:{term['term']}", kind="term", score=0,
                metadata={"tables": term["tables"], "columns": term["columns"], "definition": term["definition"], "term": term["term"]},
                text=f"{term['term']} ({', '.join(term['synonyms'])}): {term['definition']}"))
    return docs


def example_documents(snapshot: SchemaSnapshot) -> list[RetrievedDoc]:
    return [RetrievedDoc(id=f"example:{i}", kind="example", text=e["question"], score=0,
                         metadata={"question": e["question"], "explanation": e["explanation"], "tables": e["tables"],
                                   "output": e["output"], "concepts": e["concepts"],
                                   "sql": example_sql(e, snapshot.dialect, snapshot.reference_date)})
            for i, e in enumerate(load_examples()) if set(e["tables"]) <= set(snapshot.table_names)]


def index_all(store: VectorStore, snapshot: SchemaSnapshot) -> dict[str, bool]:
    return {SCHEMA: store.sync(SCHEMA, schema_documents(snapshot)), EXAMPLES: store.sync(EXAMPLES, example_documents(snapshot))}
