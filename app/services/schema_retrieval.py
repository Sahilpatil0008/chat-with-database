"""Select the tables, columns and business terms relevant to a question."""
from __future__ import annotations

import re
from collections import deque

from app.config import Settings
from app.retrieval.indexing import load_terms
from app.retrieval.vector_store import SCHEMA, VectorStore
from app.schemas.response_schemas import RetrievedContext
from app.schemas.sql_schemas import SchemaSnapshot, TableInfo
from app.services.example_retrieval import ExampleRetrieval
from app.utils.logging import get_logger

log = get_logger("schema_retrieval")
TABLE_CUTOFF = 0.82   # keep tables scoring at least this share of the best score
TERM_CUTOFF = 0.90    # same, for business terms not literally named in the question


class SchemaRetrieval:
    def __init__(self, store: VectorStore, examples: ExampleRetrieval, settings: Settings):
        self.store, self.examples, self.settings = store, examples, settings

    def retrieve(self, question: str, snapshot: SchemaSnapshot) -> RetrievedContext:
        backend = self.store.embedder.name
        try:
            vector = self.store.embedder.embed([question])[0]
            hits = self.store.search(SCHEMA, question, 200, vector)
            examples = self.examples.retrieve(question, vector)
        except Exception as exc:
            log.error("retrieval failed", extra={"error": str(exc)})
            return self._full_schema(snapshot, f"Retrieval failed ({type(exc).__name__})", backend)

        if not hits or hits[0].score < self.settings.min_similarity:
            ctx = self._full_schema(snapshot, "No schema document was similar enough to the question", backend)
            return ctx.model_copy(update={"examples": examples, "hits": hits[:10]})

        # Hybrid: a term, table or column named in the question always counts, whatever its vector score.
        words = f" {_stems(question)} "
        named_terms = {t["term"] for t in load_terms()
                       if any(f" {_stems(p)} " in words for p in [t["term"], *t["synonyms"]])}
        terms = [h for h in hits if h.kind == "term"]
        terms = [t for t in terms if t.metadata["term"] in named_terms or (
            not named_terms and t.score >= max(hits[0].score * TERM_CUTOFF, self.settings.min_similarity))][:4]
        scores: dict[str, float] = {}
        for h in hits:
            if h.kind in ("table", "column") or h in terms:
                for t in h.metadata["tables"]:
                    scores[t] = max(scores.get(t, 0), h.score)
        best = max(scores.values(), default=0.0)
        for h in hits:
            name = h.metadata["tables"][0] if h.kind == "table" else (h.metadata.get("columns") or [""])[0].split(".")[-1]
            if h in terms or (h.kind in ("table", "column") and f" {_stems(name)} " in words):
                for t in h.metadata["tables"]:
                    scores[t] = max(scores[t], best)
        named_values = _named_values(words, snapshot)     # "Beauty" is a category_name, "corporate" a customer_segment
        for column in named_values:
            scores[column.split(".")[0]] = max(best, self.settings.min_similarity)
        best = max(best, self.settings.min_similarity) if named_values else best
        ranked = sorted(((t, s) for t, s in scores.items() if s >= max(best * TABLE_CUTOFF, self.settings.min_similarity)),
                        key=lambda x: -x[1])[: self.settings.top_k_schema]
        if not ranked:  # only a relationship or an unrelated term matched
            ctx = self._full_schema(snapshot, "No table was similar enough to the question", backend)
            return ctx.model_copy(update={"terms": terms, "examples": examples, "hits": hits[:12]})
        selected = dict(ranked)
        for bridge in _bridges(set(selected), snapshot):
            selected.setdefault(bridge, 0.0)

        wanted = {c for t in terms for c in t.metadata["columns"]} | named_values
        wanted |= {c for h in hits if h.kind == "column" for c in h.metadata["columns"]
                   if h.score >= best - 0.2 or f" {_stems(c.split('.')[-1])} " in words}
        tables = [_trim(snapshot.table(t), wanted) for t in selected if snapshot.table(t)]
        links = [str(r) for r in snapshot.relationships if r.from_table in selected and r.to_table in selected]
        return RetrievedContext(tables=tables, table_scores=selected, relationships=links, terms=terms, examples=examples,
                                hits=hits[:12], embedding_backend=backend)

    @staticmethod
    def _full_schema(snapshot: SchemaSnapshot, reason: str, backend: str) -> RetrievedContext:
        everything = {f"{t.table}.{c.name}" for t in snapshot.tables for c in t.columns}
        return RetrievedContext(tables=[_trim(t, everything) for t in snapshot.tables],
                                table_scores={t: 0.0 for t in snapshot.table_names},
                                relationships=[str(r) for r in snapshot.relationships],
                                fallback_used=True, fallback_reason=reason + "; using the full schema.", embedding_backend=backend)


def _named_values(words: str, snapshot: SchemaSnapshot) -> set[str]:
    """Columns with a stored value that the question mentions, e.g. {"categories.category_name"}."""
    found = set()
    for t in snapshot.tables:
        for c in t.columns:
            for value in c.distinct_values:
                stem = _stems(value)
                if len(stem) > 2 and (f" {stem} " in words or (len(first := stem.split(" ")[0]) > 4 and " " in stem and f" {first} " in words)):
                    found.add(f"{t.table}.{c.name}")
    return found


def _stems(text: str) -> str:
    """Lower-case words with plural endings removed, so 'categories' matches 'category'."""
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        out.append(w[:-3] + "y" if w.endswith("ies") and len(w) > 4 else w[:-1] if w.endswith("s") and not w.endswith(("ss", "us")) and len(w) > 3 else w)
    return " ".join(out)


def _trim(table: TableInfo, wanted: set[str]) -> TableInfo:
    """Keep keys, business labels and the relevant columns. Restricted columns are never exposed."""
    label = next((c.name for c in table.columns if c.name.endswith("_name") and not c.references), None)
    keep = [c for c in table.columns if not c.restricted and (
        c.primary_key or c.references or c.name == label or f"{table.table}.{c.name}" in wanted)]
    return table.model_copy(update={"columns": keep})


def _bridges(selected: set[str], snapshot: SchemaSnapshot) -> set[str]:
    """Tables needed to connect the selected ones along foreign keys (shortest paths)."""
    graph: dict[str, set[str]] = {t: set() for t in snapshot.table_names}
    for r in snapshot.relationships:
        graph[r.from_table].add(r.to_table)
        graph[r.to_table].add(r.from_table)
    connected, extra = _reachable(next(iter(sorted(selected))), graph, selected), set()
    while missing := (selected - connected):
        # Breadth-first from everything already connected to the nearest selected table outside it.
        parents: dict[str, str | None] = {t: None for t in connected}
        queue = deque(sorted(connected))
        target = None
        while queue and target is None:
            node = queue.popleft()
            for nxt in sorted(graph.get(node, ())):
                if nxt not in parents:
                    parents[nxt] = node
                    queue.append(nxt)
                    if nxt in missing:
                        target = nxt
                        break
        if target is None:
            break  # genuinely unrelated tables
        while target is not None:
            if target not in selected:
                extra.add(target)
            target = parents[target]
        connected = _reachable(next(iter(connected)), graph, selected | extra)
    return extra


def _reachable(start: str, graph: dict[str, set[str]], within: set[str]) -> set[str]:
    seen, stack = {start}, [start]
    while stack:
        for nxt in (graph.get(stack.pop(), set()) & within) - seen:
            seen.add(nxt)
            stack.append(nxt)
    return seen
