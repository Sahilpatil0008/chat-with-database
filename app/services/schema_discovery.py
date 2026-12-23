"""Inspect the live database and keep a refreshable metadata snapshot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sqlalchemy import Engine, String, Text, inspect
from sqlalchemy.exc import DBAPIError

from app.config import DATA_DIR, Settings
from app.database.models import Base
from app.schemas.response_schemas import utcnow
from app.schemas.sql_schemas import ColumnInfo, IndexInfo, Relationship, SchemaSnapshot, TableInfo
from app.utils.helpers import jsonable
from app.utils.logging import get_logger

log = get_logger("schema_discovery")
MAX_DISTINCT = 60


class SchemaDiscovery:
    """Everything here comes from the database. Descriptions come from database comments and
    fall back to the ORM comments on SQLite, which cannot store them."""

    def __init__(self, engine: Engine, settings: Settings, cache_path: Path | None = None):
        self.engine, self.settings = engine, settings
        self.cache_path = cache_path or DATA_DIR / f"schema_{settings.dialect}.json"
        self._snapshot: SchemaSnapshot | None = None

    def snapshot(self) -> SchemaSnapshot:
        if self._snapshot is None:
            self.refresh()
        return self._snapshot

    def refresh(self) -> bool:
        """Re-inspect the database. Returns True when the structure changed since the last run."""
        fresh = self._discover()
        previous = self._snapshot.fingerprint if self._snapshot else self._cached_fingerprint()
        self._snapshot = fresh
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(fresh.model_dump_json(indent=2), encoding="utf-8")
        changed = previous != fresh.fingerprint
        log.info("schema refreshed", extra={"tables": len(fresh.tables), "changed": changed})
        return changed

    def _cached_fingerprint(self) -> str | None:
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8")).get("fingerprint")
        except (OSError, ValueError):
            return None

    # ------------------------------------------------------------------ discovery
    def _discover(self) -> SchemaSnapshot:
        insp = inspect(self.engine)
        quote = self.engine.dialect.identifier_preparer.quote
        allowed, restricted = self.settings.allowed_table_set, self.settings.restricted_column_set
        names = [t for t in sorted(insp.get_table_names()) if not allowed or t.lower() in allowed]
        tables, relationships = [], []

        for name in names:
            pk = set(insp.get_pk_constraint(name).get("constrained_columns") or [])
            fks = {}
            for fk in insp.get_foreign_keys(name):
                if len(fk["constrained_columns"]) == 1 and fk["referred_table"] in names:
                    col, target = fk["constrained_columns"][0], fk["referred_columns"][0]
                    fks[col] = f"{fk['referred_table']}.{target}"
                    relationships.append(Relationship(from_table=name, from_column=col,
                                                      to_table=fk["referred_table"], to_column=target))
            columns = []
            for c in insp.get_columns(name):
                hidden = f"{name}.{c['name']}".lower() in restricted
                info = ColumnInfo(
                    name=c["name"], type=str(c["type"]), nullable=bool(c["nullable"]), primary_key=c["name"] in pk,
                    references=fks.get(c["name"]), restricted=hidden,
                    description=self._describe(name, c["name"], c.get("comment")))
                if not hidden:
                    self._add_samples(info, c["type"], quote(name), quote(c["name"]))
                columns.append(info)
            tables.append(TableInfo(
                table=name, description=self._table_comment(insp, name), columns=columns,
                indexes=[IndexInfo(name=i["name"] or "", columns=[x for x in i["column_names"] if x], unique=bool(i["unique"]))
                         for i in insp.get_indexes(name)],
                row_count=self._scalar(f"SELECT COUNT(*) FROM {quote(name)}") or 0))

        structure = [(t.table, t.description, [(c.name, c.type, c.description, c.references, c.restricted, c.distinct_values)
                                               for c in t.columns]) for t in tables]
        return SchemaSnapshot(
            dialect=self.settings.dialect, tables=tables, relationships=relationships, refreshed_at=utcnow(),
            fingerprint=hashlib.sha256(json.dumps(structure).encode()).hexdigest()[:16],
            reference_date=self._reference_date(names))

    def _add_samples(self, info: ColumnInfo, sa_type, table: str, column: str) -> None:
        if info.primary_key or info.references:
            return
        rows = self._rows(f"SELECT DISTINCT {column} FROM {table} WHERE {column} IS NOT NULL ORDER BY {column} LIMIT {MAX_DISTINCT + 1}")
        values = [jsonable(r[0]) for r in rows]
        info.sample_values = values[:3]
        if isinstance(sa_type, String) and not isinstance(sa_type, Text) and len(values) <= MAX_DISTINCT:
            info.distinct_values = values

    def _table_comment(self, insp, table: str) -> str:
        try:
            comment = insp.get_table_comment(table).get("text")
        except NotImplementedError:
            comment = None
        model = Base.metadata.tables.get(table)
        return comment or (model.comment if model is not None else "") or ""

    @staticmethod
    def _describe(table: str, column: str, comment: str | None) -> str:
        model = Base.metadata.tables.get(table)
        fallback = model.columns[column].comment if model is not None and column in model.columns else ""
        return comment or fallback or ""

    def _reference_date(self, names: list[str]) -> str:
        if self.settings.reference_date:
            return self.settings.reference_date
        latest = self._scalar("SELECT MAX(order_date) FROM orders") if "orders" in names else None
        return str(jsonable(latest))[:10] if latest else utcnow().date().isoformat()

    def _rows(self, sql: str) -> list:
        try:
            with self.engine.connect() as conn:
                return list(conn.exec_driver_sql(sql))
        except DBAPIError as exc:  # e.g. a column the read-only role was not granted
            log.warning("metadata query failed", extra={"sql": sql, "error": str(exc.orig)})
            return []

    def _scalar(self, sql: str):
        rows = self._rows(sql)
        return rows[0][0] if rows else None

    # ------------------------------------------------------------------ explorer
    def sample_rows(self, table: str, limit: int = 10) -> tuple[list[str], list[list]]:
        """Read-only preview that leaves out restricted columns."""
        info = self.snapshot().table(table)
        if info is None:
            raise KeyError(table)
        quote = self.engine.dialect.identifier_preparer.quote
        cols = [c.name for c in info.columns if not c.restricted]
        order = next((c.name for c in info.columns if c.primary_key), cols[0])
        rows = self._rows(f"SELECT {', '.join(map(quote, cols))} FROM {quote(table)} ORDER BY {quote(order)} LIMIT {min(int(limit), 50)}")
        return cols, [[jsonable(v) for v in r] for r in rows]
