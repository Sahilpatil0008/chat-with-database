"""Layered SQL validation on the parsed syntax tree.

The policy is an allowlist: a query passes only if every node, function, table and column in its
tree is known to be safe. The SQL that gets executed is rebuilt from that approved tree, so
comments and anything the parser did not understand can never reach the database.
"""
from __future__ import annotations

import logging
import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError, SqlglotError
from sqlglot.optimizer.qualify import qualify
from sqlglot.tokens import TokenType

from app.config import Settings
from app.schemas.sql_schemas import ErrorCategory, SchemaSnapshot, ValidationResult
from app.utils.helpers import map_sql

logging.getLogger("sqlglot").setLevel(logging.CRITICAL)


def _classes(names: str) -> set[type]:
    return {getattr(exp, n) for n in names.split() if hasattr(exp, n)}


STRUCTURE = _classes(
    "Select Union Intersect Except With CTE Subquery From Join Where Group Having Order Ordered Limit LimitOptions Offset Fetch "
    "Distinct Table TableAlias Column Identifier Alias Star Literal Boolean Null Placeholder Paren Tuple Neg Not "
    "EQ NEQ GT GTE LT LTE NullSafeEQ NullSafeNEQ Add Sub Mul Div IntDiv Mod DPipe Is In Between Like ILike Escape "
    "Interval Var DataType DataTypeParam Window WindowSpec Filter WithinGroup IgnoreNulls RespectNulls Any All")
FUNCTIONS = _classes(
    "And Or Exists Case If Cast Coalesce Nullif Count Sum Avg Min Max Round Abs Ceil Floor Sqrt Greatest Least "
    "Stddev StddevSamp StddevPop Variance VariancePop PercentileCont PercentileDisc Median "
    "Extract DateTrunc TimestampTrunc TimeToStr ToChar Date TsOrDsToDate TsOrDsToTimestamp DateAdd DateSub DateDiff CurrentDate "
    "Lag Lead Rank DenseRank RowNumber Ntile PercentRank CumeDist FirstValue LastValue "
    "Upper Lower Initcap Trim Length Concat ConcatWs Substring Left Right StrPosition GroupConcat Year Month Day Quarter")
ANONYMOUS_FUNCTIONS = {"strftime", "julianday", "date", "age", "date_part", "percent_rank", "cume_dist", "rank",
                       "dense_rank", "ntile", "instr", "initcap", "total"}
CAST_TYPES = {"INT", "BIGINT", "SMALLINT", "DECIMAL", "FLOAT", "DOUBLE", "TEXT", "VARCHAR", "CHAR", "DATE", "TIMESTAMP",
              "BOOLEAN", "INTERVAL", "BIGDECIMAL"}
SYSTEM_SCHEMAS = {"information_schema", "pg_catalog", "pg_toast", "pg_temp", "temp"}
MAX_NODES = 1500


class _Reject(Exception):
    def __init__(self, kind: str, message: str, category: ErrorCategory | None = None):
        super().__init__(message)
        self.kind = kind
        self.category = category or {
            "security": ErrorCategory.UNSAFE_SQL, "syntax": ErrorCategory.SYNTAX,
            "complexity": ErrorCategory.RESOURCE_LIMIT}.get(kind, ErrorCategory.UNDEFINED_COLUMN)


class SQLValidator:
    def __init__(self, settings: Settings):
        self.settings = settings

    def validate(self, sql: str, snapshot: SchemaSnapshot) -> ValidationResult:
        result = ValidationResult(original_sql=sql)
        try:
            tree = self._parse(sql, snapshot.dialect)                  # layer 1: one well-formed statement
            tree = self._check_statement(tree)                         # layer 2: SELECT only
            self._check_nodes(tree)                                    # layer 3: every node allowlisted
            result.is_read_only = True
            physical = self._check_tables(tree, snapshot)
            result.tables = sorted({t.name.lower() for t in physical})
            tree, result.columns = self._check_columns(tree, physical, snapshot, result.warnings)
            result.tables_allowed = True
            self._check_complexity(tree)                               # layer 4: bounded cost and size
            self._apply_limit(tree, result)
            result.sql = render(tree, snapshot.dialect)
            result.is_valid = True
        except _Reject as exc:
            result.failure_kind, result.error_category = exc.kind, exc.category
            result.safety_errors.append(str(exc))
        except (SqlglotError, RecursionError) as exc:
            result.failure_kind, result.error_category = "syntax", ErrorCategory.SYNTAX
            result.safety_errors.append(f"The SQL could not be analysed: {_first_line(exc)}")
        return result

    # ------------------------------------------------------------------ layer 1
    def _parse(self, sql: str, dialect: str) -> exp.Expression:
        if not sql or not sql.strip():
            raise _Reject("syntax", "The SQL is empty.")
        if len(sql) > self.settings.max_sql_length:
            raise _Reject("complexity", f"The SQL is longer than {self.settings.max_sql_length} characters.")
        if "\x00" in sql:
            raise _Reject("security", "The SQL contains a NUL byte.")
        try:
            tokens = sqlglot.tokenize(sql, read=dialect)
        except SqlglotError as exc:
            raise _Reject("syntax", f"Invalid SQL: {_first_line(exc)}") from exc
        if not tokens:
            raise _Reject("syntax", "The SQL contains no statement.")
        while tokens and tokens[-1].token_type == TokenType.SEMICOLON:
            tokens.pop()
        if any(t.token_type == TokenType.SEMICOLON for t in tokens):
            raise _Reject("security", "Multiple SQL statements are not allowed.")
        if not tokens or tokens[0].token_type not in (TokenType.SELECT, TokenType.WITH, TokenType.L_PAREN):
            first = tokens[0].text.upper() if tokens else "Empty"
            raise _Reject("security", f"Only SELECT queries are allowed, not {first}.")
        try:
            statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
        except SqlglotError as exc:
            raise _Reject("syntax", f"Invalid SQL: {_first_line(exc)}") from exc
        if len(statements) != 1:
            raise _Reject("security", "Exactly one SQL statement is allowed.")
        return statements[0]

    # ------------------------------------------------------------------ layer 2
    @staticmethod
    def _check_statement(tree: exp.Expression) -> exp.Expression:
        if isinstance(tree, exp.Subquery) and not tree.alias and set(k for k, v in tree.args.items() if v) == {"this"}:
            tree = tree.this
        if not isinstance(tree, (exp.Select, exp.SetOperation)):
            raise _Reject("security", f"Only SELECT queries are allowed, not {tree.key.upper()}.")
        return tree

    # ------------------------------------------------------------------ layer 3
    @staticmethod
    def _check_nodes(tree: exp.Expression) -> None:
        count = 0
        for node in tree.walk():
            count += 1
            kind = type(node)
            if isinstance(node, (exp.DML, exp.DDL, exp.Command)) and not isinstance(node, exp.Query):
                raise _Reject("security", f"{node.key.upper()} is a modifying or administrative operation.")
            if isinstance(node, exp.Into):
                raise _Reject("security", "SELECT INTO creates a table and is not allowed.")
            if isinstance(node, exp.Lock):
                raise _Reject("security", "Row locking (FOR UPDATE / FOR SHARE) is not allowed.")
            if isinstance(node, exp.Join) and node.method:
                raise _Reject("security", f"{node.method.upper()} JOIN is not allowed; state the join condition explicitly.")
            if isinstance(node, exp.With) and node.recursive:
                raise _Reject("security", "Recursive CTEs are not allowed because their cost cannot be bounded.")
            if isinstance(node, exp.Anonymous):
                name = str(node.this).lower()
                if name not in ANONYMOUS_FUNCTIONS or not isinstance(node.this, str):
                    raise _Reject("security", f"Function {name}() is not on the allowlist.")
            elif isinstance(node, exp.Func) and kind not in STRUCTURE:
                if kind not in FUNCTIONS:
                    raise _Reject("security", f"Function {node.sql_name()}() is not on the allowlist.")
            elif kind not in STRUCTURE:
                raise _Reject("security", f"SQL construct {node.key.upper()} is not allowed.")
            if isinstance(node, exp.Dot):
                raise _Reject("security", "Schema-qualified functions and field access are not allowed.")
            if isinstance(node, exp.Cast) and getattr(node.to.this, "name", str(node.to.this)) not in CAST_TYPES:
                raise _Reject("security", f"Casting to {node.to.sql()} is not allowed.")
            if isinstance(node, exp.Placeholder) and not node.name:
                raise _Reject("syntax", "Only named parameters such as :city are supported.")
        if count > MAX_NODES:
            raise _Reject("complexity", "The query is too complex.")

    def _check_tables(self, tree: exp.Expression, snapshot: SchemaSnapshot) -> list[exp.Table]:
        """Return physical table references. CTE names are resolved by scope, not just by name."""
        allowed_schema = "public" if snapshot.dialect == "postgres" else "main"
        for cte in tree.find_all(exp.CTE):
            name = cte.alias.lower()
            if name in snapshot.table_names or _is_system(name):
                raise _Reject("security", f"CTE name '{name}' hides a real or system table.")
        physical = []
        for table in tree.find_all(exp.Table):
            name, schema = table.name.lower(), table.db.lower()
            if not isinstance(table.this, exp.Identifier):
                raise _Reject("security", "Table functions are not allowed.")
            if table.catalog:
                raise _Reject("security", "Cross-database references are not allowed.")
            if _is_system(name) or schema in SYSTEM_SCHEMAS or schema.startswith("pg_"):
                raise _Reject("security", f"Access to system table '{table.sql()}' is not allowed.")
            if schema and schema != allowed_schema:
                raise _Reject("security", f"Schema '{schema}' is not authorised.")
            if not schema and _visible_cte(table, name):
                continue
            exact = table.name if table.this.args.get("quoted") else name
            allowed = self.settings.allowed_table_set
            if exact not in snapshot.table_names or (allowed and name not in allowed):
                raise _Reject("schema", f"Table '{table.name}' does not exist or is not authorised. "
                              f"Available tables: {', '.join(snapshot.table_names)}.", ErrorCategory.UNDEFINED_TABLE)
            physical.append(table)
        if not physical:
            raise _Reject("security", "The query must read from at least one authorised table.")
        return physical

    @staticmethod
    def _check_columns(tree, physical, snapshot: SchemaSnapshot, warnings: list[str]):
        """Resolve every column against the authorised schema; expand * to authorised columns only."""
        restricted = {(t.table, c.name) for t in snapshot.tables for c in t.columns if c.restricted}
        used_tables = {t.name.lower() for t in physical}
        schema = {t.table: {c.name: _simple_type(c.type) for c in t.columns if not c.restricted} for t in snapshot.tables}
        try:
            qualified = qualify(tree.copy(), schema=schema, dialect=snapshot.dialect, quote_identifiers=False,
                                identify=False, validate_qualify_columns=True)
        except OptimizeError as exc:
            message = _first_line(exc)
            for table, column in restricted:
                if table in used_tables and any(c.name.lower() == column for c in tree.find_all(exp.Column)):
                    raise _Reject("security", f"Column '{table}.{column}' is restricted.") from exc
            available = "; ".join(f"{t}: {', '.join(schema[t])}" for t in sorted(used_tables))
            message = f"{re.split(r'[.] Line:', message)[0].rstrip('.')}. Available columns - {available}."
            category = ErrorCategory.AMBIGUOUS_COLUMN if "ambiguous" in message.lower() else ErrorCategory.UNDEFINED_COLUMN
            raise _Reject("schema", message, category) from exc

        # `SELECT c FROM customers c` returns the whole row in PostgreSQL, restricted columns included.
        if whole_row := qualified.find(exp.TableColumn):
            raise _Reject("security", f"Whole-row reference '{whole_row.name}' is not allowed; list the columns.")

        columns = set()
        for select in qualified.find_all(exp.Select):
            aliases = {t.alias_or_name.lower(): t.name.lower() for t in _sources(select)
                       if isinstance(t, exp.Table) and t.name.lower() in schema and not _visible_cte(t, t.name.lower())}
            for col in select.find_all(exp.Column):
                table = aliases.get(col.table.lower())
                if table and col.name.lower() in schema[table]:
                    columns.add(f"{table}.{col.name.lower()}")

        if any(isinstance(p, exp.Star) or (isinstance(p, exp.Column) and isinstance(p.this, exp.Star))
               for s in tree.find_all(exp.Select) for p in s.expressions):
            if any(isinstance(st.parent, (exp.Select, exp.Column)) for st in qualified.find_all(exp.Star)):
                raise _Reject("security", "SELECT * could not be expanded to authorised columns.")
            hidden = sorted(f"{t}.{c}" for t, c in restricted if t in used_tables)
            if hidden:
                warnings.append(f"SELECT * was expanded without restricted columns: {', '.join(hidden)}.")
            tree = qualified
        return tree, sorted(columns)

    # ------------------------------------------------------------------ layer 4
    def _check_complexity(self, tree: exp.Expression) -> None:
        joins = len(list(tree.find_all(exp.Join)))
        if joins > self.settings.max_joins:
            raise _Reject("complexity", f"The query uses {joins} joins; the maximum is {self.settings.max_joins}.")
        nested = len([s for s in tree.find_all(exp.Select)]) - 1
        if nested > self.settings.max_subqueries:
            raise _Reject("complexity", f"The query uses {nested} nested queries; the maximum is {self.settings.max_subqueries}.")
        for select in tree.find_all(exp.Select):
            source = select.args.get("from_") or select.args.get("from")
            seen = [source.this] if source else []
            where = select.args.get("where")
            for join in select.args.get("joins") or []:
                names = {s.alias_or_name.lower() for s in seen}
                linked = bool(join.args.get("using")) or _links(join.args.get("on"), join.alias_or_name.lower(), names) \
                    or (where is not None and join.args.get("on") is None and not join.side
                        and _links(where.this, join.alias_or_name.lower(), names))
                if not linked and not _single_row(join.this) and not all(map(_single_row, seen)):
                    raise _Reject("complexity", f"Joining '{join.alias_or_name}' without an equality condition would create a "
                                  "Cartesian product. Use JOIN ... ON a.key = b.key.")
                seen.append(join.this)

    def _apply_limit(self, tree: exp.Expression, result: ValidationResult) -> None:
        cap = self.settings.max_rows
        current = tree.args.get("limit")
        if current is None:
            if isinstance(tree, exp.Select) and _single_row_select(tree):
                result.has_limit = True   # an ungrouped aggregate always returns exactly one row
                return
            tree.set("limit", exp.Limit(expression=exp.Literal.number(cap)))
            result.limit_applied = True
            result.warnings.append(f"LIMIT {cap} was added.")
        else:
            value = current.args.get("count") if isinstance(current, exp.Fetch) else current.expression
            if isinstance(current, exp.Fetch) and current.args.get("limit_options"):
                options = current.args["limit_options"]
                if options.args.get("percent") or options.args.get("with_ties"):
                    raise _Reject("complexity", "FETCH ... PERCENT / WITH TIES cannot be bounded.")
            if not (isinstance(value, exp.Literal) and not value.is_string and value.this.isdigit()):
                raise _Reject("complexity", "LIMIT must be a literal whole number.")
            if int(value.this) > cap:
                tree.set("limit", exp.Limit(expression=exp.Literal.number(cap)))
                result.limit_applied = True
                result.warnings.append(f"LIMIT was reduced from {value.this} to {cap}.")
        result.has_limit = True


# ---------------------------------------------------------------------- helpers
def render(tree: exp.Expression, dialect: str) -> str:
    """Regenerate SQL from the tree, without comments and with :named parameters."""
    sql = tree.sql(dialect=dialect, comments=False, pretty=True)
    return map_sql(sql, code=lambda s: re.sub(r"%\((\w+)\)s", r":\1", s))


def _first_line(exc: Exception) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", str(exc)).split("\n")[0].strip()


def _is_system(name: str) -> bool:
    return name.startswith(("pg_", "sqlite_", "pragma_")) or name in SYSTEM_SCHEMAS


def _simple_type(raw: str) -> str:
    base = raw.split("(")[0].upper()
    return base if base in {"INTEGER", "NUMERIC", "VARCHAR", "TEXT", "DATE", "REAL", "BOOLEAN", "TIMESTAMP"} else "VARCHAR"


def _visible_cte(table: exp.Table, name: str) -> bool:
    """True if `name` refers to a CTE that is actually in scope at this position."""
    node, child = table.parent, table
    while node is not None:
        with_ = node.args.get("with_") or node.args.get("with")
        if with_ is not None:
            for cte in with_.expressions:
                if child is with_ and _contains(cte, table):
                    break  # inside a non-recursive CTE only earlier siblings are visible
                if cte.alias.lower() == name:
                    return True
        child, node = node, node.parent
    return False


def _contains(ancestor: exp.Expression, node: exp.Expression) -> bool:
    while node is not None:
        if node is ancestor:
            return True
        node = node.parent
    return False


def _sources(select: exp.Select) -> list[exp.Expression]:
    source = select.args.get("from_") or select.args.get("from")
    return ([source.this] if source else []) + [j.this for j in select.args.get("joins") or []]


def _links(condition: exp.Expression | None, new: str, existing: set[str]) -> bool:
    """Does an AND-ed equality connect the new source to an earlier one?"""
    if condition is None:
        return False
    parts = list(condition.flatten()) if isinstance(condition, exp.And) else [condition]
    for part in parts:
        part = part.unnest()
        if isinstance(part, exp.EQ):
            tables = [{c.table.lower() for c in side.find_all(exp.Column)} for side in (part.left, part.right)]
            if not all(tables):
                continue
            if tables == [{""}, {""}]:
                return True   # unqualified on both sides; ambiguity was already checked
            for a, b in (tables, tables[::-1]):
                if new in a and (b & existing or "" in b) or "" in a and new in b:
                    return True
    return False


def _single_row_select(select: exp.Expression) -> bool:
    if not isinstance(select, exp.Select) or select.args.get("group") or select.args.get("having"):
        return False
    return bool(select.expressions) and all(
        any(isinstance(n, exp.AggFunc) and not isinstance(n.parent, exp.Window) and n.find_ancestor(exp.Select) is select
            for n in p.find_all(exp.AggFunc)) for p in select.expressions)


def _single_row(source: exp.Expression) -> bool:
    query = source.this if isinstance(source, exp.Subquery) else None
    if isinstance(source, exp.Table):
        node = source.parent
        while node is not None and query is None:
            with_ = node.args.get("with_") or node.args.get("with")
            for cte in (with_.expressions if with_ else []):
                if cte.alias.lower() == source.name.lower():
                    query = cte.this
            node = node.parent
    if query is None:
        return False
    limit = query.args.get("limit")
    if isinstance(limit, exp.Limit) and isinstance(limit.expression, exp.Literal) and limit.expression.this in ("0", "1"):
        return True
    return _single_row_select(query)
