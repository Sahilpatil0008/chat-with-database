"""Explain query results in plain English. The text is built only from the returned rows, so it cannot invent numbers."""
from __future__ import annotations

import re
from typing import Any

from app.schemas.response_schemas import RetrievedContext
from app.schemas.sql_schemas import ExecutionResult, GeneratedSQL
from app.utils.helpers import format_value, humanize

_MONEY = re.compile(r"revenue|amount|price|cost|sales|spen[dt]|profit|value|total_spent|collected", re.I)
_NOT_MONEY = re.compile(r"pct|percent|growth|count|quantity|units|rating|_id$", re.I)


class ResultExplainer:
    """Deterministic explanation built directly from the returned rows."""

    def __init__(self, currency: str = "₹"):
        self.currency = currency

    def explain(self, question: str, generated: GeneratedSQL, result: ExecutionResult, context: RetrievedContext | None = None) -> str:
        rows, cols = result.rows, result.columns
        if not rows or (len(rows) == 1 and all(v is None for v in rows[0])):
            return "No matching records were found for this question." + self._notes(generated)
        if len(rows) == 1 and len(cols) == 1:
            text = f"The {humanize(cols[0])} is **{self._fmt(cols[0], rows[0][0])}**."
        else:
            measured = generated.expected_result_type != "table" or len(cols) <= 3
            text = (self._ranking(cols, rows, result) if measured else None) or self._records(cols, rows, result)
        if result.truncated:
            text += f" The result was cut off at the {len(rows):,}-row limit, so more rows may exist."
        return text + self._notes(generated)

    def _ranking(self, cols: list[str], rows: list[list], result: ExecutionResult) -> str | None:
        """A label column followed by one main measure."""
        label = next((i for i, c in enumerate(cols) if not c.endswith("_id") and any(isinstance(r[i], str) for r in rows)), None)
        numeric = [i for i, c in enumerate(cols) if not c.endswith("_id") and i != label
                   and all(isinstance(r[i], (int, float)) or r[i] is None for r in rows) and any(r[i] is not None for r in rows)]
        if label is None or not numeric or sum(isinstance(rows[0][i], str) for i in range(len(cols))) > 2:
            return None
        labels = [i for i, c in enumerate(cols) if i < numeric[0] and not c.endswith("_id")]
        m, name = numeric[0], humanize(cols[numeric[0]])

        def show(r):
            return f"**{' / '.join(str(r[i]) for i in labels)}** ({self._fmt(cols[m], r[m])})"
        known = [r for r in rows if r[m] is not None]
        if len(rows) == 1:
            others = "".join(f" {humanize(cols[i]).capitalize()}: {self._fmt(cols[i], rows[0][i])}." for i in numeric[1:])
            return f"**{' / '.join(str(rows[0][i]) for i in labels)}**, with {name} of {self._fmt(cols[m], rows[0][m])}.{others}"
        growth = next((i for i in numeric if cols[i] == "growth_pct"), None)
        high, low = max(known, key=lambda r: r[m]), min(known, key=lambda r: r[m])
        if cols[label] in ("month", "quarter", "year", "day", "order_date") or re.fullmatch(r"\d{4}(-\d{2}|-Q\d)?", str(rows[0][label])):
            text = f"Across {len(rows)} periods, {name} was highest in {show(high)} and lowest in {show(low)}."
            if growth is not None and rows[-1][growth] is not None:
                change = rows[-1][growth]
                text += f" The latest period, {rows[-1][label]}, {'rose' if change >= 0 else 'fell'} {abs(change):,.2f}% from the one before."
            return text
        values = [r[m] for r in known]
        ordered = values == sorted(values, reverse=True) or values == sorted(values)
        if not ordered:
            return f"{len(rows)} rows. Highest {name}: {show(high)}. Lowest: {show(low)}."
        lead = "the highest" if values[0] >= values[-1] else "the lowest"
        text = f"{show(rows[0])} has {lead} {name}" + (f", followed by {' and '.join(show(r) for r in rows[1:3])}" if len(rows) > 1 else "") + "."
        tied = [r for r in rows[1:] if r[m] == rows[0][m]]
        if tied:
            text = f"{len(tied) + 1} entries tie for {lead} {name}: {', '.join(show(r) for r in [rows[0], *tied[:4]])}."
        return text + (f" The result has {len(rows):,} rows." if len(rows) > 3 else "")

    def _records(self, cols: list[str], rows: list[list], result: ExecutionResult) -> str:
        named = next((i for i, c in enumerate(cols) if c.endswith("_name") and c not in ("first_name", "last_name")), None)
        if "first_name" in cols and "last_name" in cols:
            a, b = cols.index("first_name"), cols.index("last_name")
            names = [f"{r[a]} {r[b]}" for r in rows]
        elif cols[0].endswith("_id"):
            names = [f"{humanize(cols[0])[:-3]} {r[0]}" for r in rows]
        else:
            names = [str(r[named if named is not None else 0]) for r in rows]
        if len(rows) == 1:
            return f"One record matches: **{names[0]}** (" + ", ".join(f"{humanize(c)}: {self._fmt(c, v)}" for c, v in list(zip(cols, rows[0]))[:6]) + ")."
        if "category_name" in cols and "product_name" in cols and len(cols) == 2 and len(rows) <= 12:
            p, c = cols.index("product_name"), cols.index("category_name")
            return "; ".join(f"**{r[p]}** belongs to {r[c]}" for r in rows) + "."
        listed = ", ".join(dict.fromkeys(names[:5]))
        return f"**{len(rows):,}** records match" + (f", starting with {listed}." if len(rows) > 5 else f": {listed}.")

    def _fmt(self, column: str, value: Any) -> str:
        text = format_value(value, self.currency if _MONEY.search(column) and not _NOT_MONEY.search(column) else "")
        return text + "%" if re.search(r"pct|percent|^(average_)?discount$", column) and value is not None else text

    @staticmethod
    def _notes(generated: GeneratedSQL) -> str:
        return "\n\n" + " ".join(f"_{a}_" for a in generated.assumptions) if generated.assumptions else ""
