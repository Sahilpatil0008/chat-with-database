"""Small shared helpers."""
from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Callable

import pandas as pd

_QUOTED = re.compile(r"('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\")")


def jsonable(value: Any) -> Any:
    """Convert a database value into a JSON-safe Python value."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() and value.as_tuple().exponent >= 0 else float(value)
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def map_sql(sql: str, code: Callable[[str], str] = lambda s: s, quoted: Callable[[str], str] = lambda s: s) -> str:
    """Apply one function outside quoted literals/identifiers and another inside them."""
    return "".join(quoted(p) if i % 2 else code(p) for i, p in enumerate(_QUOTED.split(sql)))


def format_value(value: Any, money: str = "") -> str:
    if value is None:
        return "no value"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return f"{money}{value:,}"
    if isinstance(value, float):
        return f"{money}{value:,.2f}"
    return str(value)


def humanize(name: str) -> str:
    return name.replace("_", " ").strip()


def to_frame(columns: list[str], rows: list[list]) -> pd.DataFrame:
    """Build a DataFrame, renaming duplicate column names that tables cannot show."""
    seen: dict[str, int] = {}
    names = []
    for c in columns:
        seen[c] = seen.get(c, 0) + 1
        names.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
    return pd.DataFrame(rows, columns=names)


def to_csv(df: pd.DataFrame) -> bytes:
    """CSV for spreadsheets. Text that a spreadsheet would run as a formula is neutralised."""
    safe = df.map(lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" else v)
    return safe.to_csv(index=False).encode("utf-8-sig")
