"""Chart selection and drawing. Knows nothing about the web framework, so every interface can use it."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from app.utils.helpers import humanize

LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
TIME = {"month", "quarter", "year", "day"}
MAX_SERIES, MAX_BARS, MAX_SLICES = 6, 20, 6


def style(fig: go.Figure, dark: bool = False, height: int = 340) -> go.Figure:
    grid = "#383838" if dark else "#e6e6e6"
    ink = "#9c9c9c" if dark else "#666666"
    fig.update_layout(height=height, margin=dict(l=8, r=24, t=16, b=8), barcornerradius=4, hoverlabel=dict(font_size=13),
                      legend=dict(orientation="h", y=1.08, x=0, title=None), font=dict(size=13))
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, tickfont_color=ink, title_font_color=ink, automargin=True)
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, tickfont_color=ink, title_font_color=ink, automargin=True)
    return fig


def suggest(df: pd.DataFrame) -> list[str]:
    """Chart types that suit this result, best first. An empty list means a table is the right view."""
    measure, time, labels = roles(df)
    if measure is None or len(df) < 2:
        return []
    if time:
        return ["Line", "Bar"]
    if not labels or len(df) > 200:
        return []
    kinds = ["Bar"]
    if len(labels) == 1 and df[measure].min() >= 0 and len(df) > 1 and additive(measure):
        kinds.append("Pie")
    return kinds


def additive(measure: str) -> bool:
    return not any(w in measure for w in ("average", "avg", "pct", "margin", "rating", "price"))


def roles(df: pd.DataFrame) -> tuple[str | None, str | None, list[str]]:
    """Find the measure, the time axis and the label columns of a result."""
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not c.endswith("_id") and c not in TIME and df[c].notna().any()]
    time = next((c for c in df.columns if c in TIME), None)
    labels = [c for c in df.columns if c not in numeric and c != time and not c.endswith("_id") and df[c].map(lambda v: isinstance(v, str)).all()]
    if len(labels) > 1 or len(numeric) > 3:
        return None, None, []     # a list of records, not a measure by category
    return (numeric[0] if numeric else None), time, labels


def result_figure(df: pd.DataFrame, kind: str, dark: bool = False) -> tuple[go.Figure, str]:
    """The chart, and a note when it does not show every row."""
    note = ""
    measure, time, labels = roles(df)
    colors, title = DARK if dark else LIGHT, humanize(measure).capitalize()
    if kind == "Line" and time:
        fig = go.Figure()
        if labels:
            totals = df.groupby(labels[0])[measure].sum().sort_values(ascending=False)
            for i, name in enumerate(totals.index[:MAX_SERIES]):
                part = df[df[labels[0]] == name].sort_values(time)
                fig.add_scatter(x=part[time], y=part[measure], name=str(name), mode="lines", line=dict(width=2, color=colors[i]))
            if len(totals) > MAX_SERIES:
                note = (f"The chart shows the {MAX_SERIES} largest of {len(totals)}. The table has all of them.")
        else:
            part = df.sort_values(time)
            fig.add_scatter(x=part[time], y=part[measure], mode="lines+markers", line=dict(width=2, color=colors[0]), marker=dict(size=8), name=title,
                            hovertemplate="%{x}<br>%{y:,.2f}<extra></extra>")
        fig.update_layout(hovermode="x unified" if labels else "closest")
        fig.update_xaxes(type="category", showgrid=False)
        fig.update_yaxes(title=title, rangemode="tozero")
        return style(fig, dark), note
    label = labels[0] if labels else time
    data = df[[label, measure]].dropna()
    if labels and time:
        data = data.groupby(label, as_index=False)[measure].sum()
    if kind == "Pie":
        data = data.sort_values(measure, ascending=False)
        if len(data) > MAX_SLICES:
            rest = pd.DataFrame({label: ["Other"], measure: [data[measure][MAX_SLICES - 1:].sum()]})
            data = pd.concat([data[: MAX_SLICES - 1], rest])
        fig = go.Figure(go.Pie(labels=data[label], values=data[measure], hole=.55, sort=False, textinfo="percent",
                               marker=dict(colors=colors[: len(data)], line=dict(color="#191919" if dark else "#ffffff", width=2)),
                               hovertemplate="%{label}<br>%{value:,.2f} (%{percent})<extra></extra>"))
        return style(fig, dark), note
    if time and not labels:
        fig = go.Figure(go.Bar(x=data[label], y=data[measure], marker_color=colors[0], hovertemplate="%{x}<br>%{y:,.2f}<extra></extra>"))
        fig.update_xaxes(type="category", showgrid=False)
        fig.update_yaxes(title=title)
        return style(fig, dark), note
    if len(data) > MAX_BARS:
        note = (f"The chart shows the first {MAX_BARS} of {len(data)} rows. The table has all of them.")
        data = data[:MAX_BARS]
    return hbar(data[label], data[measure], title, color=colors[0], dark=dark), note


def hbar(names, values, title: str, fmt: str = ",.2~f", color: str = LIGHT[0], dark: bool = False) -> go.Figure:
    fig = go.Figure(go.Bar(x=list(values), y=[str(n) for n in names], orientation="h", marker_color=color, texttemplate="%{x:" + fmt + "}",
                           textposition="outside", cliponaxis=False, hovertemplate="%{y}<br>%{x:" + fmt + "}<extra></extra>", width=.6))
    top = max([v for v in values if v is not None] or [1])
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
    fig.update_xaxes(title=title, range=[min(0, min(values)), top * 1.18 or 1])
    return style(fig, dark, max(140, 60 + 34 * len(list(names))))
