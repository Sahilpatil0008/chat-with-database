"""Show charts in Streamlit, in the viewer's light or dark theme."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.utils import figures
from app.utils.figures import suggest  # noqa: F401  (used by the pages)


def is_dark() -> bool:
    return st.context.theme.type == "dark"


def palette() -> list[str]:
    return figures.DARK if is_dark() else figures.LIGHT


def show(fig: go.Figure, height: int = 340, key: str | None = None) -> None:
    _plot(figures.style(fig, is_dark(), height), key)


def _plot(fig: go.Figure, key: str | None) -> None:
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def result_chart(df: pd.DataFrame, kind: str, key: str) -> None:
    fig, note = figures.result_figure(df, kind, is_dark())
    if note:
        st.caption(note)
    _plot(fig, key)


def hbar(names, values, title: str, key: str, fmt: str = ",.2~f") -> None:
    _plot(figures.hbar(names, values, title, fmt, palette()[0], is_dark()), key)
