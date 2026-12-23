"""Database explorer: live schema, relationships and safe samples."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui.query_inspector import to_frame


def _diagram(snapshot) -> str:
    dark = st.context.theme.type == "dark"
    ink, fill, line = ("#efefef", "#242424", "#9c9c9c") if dark else ("#191919", "#f5f6f8", "#666666")
    out = [f'digraph {{ rankdir=LR; bgcolor="transparent"; node [shape=box style="rounded,filled" fontname="sans-serif" fontsize=11 fontcolor="{ink}" fillcolor="{fill}" color="{line}"]; '
           f'edge [color="{line}" fontcolor="{line}" fontname="sans-serif" fontsize=9];']
    out += [f'"{t.table}" [label="{t.table}\\n{t.row_count:,} rows"];' for t in snapshot.tables]
    out += [f'"{r.from_table}" -> "{r.to_table}" [label="{r.from_column}"];' for r in snapshot.relationships]
    return "\n".join(out) + "}"


def page(service) -> None:
    head, action = st.columns([4, 1], vertical_alignment="bottom")
    head.title("Database explorer", anchor=False)
    if action.button("Refresh schema", icon=":material/refresh:", width="stretch"):
        with st.spinner("Reading the database structure"):
            changed = service.refresh_schema()
        st.toast("The structure changed and was re-indexed." if changed else "The structure has not changed.")
    snapshot = service.snapshot()
    st.caption(f"{'PostgreSQL' if snapshot.dialect == 'postgres' else 'SQLite'}, {len(snapshot.tables)} tables, last read {snapshot.refreshed_at:%Y-%m-%d %H:%M} UTC")

    with st.expander("Relationships", expanded=True, icon=":material/account_tree:"):
        st.graphviz_chart(_diagram(snapshot), width="stretch")

    search = st.text_input("Search tables and columns", placeholder="Search tables, columns or descriptions").lower()
    matches = [t for t in snapshot.tables if search in f"{t.table} {t.description} {' '.join(c.name + ' ' + c.description for c in t.columns)}".lower()]
    if not matches:
        st.info("No table or column matches that search.")
        return
    name = st.segmented_control("Table", [t.table for t in matches], default=matches[0].table, label_visibility="collapsed") or matches[0].table
    table = snapshot.table(name)
    st.subheader(table.table, anchor=False)
    st.markdown(table.description)
    a, b, c = st.columns(3)
    a.metric("Rows", f"{table.row_count:,}")
    b.metric("Columns", len(table.columns))
    c.metric("Indexes", len(table.indexes))

    columns, sample, links = st.tabs(["Columns", "Sample rows", "Keys and indexes"])
    with columns:
        st.dataframe(pd.DataFrame([{
            "Column": x.name, "Type": x.type, "Key": "Primary" if x.primary_key else f"→ {x.references}" if x.references else "", "Nullable": x.nullable,
            "Description": x.description + (" Restricted: never queried." if x.restricted else ""),
            "Sample values": ", ".join(str(v) for v in x.sample_values)[:80]} for x in table.columns]),
            hide_index=True, width="stretch", column_config={"Description": st.column_config.TextColumn(width="large")})
    with sample:
        cols, rows = service.discovery.sample_rows(name)
        st.dataframe(to_frame(cols, rows), hide_index=True, width="stretch")
        hidden = [x.name for x in table.columns if x.restricted]
        if hidden:
            st.caption(f"Hidden because it is restricted: {', '.join(hidden)}")
    with links:
        for r in snapshot.relationships:
            if name in (r.from_table, r.to_table):
                st.markdown(f"`{r.from_table}.{r.from_column}` → `{r.to_table}.{r.to_column}` (many to one)")
        for i in table.indexes:
            st.markdown(f"Index `{i.name}` on {', '.join(f'`{x}`' for x in i.columns)}{' (unique)' if i.unique else ''}")
