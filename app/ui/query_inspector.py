"""SQL inspector, result viewer, query debugger, and the Query history page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.schemas.response_schemas import FinalResponse
from app.schemas.sql_schemas import QueryAttempt
from app.ui import charts
from app.utils.helpers import humanize

STATUS = {"answered": ("Answered", "green", ":material/check_circle:"), "clarification": ("Needs detail", "blue", ":material/help:"),
          "unanswerable": ("Not in the data", "gray", ":material/info:"), "blocked": ("Blocked", "red", ":material/block:"),
          "failed": ("Failed", "orange", ":material/error:")}


def to_frame(columns: list[str], rows: list[list]) -> pd.DataFrame:
    """Build a DataFrame, renaming duplicate column names that Streamlit cannot show."""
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


def render_badges(r: FinalResponse) -> None:
    label, color, icon = STATUS[r.status]
    with st.container(horizontal=True, gap="small"):
        st.badge(label, color=color, icon=icon)
        if r.result and r.result.status == "success":
            st.badge(f"{r.result.row_count:,} row{'s' if r.result.row_count != 1 else ''}", color="gray")
            st.badge(f"{r.result.execution_time_ms:,.1f} ms", color="gray")
        if r.retries:
            st.badge(f"{r.retries} repair{'s' if r.retries != 1 else ''}", color="orange", icon=":material/build:")
        if r.usage.model_calls:
            st.badge(f"{r.engine}, {r.total_time_ms / 1000:,.0f} s", color="violet", icon=":material/memory:")
        if r.classification.label == "partially_answerable":
            st.badge("Partial answer", color="orange")


def render_details(r: FinalResponse, key: str) -> None:
    """Tabs under an answer. Every value comes from the stored response of a real run."""
    if not r.attempts:
        return
    ok = r.result is not None and r.result.status == "success"
    df = to_frame(r.result.columns, r.result.rows) if ok else None
    kinds = charts.suggest(df) if ok else []
    names = (["Chart"] if kinds else []) + (["Table"] if ok else []) + ["SQL", "Debugger", "Retrieved context"]
    tabs = dict(zip(names, st.tabs(names)))
    if kinds:
        with tabs["Chart"]:
            kind = st.segmented_control("Chart type", kinds, default=kinds[0], key=f"{key}-kind", label_visibility="collapsed") if len(kinds) > 1 else kinds[0]
            charts.result_chart(df, kind or kinds[0], f"{key}-chart")
    if ok:
        with tabs["Table"]:
            st.dataframe(df, hide_index=True, width="stretch", height=min(420, 38 + 35 * max(1, len(df))),
                         column_config={c: st.column_config.NumberColumn(humanize(c).capitalize(), format="%d" if c.endswith("_id") else "localized") if pd.api.types.is_numeric_dtype(df[c])
                                        else st.column_config.Column(humanize(c).capitalize()) for c in df.columns})
            if r.result.truncated:
                st.warning(f"Only the first {r.result.row_count:,} rows are shown.", icon=":material/content_cut:")
            st.download_button("Download CSV", to_csv(df), "result.csv", "text/csv", key=f"{key}-csv", icon=":material/download:", on_click="ignore")
    with tabs["SQL"]:
        render_sql(r)
    with tabs["Debugger"]:
        render_attempts(r.attempts)
    with tabs["Retrieved context"]:
        render_context(r)


def render_sql(r: FinalResponse) -> None:
    last = r.attempts[-1]
    st.code(r.final_sql or last.sql, language="sql")
    if r.params:
        st.caption("Parameters: " + ", ".join(f"`:{k}` = `{v}`" for k, v in r.params.items()))
    if r.generated:
        st.markdown(r.generated.explanation)
    if r.usage.model_calls:
        st.caption(":material/info: The trained model wrote this SQL. It passed the safety checks, but check that it matches what you meant.")
    v = last.validation
    cols = st.columns(4)
    cols[0].metric("Validation", "Passed" if v.is_valid else "Rejected")
    cols[1].metric("Execution", (r.result.status if r.result else "not run").capitalize())
    cols[2].metric("Query time", f"{r.result.execution_time_ms:,.1f} ms" if r.result and r.result.status == "success" else "-")
    cols[3].metric("Rows", f"{r.result.row_count:,}" if r.result and r.result.status == "success" else "-")
    for w in v.warnings:
        st.caption(f":material/info: {w}")


def render_attempts(attempts: list[QueryAttempt]) -> None:
    for a in attempts:
        title = "Original SQL" if a.attempt == 1 else f"Repair {a.attempt - 1}"
        outcome = "succeeded" if a.error is None else a.error.category.replace("_", " ")
        with st.expander(f"{title}: {outcome}", expanded=len(attempts) > 1 or a.error is not None,
                         icon=":material/check_circle:" if a.error is None else ":material/error:"):
            if a.repair_note:
                st.caption(a.repair_note)
            st.code(a.sql, language="sql")
            if a.error:
                st.error(f"{a.error.message}", icon=":material/error:")
                st.caption(f"Raised by the {a.error.source}. " + ("This kind of error can be repaired." if a.error.recoverable else "This kind of error is never retried."))
            checks = {"One read-only statement": a.validation.is_read_only, "Authorised tables and columns": a.validation.tables_allowed,
                      "Bounded row count": a.validation.has_limit, "Approved to run": a.validation.is_valid}
            st.markdown("  \n".join(f"{':green[:material/check:]' if ok else ':red[:material/close:]'} {name}" for name, ok in checks.items()))


def render_context(r: FinalResponse) -> None:
    c = r.context
    if c is None:
        st.caption("No context was retrieved for this question.")
        return
    if c.fallback_used:
        st.warning(c.fallback_reason, icon=":material/warning:")
    st.caption(f"Embeddings: {c.embedding_backend}. Only this part of the schema was used as context.")
    st.dataframe(pd.DataFrame([{"Table": t.table, "Similarity": c.table_scores.get(t.table) or None,
                                "Why": "matched the question" if c.table_scores.get(t.table) else "full-schema fallback" if c.fallback_used else "needed to join the others",
                                "Columns": ", ".join(x.name for x in t.columns)} for t in c.tables]), hide_index=True, width="stretch")
    for t in c.terms:
        st.markdown(f"**{t.metadata['term'].capitalize()}** ({t.score:.2f}): {t.metadata['definition']}")
    if c.examples:
        st.markdown("**Similar example queries**")
        for e in c.examples:
            with st.expander(f"{e.question} ({e.score:.2f})"):
                st.code(e.sql, language="sql")


def page(service) -> None:
    st.title("Query history")
    history, lab = st.tabs(["History", "SQL lab"])
    with history:
        logs = service.store.query_logs(1000)
        if not logs:
            st.info("No questions yet. Ask one in Chat and it will appear here.")
        else:
            left, right = st.columns([3, 1])
            search = left.text_input("Search", placeholder="Search questions or SQL", label_visibility="collapsed")
            status = right.selectbox("Status", ["All", *STATUS], format_func=lambda s: s if s == "All" else STATUS[s][0], label_visibility="collapsed")
            shown = [q for q in logs if (status == "All" or q["status"] == status) and search.lower() in f"{q['question']} {q['sql'] or ''}".lower()]
            st.caption(f"{len(shown):,} of {len(logs):,} questions")
            picked = st.dataframe(pd.DataFrame([{"Time (UTC)": q["created_at"], "Question": q["question"], "Status": STATUS[q["status"]][0], "Rows": q["row_count"],
                                                 "Query time (ms)": q["db_time_ms"], "Repairs": q["retries"], "Engine": q["engine"]} for q in shown]),
                                  hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", height=380)
            if shown and (rows := picked.selection.rows) and rows[0] < len(shown):
                q = shown[rows[0]]
                st.subheader(q["question"], anchor=False)
                if q["sql"]:
                    st.code(q["sql"], language="sql")
                if q["error"]:
                    st.error(q["error"])
                if not q["sql"]:
                    st.caption("No SQL was generated for this question.")
    with lab:
        st.markdown("Run your own SQL through the same validator, read-only executor and repair loop that generated queries use. "
                    "Try a misspelt column to see a repair, or a `DELETE` to see it blocked.")
        sql = st.text_area("SQL", "SELECT product_nme, price FROM products ORDER BY price DESC LIMIT 5", height=140)
        if st.button("Validate and run", type="primary", icon=":material/play_arrow:"):
            with st.spinner("Checking and running"):
                st.session_state.lab = service.run_sql(sql)
        if attempts := st.session_state.get("lab"):
            last = attempts[-1]
            if last.error is None:
                st.success(f"{last.execution.row_count:,} rows in {last.execution.execution_time_ms:,.1f} ms", icon=":material/check_circle:")
                st.dataframe(to_frame(last.execution.columns, last.execution.rows), hide_index=True, width="stretch")
            render_attempts(attempts)
