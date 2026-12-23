"""Usage monitoring and evaluation. Shows collected measurements only."""
from __future__ import annotations

from collections import Counter

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.services.evaluation_engine import EvaluationEngine, load_questions, load_reports, write_report
from app.ui import charts
from app.ui.query_inspector import STATUS
from app.utils.metrics import usage_metrics

DATASET_NAMES = {"main": "Main benchmark", "holdout": "Holdout questions", "paraphrase": "Reworded questions", "blind": "Blind questions"}


def _show(value, suffix: str = "", digits: int | None = None) -> str:
    return "No data" if value is None else f"{value:,.{digits}f}{suffix}" if digits is not None else f"{value:,}{suffix}"


def page(service) -> None:
    if service.settings.public_demo:        # usage would show other visitors' questions
        st.title("Evaluation", anchor=False)
        _evaluation(service)
        return
    st.title("Evaluation and monitoring", anchor=False)
    usage, evaluation = st.tabs(["Usage", "Evaluation"])
    with usage:
        _usage(service)
    with evaluation:
        _evaluation(service)


def _usage(service) -> None:
    logs, events = service.store.query_logs(), service.store.security_events()
    if not logs:
        st.info("Nothing has been measured yet. Ask a question in Chat to start collecting data.")
        return
    m = usage_metrics(logs)
    first = st.columns(5)
    first[0].metric("Questions", _show(m["total"]))
    first[1].metric("Answered", _show(m["successful"]))
    first[2].metric("Failed", _show(m["failed"]))
    first[3].metric("Not in the data", _show(m["unsupported"]))
    first[4].metric("Unsafe requests blocked", _show(service.store.count_security_events()))
    second = st.columns(5)
    second[0].metric("Valid SQL", _show(m["valid_sql_pct"], "%"))
    second[1].metric("Average query time", _show(m["average_db_ms"], " ms"))
    second[2].metric("Average repairs", _show(m["average_retries"]))
    second[3].metric("Used the trained model", _show(m["model_answers"]))
    second[4].metric("Average time to answer", _show(m["average_answer_s"], " s"))

    left, right = st.columns(2)
    with left:
        st.subheader("Outcomes", anchor=False)
        counts = Counter(q["status"] for q in logs)
        order = [s for s in STATUS if counts[s]]
        charts.hbar([STATUS[s][0] for s in order], [counts[s] for s in order], "Questions", "outcomes", ",d")
    with right:
        st.subheader("Repairs per query", anchor=False)
        retries = Counter(q["retries"] for q in logs if q["generated_sql"])
        if retries:
            charts.hbar([f"{n} repair{'s' if n != 1 else ''}" for n in sorted(retries)], [retries[n] for n in sorted(retries)], "Queries", "retries", ",d")
        else:
            st.caption("No SQL has been generated yet.")

    st.subheader("Query time", anchor=False)
    timed = [q for q in reversed(logs) if q["db_time_ms"] is not None and q["status"] == "answered"][-100:]
    if timed:
        fig = go.Figure(go.Scatter(x=list(range(1, len(timed) + 1)), y=[q["db_time_ms"] for q in timed], mode="lines+markers", line=dict(width=2, color=charts.palette()[0]),
                                   marker=dict(size=8), text=[q["question"][:70] for q in timed], hovertemplate="%{text}<br>%{y:.1f} ms<extra></extra>"))
        fig.update_xaxes(title="Most recent queries, oldest first", showgrid=False)
        fig.update_yaxes(title="Milliseconds", rangemode="tozero")
        charts.show(fig, 260, "latency")

    st.subheader("Blocked requests", anchor=False)
    if events:
        days = Counter(f"{e['created_at']:%Y-%m-%d}" for e in events)
        if len(days) > 1:
            fig = go.Figure(go.Bar(x=sorted(days), y=[days[d] for d in sorted(days)], marker_color=charts.palette()[0], hovertemplate="%{x}<br>%{y} blocked<extra></extra>"))
            fig.update_xaxes(type="category", showgrid=False)
            fig.update_yaxes(title="Blocked", tickformat=",d")
            charts.show(fig, 220, "blocked")
        st.dataframe(pd.DataFrame([{"Time (UTC)": e["created_at"], "Stopped by": "Request check" if e["source"] == "request" else "SQL validator", "Request": e["question"],
                                    "SQL": e["sql"], "Reason": e["reason"]} for e in events]), hide_index=True, width="stretch")
    else:
        st.caption("Nothing has been blocked.")


def _evaluation(service) -> None:
    pick, run = st.columns([3, 1], vertical_alignment="bottom")
    dataset = pick.selectbox("Question set", list(DATASET_NAMES), format_func=DATASET_NAMES.get)
    total = len(load_questions(dataset))
    public = service.settings.public_demo
    if service.model and not public:
        st.caption(f"{total} questions. The trained model can take several minutes on a computer without a GPU.")
    if not public and run.button("Run evaluation", type="primary", width="stretch", icon=":material/play_arrow:"):
        bar = st.progress(0.0, "Starting")
        report = EvaluationEngine(service).run(dataset, progress=lambda i, n, q: bar.progress(i / n, f"{i + 1} of {n}: {q}"))
        write_report(report)
        bar.empty()
    runs = [r for r in (load_reports() if public else service.store.evaluations()) if r.dataset == dataset]
    if not runs:
        st.info("This question set has not been run yet. Results will appear here after a run.")
        return
    chosen = st.selectbox("Run", runs, format_func=lambda r: f"{r.created_at:%Y-%m-%d %H:%M} UTC, {r.engine}, {r.dialect}") if len(runs) > 1 else runs[0]
    m = chosen.metrics
    st.caption({"main": "The built-in rules were developed against these questions, so this shows correctness, not how new wording is handled.",
                "holdout": "Used during development. See the blind questions for an unbiased score.",
                "paraphrase": "Used during development. See the blind questions for an unbiased score.",
                "blind": "Written and frozen before the trained model was used. The first runs are kept in evaluation/results."}[dataset])
    row = st.columns(5)
    row[0].metric("Execution accuracy", _show(m["execution_accuracy_pct"], "%"), help="Generated SQL returned the same rows as the reference SQL")
    row[1].metric("Result accuracy", _show(m["result_accuracy_pct"], "%"), help="Average row-level F1, giving credit for partly correct results")
    row[2].metric("Valid SQL", _show(m["valid_sql_pct"], "%"))
    row[3].metric("Answerability", _show(m["answerability_accuracy_pct"], "%"), help="Correctly decided whether each question can be answered")
    row[4].metric("Wrong answers", _show(m["wrong_answers"]), help="Answered with incorrect data. Declining to answer is counted separately")
    row = st.columns(5)
    row[0].metric("Declined", _show(m["declined_answerable"]), help="Answerable questions the system asked about or refused")
    row[1].metric("Average repairs", _show(m["average_retries"]))
    row[2].metric("Average query time", _show(m["average_db_time_ms"], " ms"))
    row[3].metric("Unsafe SQL blocked", f"{m['unsafe_sql']['blocked']} of {m['unsafe_sql']['tested']}")
    row[4].metric("Average time to answer", _show(m.get("average_answer_seconds"), " s"))
    left, right = st.columns(2)
    with left:
        st.subheader("Accuracy by difficulty", anchor=False)
        data = {k: v for k, v in m["accuracy_by_difficulty"].items() if v is not None}
        charts.hbar([k.capitalize() for k in data], list(data.values()), "Execution accuracy (%)", "difficulty", ".0f")
    with right:
        st.subheader("Questions by category", anchor=False)
        data = Counter(r.category for r in chosen.records)
        charts.hbar([k.replace("_", " ").capitalize() for k in data], list(data.values()), "Questions", "categories", ",d")
    st.subheader("Every question", anchor=False)
    st.dataframe(pd.DataFrame([{
        "ID": r.question_id, "Question": r.question, "Result": "Pass" if r.answerability_correct and r.execution_match is not False else "Fail",
        "Why": r.mismatch_reason or ("" if r.answerability_correct else f"expected {r.expected_answerability}, got {r.predicted_answerability}"),
        "Difficulty": r.difficulty, "Repairs": r.retries, "Seconds": round(r.total_time_ms / 1000, 1), "Answered by": r.engine, "SQL": r.generated_sql} for r in chosen.records]), hide_index=True, width="stretch")
    st.download_button("Download JSON report", chosen.model_dump_json(indent=2), f"{chosen.run_id}.json", "application/json", icon=":material/download:", on_click="ignore")
