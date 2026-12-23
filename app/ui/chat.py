"""Chat page: ask, answer, inspect."""
from __future__ import annotations

import streamlit as st

from app.schemas.response_schemas import FinalResponse
from app.ui.query_inspector import render_badges, render_details

SUGGESTIONS = [
    ("Which 5 products generated the highest revenue?", ":material/trophy:"),
    ("Show monthly revenue growth", ":material/trending_up:"),
    ("What were our total sales last month?", ":material/payments:"),
    ("Compare revenue across regions", ":material/map:"),
    ("Which products have never been ordered?", ":material/inventory_2:"),
    ("Identify customers who have not purchased in the last 90 days", ":material/person_off:"),
]


def _text(value: str) -> str:
    return value.replace("$", "\\$")  # Streamlit would read $...$ as LaTeX


def _turn(r: FinalResponse, key: str) -> None:
    with st.chat_message("user"):
        st.text(r.question)
    with st.chat_message("assistant"):
        if r.resolved_question:
            st.caption(f"Using the earlier answer, understood as: {_text(r.resolved_question)}")
        st.markdown(_text(r.answer))
        render_badges(r)
        render_details(r, key)


def page(service) -> None:
    cid = st.session_state.get("cid")
    turns = service.store.turns(cid) if cid else []
    pending = st.chat_input("Ask a question about sales, orders, customers, products, payments or reviews", max_chars=1000)
    if not turns and not pending:
        snapshot = service.snapshot()
        st.title("Chat with your database", anchor=False)
        st.markdown(f"Ask in plain English. Each answer comes from a real, read-only query on **{len(snapshot.tables)} tables** and "
                    f"**{sum(t.row_count for t in snapshot.tables):,} rows**, and you can inspect the SQL behind it.")
        columns = st.columns(2)
        for i, (question, icon) in enumerate(SUGGESTIONS):
            if columns[i % 2].button(question, icon=icon, width="stretch", key=f"suggest-{i}"):
                pending = question
        st.caption(f"Relative dates such as \"last month\" are counted from {snapshot.reference_date}, the latest order in the data.")
        if service.settings.public_demo:
            st.caption("This is a shared demo with made-up data. Questions are stored on the server, so do not type anything private.")
    for i, turn in enumerate(turns):
        _turn(turn, f"{cid}-{i}")
    if pending and pending.strip():
        st.session_state.cid = cid = service.conversations.ensure(cid, pending)
        st.query_params["c"] = cid
        st.session_state.setdefault("mine", set()).add(cid)
        with st.chat_message("user"):
            st.text(pending)
        with st.chat_message("assistant"), st.spinner("Finding the data, writing SQL and checking it. Unusual questions go to the trained model and can take a minute."):
            service.ask(pending, cid)
        st.rerun()
