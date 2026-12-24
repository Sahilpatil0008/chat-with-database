"""Conversation history and the context used to resolve follow-up questions."""
from __future__ import annotations

from typing import Any

from app.schemas.response_schemas import FinalResponse
from app.services.state_store import StateStore

HISTORY_TURNS, HISTORY_ROWS = 4, 10


class ConversationManager:
    def __init__(self, store: StateStore):
        self.store = store

    def ensure(self, conversation_id: str | None, question: str) -> str:
        if conversation_id and self.store.conversation_exists(conversation_id):
            return conversation_id
        return self.store.create_conversation(question)

    def context(self, conversation_id: str | None) -> tuple[dict[str, Any], list[dict]]:
        """Structured state for the built-in rules and recent turns for the trained model.

        Previous SQL is only ever a hint: whatever is generated next goes through full validation."""
        if not conversation_id:
            return {}, []
        answered = [t for t in self.store.turns(conversation_id) if t.status == "answered" and t.result]
        history = [{"question": t.resolved_question or t.question, "sql": t.final_sql, "params": t.params, "columns": t.result.columns,
                    "first_rows": t.result.rows[:HISTORY_ROWS], "row_count": t.result.row_count} for t in answered[-HISTORY_TURNS:]]
        return (answered[-1].state if answered else {}), history

    def record(self, conversation_id: str, response: FinalResponse) -> None:
        self.store.add_turn(conversation_id, response)
