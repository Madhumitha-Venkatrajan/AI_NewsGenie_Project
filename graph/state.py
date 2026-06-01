"""Shared state definition for the NewsGenie LangGraph workflow."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages

Route = Literal["news", "general", "chitchat"]


class AgentState(TypedDict, total=False):
    """State threaded through every node in the graph.

    `messages` uses LangGraph's `add_messages` reducer so conversation history
    accumulates across turns when a checkpointer is attached.
    """

    # Conversation history (accumulated via reducer).
    messages: Annotated[list, add_messages]

    # Current turn inputs.
    query: str
    category: str

    # Routing decision from the classifier.
    route: Route

    # Tool outputs.
    news: list[dict]
    sources: list[dict]
    used_fallback: bool

    # Final answer + any non-fatal error surfaced to the UI.
    answer: str
    error: str
