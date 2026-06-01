"""Builds and compiles the NewsGenie LangGraph workflow.

Flow:
    classify -> (news | web_search | general_chat)
    news     -> synthesize, OR fall back to web_search when empty/failed
    web_search -> synthesize
    general_chat -> END
    synthesize -> END

A MemorySaver checkpointer is attached so conversation context persists across
turns when invoked with a stable thread_id.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from graph.nodes import (
    classify_query,
    fetch_news,
    general_chat,
    synthesize,
    web_search,
)
from graph.state import AgentState


def _route_from_classifier(state: AgentState) -> str:
    """Pick the first node based on the classifier label."""
    route = state.get("route", "general")
    if route == "news":
        return "fetch_news"
    if route == "chitchat":
        return "general_chat"
    return "web_search"


def _route_after_news(state: AgentState) -> str:
    """If news came back empty/failed, fall back to web search."""
    if state.get("news"):
        return "synthesize"
    return "fallback_search"


def _fallback_search(state: AgentState) -> dict:
    """Web-search fallback that also records that a fallback occurred."""
    update = web_search(state)
    update["used_fallback"] = True
    return update


def build_graph():
    """Construct and compile the workflow graph with an in-memory checkpointer."""
    builder = StateGraph(AgentState)

    builder.add_node("classify", classify_query)
    builder.add_node("fetch_news", fetch_news)
    builder.add_node("web_search", web_search)
    builder.add_node("fallback_search", _fallback_search)
    builder.add_node("general_chat", general_chat)
    builder.add_node("synthesize", synthesize)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        _route_from_classifier,
        {
            "fetch_news": "fetch_news",
            "web_search": "web_search",
            "general_chat": "general_chat",
        },
    )
    builder.add_conditional_edges(
        "fetch_news",
        _route_after_news,
        {
            "synthesize": "synthesize",
            "fallback_search": "fallback_search",
        },
    )
    builder.add_edge("web_search", "synthesize")
    builder.add_edge("fallback_search", "synthesize")
    builder.add_edge("general_chat", END)
    builder.add_edge("synthesize", END)

    return builder.compile(checkpointer=MemorySaver())


def run_turn(graph, query: str, category: str, thread_id: str) -> dict:
    """Execute one conversation turn and return a normalized result dict.

    Returns: {"answer": str, "route": str, "sources": list, "news": list,
              "used_fallback": bool, "error": str}
    """
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {
        "query": query,
        "category": category,
        "messages": [HumanMessage(content=query)],
        "used_fallback": False,
    }

    try:
        final = graph.invoke(inputs, config=config)
    except Exception as exc:
        return {
            "answer": (
                "Something went wrong while processing your request. "
                "Please try again."
            ),
            "route": "error",
            "sources": [],
            "news": [],
            "used_fallback": False,
            "error": f"Workflow error: {exc}",
        }

    answer = final.get("answer", "I wasn't able to produce a response.")

    # Append the assistant turn to the persisted message history so future
    # turns retain context.
    try:
        graph.update_state(
            config, {"messages": [AIMessage(content=answer)]}
        )
    except Exception:
        pass

    return {
        "answer": answer,
        "route": final.get("route", "general"),
        "sources": final.get("sources", []),
        "news": final.get("news", []),
        "used_fallback": final.get("used_fallback", False),
        "error": final.get("error", ""),
    }
