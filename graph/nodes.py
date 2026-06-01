"""LangGraph node implementations for NewsGenie.

Each node takes the shared `AgentState` and returns a partial update. Nodes are
defensive: any LLM or tool failure degrades gracefully rather than raising.
"""

from __future__ import annotations

import functools

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import settings
from graph.state import AgentState
from tools.news_tool import fetch_news as news_fetch
from tools.search_tool import web_search as tavily_search

# Keywords used for heuristic fallback classification when the LLM is down.
_NEWS_HINTS = (
    "news",
    "headline",
    "headlines",
    "latest",
    "breaking",
    "today",
    "update",
    "happening",
)
_CHITCHAT_HINTS = (
    "hello",
    "hi ",
    "hey",
    "thanks",
    "thank you",
    "who are you",
    "what can you do",
    "good morning",
    "good evening",
)


@functools.lru_cache(maxsize=1)
def _llm() -> ChatOpenAI | None:
    """Lazily build a cached ChatOpenAI client, or None if no key."""
    if not settings.llm_available:
        return None
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=settings.temperature,
        timeout=settings.request_timeout,
        max_retries=1,
    )


def _heuristic_route(query: str) -> str:
    q = query.lower().strip()
    if any(h in q for h in _CHITCHAT_HINTS) and len(q.split()) <= 6:
        return "chitchat"
    if any(h in q for h in _NEWS_HINTS):
        return "news"
    return "general"


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #
def classify_query(state: AgentState) -> dict:
    """Label the query as news / general / chitchat.

    Uses the LLM with a constrained prompt; falls back to keyword heuristics
    on any failure so the workflow always produces a route.
    """
    query = state.get("query", "")
    llm = _llm()

    if llm is None:
        return {"route": _heuristic_route(query)}

    system = SystemMessage(
        content=(
            "You are a router for an AI news assistant. Classify the user's "
            "message into exactly one label:\n"
            "- 'news': the user wants current news, headlines, or recent events "
            "about a topic or category.\n"
            "- 'general': an open-domain factual/how-to question best answered "
            "with a web search.\n"
            "- 'chitchat': greetings, small talk, or questions about the "
            "assistant itself.\n"
            "Respond with ONLY the single label word."
        )
    )
    try:
        resp = llm.invoke([system, HumanMessage(content=query)])
        label = (resp.content or "").strip().lower()
        if label not in {"news", "general", "chitchat"}:
            label = _heuristic_route(query)
        return {"route": label}
    except Exception:
        return {"route": _heuristic_route(query)}


def fetch_news(state: AgentState) -> dict:
    """Pull headlines from NewsAPI; flag for fallback if it comes back empty."""
    query = state.get("query", "")
    category = state.get("category", "general")

    result = news_fetch(query=query, category=category)
    if result.ok:
        return {"news": result.articles, "error": ""}

    # Signal the conditional edge to route into the Tavily fallback.
    return {"news": [], "error": result.error or "No news found."}


def web_search(state: AgentState) -> dict:
    """Run a Tavily web search (primary for general queries, fallback for news)."""
    query = state.get("query", "")
    result = tavily_search(query)

    if result.ok:
        sources = list(result.results)
        # Fold Tavily's quick answer in as a synthetic top source so the
        # synthesizer can lean on it.
        if result.answer:
            sources.insert(
                0,
                {
                    "title": "Tavily quick answer",
                    "url": "",
                    "content": result.answer,
                },
            )
        return {"sources": sources, "error": ""}

    return {"sources": [], "error": result.error or "No web results found."}


def general_chat(state: AgentState) -> dict:
    """Answer greetings / small talk / capability questions directly."""
    query = state.get("query", "")
    llm = _llm()

    if llm is None:
        return {
            "answer": (
                "Hi! I'm NewsGenie. I can fetch real-time news by category, "
                "answer general questions using web search, and chat with you. "
                "Note: the OpenAI key isn't configured, so replies are limited."
            )
        }

    system = SystemMessage(
        content=(
            "You are NewsGenie, a friendly AI news and information assistant. "
            "Keep replies concise. If asked what you can do, mention: real-time "
            "news by category, general web-search answers, and conversational help."
        )
    )
    history = state.get("messages", [])
    try:
        resp = llm.invoke([system, *history, HumanMessage(content=query)])
        return {"answer": resp.content}
    except Exception as exc:
        return {
            "answer": "Sorry, I had trouble responding just now.",
            "error": f"Chat error: {exc}",
        }


def synthesize(state: AgentState) -> dict:
    """Summarize news/web results into a cited, trustworthy answer."""
    query = state.get("query", "")
    news = state.get("news", [])
    sources = state.get("sources", [])
    used_fallback = state.get("used_fallback", False)
    llm = _llm()

    # Build a compact context block from whatever we gathered.
    context_lines: list[str] = []
    if news:
        context_lines.append("NEWS HEADLINES:")
        for i, a in enumerate(news, 1):
            context_lines.append(
                f"{i}. {a['title']} ({a['source']}) - {a['description']} [{a['url']}]"
            )
    if sources:
        context_lines.append("\nWEB RESULTS:")
        for i, s in enumerate(sources, 1):
            context_lines.append(f"{i}. {s['title']} - {s['content']} [{s['url']}]")

    context = "\n".join(context_lines).strip()

    if not context:
        return {
            "answer": (
                "I couldn't find reliable information for that right now. "
                "Please try rephrasing or check back shortly."
            )
        }

    if llm is None:
        # No LLM: return a clean, link-rich digest built from raw results.
        return {"answer": _format_without_llm(news, sources)}

    fallback_note = (
        " Note that live news was unavailable, so this draws on general web "
        "results."
        if used_fallback
        else ""
    )
    system = SystemMessage(
        content=(
            "You are NewsGenie, a careful news and information assistant. "
            "Using ONLY the provided context, write a clear, concise answer to "
            "the user's request. Group related points, cite sources inline as "
            "markdown links [source](url), and do not invent facts. If sources "
            "conflict or seem unverified, explicitly flag the uncertainty so the "
            "user is not misled." + fallback_note
        )
    )
    user = HumanMessage(
        content=f"User request: {query}\n\nContext:\n{context}"
    )
    try:
        resp = llm.invoke([system, user])
        return {"answer": resp.content}
    except Exception as exc:
        # Graceful degradation: hand back the raw digest.
        return {
            "answer": _format_without_llm(news, sources),
            "error": f"Synthesis error: {exc}",
        }


def _format_without_llm(news: list[dict], sources: list[dict]) -> str:
    """Produce a readable markdown digest when the LLM is unavailable."""
    lines: list[str] = []
    if news:
        lines.append("### Latest headlines")
        for a in news:
            lines.append(f"- **[{a['title']}]({a['url']})** — {a['source']}")
            if a["description"]:
                lines.append(f"  {a['description']}")
    if sources:
        lines.append("\n### Web results")
        for s in sources:
            lines.append(f"- **[{s['title']}]({s['url']})**")
            if s["content"]:
                lines.append(f"  {s['content'][:200]}")
    return "\n".join(lines) if lines else "No information available."
