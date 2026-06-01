"""Web search via Tavily.

Used for general/open-domain queries and as a fallback when NewsAPI fails or
returns nothing. Results are normalized to mirror the news tool shape so the
synthesis node can treat both uniformly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from tavily import TavilyClient

from config import settings


@dataclass
class SearchResult:
    """Outcome of a web search."""

    results: list[dict] = field(default_factory=list)
    answer: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and (bool(self.results) or bool(self.answer))


def _client() -> TavilyClient | None:
    if not settings.search_available:
        return None
    return TavilyClient(api_key=settings.tavily_api_key)


def web_search(query: str) -> SearchResult:
    """Run a Tavily search with a short, LLM-ready answer and source list."""
    if not settings.search_available:
        return SearchResult(error="TAVILY_API_KEY is not configured.")

    if not query.strip():
        return SearchResult(error="Empty search query.")

    last_error: str | None = None
    for _ in range(2):
        try:
            client = _client()
            if client is None:
                return SearchResult(error="TAVILY_API_KEY is not configured.")

            resp = client.search(
                query=query.strip(),
                search_depth="basic",
                include_answer=True,
                max_results=settings.max_search_results,
            )

            normalized = [
                {
                    "title": (r.get("title") or "").strip(),
                    "url": r.get("url") or "",
                    "content": (r.get("content") or "").strip(),
                }
                for r in resp.get("results", [])
            ]

            answer = resp.get("answer")
            if not normalized and not answer:
                return SearchResult(error="No web results were found.")

            return SearchResult(results=normalized, answer=answer)

        except Exception as exc:
            last_error = f"Web search error: {exc}"

        time.sleep(0.6)

    return SearchResult(error=last_error or "Unknown web search error.")
