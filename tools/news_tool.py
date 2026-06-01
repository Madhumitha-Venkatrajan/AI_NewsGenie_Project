"""Real-time news retrieval via NewsAPI.org.

Exposes a small, normalized interface used by the LangGraph nodes. All calls
are wrapped with a single retry and return structured results so the workflow
can decide whether to fall back to web search.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from newsapi import NewsApiClient
from newsapi.newsapi_exception import NewsAPIException

from config import NEWS_CATEGORIES, settings


@dataclass
class NewsResult:
    """Outcome of a news lookup."""

    articles: list[dict] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and len(self.articles) > 0


def _client() -> NewsApiClient | None:
    if not settings.news_available:
        return None
    return NewsApiClient(api_key=settings.newsapi_key)


def _normalize(raw_articles: list[dict]) -> list[dict]:
    """Reduce NewsAPI payloads to the fields we actually display."""
    normalized: list[dict] = []
    for art in raw_articles or []:
        normalized.append(
            {
                "title": (art.get("title") or "").strip(),
                "source": ((art.get("source") or {}).get("name") or "Unknown").strip(),
                "url": art.get("url") or "",
                "description": (art.get("description") or "").strip(),
                "publishedAt": art.get("publishedAt") or "",
            }
        )
    # Drop empty/removed entries that NewsAPI sometimes returns.
    return [a for a in normalized if a["title"] and a["title"] != "[Removed]"]


def fetch_news(query: str = "", category: str = "general") -> NewsResult:
    """Fetch news headlines.

    If a query is provided, search across all sources via `/everything`.
    Otherwise pull `top_headlines` for the selected category. One retry is
    attempted on transient failures.
    """
    if not settings.news_available:
        return NewsResult(error="NEWSAPI_KEY is not configured.")

    category = category if category in NEWS_CATEGORIES else "general"

    last_error: str | None = None
    for attempt in range(2):
        try:
            client = _client()
            if client is None:
                return NewsResult(error="NEWSAPI_KEY is not configured.")

            if query.strip():
                resp = client.get_everything(
                    q=query.strip(),
                    language="en",
                    sort_by="relevancy",
                    page_size=settings.max_news_results,
                )
            else:
                resp = client.get_top_headlines(
                    category=category,
                    country=settings.news_country,
                    page_size=settings.max_news_results,
                )

            articles = _normalize(resp.get("articles", []))

            # A category headline call can be empty for small countries; retry
            # once as a keyword search on the category name before giving up.
            if not articles and not query.strip() and attempt == 0:
                query = category
                last_error = "No headlines found; retrying as keyword search."
                continue

            if not articles:
                return NewsResult(error="No relevant news articles were found.")

            return NewsResult(articles=articles)

        except NewsAPIException as exc:
            last_error = f"NewsAPI error: {exc}"
        except Exception as exc:  # network / unexpected
            last_error = f"Unexpected news error: {exc}"

        time.sleep(0.6)  # brief backoff before the single retry

    return NewsResult(error=last_error or "Unknown news error.")
