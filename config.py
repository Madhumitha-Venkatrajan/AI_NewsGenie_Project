"""Central configuration and graceful API-key validation for NewsGenie.

This module loads environment variables once and exposes them along with
helper utilities so the rest of the app can fail gracefully when keys are
missing instead of crashing on import.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


# News categories supported by NewsAPI top-headlines.
NEWS_CATEGORIES = [
    "general",
    "business",
    "technology",
    "sports",
    "health",
    "science",
    "entertainment",
]


@dataclass
class Settings:
    """Resolved runtime settings sourced from the environment."""

    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    newsapi_key: str = field(default_factory=lambda: os.getenv("NEWSAPI_KEY", "").strip())
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", "").strip())

    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip())
    news_country: str = field(default_factory=lambda: os.getenv("NEWS_COUNTRY", "us").strip())

    # Generation + request tuning shared across the app.
    temperature: float = 0.3
    request_timeout: int = 30
    max_news_results: int = 6
    max_search_results: int = 5

    def key_status(self) -> dict[str, bool]:
        """Return a map of service -> whether its key is configured."""
        return {
            "OpenAI": bool(self.openai_api_key),
            "NewsAPI": bool(self.newsapi_key),
            "Tavily": bool(self.tavily_api_key),
        }

    def missing_keys(self) -> list[str]:
        return [name for name, present in self.key_status().items() if not present]

    @property
    def llm_available(self) -> bool:
        return bool(self.openai_api_key)

    @property
    def news_available(self) -> bool:
        return bool(self.newsapi_key)

    @property
    def search_available(self) -> bool:
        return bool(self.tavily_api_key)


# Single shared settings instance.
settings = Settings()
