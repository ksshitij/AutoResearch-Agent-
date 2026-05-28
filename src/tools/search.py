"""Tavily web search tool."""

from __future__ import annotations

import os
from typing import Any

from tavily import TavilyClient


def tavily_search(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Run a Tavily search and return normalized result dicts."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY is not set. Add it to your .env file.")

    client = TavilyClient(api_key=api_key)
    response = client.search(query=query, max_results=max_results, include_raw_content=False)

    results: list[dict[str, Any]] = []
    for item in response.get("results", []):
        results.append(
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content", ""),
                "score": item.get("score", 0.0),
            }
        )
    return results
