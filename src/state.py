"""Shared graph state for the research pipeline."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class ThoughtEvent(TypedDict, total=False):
    agent: str
    step: str
    content: str
    confidence: float


class ResearchState(TypedDict, total=False):
    query: str
    plan: list[str]
    search_results: list[dict[str, Any]]
    notes: str
    draft_report: str
    final_report: str
    citations: list[dict[str, str]]
    confidence: float
    retry_count: int
    max_retries: int
    thoughts: Annotated[list[ThoughtEvent], operator.add]
    status: str
