"""Quality agent — scores confidence and triggers retry on low quality."""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage

from src.state import ResearchState, ThoughtEvent
from src.utils.llm import get_llm

QUALITY_SYSTEM = """You evaluate research report quality.
Return ONLY a JSON object: {"confidence": 0.0-1.0, "reason": "brief explanation"}
Score based on: completeness, source usage, relevance to query, factual density."""


def evaluate_quality(state: ResearchState) -> dict:
    query = state["query"]
    report = state.get("final_report", state.get("draft_report", ""))
    num_sources = len(state.get("search_results", []))
    retry_count = state.get("retry_count", 0)

    llm = get_llm(temperature=0.0)
    messages = [
        SystemMessage(content=QUALITY_SYSTEM),
        HumanMessage(
            content=(
                f"Query: {query}\n"
                f"Sources used: {num_sources}\n"
                f"Report preview:\n{report[:2500]}"
            )
        ),
    ]
    response = llm.invoke(messages)
    raw = response.content if isinstance(response.content, str) else str(response.content)

    confidence = 0.6
    reason = "Default confidence"
    try:
        import json

        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group() if match else raw)
        confidence = float(data.get("confidence", 0.6))
        reason = str(data.get("reason", ""))
    except (json.JSONDecodeError, ValueError, TypeError):
        num_match = re.search(r"confidence[\"']?\s*:\s*([\d.]+)", raw, re.IGNORECASE)
        if num_match:
            confidence = float(num_match.group(1))

    thought: ThoughtEvent = {
        "agent": "Quality",
        "step": "evaluation",
        "content": f"Confidence: {confidence:.0%} — {reason}",
        "confidence": confidence,
    }

    max_retries = state.get("max_retries", 1)
    needs_retry = confidence < 0.55 and retry_count < max_retries

    if needs_retry:
        thought["content"] += f"\n\nLow confidence — scheduling retry ({retry_count + 1}/{max_retries})."

    return {
        "confidence": confidence,
        "retry_count": retry_count + (1 if needs_retry else 0),
        "thoughts": [thought],
        "status": "retry" if needs_retry else "complete",
    }
