"""Synthesis agent — turns research notes into a structured report."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from src.state import ResearchState, ThoughtEvent
from src.utils.llm import get_llm

SYNTHESIZER_SYSTEM = """You are a research synthesis agent.
Write a clear, well-structured research report in Markdown with:
- Executive Summary
- Key Findings (bullet points)
- Detailed Analysis (2-4 sections)
- Conclusion

Use only facts from the provided notes. Be objective and thorough."""


def synthesize_report(state: ResearchState) -> dict:
    query = state["query"]
    notes = state.get("notes", "")
    results = state.get("search_results", [])

    source_summary = "\n".join(
        f"- {r.get('title', 'Source')}: {r.get('url', '')}" for r in results[:12]
    )

    llm = get_llm(temperature=0.4)
    thought: ThoughtEvent = {
        "agent": "Synthesizer",
        "step": "synthesis",
        "content": f"Synthesizing report from {len(results)} sources for: \"{query}\"",
    }

    messages = [
        SystemMessage(content=SYNTHESIZER_SYSTEM),
        HumanMessage(
            content=(
                f"Query: {query}\n\n"
                f"Research notes:\n{notes}\n\n"
                f"Available sources:\n{source_summary}"
            )
        ),
    ]
    response = llm.invoke(messages)
    draft = response.content if isinstance(response.content, str) else str(response.content)

    thought["content"] += f"\n\nDraft length: {len(draft)} characters."

    return {
        "draft_report": draft,
        "thoughts": [thought],
        "status": "synthesized",
    }
