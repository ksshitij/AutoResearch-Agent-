"""Citation agent — attaches formatted references to the report."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from src.state import ResearchState, ThoughtEvent
from src.utils.llm import get_llm

CITATION_SYSTEM = """You are a citation agent.
Given a research report and source list, return the report with:
1. Inline [n] citation markers where claims are supported
2. A ## References section at the end with numbered links

Preserve all original content. Only add citations and the references section."""


def add_citations(state: ResearchState) -> dict:
    draft = state.get("draft_report", "")
    results = state.get("search_results", [])

    citations: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for r in results:
        url = r.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            citations.append(
                {
                    "title": r.get("title", "Untitled"),
                    "url": url,
                }
            )

    thought: ThoughtEvent = {
        "agent": "Citation",
        "step": "citation",
        "content": f"Adding citations from {len(citations)} unique sources.",
    }

    if not citations:
        refs_block = "\n\n## References\n\n_No web sources were retrieved._"
        return {
            "final_report": draft + refs_block,
            "citations": [],
            "thoughts": [thought],
            "status": "cited",
        }

    source_list = "\n".join(
        f"[{i + 1}] {c['title']} — {c['url']}" for i, c in enumerate(citations[:15])
    )

    llm = get_llm(temperature=0.1)
    messages = [
        SystemMessage(content=CITATION_SYSTEM),
        HumanMessage(content=f"Report:\n{draft}\n\nSources:\n{source_list}"),
    ]
    response = llm.invoke(messages)
    final = response.content if isinstance(response.content, str) else str(response.content)

    thought["content"] += "\n\nCitations and references section added."

    return {
        "final_report": final,
        "citations": citations,
        "thoughts": [thought],
        "status": "cited",
    }
