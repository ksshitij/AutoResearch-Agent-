"""LangGraph multi-agent research pipeline."""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from src.agents.citation import add_citations
from src.agents.planner import plan_research
from src.agents.quality import evaluate_quality
from src.agents.researcher import run_research
from src.agents.synthesizer import synthesize_report
from src.state import ResearchState


def _route_after_quality(state: ResearchState) -> str:
    if state.get("status") == "retry":
        return "research"
    return "end"


def build_research_graph():
    """Build and compile the multi-agent LangGraph pipeline."""
    graph = StateGraph(ResearchState)

    graph.add_node("plan", plan_research)
    graph.add_node("research", run_research)
    graph.add_node("synthesize", synthesize_report)
    graph.add_node("cite", add_citations)
    graph.add_node("quality", evaluate_quality)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "research")
    graph.add_edge("research", "synthesize")
    graph.add_edge("synthesize", "cite")
    graph.add_edge("cite", "quality")
    graph.add_conditional_edges(
        "quality",
        _route_after_quality,
        {"research": "research", "end": END},
    )

    return graph.compile()


def run_research_pipeline(
    query: str,
    max_retries: int = 1,
) -> ResearchState:
    """Run the full pipeline synchronously."""
    app = build_research_graph()
    initial: ResearchState = {
        "query": query,
        "thoughts": [],
        "search_results": [],
        "retry_count": 0,
        "max_retries": max_retries,
        "status": "starting",
    }
    return app.invoke(initial)


def stream_research_pipeline(query: str, max_retries: int = 1):
    """Stream node outputs for real-time UI updates."""
    app = build_research_graph()
    initial: ResearchState = {
        "query": query,
        "thoughts": [],
        "search_results": [],
        "retry_count": 0,
        "max_retries": max_retries,
        "status": "starting",
    }
    for event in app.stream(initial, stream_mode="updates"):
        yield event
