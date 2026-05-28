"""Research agent — ReAct-style loop with Tavily search."""

from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from src.state import ResearchState, ThoughtEvent
from src.tools.search import tavily_search
from src.utils.llm import get_llm

RESEARCHER_SYSTEM = """You are a web research agent using ReAct reasoning.
For each sub-question:
1. THINK about what to search
2. CALL tavily_search with a precise query
3. OBSERVE results and extract key facts

When you have enough information for all sub-questions, respond with:
FINAL_ANSWER: <concise bullet notes with source URLs inline>"""


@tool
def tavily_search_tool(query: str) -> str:
    """Search the web via Tavily. Input: search query string."""
    results = tavily_search(query, max_results=4)
    if not results:
        return "No results found."
    lines = []
    for r in results:
        lines.append(f"- [{r['title']}]({r['url']}): {r['content'][:400]}")
    return "\n".join(lines)


def _parse_tool_calls(content: str) -> list[tuple[str, str]]:
    """Extract ACTION: tool / ACTION_INPUT: query pairs from model text."""
    calls: list[tuple[str, str]] = []
    blocks = re.split(r"(?=ACTION:\s*)", content, flags=re.IGNORECASE)
    for block in blocks:
        tool_match = re.search(r"ACTION:\s*(\w+)", block, re.IGNORECASE)
        input_match = re.search(r"ACTION_INPUT:\s*(.+?)(?=ACTION:|FINAL_ANSWER:|$)", block, re.IGNORECASE | re.DOTALL)
        if tool_match and input_match:
            calls.append((tool_match.group(1).strip(), input_match.group(1).strip().strip('"\'')))
    return calls


def run_research(state: ResearchState) -> dict:
    plan = state.get("plan", [state["query"]])
    llm = get_llm(temperature=0.1).bind_tools([tavily_search_tool])

    all_results: list[dict] = list(state.get("search_results", []))
    notes_parts: list[str] = []
    thoughts: list[ThoughtEvent] = []

    for i, sub_q in enumerate(plan):
        thought: ThoughtEvent = {
            "agent": "Researcher",
            "step": f"research_{i + 1}/{len(plan)}",
            "content": f"ReAct loop for: {sub_q}",
        }

        messages = [
            SystemMessage(content=RESEARCHER_SYSTEM),
            HumanMessage(
                content=(
                    f"Sub-question ({i + 1}/{len(plan)}): {sub_q}\n"
                    "Use tavily_search_tool. Think step by step, then search."
                )
            ),
        ]

        max_iterations = 3
        sub_notes = ""

        for iteration in range(max_iterations):
            response = llm.invoke(messages)
            content = response.content if isinstance(response.content, str) else str(response.content)

            thought["content"] += f"\n\n[Iteration {iteration + 1}]\n{content[:600]}"

            if "FINAL_ANSWER:" in content.upper():
                match = re.search(r"FINAL_ANSWER:\s*(.+)", content, re.IGNORECASE | re.DOTALL)
                sub_notes = match.group(1).strip() if match else content
                break

            # Native tool calls from Gemini
            if getattr(response, "tool_calls", None):
                messages.append(response)
                for tc in response.tool_calls:
                    q = tc["args"].get("query", sub_q)
                    try:
                        result_str = tavily_search_tool.invoke({"query": q})
                        raw_results = tavily_search(q, max_results=4)
                        all_results.extend(raw_results)
                    except Exception as exc:
                        result_str = f"Search error: {exc}"
                        raw_results = []

                    messages.append(
                        ToolMessage(content=result_str, tool_call_id=tc["id"])
                    )
                    thought["content"] += f"\n→ Searched: {q}"
                continue

            # Fallback: parse ReAct-style ACTION blocks
            calls = _parse_tool_calls(content)
            if not calls:
                sub_notes = content
                break

            for tool_name, query in calls:
                if "tavily" in tool_name.lower() or "search" in tool_name.lower():
                    try:
                        result_str = tavily_search_tool.invoke({"query": query})
                        raw_results = tavily_search(query, max_results=4)
                        all_results.extend(raw_results)
                    except Exception as exc:
                        result_str = f"Search error: {exc}"
                    messages.append(AIMessage(content=content))
                    messages.append(HumanMessage(content=f"Observation:\n{result_str}"))
                    thought["content"] += f"\n→ Searched: {query}"

        notes_parts.append(f"### {sub_q}\n{sub_notes or 'No notes collected.'}")
        thoughts.append(thought)

    combined_notes = "\n\n".join(notes_parts)
    return {
        "search_results": all_results,
        "notes": combined_notes,
        "thoughts": thoughts,
        "status": "researched",
    }
