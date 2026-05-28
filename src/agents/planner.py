"""Planning agent — breaks a query into research sub-tasks."""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from src.state import ResearchState, ThoughtEvent
from src.utils.llm import get_llm

PLANNER_SYSTEM = """You are a research planning agent.
Given a user query, produce a JSON array of 3-5 focused research sub-questions.
Each item should be a string. Return ONLY valid JSON, e.g. ["question 1", "question 2"]."""


def plan_research(state: ResearchState) -> dict:
    query = state["query"]
    llm = get_llm(temperature=0.2)

    thought: ThoughtEvent = {
        "agent": "Planner",
        "step": "planning",
        "content": f"Breaking down the query into research sub-tasks: \"{query}\"",
    }

    messages = [
        SystemMessage(content=PLANNER_SYSTEM),
        HumanMessage(content=f"Research query: {query}"),
    ]
    response = llm.invoke(messages)
    raw = response.content if isinstance(response.content, str) else str(response.content)

    plan: list[str] = []
    try:
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        plan = json.loads(match.group() if match else raw)
        if not isinstance(plan, list):
            plan = [str(plan)]
        plan = [str(p) for p in plan[:5]]
    except (json.JSONDecodeError, AttributeError):
        plan = [query, f"Latest developments on {query}", f"Key facts about {query}"]

    thought["content"] += f"\n\nPlanned {len(plan)} research steps:\n" + "\n".join(
        f"  {i + 1}. {p}" for i, p in enumerate(plan)
    )

    return {
        "plan": plan,
        "thoughts": [thought],
        "status": "planned",
    }
