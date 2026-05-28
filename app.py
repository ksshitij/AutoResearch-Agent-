"""Streamlit UI — AutoResearch Agent with real-time thought streaming."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Ensure project root is on path when run via `streamlit run app.py`
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.graph import stream_research_pipeline

AGENT_COLORS = {
    "Planner": "#6366f1",
    "Researcher": "#0ea5e9",
    "Synthesizer": "#10b981",
    "Citation": "#f59e0b",
    "Quality": "#ef4444",
}

NODE_LABELS = {
    "plan": ("Planner", "📋"),
    "research": ("Researcher", "🔍"),
    "synthesize": ("Synthesizer", "📝"),
    "cite": ("Citation", "🔗"),
    "quality": ("Quality", "✅"),
}


def _check_keys() -> list[str]:
    missing = []
    if not os.getenv("GOOGLE_API_KEY"):
        missing.append("GOOGLE_API_KEY")
    if not os.getenv("TAVILY_API_KEY"):
        missing.append("TAVILY_API_KEY")
    return missing


def _render_thought(thought: dict) -> None:
    agent = thought.get("agent", "Agent")
    color = AGENT_COLORS.get(agent, "#94a3b8")
    step = thought.get("step", "")
    content = thought.get("content", "")
    confidence = thought.get("confidence")

    header = f"**{agent}**"
    if step:
        header += f" · `{step}`"
    if confidence is not None:
        header += f" · confidence `{confidence:.0%}`"

    st.markdown(
        f'<div style="border-left:4px solid {color};padding:0.6rem 1rem;margin:0.5rem 0;'
        f'background:rgba(255,255,255,0.03);border-radius:0 8px 8px 0;">'
        f"{header}<br><span style='opacity:0.9'>{content.replace(chr(10), '<br>')}</span></div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="AutoResearch Agent",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🔬 AutoResearch Agent")
    st.caption(
        "Autonomous multi-agent research · LangGraph · Gemini · Tavily · "
        "[GitHub](https://github.com/ksshitij/AutoResearch-Agent)"
    )

    with st.sidebar:
        st.header("Configuration")
        missing = _check_keys()
        if missing:
            st.error("Missing API keys in `.env`:\n" + "\n".join(f"- `{k}`" for k in missing))
            st.info("Copy `.env.example` to `.env` and add your keys.")
        else:
            st.success("API keys loaded")

        max_retries = st.slider("Max retries on low confidence", 0, 2, 1)
        st.markdown("---")
        st.markdown(
            "**Pipeline**\n"
            "1. Planner — research plan\n"
            "2. Researcher — ReAct + Tavily\n"
            "3. Synthesizer — report draft\n"
            "4. Citation — references\n"
            "5. Quality — confidence check"
        )

    query = st.text_area(
        "Research query",
        placeholder="e.g. What are the latest advances in quantum error correction?",
        height=100,
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        run_btn = st.button("🚀 Start Research", type="primary", use_container_width=True)
    with col2:
        st.caption("Agents stream their reasoning steps in real time below.")

    if not run_btn:
        st.markdown("---")
        st.subheader("Example queries")
        examples = [
            "Impact of LLM agents on software engineering workflows in 2025",
            "Current state of fusion energy startups and timelines",
            "Compare RAG vs fine-tuning for enterprise document Q&A",
        ]
        for ex in examples:
            if st.button(ex, key=ex):
                st.session_state["example_query"] = ex
                st.rerun()
        if "example_query" in st.session_state:
            st.info(f"Selected: {st.session_state['example_query']}")
        return

    if not query.strip():
        st.warning("Please enter a research query.")
        return

    if missing:
        st.stop()

    thoughts_container = st.container()
    report_container = st.container()

    accumulated: dict = {
        "thoughts": [],
        "final_report": "",
        "confidence": None,
        "status": "running",
    }

    with thoughts_container:
        st.subheader("🧠 Agent Thoughts (live)")
        thought_placeholder = st.empty()
        progress = st.progress(0, text="Initializing pipeline…")

    steps_done = 0
    total_steps = 5

    try:
        for event in stream_research_pipeline(query.strip(), max_retries=max_retries):
            for node_name, node_output in event.items():
                label, icon = NODE_LABELS.get(node_name, (node_name, "⚙️"))
                steps_done = min(steps_done + 1, total_steps)
                progress.progress(
                    steps_done / total_steps,
                    text=f"{icon} {label} finished",
                )

                new_thoughts = node_output.get("thoughts", [])
                accumulated["thoughts"].extend(new_thoughts)

                if node_output.get("final_report"):
                    accumulated["final_report"] = node_output["final_report"]
                if node_output.get("draft_report") and not accumulated["final_report"]:
                    accumulated["final_report"] = node_output["draft_report"]
                if node_output.get("confidence") is not None:
                    accumulated["confidence"] = node_output["confidence"]
                if node_output.get("status"):
                    accumulated["status"] = node_output["status"]

                with thought_placeholder.container():
                    for t in accumulated["thoughts"]:
                        _render_thought(t)

        progress.progress(1.0, text="Research complete ✓")

    except Exception as exc:
        st.error(f"Pipeline error: {exc}")
        st.stop()

    with report_container:
        st.subheader("📄 Research Report")
        report = accumulated.get("final_report", "")
        if report:
            st.markdown(report)
        else:
            st.warning("No report was generated.")

        if accumulated.get("confidence") is not None:
            conf = accumulated["confidence"]
            st.metric("Quality confidence", f"{conf:.0%}")

        st.download_button(
            "Download report (.md)",
            data=report,
            file_name="research_report.md",
            mime="text/markdown",
        )


if __name__ == "__main__":
    main()
