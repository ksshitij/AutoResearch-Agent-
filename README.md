# AutoResearch Agent

**Autonomous Multi-Agent Research System** · LangGraph · Gemini API · Tavily · Streamlit

[![GitHub](https://img.shields.io/badge/GitHub-ksshitij-blue?logo=github)](https://github.com/ksshitij/AutoResearch-Agent)

Turn a single research question into a fully cited report — with live visibility into every agent's reasoning step.

## Features

- **Multi-agent LangGraph pipeline** — specialized agents for planning, web search, synthesis, citation, and quality control
- **ReAct-style research loop** — agents think, call Tavily Search, observe results, and self-correct
- **Gemini-powered reasoning** — Google Gemini 2.0 Flash for planning, synthesis, and evaluation
- **Streamlit UX** — real-time streaming of agent thoughts, mimicking production agentic AI interfaces
- **Quality gate with retry** — low-confidence outputs trigger an automatic research retry

## Architecture

```mermaid
flowchart LR
    Q[User Query] --> P[Planner]
    P --> R[Researcher]
    R --> S[Synthesizer]
    S --> C[Citation]
    C --> QL[Quality]
    QL -->|low confidence| R
    QL -->|pass| OUT[Final Report]
```

| Agent | Role |
|-------|------|
| **Planner** | Decomposes query into 3–5 sub-questions |
| **Researcher** | ReAct loop with Tavily web search |
| **Synthesizer** | Structured Markdown report |
| **Citation** | Inline `[n]` markers + References section |
| **Quality** | Confidence score; retries if below 55% |

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/ksshitij/AutoResearch-Agent.git
cd AutoResearch-Agent
python -m venv .venv

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

### 2. API keys

Copy `.env.example` to `.env` and add:

| Key | Where to get it |
|-----|-----------------|
| `GOOGLE_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) |
| `TAVILY_API_KEY` | [Tavily](https://tavily.com/) |

### 3. Run

```bash
streamlit run app.py
```

Open `http://localhost:8501`, enter a query, and watch agents work in real time.

## Project structure

```
AutoResearch-Agent/
├── app.py                 # Streamlit UI
├── src/
│   ├── graph.py           # LangGraph pipeline
│   ├── state.py           # Shared state schema
│   ├── agents/
│   │   ├── planner.py
│   │   ├── researcher.py  # ReAct + Tavily
│   │   ├── synthesizer.py
│   │   ├── citation.py
│   │   └── quality.py
│   ├── tools/
│   │   └── search.py      # Tavily client
│   └── utils/
│       └── llm.py         # Gemini factory
├── requirements.txt
└── .env.example
```

## Author

**Kshitij Patidar** — [@ksshitij](https://github.com/ksshitij)

- Portfolio: [kshitijdev.vercel.app](https://kshitijdev.vercel.app/)
- LinkedIn: [kshitij-patidar](https://www.linkedin.com/in/kshitij-patidar-969a8322b/)

## License

MIT
