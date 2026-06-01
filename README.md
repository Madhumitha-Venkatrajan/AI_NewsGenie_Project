# NewsGenie — An AI-Powered Information and News Assistant

NewsGenie is a unified platform that helps users navigate today's fast-paced
digital landscape. It filters noise, curates reliable and up-to-date news, and
answers general queries — all from a single conversational interface.

It combines:

- An **AI chatbot** (OpenAI) that interprets queries and distinguishes news
  requests from general questions and small talk.
- A **real-time news API** (NewsAPI.org) for category-specific headlines.
- A **web search tool** (Tavily) for open-domain answers and news fallback.
- A **LangGraph workflow** that routes requests, maintains conversation
  context, and handles failures gracefully.
- A **Streamlit UI** with category selection, chat history, and session
  management.

---

## Architecture

```mermaid
flowchart TD
    User["Streamlit UI: category + chat input"] --> Classify["classify_query (OpenAI)"]
    Classify -->|news| News["fetch_news (NewsAPI)"]
    Classify -->|general| Search["web_search (Tavily)"]
    Classify -->|chitchat| Chat["general_chat (OpenAI)"]
    News -->|results| Synth["synthesize (OpenAI, cited)"]
    News -->|"empty / API fail"| Fallback["fallback_search (Tavily)"]
    Fallback --> Synth
    Search --> Synth
    Chat --> Done["END"]
    Synth --> Done
    Done --> User
```

### Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit frontend (chat UI, sidebar, session state). |
| `config.py` | Loads `.env`, validates keys gracefully, central settings. |
| `tools/news_tool.py` | NewsAPI wrapper with retry + normalization. |
| `tools/search_tool.py` | Tavily web-search wrapper with retry. |
| `graph/state.py` | `AgentState` definition (typed shared state). |
| `graph/nodes.py` | Node logic: classify, fetch_news, web_search, chat, synthesize. |
| `graph/workflow.py` | Builds/compiles the graph; conditional routing + fallback. |
| `requirements.txt` | Pinned dependencies. |
| `.env.example` | Template for required API keys. |

---

## Setup

1. **Create a virtual environment and install dependencies:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. **Configure API keys:**

```bash
cp .env.example .env
```

Then edit `.env` and add your keys:

- `OPENAI_API_KEY` — https://platform.openai.com/api-keys
- `NEWSAPI_KEY` — https://newsapi.org/register (free)
- `TAVILY_API_KEY` — https://app.tavily.com/ (free)

3. **Run the app:**

```bash
streamlit run app.py
```

The app opens at http://localhost:8501.

---

## How it works

1. **Classification** — `classify_query` asks the LLM to label each message as
   `news`, `general`, or `chitchat`. If the LLM call fails, a keyword heuristic
   takes over so a route is always produced.
2. **Routing** — Conditional edges send the request to the right tool:
   - `news` → NewsAPI (category headlines or keyword search)
   - `general` → Tavily web search
   - `chitchat` → direct conversational reply
3. **Synthesis** — `synthesize` condenses gathered context into a concise answer
   with inline source citations and explicitly flags uncertain or conflicting
   information (a guardrail against spreading misinformation).
4. **Context** — A `MemorySaver` checkpointer keyed by a per-session
   `thread_id` keeps conversation history across turns.

---

## Fallback mechanisms

- **News → web search fallback:** If NewsAPI errors out or returns no articles,
  a conditional edge (`_route_after_news`) reroutes the request to Tavily, and
  the answer notes that live news was unavailable.
- **Empty category headlines:** `news_tool` retries a category headline call as
  a keyword search before declaring "no results."
- **LLM failure:** Classification falls back to keyword heuristics; synthesis
  falls back to a clean, link-rich markdown digest built directly from raw
  results — no LLM required.
- **Missing API keys:** `config.py` validates keys without crashing. The UI
  shows per-service status and degrades gracefully (e.g., non-LLM digest mode
  when OpenAI is absent).
- **Workflow-level guard:** `run_turn` wraps graph execution in try/except and
  returns a friendly error message instead of crashing the UI.

---

## Optimization strategies

- **Cached resources:** `@st.cache_resource` builds the compiled graph once per
  process; the LLM client is cached via `lru_cache`, avoiding re-initialization
  on every Streamlit rerun.
- **Bounded requests:** Result counts (`max_news_results`, `max_search_results`)
  and a shared `request_timeout` keep latency predictable.
- **Single retry with backoff:** Tools retry once on transient failures rather
  than failing immediately or retrying indefinitely.
- **Lean context:** Tool outputs are normalized to only the fields used for
  display/synthesis, reducing token usage and speeding up responses.
- **Basic Tavily search depth + quick answer:** Favors fast responses for
  interactive chat.

---

## Notes

- NewsAPI's free tier serves `top_headlines` for a set of countries; the default
  country is `us` (override with `NEWS_COUNTRY` in `.env`).
- The default model is `gpt-4o-mini` (override with `OPENAI_MODEL`).
