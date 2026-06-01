"""NewsGenie - Streamlit frontend.

An interactive chat UI that lets users pick a news category and ask questions.
Requests are routed through the compiled LangGraph workflow. The compiled graph
and clients are cached so reruns stay fast, and session state preserves chat
history plus a stable thread_id for conversational context.
"""

from __future__ import annotations

import uuid

import streamlit as st

from config import NEWS_CATEGORIES, settings
from graph.workflow import build_graph, run_turn

st.set_page_config(
    page_title="NewsGenie",
    page_icon="📰",
    layout="centered",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_graph():
    """Build the workflow once per process (cached across reruns)."""
    return build_graph()


def init_session() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "category" not in st.session_state:
        st.session_state.category = "general"


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Settings")

        st.session_state.category = st.selectbox(
            "News category",
            options=NEWS_CATEGORIES,
            index=NEWS_CATEGORIES.index(st.session_state.category),
            help="Used when you ask for news/headlines.",
        )

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()

        st.divider()
        st.subheader("API key status")
        status = settings.key_status()
        for service, present in status.items():
            icon = "✅" if present else "❌"
            st.markdown(f"{icon} **{service}**")

        missing = settings.missing_keys()
        if missing:
            st.warning(
                "Missing keys: "
                + ", ".join(missing)
                + ". Copy `.env.example` to `.env` and add them. The app still "
                "runs with reduced capability."
            )

        st.divider()
        st.caption(
            "NewsGenie routes your message through a LangGraph workflow: "
            "classify -> news/web-search/chat -> synthesize, with automatic "
            "web-search fallback when live news is unavailable."
        )


def render_history() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            meta = msg.get("meta")
            if meta:
                _render_meta(meta)


def _render_meta(meta: dict) -> None:
    """Render route badge, fallback note, and source expander."""
    badges = []
    route = meta.get("route")
    if route:
        badges.append(f"`{route}`")
    if meta.get("used_fallback"):
        badges.append("`web-search fallback`")
    if badges:
        st.caption(" · ".join(badges))

    news = meta.get("news") or []
    sources = meta.get("sources") or []
    if news or sources:
        with st.expander("Sources"):
            for a in news:
                st.markdown(f"- [{a['title']}]({a['url']}) — {a['source']}")
            for s in sources:
                if s.get("url"):
                    st.markdown(f"- [{s['title']}]({s['url']})")


def main() -> None:
    init_session()
    render_sidebar()

    st.title("📰 NewsGenie")
    st.caption(
        "Your AI-powered news and information assistant. Ask for the latest "
        "headlines, general questions, or just chat."
    )

    if not settings.llm_available:
        st.info(
            "OpenAI key not configured — responses use a basic non-LLM digest. "
            "Add `OPENAI_API_KEY` in `.env` for full conversational answers."
        )

    render_history()

    prompt = st.chat_input("Ask NewsGenie anything...")
    if not prompt:
        return

    # Show the user's message immediately.
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            graph = get_graph()
            result = run_turn(
                graph,
                query=prompt,
                category=st.session_state.category,
                thread_id=st.session_state.thread_id,
            )

        st.markdown(result["answer"])

        if result.get("error"):
            st.warning(result["error"])

        meta = {
            "route": result.get("route"),
            "used_fallback": result.get("used_fallback"),
            "news": result.get("news"),
            "sources": result.get("sources"),
        }
        _render_meta(meta)

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "meta": meta}
    )


if __name__ == "__main__":
    main()
