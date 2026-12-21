"""Chat page: conversation, sources panel, memory view and latency readouts."""

from __future__ import annotations

import streamlit as st

from app.ui.resources import get_assistant
from app.ui.style import esc, gauges, page_header, status_badge
from autocontext.assistant import InvalidQuestion
from autocontext.serialize import response_to_dict

EXAMPLES = {
    "Charging conversation (3 turns)": [
        "What affects the charging speed of an electric car?",
        "How does cold weather affect it?",
        "Compare that with charging in summer",
    ],
    "Driver assistance (2 turns)": ["What are the SAE levels of driving automation?", "Who is responsible at level 2?"],
    "Similar terms": ["What is the difference between state of charge and state of health?"],
    "Out of scope": ["What is the best pizza in Naples?"],
    "Safety boundary": ["How do I disable the airbag?"],
}
METHOD_HELP = {
    "hybrid": "Hybrid: BM25 and dense rankings fused with reciprocal rank fusion",
    "bm25": "BM25: keyword matching weighted by term rarity",
    "dense": "Dense: MiniLM sentence embeddings searched with FAISS",
}
MODE_TEXT = {
    "extractive": "Extractive answer: sentences quoted from the knowledge base. No language model wrote this text.",
    "none": "No answer text was generated.",
}


def _state():
    st.session_state.setdefault("ac_session_id", None)
    st.session_state.setdefault("ac_messages", [])


def _reset():
    sid = st.session_state.get("ac_session_id")
    if sid:
        get_assistant().sessions.delete(sid)
    st.session_state.ac_session_id = None
    st.session_state.ac_messages = []


def _ask(question: str, method: str, use_memory: bool, top_k: int) -> None:
    assistant = get_assistant()
    previous = st.session_state.ac_session_id
    try:
        result = assistant.ask(question, previous, method=method, use_memory=use_memory, top_k=top_k)
    except InvalidQuestion as exc:
        st.session_state.ac_flash = str(exc)
        return
    payload = response_to_dict(result)
    payload["renewed"] = bool(previous) and previous != result.session_id
    st.session_state.ac_session_id = result.session_id
    st.session_state.ac_messages.append(payload)


def _sidebar() -> tuple[str, bool, int, list[str] | None]:
    with st.sidebar:
        st.subheader("Retrieval")
        method = st.radio("Method", ["hybrid", "bm25", "dense"], format_func=lambda m: METHOD_HELP[m], index=0)
        use_memory = st.toggle(
            "Use conversation memory",
            value=True,
            help="Follow-up questions borrow key terms from your recent answered questions.",
        )
        top_k = st.slider("Chunks to retrieve", 3, 8, 5)
        st.button("Reset conversation", icon=":material/restart_alt:", on_click=_reset, use_container_width=True)
        st.subheader("Try an example")
        chosen = None
        for label, questions in EXAMPLES.items():
            if st.button(label, use_container_width=True):
                chosen = questions
        st.divider()
        st.caption(
            "AutoContext explains general automotive concepts from a small, original knowledge base. It is not "
            "certified diagnostic or repair software and gives no safety-critical repair instructions. "
            "Conversations are kept in memory for up to one hour and are never written to disk."
        )
    return method, use_memory, top_k, chosen


def _answer_block(msg: dict) -> None:
    a = msg["answer"]
    conf = f" · confidence {a['confidence']}" if a["status"] == "answered" else ""
    st.markdown(
        status_badge(a["status"]) + f'<span class="ac-mode">{esc(MODE_TEXT.get(a["mode"], a["mode"]))}'
        f"{esc(conf)}</span>",
        unsafe_allow_html=True,
    )
    if a.get("explanation") and a["generated_by_language_model"]:
        st.markdown("**Language-model summary** (generated, checked for valid citations)")
    st.markdown(esc(a["text"]))
    for note in a["notes"]:
        st.markdown(f'<div class="ac-note">{esc(note)}</div>', unsafe_allow_html=True)
    if msg.get("renewed"):
        st.info("Your previous conversation had expired, so this question started a new one.")


def _sources_panel(msg: dict) -> None:
    sources = msg["answer"]["sources"]
    if not sources:
        st.caption("No sources are shown because no answer was given.")
    for s in sources:
        with st.expander(f"[{s['number']}] {s['title']} · {s['section']}", expanded=s["number"] == 1):
            st.markdown(f'<div class="ac-quote">{esc(s["quote"])}</div>', unsafe_allow_html=True)
            sim = "n/a" if s["similarity"] is None else f"{s['similarity']:.3f}"
            st.caption(f"Document `{s['doc_id']}` · chunk `{s['chunk_id']}` · cosine similarity {sim}")
    if msg["retrieval"]:
        with st.expander("All retrieved chunks and their ranks"):
            rows = [
                {
                    "rank": h["rank"],
                    "document": h["doc_id"],
                    "section": h["section"],
                    "bm25 rank": h["bm25_rank"],
                    "dense rank": h["dense_rank"],
                    "similarity": h["similarity"],
                }
                for h in msg["retrieval"]["hits"]
            ]
            st.dataframe(rows, hide_index=True, use_container_width=True)


def _memory_panel(msg: dict) -> None:
    ctx = msg["context"]
    if ctx["is_follow_up"]:
        terms = "".join(f'<span class="ac-term">{esc(t)}</span>' for t in ctx["carried_terms"]) or "none"
        st.markdown(
            f"**Follow-up detected:** {esc(ctx['reason'])}.<br>Terms carried from earlier turns: {terms}",
            unsafe_allow_html=True,
        )
        st.markdown("Query used for retrieval:")
        st.code(ctx["retrieval_query"], language=None, wrap_lines=True)
    else:
        st.markdown(f"**Stand-alone question:** {esc(ctx['reason'])}.")
    st.markdown(f"**Session memory** ({len(msg['memory'])} of {get_assistant().settings.max_turns} turns kept)")
    for i, t in enumerate(msg["memory"], start=1):
        st.markdown(f"{i}. {esc(t['question'])} " + status_badge(t["status"]), unsafe_allow_html=True)


def _latency_panel(msg: dict) -> None:
    lat = msg["latency_ms"]
    labels = {
        "retrieval_embed_ms": "Embed question",
        "retrieval_bm25_ms": "BM25 scoring",
        "retrieval_faiss_ms": "FAISS search",
        "question_check_ms": "Own-words support check",
        "generation_ms": "Answer selection",
        "total_ms": "Total",
    }
    rows = [{"step": labels[k], "milliseconds": round(v, 1)} for k, v in lat.items() if k in labels]
    st.dataframe(rows, hide_index=True, use_container_width=True)
    if msg["support"]:
        st.caption(
            "Support check: best chunk similarity {top_similarity:.3f} (query), {question_similarity:.3f} "
            "(your own words). Answers need at least {s:.3f} and {q:.3f}, values fixed on the dev set.".format(
                **msg["support"],
                s=get_assistant().settings.min_support_similarity,
                q=get_assistant().settings.min_question_similarity,
            )
        )
    st.caption("Measured on the server for this request, on a shared CPU.")


def render() -> None:
    _state()
    method, use_memory, top_k, example = _sidebar()
    page_header("AutoContext", "Automotive explanations grounded in cited sources, with conversation memory.")

    if example:
        _reset()
        for q in example:
            _ask(q, method, use_memory, top_k)

    question = st.chat_input("Ask about EV charging, batteries, driver assistance, infotainment ...", max_chars=500)
    if question:
        _ask(question, method, use_memory, top_k)
    if flash := st.session_state.pop("ac_flash", None):
        st.warning(flash)

    messages = st.session_state.ac_messages
    last = messages[-1] if messages else None
    gauges(
        [
            ("Method", method.upper() if method == "bm25" else method.capitalize()),
            ("Memory", "on" if use_memory else "off"),
            ("Turns", f"{len(last['memory']) if last else 0}/{get_assistant().settings.max_turns}"),
            ("Last answer", f"{last['latency_ms']['total_ms']:.0f} ms" if last else "-"),
            ("Generator", "extractive"),
        ]
    )

    chat, side = st.columns([3, 2], gap="large")
    with chat:
        if not messages:
            st.markdown(
                "Ask a question, or pick an example in the sidebar. Try a follow-up such as *How does cold weather "
                "affect it?* to see the memory at work."
            )
        for msg in messages:
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(esc(msg["question"]))
            with st.chat_message("assistant", avatar=":material/directions_car:"):
                _answer_block(msg)
    with side, st.container(key="ac-side"):
        if last:
            sources, memory, latency = st.tabs(["Sources", "Memory", "Latency"])
            with sources:
                _sources_panel(last)
            with memory:
                _memory_panel(last)
            with latency:
                _latency_panel(last)
        else:
            st.caption("Sources, memory and latency for the latest answer appear here.")
