"""Knowledge base page: documents with provenance, and a side-by-side search of the three methods."""

from __future__ import annotations

import streamlit as st

from app.ui.resources import get_assistant
from app.ui.style import page_header

METHODS = ("bm25", "dense", "hybrid")


def render() -> None:
    page_header("Knowledge base", "Original explainer documents written for this project, with their references.")
    assistant = get_assistant()
    counts: dict[str, int] = {}
    for c in assistant.index.chunks:
        counts[c.doc_id] = counts.get(c.doc_id, 0) + 1
    manifest = assistant.index.manifest
    st.caption(
        f"{len(assistant.index.documents)} documents · {len(assistant.index.chunks)} chunks · embedding model "
        f"`{manifest['embedding_model']}` · {len(manifest.get('duplicates', []))} duplicate chunks removed · "
        f"{len(manifest.get('quarantined', []))} chunks quarantined for instruction-like text"
    )

    st.subheader("Compare retrieval methods")
    query = st.text_input("Search query", value="cold battery fast charging", max_chars=300)
    if query.strip():
        cols = st.columns(3)
        for col, method in zip(cols, METHODS, strict=True):
            result = assistant.retriever.search(query, method, k=5)
            with col:
                st.markdown(
                    f"**{method.upper() if method == 'bm25' else method.capitalize()}** · {result.latency_ms:.0f} ms"
                )
                for h in result.hits:
                    st.markdown(f"{h.rank}. `{h.chunk.doc_id}`  \n{h.chunk.section}")

    st.subheader("Documents")
    st.dataframe(
        [
            {
                "title": d["title"],
                "topic": d["topic"],
                "chunks": counts.get(doc_id, 0),
                "file": d["path"],
                "references": " ; ".join(d["references"]),
            }
            for doc_id, d in sorted(assistant.index.documents.items(), key=lambda x: (x[1]["topic"], x[1]["title"]))
        ],
        hide_index=True,
        use_container_width=True,
        column_config={"references": st.column_config.TextColumn("References (background reading)", width="large")},
    )
    st.caption(
        "The documents were written from general, public knowledge. The references are pointers for further "
        "reading; no text was copied from them, and no manufacturer manuals or restricted documentation are included."
    )
