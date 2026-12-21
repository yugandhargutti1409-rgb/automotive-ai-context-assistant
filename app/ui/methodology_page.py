"""Methodology page: how a question flows through the system, and what the system does not do."""

from __future__ import annotations

import streamlit as st

from app.ui.resources import get_assistant, load_frozen
from app.ui.style import page_header

PIPELINE = """
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#B8C2CE", fontname="Helvetica", fontsize=11];
  edge [color="#5B6573", fontname="Helvetica", fontsize=10];
  q [label="Question", fillcolor="#E3F2F3", color="#0B6E79"];
  g [label="Safety and\\nscope checks"];
  m [label="Session memory\\n(follow-up rewrite)"];
  b [label="BM25"]; d [label="Dense\\nMiniLM + FAISS"];
  f [label="Reciprocal\\nrank fusion"];
  s [label="Support check\\n(thresholds from dev)"];
  a [label="Extractive answer\\nwith citations", fillcolor="#E3F2F3", color="#0B6E79"];
  r [label="Refuse or\\n'not enough information'", fillcolor="#FFF4DC", color="#8A5A00"];
  q -> g -> m; m -> b; m -> d; b -> f; d -> f; f -> s; s -> a [label="supported"];
  s -> r [label="weak"]; g -> r [label="unsafe or\\nout of scope"];
}
"""


def render() -> None:
    page_header("Methodology", "How AutoContext answers, how it was evaluated, and where it stops.")
    st.graphviz_chart(PIPELINE, use_container_width=True)
    s = get_assistant().settings
    frozen = load_frozen() or {"settings": {}}

    st.subheader("Pipeline")
    st.markdown(f"""
1. **Checks before retrieval.** Requests to disable, bypass or repair safety-critical or high-voltage systems are
   refused. Questions about prices, market statistics, current model-specific figures or brand rankings are
   declined, because the knowledge base does not contain them by design.
2. **Memory.** Each browser session has its own in-memory conversation (last {s.max_turns} turns, expires after
   {s.session_ttl_seconds // 60} minutes of inactivity, never written to disk). A question with a pronoun such as
   *it* or *that*, a follow-up opening, or very few content words borrows up to {s.max_carry_terms} informative
   terms from the last {s.context_turns} answered turns. Only retrieval sees the expanded query.
3. **Retrieval.** BM25 and dense search each rank the top {s.candidate_depth} chunks; hybrid mode fuses them with
   reciprocal rank fusion (k = {s.rrf_k}).
4. **Support check.** The best chunk must reach cosine similarity {frozen["settings"].get("min_support_similarity")}
   and, for follow-ups, the user's own words must reach {frozen["settings"].get("min_question_similarity")}.
   Both values were chosen on the dev split only.
5. **Answer.** The hosted demo quotes the most relevant sentences from the top chunks and numbers each citation.
   No language model runs on the free hosting tier, so nothing is paraphrased or invented. Locally, an optional
   Ollama or transformers model can write a summary; it only sees the retrieved sources, must cite them, and its
   text is shown separately from the quoted evidence.
""")

    st.subheader("Evaluation protocol")
    st.markdown("""
- 26 documents, 73 conversations (dev 35, held-out 38) covering single-turn, multi-turn, similar-terminology,
  ambiguous, out-of-scope, unanswerable, safety and prompt-injection questions.
- The held-out set was committed before any tuning and run once, after the thresholds were frozen.
- Metrics: Recall@5, Precision@5, MRR and Hit@1 at document level; unsupported-answer and false-abstention rates;
  citation precision; follow-up retrieval with and without memory; latency.
""")

    st.subheader("Limitations")
    st.markdown("""
- The corpus is small, and the same person wrote the documents, the questions and the relevance labels. Real user
  questions would use more varied wording; the scores are a regression baseline, not a benchmark.
- The safety and scope checks are keyword patterns. They catch the phrasings they were written for and will miss
  others, which is why answers are also limited to quoted knowledge-base text.
- Extractive answers can be choppy and may quote a nearby but less relevant sentence.
- Relevance is judged per document, not per sentence.
- This is not certified diagnostic or repair software. Always follow the vehicle's owner's manual and qualified
  workshops.
""")
