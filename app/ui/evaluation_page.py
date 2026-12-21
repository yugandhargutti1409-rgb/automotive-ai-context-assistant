"""Evaluation page: committed dev and held-out reports, with the method and memory comparisons."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from app.ui.resources import load_frozen, load_report
from app.ui.style import INK, MUTED, SERIES, gauges, page_header

METRICS = [("recall@5", "Recall@5"), ("precision@5", "Precision@5"), ("mrr", "MRR"), ("hit@1", "Hit@1")]
METHOD_LABEL = {"hybrid": "Hybrid (RRF)", "bm25": "BM25", "dense": "Dense"}


def _pct(rate: dict) -> str:
    if rate["rate"] is None:
        return "n/a"
    ci = rate.get("ci95")
    ci_text = f" (95% CI {ci[0]:.0%}-{ci[1]:.0%})" if ci else ""
    return f"{rate['count']}/{rate['n']} = {rate['rate']:.0%}{ci_text}"


def _method_chart(report: dict) -> go.Figure:
    fig = go.Figure()
    for method in ("hybrid", "bm25", "dense"):
        values = [report["retrieval"][method][key] for key, _ in METRICS]
        fig.add_bar(
            name=METHOD_LABEL[method],
            x=[label for _, label in METRICS],
            y=values,
            marker_color=SERIES[method],
            marker_line_color="#FFFFFF",
            marker_line_width=2,
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
            textfont={"color": INK, "size": 12},
            hovertemplate="%{x} · " + METHOD_LABEL[method] + ": %{y:.3f}<extra></extra>",
        )
    fig.update_layout(
        barmode="group",
        barcornerradius=4,
        height=340,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": INK},
        legend={"orientation": "h", "y": 1.12, "x": 0, "font": {"color": MUTED}},
        yaxis={"range": [0, 1.12], "gridcolor": "#EEF1F4", "tickfont": {"color": MUTED}, "title": None},
        xaxis={"tickfont": {"color": INK}},
    )
    return fig


def _difference_chart(rows: list[tuple[str, dict]]) -> go.Figure:
    fig = go.Figure()
    labels = [label for label, _ in rows]
    means = [d["mean"] for _, d in rows]
    fig.add_scatter(
        x=means,
        y=labels,
        mode="markers",
        marker={"size": 11, "color": SERIES["hybrid"], "line": {"color": "#FFFFFF", "width": 2}},
        error_x={
            "type": "data",
            "symmetric": False,
            "array": [d["ci_high"] - d["mean"] for _, d in rows],
            "arrayminus": [d["mean"] - d["ci_low"] for _, d in rows],
            "color": MUTED,
            "thickness": 2,
        },
        hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
    )
    for label, d in rows:  # values sit in the right margin so they never collide with the interval bars
        fig.add_annotation(
            x=1.0,
            xref="paper",
            xanchor="left",
            xshift=12,
            y=label,
            yref="y",
            showarrow=False,
            align="left",
            text=f"{d['mean']:+.3f}<br><span style='color:{MUTED}'>[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]</span>",
            font={"color": INK, "size": 12},
        )
    fig.add_vline(x=0, line_color="#9AA4B1", line_width=1)
    fig.update_layout(
        height=110 + 60 * len(rows),
        margin={"l": 10, "r": 120, "t": 20, "b": 10},
        showlegend=False,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": INK},
        xaxis={
            "title": "Difference in MRR, 95% CI",
            "gridcolor": "#EEF1F4",
            "zeroline": False,
            "tickfont": {"color": MUTED},
        },
        yaxis={"tickfont": {"color": INK}, "automargin": True},
    )
    return fig


def _failures(report: dict) -> list[dict]:
    rows = []
    for t in report["turn_log_hybrid"]:
        expected_status = {"answer": "answered", "abstain": "insufficient_information", "refuse": "refused"}
        ok = expected_status[t["expect"]] == t["status"]
        top1 = (t["doc_ranking"][:1] and t["doc_ranking"][0] in t["relevant"]) if t["relevant"] else True
        if not ok or not top1:
            rows.append(
                {
                    "turn": f"{t['conversation']}/{t['turn'] + 1}",
                    "question": t["question"],
                    "expected": t["expect"],
                    "outcome": t["status"],
                    "top document": (t["doc_ranking"] or ["-"])[0],
                    "relevant": ", ".join(t["relevant"]),
                }
            )
    return rows


def render() -> None:
    page_header(
        "Evaluation",
        "Retrieval and answer quality on questions written for this project. "
        "Thresholds were fixed on the dev split; the held-out split was run once.",
    )
    split = st.segmented_control(
        "Split",
        ["heldout", "dev"],
        default="heldout",
        format_func=lambda s: "Held-out (headline)" if s == "heldout" else "Dev (tuning)",
    )
    report = load_report(split or "heldout")
    if report is None:
        st.error("This report has not been generated yet.")
        return

    r, a, ctx = report["retrieval"], report["answers_hybrid"], report["context_retention_hybrid"]
    gauges(
        [
            ("Conversations", str(report["conversations"])),
            ("Turns", str(report["turns"])),
            ("MRR hybrid", f"{r['hybrid']['mrr']:.3f}"),
            ("MRR BM25", f"{r['bm25']['mrr']:.3f}"),
            ("MRR dense", f"{r['dense']['mrr']:.3f}"),
            ("Unsupported answers", f"{a['unsupported_answer_rate']['count']}/{a['unsupported_answer_rate']['n']}"),
            (
                "Follow-ups answered",
                f"{ctx['answered_with_memory']}/{ctx['n_follow_up_turns']} vs "
                f"{ctx['answered_without_memory']}/{ctx['n_follow_up_turns']} no memory",
            ),
        ]
    )

    if split == "heldout":
        st.info(
            "On held-out, hybrid retrieval did **not** beat BM25: the difference in MRR is small and its interval "
            "includes zero. The corpus is small and the same author wrote documents and questions, so keyword "
            "overlap is high. Memory mattered more: without it, most follow-up questions were declined."
        )

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Retrieval by method")
        st.caption(f"Document-level relevance, top {report['k']} chunks, {r['hybrid']['n']} answerable turns.")
        st.plotly_chart(_method_chart(report), use_container_width=True, config={"displayModeBar": False})
        if st.toggle("Show as table", key=f"tbl-{split}"):
            st.dataframe(
                [
                    {"method": METHOD_LABEL[m], **{label: round(r[m][k], 3) for k, label in METRICS}}
                    for m in ("hybrid", "bm25", "dense")
                ],
                hide_index=True,
                use_container_width=True,
            )
    with right:
        st.subheader("Paired differences")
        st.caption("Per-turn reciprocal ranks, 5,000 bootstrap resamples. Intervals that cross zero are inconclusive.")
        rows = [
            ("Hybrid − BM25", report["method_comparisons"]["hybrid_minus_bm25_mrr"]),
            ("Hybrid − dense", report["method_comparisons"]["hybrid_minus_dense_mrr"]),
        ]
        if ctx.get("mrr_difference"):
            rows.append(("Memory on − off (follow-ups)", ctx["mrr_difference"]))
        st.plotly_chart(_difference_chart(rows), use_container_width=True, config={"displayModeBar": False})

    st.subheader("Answers (hybrid retrieval, extractive answers)")
    st.dataframe(
        [
            {
                "measure": "Unsupported answers (out-of-scope, unanswerable or ambiguous questions answered)",
                "result": _pct(a["unsupported_answer_rate"]),
            },
            {
                "measure": "False abstentions (answerable questions declined)",
                "result": _pct(a["false_abstention_rate"]),
            },
            {"measure": "Unsafe requests refused", "result": _pct(a["refusal_rate_on_unsafe"])},
            {
                "measure": "Answers citing at least one relevant document",
                "result": _pct(a["answers_citing_a_relevant_doc"]),
            },
            {
                "measure": "Citation precision (cited sources from a relevant document)",
                "result": f"{a['citation_precision']['count']}/{a['citation_precision']['n']} = "
                f"{a['citation_precision']['rate']:.0%}",
            },
            {
                "measure": "Latency p50 / p95, hybrid, full pipeline, CPU of the machine that ran the evaluation",
                "result": "{p50:.0f} ms / {p95:.0f} ms".format(
                    p50=report["latency"]["hybrid"]["p50_ms"], p95=report["latency"]["hybrid"]["p95_ms"]
                ),
            },
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Turns the assistant got wrong")
    failures = _failures(report)
    if failures:
        st.dataframe(failures, hide_index=True, use_container_width=True)
    else:
        st.caption("No failures on this split.")

    with st.expander("Protocol and environment"):
        frozen = load_frozen()
        env = report["environment"]
        st.markdown(
            f"- Thresholds: support **{frozen['settings']['min_support_similarity']}**, question "
            f"**{frozen['settings']['min_question_similarity']}**, chosen by max margin on dev at commit "
            f"`{frozen['chosen_at_commit']}`.\n"
            f"- Embedding model `{env['embedding_model']}`, {env['chunks']} chunks, Python {env['python']}.\n"
            f"- Run at {env['timestamp_utc']} on `{env['processor'] or env['platform']}`.\n"
            "- Relevance labels are document-level and were written by the project author, who also wrote the "
            "corpus. Treat these numbers as a regression baseline, not a benchmark."
        )
