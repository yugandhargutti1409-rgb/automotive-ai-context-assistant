"""Visual style: a light instrument-cluster look (graphite text, teal accent, monospace readouts)."""

from __future__ import annotations

import html

import streamlit as st

ACCENT = "#0B6E79"
INK = "#14181F"
MUTED = "#5B6573"
SERIES = {"hybrid": "#257de0", "bm25": "#f47230", "dense": "#00b894"}  # validated categorical slots 1-3
STATUS = {
    "answered": ("Grounded answer", "#0B6E79", "#E3F2F3"),
    "insufficient_information": ("Not enough information", "#8A5A00", "#FFF4DC"),
    "refused": ("Declined for safety", "#A12A2B", "#FDE8E8"),
}

CSS = f"""
<style>
.block-container {{padding-top: 2.2rem; max-width: 1280px;}}
h1, h2, h3 {{letter-spacing: -0.01em; color: {INK};}}
.ac-cluster {{display: flex; gap: .5rem; flex-wrap: wrap; margin: .2rem 0 1rem 0;}}
.ac-gauge {{background: #FFFFFF; border: 1px solid #D5DBE3; border-radius: 10px; padding: .45rem .8rem;
  min-width: 118px;}}
.ac-gauge .label {{font-size: .68rem; text-transform: uppercase; letter-spacing: .08em; color: {MUTED};}}
.ac-gauge .value {{font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 1.02rem;
  color: {INK}; font-weight: 600;}}
.ac-badge {{display: inline-block; border-radius: 999px; padding: .1rem .6rem; font-size: .78rem; font-weight: 600;
  margin-right: .35rem;}}
.ac-mode {{font-size: .78rem; color: {MUTED};}}
.ac-quote {{border-left: 3px solid {ACCENT}; padding: .2rem .7rem; color: #2A313B; font-size: .9rem;
  background: #FFFFFF; border-radius: 0 6px 6px 0;}}
.ac-term {{display: inline-block; font-family: ui-monospace, Consolas, monospace; font-size: .78rem;
  background: #E3F2F3; color: {ACCENT}; border-radius: 4px; padding: 0 .35rem; margin: 0 .2rem .2rem 0;}}
.ac-note {{font-size: .82rem; color: {MUTED};}}
[data-testid="stLayoutWrapper"]:has(> .st-key-ac-side) {{position: sticky; top: 3.4rem; align-self: flex-start;
  max-height: calc(100vh - 4.5rem); overflow-y: auto;}}
.ac-strip {{height: 4px; border-radius: 2px; background: linear-gradient(90deg, {ACCENT} 0%, #257de0 100%);
  margin-bottom: .6rem; width: 120px;}}
</style>
"""


def inject_css() -> None:
    st.html(CSS)  # st.html keeps selectors such as ">" intact (markdown would escape them)


def esc(text: object) -> str:
    return html.escape(str(text))


def gauges(items: list[tuple[str, str]]) -> None:
    cells = "".join(
        f'<div class="ac-gauge"><div class="label">{esc(k)}</div><div class="value">{esc(v)}</div></div>'
        for k, v in items
    )
    st.markdown(f'<div class="ac-cluster">{cells}</div>', unsafe_allow_html=True)


def status_badge(status: str) -> str:
    label, fg, bg = STATUS.get(status, (status, INK, "#EEE"))
    return f'<span class="ac-badge" style="color:{fg};background:{bg}">{esc(label)}</span>'


def page_header(title: str, subtitle: str) -> None:
    st.markdown('<div class="ac-strip"></div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)
