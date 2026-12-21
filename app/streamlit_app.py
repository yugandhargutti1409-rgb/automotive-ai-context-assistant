"""AutoContext Streamlit app: entry point and navigation."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st  # noqa: E402

from app.ui import assistant_page, evaluation_page, knowledge_page, methodology_page  # noqa: E402
from app.ui.style import inject_css  # noqa: E402

st.set_page_config(page_title="AutoContext", page_icon=":material/directions_car:", layout="wide")
inject_css()

pages = [
    st.Page(assistant_page.render, title="Assistant", icon=":material/forum:", url_path="assistant", default=True),
    st.Page(evaluation_page.render, title="Evaluation", icon=":material/speed:", url_path="evaluation"),
    st.Page(knowledge_page.render, title="Knowledge base", icon=":material/menu_book:", url_path="knowledge-base"),
    st.Page(methodology_page.render, title="Methodology", icon=":material/schema:", url_path="methodology"),
]
st.navigation(pages, position="top").run()
