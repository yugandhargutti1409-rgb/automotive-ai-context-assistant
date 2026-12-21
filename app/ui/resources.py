"""Cached heavy resources shared by all browser sessions of one Streamlit process."""

from __future__ import annotations

import json

import streamlit as st

from autocontext.config import FROZEN_CONFIG, PROJECT_ROOT, load_settings


@st.cache_resource(show_spinner="Loading the embedding model and the knowledge index ...")
def get_assistant():
    from autocontext.runtime import build_assistant

    # The hosted demo is retrieval plus extractive answers; no language model runs on free hosting.
    return build_assistant(load_settings(generator="extractive"))


@st.cache_data
def load_report(split: str) -> dict | None:
    path = PROJECT_ROOT / "reports" / f"eval_{split}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def load_frozen() -> dict | None:
    return json.loads(FROZEN_CONFIG.read_text(encoding="utf-8")) if FROZEN_CONFIG.exists() else None
