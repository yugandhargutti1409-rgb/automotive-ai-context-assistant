"""Shared fixtures. Fast tests use a small synthetic knowledge base and the deterministic
hashing embedder; tests marked `model` load the real MiniLM index from data/index."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from autocontext.assistant import Assistant
from autocontext.config import Settings
from autocontext.index.embeddings import HashingEmbedder
from autocontext.index.store import build_index

DOCS = {
    "charging-speed": (
        "Charging speed",
        "charging",
        """
        # Charging speed
        Charging speed depends on several limits.

        ## Battery temperature
        A cold battery charges slowly because the battery management system limits current. Preconditioning warms
        the battery before fast charging.

        ## State of charge
        Charging power falls above eighty percent state of charge, so the last part takes longer.
        """,
    ),
    "cold-weather": (
        "Cold weather",
        "climate",
        """
        # Cold weather
        Cold weather reduces range because heating the cabin and the battery uses energy.

        ## Heat pumps
        A heat pump moves heat and uses less electricity than a resistive heater in winter.
        """,
    ),
    "hot-weather": (
        "Hot weather and summer",
        "climate",
        """
        # Hot weather
        In summer the battery starts warm, so fast charging begins quickly, but extreme heat can reduce charging
        power during long sessions to protect the cells.
        """,
    ),
    "lane-assist": (
        "Lane assistance",
        "adas",
        """
        # Lane assistance
        Lane keeping assist corrects the steering near the lane edge. Lane centring steers continuously to keep the
        car in the middle of the lane. The driver remains responsible at all times.
        """,
    ),
}


def write_kb(directory: Path, docs: dict = DOCS) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for doc_id, (title, topic, body) in docs.items():
        (directory / f"{doc_id}.md").write_text(
            f"---\nid: {doc_id}\ntitle: {title}\ntopic: {topic}\nreferences:\n  - https://example.org/{doc_id}\n---\n"
            + textwrap.dedent(body).strip()
            + "\n",
            encoding="utf-8",
        )
    return directory


@pytest.fixture
def kb_dir(tmp_path: Path) -> Path:
    return write_kb(tmp_path / "kb")


@pytest.fixture
def small_index(kb_dir: Path):
    index, _ = build_index(kb_dir, HashingEmbedder(512), max_words=60, overlap=10)
    return index


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        index_dir=tmp_path / "index",
        min_support_similarity=0.05,
        min_question_similarity=0.02,
        max_turns=4,
        context_turns=2,
    )


@pytest.fixture
def assistant(small_index, settings) -> Assistant:
    return Assistant(small_index, settings)


@pytest.fixture(scope="session")
def real_assistant():
    """The shipped index with the real embedding model and frozen thresholds."""
    from autocontext.config import load_settings
    from autocontext.runtime import build_assistant

    return build_assistant(load_settings(generator="extractive"))
