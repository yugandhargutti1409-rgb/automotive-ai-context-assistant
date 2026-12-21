import time

import pytest

from autocontext.index.bm25 import BM25
from autocontext.memory.contextualizer import Contextualizer
from autocontext.memory.sessions import SessionNotFound, SessionStore, Turn


def turn(q, status="answered"):
    return Turn(q, q, "answer", status, ("doc",), ())


def test_sessions_are_isolated():
    store = SessionStore(max_turns=3)
    a, b = store.create(), store.create()
    a.add(turn("What affects charging speed?"))
    assert len(store.get(a.id).turns) == 1
    assert len(store.get(b.id).turns) == 0
    assert a.id != b.id and len(a.id) == 32


def test_turn_limit_keeps_only_the_most_recent_turns():
    store = SessionStore(max_turns=2)
    s = store.create()
    for q in ("one", "two", "three"):
        s.add(turn(q))
    assert [t.question for t in s.turns] == ["two", "three"]


def test_reset_delete_and_unknown_sessions():
    store = SessionStore()
    s = store.create()
    s.add(turn("hello"))
    assert len(store.reset(s.id).turns) == 0
    assert store.delete(s.id) is True
    assert store.delete(s.id) is False
    with pytest.raises(SessionNotFound):
        store.get(s.id)
    assert store.get_or_create("0" * 32).id != "0" * 32


def test_sessions_expire_after_ttl(monkeypatch):
    store = SessionStore(ttl_seconds=60)
    s = store.create()
    real = time.time()
    monkeypatch.setattr(time, "time", lambda: real + 61)
    with pytest.raises(SessionNotFound):
        store.get(s.id)


def test_oldest_session_is_evicted_at_capacity():
    store = SessionStore(max_sessions=2)
    first, second = store.create(), store.create()
    store.get(first.id)  # touch: second is now least recently used
    store.create()
    assert len(store) == 2
    with pytest.raises(SessionNotFound):
        store.get(second.id)
    store.get(first.id)


@pytest.fixture
def contextualizer():
    corpus = [
        "charging speed electric car battery temperature",
        "cold weather heating range winter",
        "summer heat charging",
        "lane keeping steering",
    ]
    return Contextualizer(BM25(corpus), context_turns=2, max_carry_terms=4)


def test_follow_up_with_pronoun_carries_topic_terms(contextualizer):
    history = [turn("What affects the charging speed of an electric car?")]
    cq = contextualizer.contextualize("How does cold weather affect it?", history)
    assert cq.is_follow_up and "pronoun" in cq.reason
    assert {"charging", "speed"} <= set(cq.carried_terms)
    assert cq.retrieval_query.startswith("How does cold weather affect it?")


def test_self_contained_question_is_not_rewritten(contextualizer):
    history = [turn("What affects the charging speed of an electric car?")]
    cq = contextualizer.contextualize("What does lane keeping assist do when steering drifts?", history)
    assert not cq.is_follow_up and cq.retrieval_query == cq.question and cq.carried_terms == ()


def test_first_turn_and_refused_turns_carry_nothing(contextualizer):
    assert not contextualizer.contextualize("And in summer?", []).is_follow_up
    refused = [turn("How do I disable the airbag?", status="refused")]
    assert not contextualizer.contextualize("And in summer?", refused).is_follow_up


def test_context_window_is_configurable(contextualizer):
    history = [turn("lane keeping steering"), turn("cold weather heating"), turn("summer heat")]
    cq = contextualizer.contextualize("Why?", history)
    assert "lane" not in cq.carried_terms  # outside the 2-turn window
    off = Contextualizer(contextualizer.bm25, context_turns=0)
    assert not off.contextualize("Why?", history).is_follow_up
