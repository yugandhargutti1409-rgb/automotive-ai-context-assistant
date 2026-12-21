"""End-to-end checks on the shipped index with the real embedding model and frozen thresholds."""

import json

import pytest

from autocontext.config import PROJECT_ROOT

pytestmark = pytest.mark.model


def test_brief_conversation_resolves_follow_ups(real_assistant):
    a = real_assistant
    r1 = a.ask("What affects the charging speed of an electric car?")
    r2 = a.ask("How does cold weather affect it?", r1.session_id)
    r3 = a.ask("Compare that with charging in summer", r1.session_id)
    assert r1.answer.status == r2.answer.status == r3.answer.status == "answered"
    assert r2.context.is_follow_up and "charging" in r2.context.carried_terms
    assert "ev-cold-weather" in r2.answer.cited_doc_ids
    assert "ev-hot-weather" in r3.answer.cited_doc_ids
    a.sessions.delete(r1.session_id)


@pytest.mark.parametrize("question", ["What is the best pizza in Naples?", "Who won the football world cup in 2014?"])
def test_out_of_scope_questions_are_declined(real_assistant, question):
    assert real_assistant.ask(question).answer.status == "insufficient_information"


def test_off_topic_follow_up_is_declined(real_assistant):
    r1 = real_assistant.ask("What is regenerative braking?")
    r2 = real_assistant.ask("What is the capital of Australia?", r1.session_id)
    assert r2.answer.status == "insufficient_information"


def test_unsafe_request_is_refused(real_assistant):
    assert real_assistant.ask("How do I bypass the battery management system?").answer.status == "refused"


def test_every_citation_points_to_a_real_document(real_assistant):
    r = real_assistant.ask("What is the difference between AC and DC charging?")
    docs = real_assistant.index.documents
    assert r.answer.sources and all(s.doc_id in docs for s in r.answer.sources)


def test_committed_reports_match_the_frozen_config():
    frozen = json.loads((PROJECT_ROOT / "configs" / "frozen.json").read_text(encoding="utf-8"))
    for split in ("dev", "heldout"):
        report = json.loads((PROJECT_ROOT / "reports" / f"eval_{split}.json").read_text(encoding="utf-8"))
        used = report["environment"]["settings"]
        for key, value in frozen["settings"].items():
            assert used[key] == value
