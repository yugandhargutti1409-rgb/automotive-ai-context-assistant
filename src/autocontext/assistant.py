"""The assistant pipeline for one question in one session.

guard -> contextualise (memory) -> retrieve -> abstain if support is weak -> answer -> remember
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from autocontext.config import Settings
from autocontext.generation.answers import INSUFFICIENT, Answer, Source, confidence_label, extractive_answer
from autocontext.generation.guard import check_request, out_of_scope_request
from autocontext.generation.llm import (
    INSUFFICIENT_TOKEN,
    SYSTEM_PROMPT,
    LLMBackend,
    LLMError,
    build_user_prompt,
    validate_citations,
)
from autocontext.index.store import KnowledgeIndex
from autocontext.memory.contextualizer import Contextualizer, ContextualQuery
from autocontext.memory.sessions import SessionStore, Turn
from autocontext.retrieval.retrievers import Method, RetrievalResult, Retriever


class InvalidQuestion(ValueError):
    """The question is empty or too long."""


@dataclass
class AssistantResponse:
    session_id: str
    question: str
    answer: Answer
    context: ContextualQuery
    retrieval: RetrievalResult | None
    memory: list[Turn]
    latency_ms: dict[str, float] = field(default_factory=dict)
    support: dict[str, float] = field(default_factory=dict)  # similarities behind the abstention decision


class Assistant:
    def __init__(
        self,
        index: KnowledgeIndex,
        settings: Settings,
        llm: LLMBackend | None = None,
        sessions: SessionStore | None = None,
    ):
        self.index = index
        self.settings = settings
        self.retriever = Retriever(index, settings.candidate_depth, settings.rrf_k)
        self.contextualizer = Contextualizer(index.bm25, settings.context_turns, settings.max_carry_terms)
        self.sessions = sessions or SessionStore(
            settings.max_sessions, settings.session_ttl_seconds, settings.max_turns
        )
        self.llm = llm

    def validate(self, question: str) -> str:
        cleaned = " ".join(question.split())
        if not cleaned:
            raise InvalidQuestion("The question is empty.")
        if len(cleaned) > self.settings.max_question_chars:
            raise InvalidQuestion(f"The question is longer than {self.settings.max_question_chars} characters.")
        return cleaned

    def ask(
        self,
        question: str,
        session_id: str | None = None,
        method: Method = "hybrid",
        use_memory: bool = True,
        top_k: int | None = None,
    ) -> AssistantResponse:
        start = time.perf_counter()
        question = self.validate(question)
        session = self.sessions.get_or_create(session_id)
        history = session.recent(self.settings.context_turns) if use_memory else []
        k = top_k or self.settings.top_k
        timings: dict[str, float] = {}

        decision = check_request(question)
        context = self.contextualizer.contextualize(question, history)
        if not decision.allowed:
            answer = Answer("refused", decision.message, "none", notes=["safety policy"])
            return self._finish(session, question, answer, context, None, timings, start)

        excluded = out_of_scope_request(question)
        if excluded:
            answer = Answer(
                "insufficient_information",
                INSUFFICIENT,
                "none",
                notes=[f"The knowledge base does not contain {excluded} by design."],
            )
            return self._finish(session, question, answer, context, None, timings, start)

        retrieval = self.retriever.search(context.retrieval_query, method, k)
        timings.update({f"retrieval_{k_}": v for k_, v in retrieval.timings.items()})
        timings["retrieval_ms"] = retrieval.latency_ms
        notes = (
            ["The question contained an instruction to change the assistant's rules; it was ignored."]
            if decision.override_attempt
            else []
        )

        question_similarity = retrieval.top_similarity
        if context.is_follow_up:
            t = time.perf_counter()
            question_similarity = float((self.index.vectors @ self.index.embedder.embed([question])[0]).max())
            timings["question_check_ms"] = (time.perf_counter() - t) * 1000
        support = {"top_similarity": retrieval.top_similarity, "question_similarity": question_similarity}
        if (
            retrieval.top_similarity < self.settings.min_support_similarity
            or question_similarity < self.settings.min_question_similarity
        ):
            answer = Answer("insufficient_information", INSUFFICIENT, "none", confidence="none", notes=notes)
            return self._finish(session, question, answer, context, retrieval, timings, start, support)

        t = time.perf_counter()
        answer = self._generate(question, context, retrieval, history)
        answer.notes = notes + answer.notes
        timings["generation_ms"] = (time.perf_counter() - t) * 1000
        return self._finish(session, question, answer, context, retrieval, timings, start, support)

    def _generate(
        self, question: str, context: ContextualQuery, retrieval: RetrievalResult, history: list[Turn]
    ) -> Answer:
        s = self.settings
        hits = retrieval.hits[: s.max_context_chunks]
        confidence = confidence_label(retrieval.top_similarity, s.min_support_similarity)
        # Sentence selection uses the expanded query, so follow-ups pick evidence about the topic.
        text, sources = extractive_answer(
            context.retrieval_query, hits, self.index.embedder, s.max_context_chunks, s.max_answer_sentences
        )
        extractive = (
            Answer("answered", text, "extractive", sources, confidence=confidence)
            if text
            else Answer("insufficient_information", INSUFFICIENT, "none")
        )
        if self.llm is None:
            return extractive

        prompt = build_user_prompt(question, hits, history)
        try:
            generated = self.llm.generate(SYSTEM_PROMPT, prompt)
        except LLMError as exc:
            extractive.notes.append(f"Language model unavailable ({exc}); showing the extractive answer.")
            return extractive
        if INSUFFICIENT_TOKEN in generated:
            return Answer(
                "insufficient_information",
                INSUFFICIENT,
                self.llm.name,
                notes=["The language model found no answer in the retrieved sources."],
            )
        cited = validate_citations(generated, len(hits))
        if not cited:
            extractive.notes.append(
                "The language model's answer cited no valid source; showing the extractive answer instead."
            )
            return extractive
        llm_sources = [
            Source(
                n,
                hits[n - 1].chunk.chunk_id,
                hits[n - 1].chunk.doc_id,
                hits[n - 1].chunk.title,
                hits[n - 1].chunk.section,
                hits[n - 1].chunk.text,
                hits[n - 1].similarity,
            )
            for n in cited
        ]
        return Answer("answered", generated, self.llm.name, llm_sources, explanation=generated, confidence=confidence)

    def _finish(
        self, session, question, answer, context, retrieval, timings, start, support: dict[str, float] | None = None
    ) -> AssistantResponse:
        session.add(
            Turn(
                question,
                context.retrieval_query,
                answer.text,
                answer.status,
                answer.cited_doc_ids,
                context.carried_terms,
            )
        )
        timings["total_ms"] = (time.perf_counter() - start) * 1000
        return AssistantResponse(
            session.id, question, answer, context, retrieval, list(session.turns), timings, support or {}
        )
