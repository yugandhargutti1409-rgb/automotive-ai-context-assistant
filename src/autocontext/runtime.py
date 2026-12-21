"""Builds a ready assistant from settings (shared by the CLI, the API and the Streamlit app)."""

from __future__ import annotations

from autocontext.assistant import Assistant
from autocontext.config import Settings
from autocontext.generation.llm import LLMBackend, OllamaBackend, TransformersBackend
from autocontext.index.embeddings import SentenceTransformerEmbedder
from autocontext.index.store import KnowledgeIndex, load_index


def load_knowledge_index(settings: Settings) -> KnowledgeIndex:
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    return load_index(settings.index_dir, embedder, settings.bm25_k1, settings.bm25_b)


def make_llm(settings: Settings) -> LLMBackend | None:
    if settings.generator == "ollama":
        return OllamaBackend(settings.ollama_url, settings.ollama_model, settings.llm_timeout_seconds)
    if settings.generator == "transformers":
        return TransformersBackend(settings.transformers_model)
    return None


def build_assistant(settings: Settings, index: KnowledgeIndex | None = None) -> Assistant:
    return Assistant(index or load_knowledge_index(settings), settings, make_llm(settings))
