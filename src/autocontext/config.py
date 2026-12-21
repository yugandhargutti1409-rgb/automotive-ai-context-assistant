"""Settings. Defaults live here; frozen evaluation values live in configs/frozen.json.

Every value can be overridden with an environment variable prefixed ``AUTOCONTEXT_``
(for example ``AUTOCONTEXT_TOP_K=8``). Nothing here is secret.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FROZEN_CONFIG = PROJECT_ROOT / "configs" / "frozen.json"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUTOCONTEXT_", extra="ignore")

    knowledge_base_dir: Path = PROJECT_ROOT / "data" / "knowledge_base"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Chunking
    max_chunk_words: int = Field(default=180, ge=40, le=1000)
    chunk_overlap_words: int = Field(default=30, ge=0, le=200)

    # Retrieval
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_depth: int = Field(default=20, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # Abstention: answer only when the best chunk is at least this similar to the question.
    min_support_similarity: float = Field(default=0.35, ge=0.0, le=1.0)
    # For follow-ups the expanded query borrows earlier terms, so the user's own words must also
    # match the knowledge base at least this well (stops "best pizza in Naples?" riding on context).
    min_question_similarity: float = Field(default=0.2, ge=0.0, le=1.0)

    # Conversation memory
    max_turns: int = Field(default=6, ge=1, le=50)
    context_turns: int = Field(default=2, ge=0, le=10)
    max_carry_terms: int = Field(default=6, ge=0, le=20)
    max_sessions: int = Field(default=500, ge=1)
    session_ttl_seconds: int = Field(default=3600, ge=60)

    # Answer generation
    max_context_chunks: int = Field(default=4, ge=1, le=10)
    max_answer_sentences: int = Field(default=4, ge=1, le=10)
    max_question_chars: int = Field(default=500, ge=20, le=4000)
    generator: str = Field(default="extractive", pattern="^(extractive|ollama|transformers)$")
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:1.5b"
    transformers_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    llm_timeout_seconds: float = Field(default=120.0, gt=0)


def load_settings(**overrides) -> Settings:
    """Precedence: explicit overrides, then AUTOCONTEXT_* environment variables, then
    configs/frozen.json (the values fixed before the held-out run), then the defaults above."""
    settings = Settings(**overrides)
    if not FROZEN_CONFIG.exists():
        return settings
    frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))["settings"]
    unset = {k: v for k, v in frozen.items() if k not in settings.model_fields_set}
    return settings.model_copy(update=Settings(**{**settings.model_dump(), **unset}).model_dump())
