# Architecture

AutoContext is a single Python package (`src/autocontext`) with two front ends: a Streamlit app and a FastAPI service. Both call the same `Assistant` object, so the hosted demo, the API and the evaluation all run identical code.

## Components

| Module | Responsibility |
|---|---|
| `ingest/documents.py` | Parses Markdown files with YAML front matter (`id`, `title`, `topic`, `references`), validates them, normalises text (NFKC, invisible characters, whitespace), splits documents into section-based chunks of at most 180 words with 30 words of overlap, drops duplicate chunks by content hash, and quarantines chunks with instruction-like text. |
| `index/text.py` | Tokeniser shared by BM25, the contextualiser and answer selection. Keeps technical tokens such as `v2g`, `0-100` and `7.4`. |
| `index/bm25.py` | Okapi BM25 (k1 = 1.5, b = 0.75), written out in full so every scoring step can be tested. |
| `index/embeddings.py` | Sentence Transformers on the CPU (`all-MiniLM-L6-v2`, 384 dimensions, normalised), plus a deterministic hashing embedder used by fast tests. |
| `index/store.py` | Builds, saves and loads the index (`chunks.jsonl`, `embeddings.npy`, `manifest.json`). FAISS `IndexFlatIP` gives exact cosine search. Loading checks the embedding model name and a SHA-256 of the chunks, so a stale index fails loudly. |
| `retrieval/retrievers.py` | BM25, dense and hybrid search. Hybrid uses reciprocal rank fusion over the top 20 of each ranking (k = 60). Every hit carries its BM25 rank, dense rank and cosine similarity. |
| `memory/sessions.py` | In-memory sessions: random 128-bit ids, a bounded turn history (6), idle expiry (1 hour), least-recently-used eviction (500 sessions), thread-safe. |
| `memory/contextualizer.py` | Detects follow-up questions and expands the retrieval query with informative terms from recent answered turns. See [context_management.md](context_management.md). |
| `generation/guard.py` | Safety refusal patterns, a scope check for information the knowledge base excludes, and detection of attempts to override the assistant's rules. |
| `generation/answers.py` | Extractive answers: ranks sentences from the top chunks by similarity to the (expanded) question, removes near-duplicates and numbers the citations. |
| `generation/llm.py` | Optional Ollama and transformers backends, the system prompt, the source-wrapping prompt and citation validation. |
| `assistant.py` | The pipeline for one question in one session (below). |
| `api/app.py` | FastAPI endpoints, validation, rate limiting, security headers and generic error handling. |
| `evaluation/` | Metrics, the evaluation runner and dev-only threshold calibration. |

## One question, step by step

1. **Validate.** Empty questions and questions over 500 characters are rejected.
2. **Safety check.** Requests to disable, bypass or repair safety-critical or high-voltage systems are refused before retrieval runs. Attempts to override the rules ("ignore previous instructions") are noted in the response.
3. **Contextualise.** If the question is a follow-up, informative terms from the last two answered turns are appended to the retrieval query. The user's wording is kept for answer selection and display.
4. **Scope check.** Questions asking for prices, market statistics, current model-specific figures or brand rankings are declined, because the knowledge base excludes them by design.
5. **Retrieve.** BM25, dense or hybrid search returns the top five chunks.
6. **Support check.** If the best chunk's cosine similarity to the query is below 0.448, or, for follow-ups, the user's own words reach less than 0.246 against the best chunk, the assistant answers "not enough information". Both thresholds were chosen on the dev split only.
7. **Answer.** Up to four sentences are quoted from the top four chunks, at most two per chunk, each with a citation number. With an optional LLM, the model receives the same chunks wrapped in `<source>` tags marked as untrusted. Its output is accepted only if it cites at least one valid source number; otherwise the extractive answer is shown with a note.
8. **Remember.** The turn (question, retrieval query, status, cited documents, carried terms) is added to the session.

The response includes everything the UI shows: answer, status, mode, confidence, sources with quotes, the retrieval query and carried terms, the session's turns, the similarities behind the support decision, and a latency breakdown.

## Why these choices

- **Extractive answers by default.** Free hosting has no room for a language model, and quoting the knowledge base means the hosted demo cannot invent anything. The trade-off is readability.
- **Exact FAISS search.** With 181 chunks an approximate index would add complexity and no speed.
- **RRF instead of score blending.** BM25 scores and cosine similarities have different scales; RRF only uses ranks, so no weighting has to be tuned.
- **In-memory sessions.** Conversations are personal data. Keeping them only in process memory with an expiry means nothing persists by default.
- **Committed index.** The hosted app starts without re-embedding the corpus, and CI checks that the committed index still matches the knowledge base.

## Deployment

- **Streamlit Community Cloud** runs `app/streamlit_app.py` with `requirements.txt` (CPU-only torch wheel). The embedding model downloads on first start and is cached by the process.
- **Docker** packages the API with the embedding model baked in and runs as a non-root user with `HF_HUB_OFFLINE=1`.
- **CI** (GitHub Actions) runs ruff, the test suite with coverage, the index consistency check, `pip-audit` and a Docker smoke test.
