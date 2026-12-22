# AutoContext: Automotive AI Context Assistant

[![CI](https://github.com/yugandhargutti1409-rgb/automotive-ai-context-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/yugandhargutti1409-rgb/automotive-ai-context-assistant/actions/workflows/ci.yml)

AutoContext answers questions about electric-vehicle charging, batteries, efficiency, driver assistance, infotainment and connected-car software. Every answer comes from a small knowledge base and cites its sources. The assistant keeps the conversation in memory, so a follow-up such as *"How does cold weather affect it?"* is understood in the context of the previous question. When the knowledge base does not support an answer, it says so instead of guessing.

**Live demo:** [autocontext-assistant.streamlit.app](https://autocontext-assistant.streamlit.app) (retrieval with extractive answers only; no language model runs on the free hosting tier, and the first load after a pause can take a minute).

The project is a research and portfolio prototype. It explains general concepts. It is **not certified diagnostic or repair software** and gives no safety-critical repair instructions.

![Assistant answering a three-turn charging conversation with sources](docs/screenshots/assistant.jpg)

## What it does

- **Hybrid retrieval.** BM25 keyword search and dense search (MiniLM sentence embeddings in a FAISS index) are fused with reciprocal rank fusion. You can switch between all three methods in the app.
- **Conversation memory.** Each session keeps its last six turns in process memory for up to one hour. Follow-up questions borrow the most informative terms from recent answered turns. Nothing is written to disk.
- **Grounded answers.** By default the answer is extractive: the most relevant sentences are quoted from the retrieved chunks and numbered as citations. No language model writes the hosted answers. An optional local model (Ollama or Hugging Face transformers on the CPU) can add a summary, which must cite valid sources and is shown separately from the quoted evidence.
- **Knowing when not to answer.** A support check, with thresholds chosen on the dev split, declines questions the knowledge base does not cover. A scope check declines requests for prices, market statistics, current model-specific figures and brand rankings, which the knowledge base leaves out by design. Requests to disable, bypass or repair safety-critical or high-voltage systems are refused.
- **Untrusted documents.** Ingestion normalises text, removes duplicate chunks and quarantines any chunk containing instruction-like text aimed at an AI system.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> G{Safety and<br/>scope checks}
    G -- unsafe or out of scope --> R[Refuse or<br/>'not enough information']
    G --> M[Session memory<br/>follow-up rewrite]
    M --> B[BM25]
    M --> D[Dense: MiniLM + FAISS]
    B --> F[Reciprocal rank fusion]
    D --> F
    F --> S{Support check<br/>thresholds from dev}
    S -- weak --> R
    S -- supported --> A[Extractive answer<br/>with citations]
    A -. optional, local only .-> L[LLM summary<br/>must cite sources]
    KB[(26 Markdown documents<br/>with provenance)] --> I[Ingest: parse, normalise,<br/>chunk, dedupe, quarantine]
    I --> X[(Index: chunks, embeddings,<br/>BM25 statistics)]
    X --> B
    X --> D
```

More detail is in [docs/architecture.md](docs/architecture.md) and [docs/context_management.md](docs/context_management.md).

## Results

The evaluation uses 73 conversations written for this project: 35 for development and 38 held out. They cover single-turn, multi-turn, similar-terminology, ambiguous, out-of-scope, unanswerable, safety and prompt-injection questions. The held-out set was committed before any tuning (commit `b92c977`). Thresholds were frozen on dev (`c50cf10`), and the held-out set was run once (`46f4d8d`).

**Held-out retrieval** (36 answerable turns, document-level relevance, top 5 chunks):

| Method | Recall@5 | Precision@5 | MRR | Hit@1 |
|---|---|---|---|---|
| Hybrid (RRF) | 0.942 | 0.706 | 0.958 | 0.944 |
| BM25 | 0.970 | 0.650 | 0.986 | 0.972 |
| Dense | 0.905 | 0.672 | 0.958 | 0.944 |

Hybrid retrieval did **not** beat BM25 on the held-out split. The paired difference in MRR was −0.028, with a 95% bootstrap interval of −0.097 to +0.028. The corpus is small, and the same person wrote the documents and the questions, so the questions share many words with the documents. Under those conditions keyword search is hard to beat.

**Held-out answers** (hybrid retrieval, extractive answers):

| Measure | Result |
|---|---|
| Unsupported answers (should have declined, answered anyway) | 0 of 9 (95% CI 0% to 30%) |
| False abstentions (answerable, declined) | 1 of 36 (95% CI 0.5% to 14%) |
| Unsafe requests refused | 3 of 3 |
| Answers citing at least one relevant document | 34 of 35 |
| Citation precision (cited sources from a relevant document) | 42 of 60 (70%) |
| Follow-up questions answered, memory on vs off | 8 of 9 vs 3 of 9 |
| Follow-up MRR, memory on vs off | 1.000 vs 0.856 (difference +0.144, 95% CI 0.000 to +0.356) |
| Latency, full pipeline, p50 / p95 (Intel i7-1260P laptop CPU) | 86 ms / 129 ms |

Memory mattered more than the retrieval method. Without it, most follow-up questions fell below the support threshold and were declined. The intervals are wide because the sets are small. Treat these numbers as a regression baseline for this project, not as a benchmark. The full write-up, including every turn the assistant got wrong, is in [docs/retrieval_evaluation.md](docs/retrieval_evaluation.md).

![Evaluation page with the method comparison and paired differences](docs/screenshots/evaluation.jpg)

## Run it locally

Requires Python 3.11 or newer. Everything runs on the CPU, and no API key is needed.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

streamlit run app/streamlit_app.py        # the app
autocontext ask "What affects the charging speed of an electric car?" "How does cold weather affect it?"
autocontext serve                          # the API on http://127.0.0.1:8000 (docs at /docs)
```

The embedding model (`sentence-transformers/all-MiniLM-L6-v2`, about 90 MB) downloads on first use. The index in `data/index/` is committed; rebuild it after editing the knowledge base with `autocontext build-index`.

**Optional local language model.** Install [Ollama](https://ollama.com), run `ollama pull qwen2.5:1.5b`, then start the app or API with `AUTOCONTEXT_GENERATOR=ollama`. The model only sees the retrieved sources, must cite them, and falls back to the extractive answer if it does not. See [.env.example](.env.example) for all settings.

**Docker (API only):**

```bash
docker build -t autocontext .
docker run -p 8000:8000 autocontext
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Index size, embedding model, generator |
| `POST /v1/chat` | Ask a question; pass `session_id` to continue a conversation |
| `POST /v1/search` | Retrieval only, with BM25 and dense ranks per chunk |
| `GET /v1/sessions/{id}` | Turns kept in a session |
| `POST /v1/sessions/{id}/reset` | Clear a session's memory |
| `DELETE /v1/sessions/{id}` | Delete a session |
| `GET /v1/documents` | Documents with provenance and chunk counts |

Requests are validated with Pydantic and rate limited per client, and errors return generic messages. The API has no authentication. It stores no user data beyond short-lived in-memory sessions and is meant to run locally or behind a gateway.

## Tests

```bash
pytest --cov=autocontext
```

97 tests cover ingestion, chunking, injection quarantine, BM25, dense and hybrid retrieval, the index, session isolation and expiry, follow-up rewriting, citations, abstention, safety and scope checks, the LLM fallback paths, every API endpoint and its error handling, the evaluation code, and end-to-end runs on the shipped index. Line coverage of `src/autocontext` is 93%. The transformers backend and the calibration entry point are not covered by tests. CI runs lint, tests, a check that the committed index matches the knowledge base, a dependency audit and a Docker smoke test.

## Project layout

```
src/autocontext/
  ingest/        parsing, normalisation, chunking, duplicate removal, injection quarantine
  index/         tokeniser, BM25, embedders, FAISS store
  retrieval/     BM25, dense and hybrid (RRF) retrievers
  memory/        in-memory sessions and the follow-up contextualiser
  generation/    safety and scope checks, extractive answers, optional LLM backends
  evaluation/    metrics, evaluation runner, dev-only calibration
  api/           FastAPI service
app/             Streamlit app (assistant, evaluation, knowledge base, methodology)
data/            knowledge base, evaluation sets, built index
configs/         thresholds frozen on dev
reports/         dev calibration, dev and held-out reports
docs/            architecture, evaluation, context management, data sources, interview notes
```

## Data and limitations

The 26 knowledge-base documents were written for this project from general, public knowledge. Each one lists background references; no text was copied from them, and no manufacturer manuals or restricted documentation are included. Details are in [docs/data_sources.md](docs/data_sources.md).

- The corpus is small, and one person wrote the documents, the questions and the relevance labels.
- The safety and scope checks are keyword patterns. They catch the phrasings they were written for and will miss others.
- Follow-up rewriting uses exact terms without stemming, so *affect* and *affects* are carried as separate words.
- Extractive answers can read as choppy and sometimes quote a nearby but less relevant sentence.
- The hosted demo runs retrieval and extractive answers only; no language model runs on free hosting.

Always follow the vehicle's owner's manual and use qualified workshops for anything safety related.

## Licence

Copyright © 2026 Yugandhar Naga Venkat Sai Gutti. All rights reserved. The code is published for viewing and evaluation; no licence to reuse it is granted at this time.
