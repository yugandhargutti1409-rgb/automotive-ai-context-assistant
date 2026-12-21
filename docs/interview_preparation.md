# Interview preparation

Notes for explaining AutoContext in an interview. Every number here comes from `reports/eval_heldout.json` or `reports/eval_dev.json`.

## Thirty-second summary

AutoContext is a retrieval-augmented assistant for automotive and EV questions. It searches 26 original explainer documents with BM25, MiniLM embeddings in FAISS, or both fused with reciprocal rank fusion. It keeps a short in-memory conversation, so follow-ups like "How does cold weather affect it?" work. Every answer cites its sources, and it declines when the knowledge base does not support an answer. I evaluated it on a held-out set written before tuning: hybrid retrieval did not beat BM25 (MRR 0.958 vs 0.986, difference not significant), but memory lifted answered follow-ups from 3 of 9 to 8 of 9, and no out-of-scope question was answered.

## Questions to expect

**Why did hybrid not beat BM25?**
The corpus is small and I wrote the questions and documents myself, so the questions share vocabulary with the answers, which favours keyword search. Every paired difference interval included zero, so the honest conclusion is "no measurable difference on this data". I kept hybrid as the default because dense retrieval is what handles paraphrases real users would write, and hybrid was never worse on dev. To settle it I would need independently written questions.

**How did you avoid tuning on the test set?**
I wrote both splits first and committed them before any tuning (`b92c977`). I only looked at dev failures, chose thresholds on dev with a max-margin rule and froze them in `configs/frozen.json` (`c50cf10`). The evaluation code refuses to run the held-out split without that file. Then I ran held-out once and committed the report unchanged (`46f4d8d`). A test checks that no question appears in both splits.

**How does the assistant decide not to answer?**
Three layers. A safety check refuses requests to disable, bypass or repair safety-critical or high-voltage systems. A scope check declines prices, market numbers, current model figures and rankings, which the knowledge base leaves out on purpose. Then a support check: the top chunk's cosine similarity must reach 0.448, and for follow-ups the user's own words must reach 0.246. On held-out, 0 of 9 should-decline questions were answered and 1 of 36 answerable ones was declined.

**Why two similarity thresholds?**
Query expansion can make an unrelated short question look answerable, because the carried terms match the corpus. In development, "What is the capital of Australia?" asked after a braking question was answered with braking text. The second check looks at the user's own words only.

**How does memory work, and what are its limits?**
Sessions live in process memory with a random id, six turns, one hour idle expiry and LRU eviction. A question with a pronoun, a follow-up opening or three or fewer content words borrows up to six high-idf terms from the user's last two answered questions. Limits: no stemming, English heuristics, only two turns back, and in-memory sessions do not work across several server instances.

**Why extractive answers instead of an LLM?**
The free hosting tier cannot run a model, and I did not want the demo to depend on a paid API. Quoting sentences means the hosted answers cannot invent facts. The cost is readability. Locally you can switch on Ollama or a small transformers model. The model only sees the retrieved sources, must cite them, and its output is rejected for the extractive answer if it cites nothing valid. The UI labels which mode produced the text.

**How do you handle prompt injection?**
Documents are treated as untrusted. Ingestion quarantines chunks with instruction-like text. LLM prompts wrap sources in tags and state that their content is data. Override attempts in user questions are flagged and the answer path stays grounded. Tests cover a poisoned document and user override attempts. The patterns are keyword based, so I would describe this as a first layer, not a guarantee.

**What would you change for production?**
A larger, independently written evaluation set with real user questions; a shared session store with the same expiry; authentication and per-user quotas on the API; stemming or a learned query rewriter for follow-ups; a cross-encoder reranker; monitoring of abstention rate and citation precision over time; and review of the knowledge base by domain experts.

**What was the hardest bug?**
The first calibration picked an arbitrary corner of a grid because many settings had zero dev errors. I switched to a max-margin rule and calibrated each threshold only on the turns it decides. Before that, the expanded "capital of Australia" turn made the support check look non-separable.

## Numbers to remember

| | Value |
|---|---|
| Documents / chunks | 26 / 181 |
| Conversations dev / held-out | 35 / 38 (45 / 48 turns) |
| Held-out MRR hybrid / BM25 / dense | 0.958 / 0.986 / 0.958 |
| Hybrid − BM25 MRR | −0.028, 95% CI −0.097 to +0.028 |
| Unsupported answers | 0 of 9 |
| False abstentions | 1 of 36 |
| Follow-ups answered with / without memory | 8 / 9 vs 3 / 9 |
| Citation precision | 42 of 60 |
| Latency p50 / p95 (hybrid, laptop CPU) | 86 / 129 ms |
| Tests / line coverage | 97 / 93% |

## Things not to claim

- That hybrid retrieval is better than BM25 here.
- That the assistant is safe for diagnostics or repairs. It is not certified, and its safety checks are keyword patterns.
- That the questions reflect real users. One person wrote all of them.
- That a language model writes the hosted answers. It does not.
