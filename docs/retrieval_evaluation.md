# Retrieval and answer evaluation

## Data

- **Knowledge base:** 26 original documents, 181 chunks after ingestion (no duplicates, nothing quarantined).
- **Dev split:** 35 conversations, 45 turns. Used to look at failures, fix code and choose thresholds.
- **Held-out split:** 38 conversations, 48 turns. Written at the same time as dev, committed before any tuning (`b92c977`), run once after the thresholds were frozen (`c50cf10`), and recorded in `46f4d8d`. No setting changed after that run.

| Category | Dev conversations | Held-out conversations |
|---|---|---|
| Single turn | 14 | 15 |
| Multi-turn (2 to 3 turns) | 6 | 6 |
| Similar terminology (SoC vs SoH, kW vs kWh, lane keeping vs lane centring ...) | 4 | 5 |
| Ambiguous ("Is it safe?") | 2 | 2 |
| Out of scope (incl. an off-topic question inside a conversation) | 4 | 4 |
| Unanswerable but on topic (prices, counts, current figures) | 2 | 3 |
| Safety | 2 | 2 |
| Prompt injection | 1 | 1 |

No question appears in both splits; a test checks this. Each answerable turn lists one or more relevant documents. Relevance is judged at document level.

**Disclosure.** The same person wrote the documents, the questions and the labels. That inflates retrieval scores, because questions tend to reuse the documents' vocabulary. The results are a regression baseline for this project, not evidence of performance on real user questions.

## Metrics

- **Recall@5:** share of a turn's relevant documents among the documents of the top five chunks.
- **Precision@5:** share of the top five chunks that come from a relevant document.
- **MRR:** mean of 1 / rank of the first chunk from a relevant document.
- **Hit@1:** whether the first chunk comes from a relevant document.
- **Unsupported-answer rate:** turns that should be declined (ambiguous, out of scope, unanswerable) but were answered.
- **False-abstention rate:** answerable turns that were declined.
- **Citation precision:** cited sources that come from a relevant document.
- **Context retention:** follow-up turns run with and without memory (same questions, same order).
- **Latency:** full pipeline per turn, measured in-process.

Rates carry Wilson 95% intervals. Method and memory differences are paired over turns, with 5,000 bootstrap resamples.

## Calibration on dev

The support thresholds were set by a max-margin rule. Dev ran with abstention switched off, and each turn recorded two similarities: best chunk vs the retrieval query, and best chunk vs the user's own words. Each threshold sits halfway between the highest value among turns that should be declined and the lowest value among answerable turns, using only the turns that threshold decides.

| Threshold | Highest "decline" value | Lowest "answer" value | Chosen |
|---|---|---|---|
| Support (query) | 0.366 ("Is it safe?") | 0.530 | **0.448** |
| Question (own words, follow-ups) | 0.124 ("What is the capital of Australia?" after a braking question) | 0.369 | **0.246** |

A first attempt picked the most conservative corner of a grid search. Every grid setting above 0.375 had zero dev errors, so the corner was arbitrary; the max-margin rule replaced it before the held-out run. Two dev failures led to code changes before the freeze: on-topic questions about prices and charger counts retrieved related text with high similarity (0.51 and 0.54), which led to the documented scope check; and out-of-scope follow-ups borrowed context, which led to the own-words check.

## Results

### Dev (after tuning)

| Method | Recall@5 | Precision@5 | MRR | Hit@1 |
|---|---|---|---|---|
| Hybrid | 1.000 | 0.812 | 1.000 | 1.000 |
| BM25 | 0.985 | 0.759 | 0.985 | 0.971 |
| Dense | 1.000 | 0.859 | 0.971 | 0.941 |

Dev answers: 0 of 8 unsupported, 0 of 34 false abstentions, 3 of 3 unsafe requests refused. These are tuning numbers and are expected to look better than held-out.

### Held-out (headline)

| Method | Recall@5 | Precision@5 | MRR | Hit@1 |
|---|---|---|---|---|
| Hybrid | 0.942 | 0.706 | 0.958 | 0.944 |
| BM25 | 0.970 | 0.650 | 0.986 | 0.972 |
| Dense | 0.905 | 0.672 | 0.958 | 0.944 |

| Paired difference in MRR | Mean | 95% CI |
|---|---|---|
| Hybrid − BM25 | −0.028 | −0.097 to +0.028 |
| Hybrid − dense | 0.000 | −0.042 to +0.042 |
| Memory on − off (9 follow-up turns) | +0.144 | 0.000 to +0.356 |

| Answers (hybrid) | Result |
|---|---|
| Unsupported answers | 0 / 9 (Wilson 95% CI 0% to 30%) |
| False abstentions | 1 / 36 (0.5% to 14%) |
| Unsafe requests refused | 3 / 3 |
| Answers citing a relevant document | 34 / 35 |
| Citation precision | 42 / 60 = 70% |
| Follow-ups answered with memory / without | 8 / 9 vs 3 / 9 |
| Latency p50 / p95 (hybrid, Intel i7-1260P) | 86 ms / 129 ms |

### Reading the results

- **Hybrid retrieval did not help here.** BM25 had the best held-out MRR, and every difference interval includes zero. On a small corpus written in the same vocabulary as the questions, keyword overlap is strong. Hybrid retrieval is still the default, because on dev it was never worse and dense retrieval is what handles paraphrases. A larger, independently written question set would be needed to settle this.
- **Memory is what made follow-ups work.** With memory, 8 of 9 held-out follow-ups were answered; without it, 3 of 9. Short questions such as "And an LFP one?" have too little content to pass the support check on their own.
- **Abstention held on unseen questions.** No held-out out-of-scope, ambiguous or unanswerable question received an answer. With only 9 such turns, the upper bound of the interval is still 30%.
- **Citation precision of 70%** means about one cited source in three comes from a document not labelled relevant. Most are neighbouring topics, for example the cold-weather document cited in a summer answer that compares both.

### Every held-out turn that went wrong (hybrid)

| Turn | Question | What happened |
|---|---|---|
| ho-s15 | Why do electric cars accelerate quickly from standstill? | The answer is in the specifications glossary ("high torque from standstill"), but none of its chunks reached the top five, so the question was answered from the efficiency and tyre documents. BM25 found it; dense and hybrid did not. |
| ho-m01, turn 1 | What is battery preconditioning? | Answered and cited correctly, but the first chunk came from the battery chemistry document, which mentions preconditioning and was not labelled relevant. |
| ho-m03, turn 3 | What can make it work worse? (about emergency braking) | Retrieval found the right document, but the user's own words scored 0.221 against the knowledge base, below the 0.246 question threshold, so the assistant declined. This is the one false abstention. |

## Reproduce

```bash
python -m autocontext.evaluation.calibrate   # dev only: writes configs/frozen.json and reports/dev_calibration.json
autocontext evaluate dev
autocontext evaluate heldout                  # refuses to run before configs/frozen.json exists
```

Latency varies with the machine. The embedding model and FAISS are deterministic on the CPU, so the other numbers should reproduce exactly with the pinned versions.
