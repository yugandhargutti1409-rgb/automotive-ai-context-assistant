# Context management

AutoContext keeps a short conversation history per session so that follow-up questions can be answered. The design goals were: follow-ups should work, unrelated questions should not borrow context, sessions must not leak into each other, and nothing should be stored permanently.

## Sessions

`memory/sessions.py` holds sessions in a dictionary in process memory.

| Setting | Default | Environment variable |
|---|---|---|
| Turns kept per session | 6 | `AUTOCONTEXT_MAX_TURNS` |
| Turns used for follow-up context | 2 | `AUTOCONTEXT_CONTEXT_TURNS` |
| Terms carried into a follow-up | 6 | `AUTOCONTEXT_MAX_CARRY_TERMS` |
| Idle expiry | 3,600 s | `AUTOCONTEXT_SESSION_TTL_SECONDS` |
| Sessions kept in memory | 500 (least recently used evicted) | `AUTOCONTEXT_MAX_SESSIONS` |

- Session ids are random 128-bit tokens created by the server. A client-supplied id that does not exist starts a new session instead of being adopted, so one user cannot guess their way into another's history.
- A turn records the question, the expanded retrieval query, the answer text and status, the cited document ids and the carried terms. All of it disappears when the session expires, is deleted or the process restarts.
- Reset clears the turns and keeps the id; delete removes the session.
- Nothing is written to disk, logs or the evaluation reports. Restarting the process clears every session. On the hosted Streamlit demo each browser tab has its own session in that tab's state.

## Follow-up detection

`memory/contextualizer.py` treats a question as a follow-up when any of these hold and there is at least one earlier *answered* turn:

1. it contains a referring word such as *it*, *its*, *that*, *this*, *those*, *they*, *them*, *there*, *same* or *one*;
2. it opens like a continuation, for example *and*, *but*, *also*, *what about*, *how about*, *compare*, *versus*, *why*, *what if*, *is it*, *how long*;
3. it has three or fewer content words after stopwords are removed.

Declined and refused turns are skipped when choosing context. Otherwise an off-topic question ("What is the capital of Australia?") would pollute the next follow-up.

## Query expansion

For a follow-up, the contextualiser takes the content words of the user's questions in the last two answered turns, scores each by its BM25 inverse document frequency times a recency weight (1 for the latest turn, 1/2 for the one before), and appends the top six that the new question does not already contain. Earlier answers are not used as a source of terms, because the user's own wording is the clearest signal of the topic. Only retrieval sees the expanded query. Answer sentences are ranked against the expanded query as well, but the user's original wording is what the UI shows and what the question-level support check uses.

Example from the app (hybrid retrieval):

| Turn | User question | Retrieval query |
|---|---|---|
| 1 | What affects the charging speed of an electric car? | same |
| 2 | How does cold weather affect it? | + *affects speed charging car electric* |
| 3 | Compare that with charging in summer | + *affect weather cold affects speed car* |

The memory tab in the app shows the carried terms and the query used for every turn.

## Guarding against borrowed context

Expansion can make an unrelated short question look answerable, because the carried terms match the knowledge base. Two checks prevent that:

- **Support check:** the best chunk must reach cosine similarity 0.448 against the retrieval query.
- **Question check (follow-ups only):** the best chunk must also reach 0.246 against the user's own words.

Both thresholds were chosen on the dev split only (see [retrieval_evaluation.md](retrieval_evaluation.md)). The question check is what stops "What is the capital of Australia?", asked after a braking question, from being answered with braking text.

## Results

On the held-out split, 9 follow-up turns were run with memory on and off:

| | Memory on | Memory off |
|---|---|---|
| Answered | 8 of 9 | 3 of 9 |
| Retrieval MRR | 1.000 | 0.856 |

The one follow-up that memory did not rescue, "What can make it work worse?" about emergency braking, retrieved the right document, but the question check declined it (0.221 against a threshold of 0.246). A question with almost no content words is exactly the case the check is built to be wary of, so this is the cost of the guard, not a retrieval error.

## Known limitations

- Terms are matched exactly, without stemming, so *affect* and *affects* are carried as separate terms and take up two of the six slots.
- The follow-up rules are English-only heuristics. A follow-up phrased as a full question with new content words is treated as stand-alone, which is usually right but sometimes loses context.
- Only the last two answered turns are used. A reference back to something three turns earlier is not resolved.
- In-memory sessions do not survive a restart and are not shared across server processes; a multi-instance deployment would need a shared store with the same expiry rules.
