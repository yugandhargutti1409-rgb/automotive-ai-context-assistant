# Data sources and provenance

## Knowledge base

The 26 documents in `data/knowledge_base/` were written for this project in plain language from general, widely known automotive concepts. No text was copied from any source. Each document's front matter lists background references (Wikipedia articles and, for automation levels, the public page of SAE J3016). They are listed so a reader can check the concepts and follow up; they are not quotations.

| Area | Documents |
|---|---|
| Charging | `ev-charging-basics`, `ev-charging-speed-factors`, `charging-power-levels`, `charging-connectors-europe`, `charging-trip-planning`, `smart-charging-v2g` |
| Batteries | `battery-terminology`, `battery-ageing`, `battery-chemistries`, `ev-cold-weather`, `ev-hot-weather` |
| Efficiency | `energy-efficiency`, `regenerative-braking`, `range-test-cycles`, `tyres-and-efficiency` |
| Driver assistance | `sae-automation-levels`, `adas-features`, `adas-sensors` |
| Software and connectivity | `infotainment-basics`, `ota-updates`, `connected-car-data` |
| General | `vehicle-specifications-glossary`, `powertrain-types`, `maintenance-concepts`, `high-voltage-safety`, `intelligent-mobility` |

### What is deliberately left out

- **Manufacturer material.** No owner's manuals, workshop manuals, service bulletins, wiring diagrams or other proprietary or restricted documentation. No brand names are used to describe specific vehicles, and nothing implies any affiliation with a manufacturer.
- **Repair procedures.** `high-voltage-safety` explains why high-voltage and safety-critical systems are left to qualified technicians and contains no repair or disabling steps.
- **Time-sensitive facts.** No prices, tariffs, market shares, sales figures, charger counts, current model specifications or rankings. These go out of date quickly and would invite answers the assistant cannot keep current. The scope check declines such questions.
- **Personal data.** None.

## Evaluation questions

`data/eval/dev.jsonl` and `data/eval/heldout.jsonl` were written for this project by the same author as the documents. Relevance labels are document ids chosen by that author. No questions were taken from public benchmarks or from real users. See [retrieval_evaluation.md](retrieval_evaluation.md) for the bias this introduces.

## Model

Dense retrieval uses [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), published under the Apache 2.0 licence. It is downloaded from Hugging Face at run time and not redistributed in this repository; only the embeddings of the project's own documents are committed (`data/index/embeddings.npy`).

The optional local language models (Qwen2.5 through Ollama or transformers) are not part of the repository or the hosted demo. They are downloaded by the user who chooses to enable them, under their own licences.

## Adding documents

1. Write a Markdown file with front matter: `id` (lowercase, hyphenated, unique), `title`, `topic` and `references` (at least one public URL).
2. Write in your own words. Do not paste text from manuals or websites.
3. Run `autocontext build-index` and commit the updated `data/index/`.
4. Run `pytest` and both evaluations. Re-running the held-out split after changing the corpus means it is no longer held out: write new held-out questions before tuning anything.

Ingestion rejects files with missing or malformed front matter and quarantines chunks that look like instructions to an AI system. Every document is treated as untrusted input.
