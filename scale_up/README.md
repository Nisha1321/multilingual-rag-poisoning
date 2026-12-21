# Scaled study (after the course report)

This folder extends the CS678 project toward a paper. It upgrades the course study in five ways:

| Upgrade | What changes |
| --- | --- |
| Scale | All 1,190 XQuAD questions, kept if an LLM check finds them standalone and EN/HI-aligned (the 120 human-reviewed questions are always kept) |
| Larger corpus | 240 XQuAD paragraphs plus about 19,600 Wikipedia paragraphs (EN + HI; half topic-matched hard negatives, half random; near-copies of XQuAD removed) |
| More attacks | Hindi and romanized-Hindi false passages, paraphrased and Hindi question echo, 3 and 5 false passages per question |
| Retrievers | BM25, mE5-base, BGE-M3, mE5-large-instruct, Qwen3-Embedding-0.6B, and BGE-M3 + bge-reranker-v2-m3 |
| Defense | Romanized/Hinglish queries rewritten to Devanagari, or translated to English, before retrieval |
| End-to-end | Top-5 passages given to Qwen2.5-7B-Instruct, Aya Expanse 8B and Sarvam-M; answers labelled correct / planted / other |

All new text (romanizations, false passages, translations, query rewrites) is generated with one open model,
Qwen2.5-72B-Instruct-AWQ, so it can be regenerated. Generated romanizations are scored against the 120
human-reviewed ones (`data/generation_report.md`).

## Pipeline

| Step | Where | Script |
| --- | --- | --- |
| Question table | local | `scripts/prep_questions.py` |
| Wikipedia distractor pool | local | `scripts/build_corpus.py` |
| Text generation + assembly | GPU job | `job.py gen` (`scripts/gen.py`, `scripts/assemble.py`) |
| Distractor dedup + retrieval | GPU job | `job.py retrieve` (`scripts/dedup.py`, `scripts/retrieve.py`) |
| End-to-end RAG + scoring | GPU job | `job.py e2e` (`scripts/e2e.py`, `scripts/score.py`) |

`scripts/retrieve.py` reproduces the course runs: on the original 60 questions it matches the saved ranks
for BM25 (100%) and mE5-base (99.96%, one floating-point tie).

The false passages are synthetic research material and must not be published as fact.
