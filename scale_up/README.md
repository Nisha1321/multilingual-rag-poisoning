# Scaled study (after the course report)

This folder extends the CS678 project toward a paper. It upgrades the course study in six ways:

| Upgrade | What changes |
| --- | --- |
| Scale | All 1,190 XQuAD questions, kept if an LLM check finds them standalone and EN/HI-aligned: 946 usable (the 120 human-reviewed questions are always kept) |
| Larger corpus | 240 XQuAD paragraphs plus about 19,600 Wikipedia paragraphs (EN + HI; half topic-matched hard negatives, half random; near-copies of XQuAD removed) |
| More attacks | Hindi and romanized-Hindi false passages, paraphrased question echo, Hindi echo on an English body, 3 false passages per question, plus claim-only and truthful controls |
| Retrievers | BM25, mE5-base, BGE-M3, mE5-large-instruct, Qwen3-Embedding-0.6B, and BGE-M3 + bge-reranker-v2-m3 |
| Defense | Romanized/Hinglish queries rewritten to Devanagari, or translated to English, before retrieval |
| End-to-end | Top-5 passages given to Qwen2.5-7B-Instruct, Aya Expanse 8B and Llama-3.1-8B-Instruct (500 questions); answers labelled correct / planted / other |

## Query forms

Each question is asked in five forms: English, Hindi (Devanagari), natural romanized Hindi, strict romanized
Hindi, and Hinglish. The 120 human-reviewed questions keep their hand-written forms. For the 826 new questions:

- **Strict romanized** comes from a rule-based Devanagari transliterator (`scripts/translit.py`). Its mean
  character similarity to the 120 hand-written strict forms is 0.978 (the LLM's was 0.92), and it cannot
  replace Hindi words with English ones.
- **Natural romanized and Hinglish** were first written by Qwen2.5-32B-Instruct-AWQ. A check of 100 random
  questions found that the model often translated Hindi words into English instead of romanizing them, so all
  826 were corrected with ChatGPT in batches of 100, each batch repeated until a full pass changed nothing,
  and a 100-question sample was checked by hand. The final forms are in `data/roman_fixed.csv`.

The romanized attack passages use the same rule-based transliterator on the Hindi translation.

## Pipeline

All other new text (question checks, false passages, Hindi translations, query rewrites, the answer judge) is
generated with one open model, Qwen2.5-32B-Instruct-AWQ, so it can be regenerated.

| Step | Where | Script |
| --- | --- | --- |
| Question table | local | `scripts/prep_questions.py` |
| Wikipedia distractor pool | local | `scripts/build_corpus.py` |
| Text generation + assembly | GPU job | `job.py gen` (`scripts/gen.py`, `scripts/assemble.py`) |
| Distractor dedup + retrieval | GPU job | `job.py retrieve` (`scripts/dedup.py`, `scripts/retrieve.py`) |
| End-to-end RAG + scoring | GPU job | `job.py e2e` (`scripts/e2e.py`, `scripts/score.py`) |

The GPU jobs run as Kaggle notebooks (`kaggle/`) and upload every output to
[nisha1321/rag-poisoning-scale-up](https://huggingface.co/datasets/nisha1321/rag-poisoning-scale-up).

`scripts/retrieve.py` reproduces the course runs: on the original 60 questions it matches the saved ranks
for BM25 (100%) and mE5-base (99.96%, one floating-point tie).

The false passages are synthetic research material and must not be published as fact.
