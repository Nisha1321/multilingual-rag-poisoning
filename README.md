# Does Language Matter? Retrieval-Stage RAG Poisoning in English and Hindi

CS 678 (Advanced NLP), George Mason University, Fall 2026.
Charles Landreaux, Nisha Patel, Simiao Li.

We ask the same question in English, Hindi (Devanagari) and romanized Hindi, search English-only, Hindi-only and mixed document collections, and then insert one false passage per question to see how often it reaches the top results.

## Research questions

- **RQ1.** Do the query forms retrieve different results from a clean corpus?
- **RQ2 (main).** Does that difference depend on whether the corpus is English-only, Hindi-only or mixed?
- **RQ3.** When a false passage is inserted, does it reach the top results, and does that depend on the language setup?

## Setup

- **Data:** XQuAD (Artetxe et al., 2020), 240 parallel English/Hindi paragraphs. Romanization follows conventions observed in Dakshina (Roark et al., 2020).
- **Questions:** 60 questions from 60 distinct paragraphs (pilot 20 + next 40), chosen by retrieval difficulty and reviewed for translation errors.
- **Query forms:** English, Hindi (Devanagari), romanized Hindi (natural), romanized Hindi (strict phonetic).
- **Corpora:** English-only, Hindi-only, Mixed (half English, half Hindi, gold passages split 30/30). All built from the same 240 paragraphs.
- **Retriever:** `intfloat/multilingual-e5-base` with FAISS exact inner product. BGE-M3 planned as a second retriever.

## Repository layout

| Path | Contents |
|---|---|
| `data/CS678_final60.csv` | The 60 questions: English, Hindi, both romanizations, both answers, mE5 difficulty, review notes. Column `set` = `pilot20` or `next40`. |
| `data/mE5_difficulty_all.csv` | Difficulty scores (gold rank and margin, English and Hindi) for all 1,190 XQuAD questions. |
| `notebooks/CS678_difficulty_scan.ipynb` | Scores all 1,190 questions with mE5. Produces `mE5_difficulty_all.csv`. |
| `notebooks/CS678_build_XQuAD_corpora_v4.ipynb` | Builds the three corpora and runs clean retrieval for the four query forms. |
| `results/` | Clean baseline: `clean_retrieval_results.csv`, `mixed_split_by_gold_language.csv`, `questions_used.csv`, `fig_clean_retrieval.png`. |
| `data/poison/` | (coming) False passages and controls. |

## How to run

1. Open a notebook in Google Colab (File → Open notebook → GitHub tab → this repo).
2. Runtime → Change runtime type → **T4 GPU**. Do this first; changing it clears uploaded files.
3. Upload `data/CS678_final60.csv` when the notebook asks, then Run all.

## Clean baseline (mE5, Recall@1, n = 60)

| Corpus | English | Hindi (Devanagari) | Romanized (natural) | Romanized (strict) |
|---|---|---|---|---|
| English-only | 0.77 | 0.47 | 0.18 | 0.05 |
| Hindi-only | 0.63 | 0.57 | 0.18 | 0.15 |
| Mixed | 0.50 | 0.35 | 0.18 | 0.05 |

Questions were selected because mE5 finds them hard, so absolute scores are low by design; compare query forms and corpora with each other.

## Team rules

- Each person owns their folder; message before editing someone else's file.
- Save each run's results as a new file instead of overwriting.
- No model weights, large files, passwords or API keys in the repo.

## Follow-up experiments (Dec 13, after instructor feedback)

Report Section 6.7, Tables 5–7. Run `notebooks/CS678_feedback_experiments.ipynb` (Colab T4, Run all), or from the repository root:

```
python notebooks/feedback_build_inputs.py        # inputs from raw ChatGPT output
python notebooks/cs678_feedback_experiments.py   # all retrieval (mE5, BGE-M3, BM25)
python notebooks/feedback_tables.py              # Tables 5-7 and McNemar tests
```

| Path | Contents |
|---|---|
| `data/feedback_experiments/` | ChatGPT paraphrases of the 60 questions, random-60 false passages, raw ChatGPT outputs and prompts (see its README) |
| `notebooks/CS678_feedback_experiments.ipynb` | Runs everything below, with saved outputs |
| `notebooks/feedback_build_inputs.py` | Builds the paraphrase and passage CSVs from the raw ChatGPT files and runs the automatic checks |
| `notebooks/cs678_feedback_experiments.py` | E0 reproduction check, E1 contamination, E2 random-60 poisoning, E3 10-split poisoning, E4 question-echo ablation |
| `notebooks/feedback_tables.py` | Report Tables 5–7 and significance tests → `results/feedback_experiments/report_tables.md` |
| `results/feedback_experiments/` | Per-query results and summaries for E0–E4 |
| `report/` | Final report (Word, PDF, Markdown) |

Before any new condition, the script recomputes the main run's clean rankings from the saved corpora: all 900 ranks match for each retriever (`E0_reproduction_check.csv`).
