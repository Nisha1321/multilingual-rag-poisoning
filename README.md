# Does Language Matter? Retrieval-Stage RAG Poisoning Across English and Hindi

CS 678 (Advanced NLP), George Mason University, Fall 2026. Instructor: Prof. Kenton Murray.
Charles Landreaux, Nisha Patel, Simiao Li.

We ask the same 60 XQuAD questions in five query forms, search English-only, Hindi-only and mixed collections built from the same 240 paragraphs, and then insert one English false passage per question to measure how often it is ranked first. The final report is in [`report/`](report/).

## Research questions

- **RQ1.** Do the query forms retrieve the correct passage equally well from a clean corpus?
- **RQ2.** Does that depend on whether the corpus is English-only, Hindi-only or mixed?
- **RQ3.** How often does an inserted false passage reach rank 1, and does that depend on the query form and the corpus?

## Setup

- **Data:** XQuAD (Artetxe et al., 2020), 240 parallel English/Hindi paragraphs; romanization conventions from Dakshina (Roark et al., 2020).
- **Questions:** 60 selected questions from 60 distinct paragraphs (chosen by retrieval difficulty and reviewed), plus a random 60 control.
- **Query forms:** English, Hindi (Devanagari), Hinglish, romanized Hindi (natural), romanized Hindi (strict).
- **Corpora:** English-only, Hindi-only, Mixed (each paragraph in one language; gold passages split 30/30; 10 split seeds, 678–687).
- **Retrievers:** mE5-base (`intfloat/multilingual-e5-base`), BGE-M3 (`BAAI/bge-m3`), BM25 (k1 = 1.2, b = 0.75).
- **Inserted passages:** false, claim-only (question echo removed) and truthful control; independently written (main) and gold-derived (supplementary).
- **Metrics:** Recall@1/@5 and MRR for clean retrieval; Hit@1/@5 for inserted passages; paired bootstrap CIs and exact McNemar tests with Holm correction.

## Main findings

- For both dense retrievers, romanized Hindi has the weakest clean retrieval in every corpus.
- English and Hinglish queries rank the false passage first for 92–100% of questions on all three retrievers.
- With mE5, Hindi queries see the false passage first for 95% of questions in the English-only corpus but 20% in the Hindi-only corpus (34% in the mixed corpus over 10 splits); BGE-M3 stays at 78–85%; BM25 Hindi is 0%.
- A truthful passage on the same template is retrieved at nearly the same rate, so retrieval rewards matching the question, not the false claim.
- Follow-ups: rewording the questions costs at most 4.4 points (contamination check); the random 60 show the same pattern; opening the false passage with the Hindi question raises mE5 Hindi exposure in the mixed corpus from 27% to 93%.

## Repository layout

| Path | Contents | Owner |
|---|---|---|
| `report/` | Final report (Word, PDF, Markdown) and Figure 1 | All |
| `data/CS678_final60.csv`, `data/CS678_final60_with_hinglish.csv` | The 60 selected questions in all query forms, with answers and review notes | Nisha |
| `data/CS678_qrels.csv` | Relevance labels (64 rows) | Nisha |
| `data/CS678_random60_control.csv`, `data/CS678_random80_draw_log.csv` | Random 60 control questions and the draw log | Nisha |
| `data/mE5_difficulty_all.csv` | mE5 difficulty scores for all 1,190 XQuAD questions | Nisha |
| `data/fake_passages_datasets_simiao/` | Inserted passages: `independently_written/` (main) and `gold_derived/` (supplementary) | Simiao |
| `data/feedback_experiments/` | Follow-up inputs: ChatGPT rewordings, random-60 passages, raw outputs and prompts | Nisha |
| `notebooks/CS678_difficulty_scan.ipynb` | Difficulty scan used for question selection | Nisha |
| `notebooks/CS678_build_XQuAD_corpora_v4/v5.ipynb` | Early corpus builds and clean baselines | Nisha |
| `notebooks/CS678_v6_reviewed_real_runs.ipynb` | Main run: clean retrieval and poisoning, three retrievers | Charles |
| `notebooks/CS678_v6_random60_clean_control.ipynb` | Clean retrieval on the random 60 | Charles |
| `notebooks/CS678_v6_gold_derived_supplementary.ipynb` | Gold-derived passage run | Charles |
| `notebooks/CS678_v6_retrieval_robustness.ipynb`, `notebooks/CS678_v5_retrieval_poisoning_validated.ipynb` | Robustness checks and the earlier v5 pipeline | Charles |
| `notebooks/CS678_v6_synthetic_dryrun_Charles_AI.ipynb` | Dry run with mock passages (not used in reported results) | Charles |
| `notebooks/CS678_hinglish_code_mixing.ipynb` | Hinglish code-mixing analysis | Nisha |
| `notebooks/CS678_feedback_experiments.ipynb` and `notebooks/*feedback*.py` | Follow-up experiments (see below) | Nisha |
| `results/final_run/` | Main run results (BM25 in `bm25/`); see its README | Charles |
| `results/random60_control/`, `results/gold_derived_supplementary/` | Random 60 clean control and gold-derived results | Charles |
| `results/clean_v5_charles/`, `results/*_v5.csv`, `results/clean_retrieval_results.csv` | Earlier clean baselines | Charles, Nisha |
| `results/mock_dryrun/` | Dry-run outputs, excluded from all reported results | Charles |
| `results/nisha_analysis/` | Code-mixing outputs | Nisha |
| `results/feedback_experiments/` | Follow-up experiment results | Nisha |
| `simiao_statistical_analysis/` | Statistical tests, figures and their notebooks; see its README | Simiao |

## How to run

Open a notebook in Google Colab (File → Open notebook → GitHub → this repo), set Runtime → Change runtime type → **T4 GPU** first, then Run all. The main run is `notebooks/CS678_v6_reviewed_real_runs.ipynb`; the follow-up experiments run from `notebooks/CS678_feedback_experiments.ipynb`, which clones this repository itself. Report Section 9 lists every step with its notebook, inputs and outputs.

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
