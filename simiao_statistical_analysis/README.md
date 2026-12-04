# CS 678 — Statistical Analysis

## Overview

Statistical analysis of the final v6 multilingual RAG poisoning experiments.

## Analysis

- Paired bootstrap 95% confidence intervals (10,000 resamples).
- Difference-of-differences analysis of query form and corpus composition.
- Exact McNemar tests with Holm correction.
- Clean retrieval and false-document exposure analysis.
- Mixed-corpus robustness analysis across 10 seeds for clean retrieval.
- Comparison of independently written and gold-derived passages.
- Random 60-question control analysis.

## Key Findings

All three exploratory focal poison exposure comparisons remain statistically significant after Holm correction, while none of the three focal clean retrieval comparisons reaches statistical significance.

Lower false-document exposure does not necessarily indicate greater robustness, as it may accompany poor clean retrieval performance.

## Contents

- `notebooks/`: statistical analysis notebook.
- `results/FINAL_V6/`: 20 statistical tables, 9 figures, and reproducibility metadata.
- `results/verified_focal/`: independent verification of the focal McNemar tests.

## Reproduce

Open `CS678_statistical_analysis_simiao_v6.ipynb` in Colab or Jupyter, set `MODE = "final"`, and run all cells.
