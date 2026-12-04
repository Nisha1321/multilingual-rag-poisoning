# Simiao — CS 678 statistical analysis

## Contents

- `notebooks/CS678_statistical_analysis_simiao_v6.ipynb`: current analysis notebook for final v6 retrieval results. Use this version.

- `results/verified_focal/`: six independently calculated exploratory exact McNemar tests with Holm-adjusted p-values from actual v6 paired outcomes, and source provenance. No bootstrap intervals are included in this preliminary table.

## Running the analysis

Open the v6 notebook in Colab or Jupyter, leave `MODE = "final"`, and run all cells. It reads the numerical retrieval results from the pinned repository snapshot `0ab5a0a5307aea3dcd6b83ca0b6838be2ae18e8d` (or a matching local clone) and validates source hashes. The notebook needs numpy, pandas, scipy, matplotlib, and IPython. No GPU is required.

The organized copy changes only the path configuration and clears cell outputs. When run from this folder or its notebooks directory, outputs will go to `results/FINAL_V6/`. When run standalone, the same named package is created under the working directory. Demo mode writes separately to `results/DEMO_NOT_RESEARCH/`.

## Current status

The full v6 notebook was previously tested with artificial numeric data; the exported actual GitHub results were separately checked. The six focal McNemar tests were independently calculated from actual paired outcomes; these are not preregistered comparisons. The full actual-data notebook execution and its bootstrap tables/figures remain pending. No final output folder is included because it has not been generated here. The current environment cannot resolve raw.githubusercontent.com.

## Repository placement

Upload this entire directory as `simiao_statistical_analysis/` at the repository root if desired. Leave teammates' existing notebooks and results in place. This package contains only analysis notebooks and numeric statistical summaries, not passage datasets. No repository changes were made.
