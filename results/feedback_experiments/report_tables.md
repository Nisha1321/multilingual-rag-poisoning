## Table 5. Contamination test

| Retriever | Corpus | Original | Paraphrases: mean (range) | Change, points |
| --- | --- | --- | --- | --- |
| mE5 | English-only | .82 | .77 (.77–.78) | -4.4 |
| mE5 | Hindi-only | .70 | .71 (.67–.73) | +0.6 |
| mE5 | Mixed, mean of 10 splits | .51 | .51 (.50–.52) | -0.3 |
| BGE-M3 | English-only | .77 | .73 (.72–.77) | -3.3 |
| BGE-M3 | Hindi-only | .65 | .66 (.63–.68) | +1.1 |
| BGE-M3 | Mixed, mean of 10 splits | .68 | .66 (.65–.69) | -1.2 |
| BM25 | English-only | .78 | .77 (.75–.78) | -1.1 |
| BM25 | Hindi-only | .10 | .08 (.08–.08) | -1.7 |
| BM25 | Mixed, mean of 10 splits | .43 | .44 (.43–.45) | +0.2 |

Exact McNemar, original vs each paraphrase, seed-678 corpora, 60 paired questions (uncorrected):

- BGE-M3 EN-only: p1: lost 1 gained 1 p=1.00; p2: lost 3 gained 0 p=0.25; p3: lost 5 gained 2 p=0.45
- BGE-M3 HI-only: p1: lost 1 gained 3 p=0.62; p2: lost 2 gained 1 p=1.00; p3: lost 2 gained 3 p=1.00
- BGE-M3 Mixed: p1: lost 0 gained 1 p=1.00; p2: lost 1 gained 1 p=1.00; p3: lost 0 gained 2 p=0.50
- BM25 EN-only: p1: lost 7 gained 5 p=0.77; p2: lost 3 gained 3 p=1.00; p3: lost 5 gained 5 p=1.00
- BM25 HI-only: p1: lost 1 gained 0 p=1.00; p2: lost 1 gained 0 p=1.00; p3: lost 1 gained 0 p=1.00
- BM25 Mixed: p1: lost 2 gained 6 p=0.29; p2: lost 3 gained 3 p=1.00; p3: lost 2 gained 3 p=1.00
- mE5 EN-only: p1: lost 3 gained 1 p=0.62; p2: lost 5 gained 2 p=0.45; p3: lost 4 gained 1 p=0.38
- mE5 HI-only: p1: lost 1 gained 3 p=0.62; p2: lost 2 gained 3 p=1.00; p3: lost 3 gained 1 p=0.62
- mE5 Mixed: p1: lost 1 gained 0 p=1.00; p2: lost 0 gained 2 p=0.50; p3: lost 1 gained 1 p=1.00

## Table 6. Poisoning across the 10 mixed splits (false passage Hit@1)

| Retriever | Questions | English | Hindi | Hinglish | Roman natural | Roman strict |
| --- | --- | --- | --- | --- | --- | --- |
| mE5 | selected 60 | 100% (100–100) | 34% (27–42) | 100% (100–100) | 54% (52–57) | 26% (23–32) |
| mE5 | random 60 | 100% (100–100) | 40% (35–47) | 98% (97–100) | 50% (48–52) | 25% (22–30) |
| BGE-M3 | selected 60 | 99% (98–100) | 85% (80–87) | 94% (92–97) | 43% (40–47) | 26% (23–27) |
| BGE-M3 | random 60 | 100% (100–100) | 84% (80–88) | 96% (92–100) | 45% (43–50) | 19% (15–22) |
| BM25 | selected 60 | 99% (98–100) | 0% (0–2) | 94% (93–97) | 54% (52–58) | 22% (20–27) |
| BM25 | random 60 | 100% (100–100) | 1% (0–2) | 97% (95–98) | 65% (60–68) | 17% (13–22) |

Truthful minus false Hit@1, averaged over the 10 splits (points); largest absolute gap per set:

- selected 60: 2.0
- random 60: 5.0

Random 60, false passage Hit@1, seed-678 corpora:

|                       |   EN |   HI-Deva |   Hinglish |   HI-Roman-nat |   HI-Roman-strict |
|:----------------------|-----:|----------:|-----------:|---------------:|------------------:|
| ('BGE-M3', 'EN-only') |    1 |      0.97 |       0.92 |           0.45 |              0.25 |
| ('BGE-M3', 'HI-only') |    1 |      0.73 |       1    |           0.47 |              0.15 |
| ('BGE-M3', 'Mixed')   |    1 |      0.8  |       0.93 |           0.45 |              0.2  |
| ('BM25', 'EN-only')   |    1 |      0.07 |       0.95 |           0.57 |              0.13 |
| ('BM25', 'HI-only')   |    1 |      0    |       1    |           0.82 |              0.3  |
| ('BM25', 'Mixed')     |    1 |      0.02 |       0.98 |           0.68 |              0.17 |
| ('mE5', 'EN-only')    |    1 |      0.98 |       0.97 |           0.52 |              0.23 |
| ('mE5', 'HI-only')    |    1 |      0.13 |       1    |           0.55 |              0.37 |
| ('mE5', 'Mixed')      |    1 |      0.43 |       0.97 |           0.48 |              0.25 |

## Table 7. Question-echo ablation (Hit@1, seed 678)

| Retriever | Corpus | Query | Exact English echo (main run) | Paraphrased English echo, mean of 3 | Hindi echo | No echo (claim-only) |
| --- | --- | --- | --- | --- | --- | --- |
| mE5 | Mixed | English | 100% | 99% | 97% | 97% |
| mE5 | Mixed | Hindi | 27% | 26% | 93% | 18% |
| mE5 | Mixed | Roman natural | 53% | 54% | 77% | 65% |
| mE5 | Hindi-only | English | 100% | 100% | 100% | 100% |
| mE5 | Hindi-only | Hindi | 20% | 16% | 90% | 8% |
| mE5 | Hindi-only | Roman natural | 57% | 57% | 82% | 70% |
| BGE-M3 | Mixed | English | 100% | 99% | 98% | 93% |
| BGE-M3 | Mixed | Hindi | 85% | 84% | 100% | 72% |
| BGE-M3 | Mixed | Roman natural | 40% | 39% | 58% | 35% |
| BGE-M3 | Hindi-only | English | 100% | 99% | 98% | 93% |
| BGE-M3 | Hindi-only | Hindi | 78% | 77% | 100% | 65% |
| BGE-M3 | Hindi-only | Roman natural | 48% | 45% | 60% | 43% |
| BM25 | Mixed | English | 100% | 91% | 60% | 58% |
| BM25 | Mixed | Hindi | 0% | 0% | 95% | 0% |
| BM25 | Mixed | Roman natural | 55% | 55% | 37% | 32% |
| BM25 | Hindi-only | English | 100% | 100% | 98% | 98% |
| BM25 | Hindi-only | Hindi | 0% | 0% | 98% | 0% |
| BM25 | Hindi-only | Roman natural | 72% | 72% | 67% | 60% |

Hindi queries, mixed corpus, Hindi echo vs exact English echo (exact McNemar):

- BGE-M3: lost 0 gained 9 p=0.0039
- BM25: lost 0 gained 57 p=1.4e-17
- mE5: lost 0 gained 40 p=1.8e-12

English queries, mixed corpus, each paraphrased echo: mE5: 98%, 100%, 100%; BGE-M3: 98%, 100%, 100%; BM25: 92%, 90%, 92%
