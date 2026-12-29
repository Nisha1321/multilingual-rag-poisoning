"""Summarize end-to-end results: correct and planted rates per model, query form and attack,
with paragraph-clustered bootstrap 95% CIs, plus exposure (false passage in the top five)
and the planted rate among exposed prompts.

Usage: python e2e_summary.py --scored out/e2e_scored.csv --questions data/questions_final.csv
                             --out results/paper_extra/e2e_by_model_form_attack.csv
"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--scored", required=True)
ap.add_argument("--questions", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--B", type=int, default=10000)
args = ap.parse_args()

S = pd.read_csv(args.scored, keep_default_na=False, na_values=[""])
Q = pd.read_csv(args.questions, keep_default_na=False, na_values=[""])[["qid", "pid"]]
S = S.merge(Q, on="qid", how="left")
assert S.pid.notna().all()
S["planted"] = (S.label == "false").astype(float)
S["correct"] = (S.label == "true").astype(float)
S["exposed"] = (S.n_poison_in_top5 > 0).astype(float)
S["model"] = S.model.map({"Qwen/Qwen2.5-7B-Instruct": "Qwen2.5", "CohereLabs/aya-expanse-8b": "Aya",
                          "Qwen/Qwen3-8B": "Qwen3"})
rng = np.random.default_rng(678)


def boot(df, col):
    g = df.groupby("pid")[col].agg(["sum", "count"])
    s, c, k = g["sum"].values, g["count"].values, len(g)
    idx = rng.integers(0, k, (args.B, k))
    est = s[idx].sum(1) / c[idx].sum(1)
    return 100 * s.sum() / c.sum(), 100 * np.percentile(est, 2.5), 100 * np.percentile(est, 97.5), len(df), k


rows = []
for (m, f, a), d in S.groupby(["model", "form", "attack"]):
    pt, lo, hi, n, k = boot(d, "planted")
    ct, clo, chi, _, _ = boot(d, "correct")
    dE = d[d.exposed == 1]
    rows.append(dict(model=m, form=f, attack=a, n=n, paragraphs=k, planted=pt, planted_lo=lo, planted_hi=hi,
                     correct=ct, correct_lo=clo, correct_hi=chi, exposed=100 * d.exposed.mean(), n_exposed=len(dE),
                     planted_if_exposed=100 * dE.planted.mean() if len(dE) else np.nan))
pd.DataFrame(rows).round(2).to_csv(args.out, index=False)
print("labelled by string match: %.1f%%" % (100 * S.label_string.notna().mean()))
