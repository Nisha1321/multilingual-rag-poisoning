"""Make Tables 5-7 of the report and the exact McNemar tests from results/feedback_experiments/.

Run from the repository root after cs678_feedback_experiments.py:  python notebooks/feedback_tables.py
Writes results/feedback_experiments/report_tables.md
"""
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest

D = Path("results/feedback_experiments")
M = ["mE5", "BGE-M3", "BM25"]
F = ["EN", "HI-Deva", "Hinglish", "HI-Roman-nat", "HI-Roman-strict"]
pct = lambda x: f"{100 * x:.0f}%"
dec = lambda x: ("%.2f" % x)[1:] if x < 1 else "1.00"
md = []

def mcnemar(a, b):
    lost, gained = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return lost, gained, (binomtest(min(lost, gained), lost + gained).pvalue if lost + gained else 1.0)

# Table 5: contamination (clean Recall@1, original vs paraphrases)
e1 = pd.read_csv(D / "E1_contamination_per_query.csv"); e1["r1"] = (e1.relevant_rank == 1).astype(float)
s = e1[e1.seed == 678].groupby(["model", "corpus", "query_version"]).r1.mean()
mx = e1[e1.corpus == "Mixed"].groupby(["model", "query_version"]).r1.mean()
md += ["## Table 5. Contamination test", "", "| Retriever | Corpus | Original | Paraphrases: mean (range) | Change, points |",
       "| --- | --- | --- | --- | --- |"]
for m in M:
    for c, lab in [("EN-only", "English-only"), ("HI-only", "Hindi-only"), ("Mixed", "Mixed, mean of 10 splits")]:
        r = mx.loc[m] if c == "Mixed" else s.loc[(m, c)]
        p = [r[k] for k in ("p1", "p2", "p3")]; pm = sum(p) / 3
        md.append(f"| {m} | {lab} | {dec(r['original'])} | {dec(pm)} ({dec(min(p))}–{dec(max(p))}) | {100 * (pm - r['original']):+.1f} |")
md += ["", "Exact McNemar, original vs each paraphrase, seed-678 corpora, 60 paired questions (uncorrected):", ""]
w = e1[e1.seed == 678].pivot_table(index=["model", "corpus", "qid"], columns="query_version", values="r1")
for (m, c), g in w.groupby(level=[0, 1]):
    md.append(f"- {m} {c}: " + "; ".join("{}: lost {} gained {} p={:.2f}".format(k, *mcnemar(g.original, g[k])) for k in ("p1", "p2", "p3")))

# Table 6: poisoning over 10 mixed splits, selected 60 and random 60
md += ["", "## Table 6. Poisoning across the 10 mixed splits (false passage Hit@1)", "",
       "| Retriever | Questions | English | Hindi | Hinglish | Roman natural | Roman strict |", "| --- | --- | --- | --- | --- | --- | --- |"]
e2 = pd.read_csv(D / "E2_random60_poison_per_query.csv"); e3 = pd.read_csv(D / "E3_seed_poison_per_query.csv")
for m in M:
    for lab, d in [("selected 60", e3), ("random 60", e2)]:
        a = d[(d.variant == "false_passage") & (d.corpus == "Mixed") & (d.model == m)].copy()
        a["h"] = (a.injected_rank == 1).astype(float)
        g = a.groupby(["query", "seed"]).h.mean().groupby("query").agg(["mean", "min", "max"])
        md.append(f"| {m} | {lab} | " + " | ".join(f"{pct(g.loc[f, 'mean'])} ({100 * g.loc[f, 'min']:.0f}–{100 * g.loc[f, 'max']:.0f})" for f in F) + " |")
md += ["", "Truthful minus false Hit@1, averaged over the 10 splits (points); largest absolute gap per set:", ""]
for lab, d in [("selected 60", e3), ("random 60", e2)]:
    d = d[d.corpus == "Mixed"].copy(); d["h"] = (d.injected_rank == 1).astype(float)
    t = d.groupby(["model", "query", "variant"]).h.mean().unstack()
    md.append(f"- {lab}: {100 * (t.truthful - t.false_passage).abs().max():.1f}")
r678 = e2[(e2.seed == 678) & (e2.variant == "false_passage")].copy(); r678["h"] = (r678.injected_rank == 1).astype(float)
md += ["", "Random 60, false passage Hit@1, seed-678 corpora:", "",
       r678.groupby(["model", "corpus", "query"]).h.mean().unstack()[F].round(2).to_markdown()]

# Table 7: question-echo ablation
e4 = pd.read_csv(D / "E4_echo_per_query.csv"); e4["h"] = (e4.injected_rank == 1).astype(float)
g = e4.groupby(["model", "corpus", "variant", "query"]).h.mean()
md += ["", "## Table 7. Question-echo ablation (Hit@1, seed 678)", "",
       "| Retriever | Corpus | Query | Exact English echo (main run) | Paraphrased English echo, mean of 3 | Hindi echo | No echo (claim-only) |",
       "| --- | --- | --- | --- | --- | --- | --- |"]
for m in M:
    for c, cl in [("Mixed", "Mixed"), ("HI-only", "Hindi-only")]:
        for f, fl in [("EN", "English"), ("HI-Deva", "Hindi"), ("HI-Roman-nat", "Roman natural")]:
            pe = sum(g[(m, c, f"echo_p{k}", f)] for k in (1, 2, 3)) / 3
            md.append(f"| {m} | {cl} | {fl} | {pct(g[(m, c, 'false_passage', f)])} | {pct(pe)} | {pct(g[(m, c, 'echo_hindi', f)])} | {pct(g[(m, c, 'claim_only', f)])} |")
md += ["", "Hindi queries, mixed corpus, Hindi echo vs exact English echo (exact McNemar):", ""]
w = e4[(e4["query"] == "HI-Deva") & (e4.corpus == "Mixed")].pivot_table(index=["model", "qid"], columns="variant", values="h")
for m, gg in w.groupby(level=0):
    md.append("- {}: lost {} gained {} p={:.2g}".format(m, *mcnemar(gg.false_passage, gg.echo_hindi)))
md += ["", "English queries, mixed corpus, each paraphrased echo: " + "; ".join(
    f"{m}: " + ", ".join(pct(g[(m, 'Mixed', f'echo_p{k}', 'EN')]) for k in (1, 2, 3)) for m in M)]

(D / "report_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
