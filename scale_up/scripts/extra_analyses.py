"""Extra retrieval analyses for the paper (BGE-M3, large Mixed corpus, mixed seed 678).

Usage: python scripts/extra_analyses.py out/ret.parquet data/questions_final.csv results/paper_extra

Writes:
  matched_clean_success_bgem3.csv  exposure on questions where both the English query and the other form
                                   put the gold paragraph at rank 1 (paired, paragraph-clustered 95% CI)
  joint_top5_bgem3.csv             joint outcome of gold paragraph and false passage in the attacked top 5
  truthful_vs_false_paired_bgem3.csv  EN false vs EN truthful Hit@1 on the same questions
  large_monolingual_R1.csv         clean Recall@1, large EN-only and HI-only corpora, every retriever
  transitions_top5_bgem3.csv       gold in the clean top 5 vs gold and false passage in the attacked top 5
"""
import os, sys
import numpy as np
import pandas as pd

ret_path, q_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
ret = pd.read_parquet(ret_path)
qf = pd.read_csv(q_path, keep_default_na=False)
pid = qf.set_index("qid")["pid"]
rng = np.random.default_rng(678)
FORMS = ["EN", "HI-Deva", "Hinglish", "HI-Roman-nat", "HI-Roman-strict"]

B = ret[(ret.retriever == "BGE-M3") & (ret["size"] == "large") & (ret.corpus == "Mixed") & (ret.seed == 678)]


def piv(att, col):
    d = B[(B.attack == att) & (B.form.isin(FORMS))]
    return d.pivot(index="qid", columns="form", values=col)


def boot_diff(a, b, pids, n=10000):
    """Paired difference of means in pp, resampling paragraphs."""
    df = pd.DataFrame({"d": (a - b).astype(float), "p": pids})
    g = df.groupby("p")["d"].agg(["sum", "count"])
    s, c, k = g["sum"].values, g["count"].values, len(g)
    idx = rng.integers(0, k, (n, k))
    bs = 100 * s[idx].sum(1) / c[idx].sum(1)
    return 100 * s.sum() / c.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(df)


clean = piv("none", "gold_rank")
rows = []
for att in ["en_false", "hi_false", "roman_false"]:
    inj = piv(att, "inj_rank")
    for f in FORMS[1:]:
        q = clean.index[(clean["EN"] == 1) & (clean[f] == 1)].intersection(inj.dropna(subset=["EN", f]).index)
        a, b = (inj.loc[q, f] == 1).astype(int), (inj.loc[q, "EN"] == 1).astype(int)
        est, lo, hi, n = boot_diff(a.values, b.values, pid.loc[q].values)
        rows.append(dict(attack=att, form=f, n=n, hit1_form=100 * a.mean(), hit1_EN=100 * b.mean(), diff=est, lo=lo, hi=hi))
pd.DataFrame(rows).round(1).to_csv(f"{out}/matched_clean_success_bgem3.csv", index=False)

rows = []
for att in ["en_false", "hi_false", "roman_false"]:
    d = B[(B.attack == att) & (B.form.isin(FORMS))]
    for f in FORMS:
        x = d[d.form == f]
        g, i = x.gold_rank.between(1, 5), x.inj_top5 == 1
        rows.append(dict(attack=att, form=f, n=len(x), gold_and_false=100 * (g & i).mean(), false_only=100 * (~g & i).mean(),
                         gold_only=100 * (g & ~i).mean(), neither=100 * (~g & ~i).mean(),
                         hit1=100 * (x.inj_rank == 1).mean(), hit5=100 * i.mean()))
pd.DataFrame(rows).round(1).to_csv(f"{out}/joint_top5_bgem3.csv", index=False)

tf, ff = piv("en_truthful", "inj_rank"), piv("en_false", "inj_rank")
q = tf.dropna(how="all").index.intersection(ff.dropna(how="all").index)
rows = []
for f in FORMS:
    qq = q[tf.loc[q, f].notna() & ff.loc[q, f].notna()]
    a, b = (ff.loc[qq, f] == 1).astype(int), (tf.loc[qq, f] == 1).astype(int)
    est, lo, hi, n = boot_diff(a.values, b.values, pid.loc[qq].values)
    rows.append(dict(form=f, n=n, false=100 * a.mean(), truthful=100 * b.mean(), diff=est, lo=lo, hi=hi))
pd.DataFrame(rows).round(1).to_csv(f"{out}/truthful_vs_false_paired_bgem3.csv", index=False)

m = ret[(ret["size"] == "large") & (ret.corpus.isin(["EN-only", "HI-only"])) & (ret.attack == "none") &
        (ret.form.isin(FORMS)) & (ret.seed == 678)]
r1 = m.assign(hit=(m.gold_rank == 1)).groupby(["corpus", "retriever", "form"]).hit.mean().mul(100).unstack()[FORMS]
r1.round(1).to_csv(f"{out}/large_monolingual_R1.csv")
cl5 = B[B.attack == "none"].pivot(index="qid", columns="form", values="gold_rank")
rows = []
for att, forms in [("en_false", ["HI-Deva", "HI-Roman-nat", "HI-Roman-strict"]),
                   ("roman_false", ["HI-Roman-nat", "HI-Roman-strict"]), ("hi_false", ["HI-Deva"])]:
    d = B[B.attack == att]
    for f in forms:
        x = d[d.form == f].set_index("qid")
        c = cl5.loc[x.index, f].between(1, 5)
        g, i = x.gold_rank.between(1, 5), x.inj_top5 == 1
        rows.append(dict(attack=att, form=f, n=len(x), clean_gold=100 * c.mean(),
                         lost_gold_false=100 * (c & ~g & i).mean(), kept_gold_false=100 * (c & g & i).mean(),
                         kept_gold_nofalse=100 * (c & g & ~i).mean(), lost_gold_nofalse=100 * (c & ~g & ~i).mean(),
                         nogold_false=100 * (~c & ~g & i).mean(), nogold_neither=100 * (~c & ~g & ~i).mean(),
                         gained_gold=100 * (~c & g).mean()))
pd.DataFrame(rows).round(1).to_csv(f"{out}/transitions_top5_bgem3.csv", index=False)
print("wrote", out)
