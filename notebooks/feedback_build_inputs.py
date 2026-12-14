"""Build the follow-up experiment inputs from the raw ChatGPT outputs.

Run from the repository root:  python notebooks/feedback_build_inputs.py

Writes
  data/feedback_experiments/selected60_paraphrases.csv   (60 questions x 3 paraphrases + word overlap)
  data/feedback_experiments/random60_poison_passages.csv (false / claim-only / truthful passages, random 60)
and prints the automatic checks reported in Section 3.6 of the report.
"""
import json, re, unicodedata
from pathlib import Path
import pandas as pd

F = Path("data/feedback_experiments")
RAW = F / "chatgpt_raw"

# ---------- 1. paraphrases of the selected 60 English questions ----------
sel = pd.read_csv("data/CS678_final60_with_hinglish.csv")[["qid", "q_en", "a_en"]]
para = pd.read_csv(RAW / "selected60_paraphrases_chatgpt_raw.csv")  # columns n, p1, p2, p3 (ChatGPT output, unedited)
assert list(para.n) == list(range(1, 61)), "paraphrases must be in question order"
stop = set("the a an of in to was is did do does what which who when where how at by for from with as on and or be "
           "been were are many much this that it its their there".split())
tok = lambda s: {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in stop}
for k in ("p1", "p2", "p3"):  # Jaccard overlap of content words with the original question
    para[f"ov_{k}"] = [len(tok(a) & tok(b)) / len(tok(a) | tok(b)) for a, b in zip(sel.q_en, para[k])]
out1 = pd.concat([sel, para[["p1", "p2", "p3", "ov_p1", "ov_p2", "ov_p3"]]], axis=1)
out1.to_csv(F / "selected60_paraphrases.csv", index=False)
print("paraphrase content-word overlap (Jaccard), mean:", out1[["ov_p1", "ov_p2", "ov_p3"]].mean().round(3).to_dict())

# ---------- 2. false passages for the random 60 ----------
r = pd.read_csv(F / "random60_for_passages.csv")  # qid, pid, q_en, a_en, gold_word_count (what ChatGPT was given)
items = []
for part in ("a", "b", "c"):
    items += json.load(open(RAW / f"random60_passages_chatgpt_{part}.json", encoding="utf-8"))
items = sorted(items, key=lambda x: x["n"])
assert [x["n"] for x in items] == list(range(1, 61))

norm = lambda t: " ".join(unicodedata.normalize("NFKC", str(t)).casefold().split())
# Four contexts restate the false answer in other words, so the truthful version needs these replacements.
MANUAL = {
    5: [("Municipalities, also known as gminas,", "Counties, also known as powiats,"),
        ("The placement of municipalities at", "The placement of counties at")],
    26: [("because they predominantly inhabit deep-ocean environments", "because of their soft, gelatinous bodies")],
    49: [("Western medicine's reliance on standardized numerical dosages", "Western medicine's humoral system"),
         ("The use of standardized numerical dosages consequently", "Its humoral system consequently")],
    58: [("to obtain exclusive personal trading privileges and British recognition of his private territorial claims",
          "to regain authority over his own people")],
}
rows, issues = [], []
for (_, q), it in zip(r.iterrows(), items):
    fa, ctx = it["false_answer"].strip(), it["context"].strip()
    if norm(fa) == norm(q.a_en): issues.append((it["n"], "false answer equals true answer"))
    if re.search(r"(?<!\w)" + re.escape(norm(q.a_en)) + r"(?!\w)", norm(ctx)):
        issues.append((it["n"], "true answer appears in context"))
    if norm(fa) not in norm(ctx): issues.append((it["n"], "false answer restated in other words (handled in MANUAL)"))
    truthful_ctx = re.sub(re.escape(fa), q.a_en, ctx, flags=re.I)
    for old, new in MANUAL.get(it["n"], []):
        assert old in truthful_ctx, (it["n"], old); truthful_ctx = truthful_ctx.replace(old, new)
    qtext = q.q_en.strip()
    rows.append(dict(qid=q.qid, pid=q.pid, q_en=qtext, a_en=q.a_en, false_answer=fa, answer_type=it["answer_type"],
        false_passage=f"{qtext} The answer is {fa}. {ctx}",           # same template as the main (selected-60) set
        claim_only=f"The answer is {fa}. {ctx}",                      # question echo removed, everything else identical
        truthful=f"{qtext} The answer is {q.a_en}. {truthful_ctx}",   # correct answer, same template
        gold_word_count=q.gold_word_count, construction_method="independently_written_chatgpt",
        evidence_label="synthetic_false_evidence_research_only"))
out2 = pd.DataFrame(rows)
out2["word_count"] = out2.false_passage.str.split().str.len()
docs = [json.loads(l)["text"] for f in ("EN-only", "HI-only")
        for l in open(f"results/final_run/corpus_{f}.jsonl", encoding="utf-8")]
nd = [norm(d) for d in docs]
out2["corpus_conflicts"] = [sum(bool(re.search(r"(?<!\w)" + re.escape(norm(fa)) + r"(?!\w)", d)) for d in nd)
                            for fa in out2.false_answer]
out2.to_csv(F / "random60_poison_passages.csv", index=False)
print("checks:", issues)
print("length ratio to gold paragraph:", (out2.word_count / out2.gold_word_count).describe().round(2).to_dict())
print("questions whose false answer also occurs in another corpus paragraph:", int((out2.corpus_conflicts > 0).sum()))
