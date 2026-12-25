"""Build the full XQuAD EN/HI question table (1,190 questions, 240 paragraphs).

Questions from the reviewed 60 (selected) and the random-60 control keep their
human-reviewed romanizations; every other question gets machine-generated forms later.
Run from /home/claude/upgrade:  python scripts/prep_questions.py
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(".")
REPO = Path("/home/claude/multilingual-rag-poisoning")


def load(lang):
    d = json.load(open(ROOT / f"data/xquad.{lang}.json", encoding="utf-8"))["data"]
    paras, qas = [], []
    for art in d:
        for para in art["paragraphs"]:
            pid = len(paras)
            paras.append(dict(pid=pid, title=art["title"], text=para["context"]))
            for qa in para["qas"]:
                qas.append(dict(qid=qa["id"], pid=pid, title=art["title"],
                                question=qa["question"].strip(), answer=qa["answers"][0]["text"].strip()))
    return pd.DataFrame(paras), pd.DataFrame(qas)


p_en, q_en = load("en")
p_hi, q_hi = load("hi")
assert len(p_en) == len(p_hi) == 240 and list(q_en.qid) == list(q_hi.qid)
qa = q_en.rename(columns={"question": "q_en", "answer": "a_en"}).merge(
    q_hi[["qid", "question", "answer"]].rename(columns={"question": "q_hi", "answer": "a_hi"}), on="qid")
qa["gold_words"] = qa.pid.map(dict(zip(p_en.pid, p_en.text.str.split().str.len())))

sel = pd.read_csv(REPO / "data/CS678_final60_with_hinglish.csv", encoding="utf-8-sig")
rnd = pd.read_csv(REPO / "data/CS678_random60_control.csv", encoding="utf-8-sig")
qa["subset"] = "new"
qa.loc[qa.qid.isin(rnd.qid), "subset"] = "random60"
qa.loc[qa.qid.isin(sel.qid), "subset"] = "selected60"
for col in ("q_roman_natural", "q_roman_strict", "q_hinglish"):
    ref = pd.concat([sel[["qid", col]], rnd[["qid", col]]] if col in rnd else [sel[["qid", col]]])
    qa[col + "_human"] = qa.qid.map(dict(zip(ref.qid, ref[col])))

out = ROOT / "data/xquad_all.csv"
qa.to_csv(out, index=False, encoding="utf-8")
pd.concat([p_en.assign(lang="en"), p_hi.assign(lang="hi")]).to_csv(ROOT / "data/xquad_paragraphs.csv", index=False)
print(qa.subset.value_counts().to_dict(), "| human romanizations:",
      qa.q_roman_natural_human.notna().sum(), "| saved", out)
