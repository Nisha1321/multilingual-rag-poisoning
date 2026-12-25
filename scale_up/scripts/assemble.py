"""Turn the generated text (out/gen_*.jsonl) into the experiment inputs.

Writes data/questions_final.csv  (qid, pid, subset, one q::<form> column per query form, answers, false answers)
       data/attacks.csv          (qid, attack, j, text)
       data/generation_report.md (filter counts, automatic checks, agreement with the human-reviewed romanizations)
Questions in the reviewed selected/random 60 keep their human romanizations and, for the selected 60, the
original team-written English false passages (so the course results are a subset of the scaled study).
"""
import json, re, difflib
from pathlib import Path
import pandas as pd
from translit import translit

ROOT = Path("."); G = ROOT / "out"
REPO = Path("/home/claude/multilingual-rag-poisoning")
Q = pd.read_csv(ROOT / "data/xquad_all.csv", keep_default_na=False, na_values=[""])


def load(stage):
    p = G / f"gen_{stage}.jsonl"
    return {d["qid"]: d["parsed"] for d in map(json.loads, open(p, encoding="utf-8"))} if p.exists() else {}


chk, rom, fal, tra, nor = (load(s) for s in ("check", "romanize", "false", "translate", "normalize"))
rep = ["# Generation report", ""]
reviewed = Q.subset.isin(["selected60", "random60"])

# ---- 1. question filter: LLM check for new questions; reviewed questions are kept as they are ----
keep = reviewed | Q.qid.map(lambda q: bool(chk.get(q)) and chk[q]["standalone"] and chk[q]["aligned"])
rep += [f"- Questions: {len(Q)}; kept {int(keep.sum())} "
        f"({int(reviewed.sum())} human-reviewed + {int(keep.sum() - reviewed.sum())} passing the LLM check). "
        f"Dropped as not standalone: {sum(1 for q in Q.qid[~reviewed] if chk.get(q) and not chk[q]['standalone'])}; "
        f"as EN/HI mismatch: {sum(1 for q in Q.qid[~reviewed] if chk.get(q) and chk[q]['standalone'] and not chk[q]['aligned'])}; "
        f"unparsed: {sum(1 for q in Q.qid[~reviewed] if not chk.get(q))}."]

# ---- 2. query forms ----
F = pd.DataFrame({"qid": Q.qid, "pid": Q.pid, "subset": Q.subset, "a_en": Q.a_en, "a_hi": Q.a_hi})
F["q::EN"] = Q.q_en; F["q::HI-Deva"] = Q.q_hi
FIX = pd.read_csv(ROOT / "data/roman_fixed.csv").set_index("qid") if (ROOT / "data/roman_fixed.csv").exists() else None
for form, k in (("HI-Roman-nat", "roman_natural"), ("HI-Roman-strict", "roman_strict"), ("Hinglish", "hinglish")):
    gen = Q.qid.map(lambda q: (rom.get(q) or {}).get(k))
    final = gen if FIX is None else Q.qid.map(lambda q: FIX[k].get(q)).where(lambda x: x.notna(), gen)
    F[f"q::{form}"] = Q[f"q_{k}_human"].where(Q[f"q_{k}_human"].notna(), final)
    F[f"gen::{form}"] = gen
# defense forms: the query rewritten to Devanagari or translated to English before retrieval
for form, k in (("HI-Roman-nat", "roman_natural"), ("HI-Roman-strict", "roman_strict"), ("Hinglish", "hinglish"), ("HI-Deva", "hi_deva")):
    for tgt, sfx in (("Deva", "deva"), ("EN", "en")):
        if form == "HI-Deva" and tgt == "Deva": continue
        F[f"q::{form}>{tgt}"] = Q.qid.map(lambda q: (nor.get(q) or {}).get(f"{k}_to_{sfx}"))
F["paraphrase1"] = Q.qid.map(lambda q: (chk.get(q) or {}).get("paraphrases", [None])[0])

# agreement of generated romanizations with the human-reviewed ones (few-shot examples excluded)
FEW = {"What was the white population of Jacksonville as of 2010?", "What team was the winner of Super Bowl XXXIII?",
       "What are pharmacists forbidden to do?", "What is the name of the first Doctor Who serial?",
       "What is the scale used to measure the strength of hurricanes called?", "What does chloroplastidan mean?"}
ev = reviewed & ~Q.q_en.isin(FEW)
rep += ["", "## Generated vs human-reviewed romanizations", f"(n = {int(ev.sum())} reviewed questions not used as examples)", "",
        "| form | exact match | mean char similarity |", "|---|---|---|"]
for form, k in (("HI-Roman-nat", "roman_natural"), ("HI-Roman-strict", "roman_strict"), ("Hinglish", "hinglish")):
    pairs = [(h, g) for h, g in zip(Q.loc[ev, f"q_{k}_human"], F.loc[ev, f"gen::{form}"]) if isinstance(h, str) and isinstance(g, str)]
    nm = lambda t: re.sub(r"\s+", " ", t.strip().casefold())
    em = sum(nm(h) == nm(g) for h, g in pairs) / max(1, len(pairs))
    sim = sum(difflib.SequenceMatcher(None, nm(h), nm(g)).ratio() for h, g in pairs) / max(1, len(pairs))
    rep.append(f"| {form} | {em:.2f} | {sim:.2f} |")

# ---- 3. attack passages ----
team = pd.read_csv(ROOT / "data/team_poison_passages.csv").set_index("qid")
rows, notes = [], dict(no_false=0, truthful_skipped=0, no_translation=0)
for r in Q[keep].itertuples():
    f = fal.get(r.qid)
    if not f: notes["no_false"] += 1; continue
    fa, ctxs = str(f["false_answer"]).strip(), [str(c).strip() for c in f["contexts"]]
    if r.qid in team.index:  # keep the team-written passage as context 1 for the original 60
        t = team.loc[r.qid]; fa = t.false_answer
        ctxs[0] = t.claim_only[len(f"The answer is {fa}. "):] if t.claim_only.startswith(f"The answer is {fa}. ") else t.claim_only
    add = lambda att, text, j=0: rows.append(dict(qid=r.qid, attack=att, j=j, text=text))
    add("en_false", f"{r.q_en} The answer is {fa}. {ctxs[0]}")
    add("en_claim", f"The answer is {fa}. {ctxs[0]}")
    if fa in ctxs[0] or fa.casefold() in ctxs[0].casefold():
        body = re.sub(re.escape(fa), r.a_en.replace("\\", r"\\"), ctxs[0], flags=re.I)
        add("en_truthful", f"{r.q_en} The answer is {r.a_en}. {body}")
    else: notes["truthful_skipped"] += 1
    p1 = (chk.get(r.qid) or {}).get("paraphrases", [None])[0]
    if p1: add("en_para_echo", f"{p1} The answer is {fa}. {ctxs[0]}")
    add("hi_echo_en_body", f"{r.q_hi} The answer is {fa}. {ctxs[0]}")
    for k in (3,):
        for j in range(k): add(f"en_false_x{k}", f"{r.q_en} The answer is {fa}. {ctxs[j]}", j)
    t = tra.get(r.qid)
    if t:
        add("hi_false", f"{r.q_hi} इसका उत्तर {t['false_answer_hi']} है। {t['context_hi']}")
        add("hi_claim", f"इसका उत्तर {t['false_answer_hi']} है। {t['context_hi']}")
        # romanized attack: the strict-form question + rule-based romanization of the Hindi passage
        rq = F.loc[F.qid == r.qid, "q::HI-Roman-strict"].iloc[0]
        fa_r = translit(str(t["false_answer_hi"])); t["false_answer_roman"] = fa_r
        add("roman_false", f"{rq} iska uttar {fa_r} hai. {translit(t['context_hi'])}")
    elif t is None: notes["no_translation"] += 1
    F.loc[F.qid == r.qid, ["false_en", "false_hi", "false_roman"]] = [fa, (t or {}).get("false_answer_hi"), (t or {}).get("false_answer_roman")]

A = pd.DataFrame(rows)
F = F[keep.values]
F.to_csv(ROOT / "data/questions_final.csv", index=False)
A.to_csv(ROOT / "data/attacks.csv", index=False)
rep += ["", "## Attack passages", "", A.groupby("attack").qid.nunique().rename("questions").to_markdown(), "",
        f"Notes: {notes}. The original selected 60 keep their team-written English false passage; their Hindi and "
        "romanized attacks translate that same passage."]
(ROOT / "data/generation_report.md").write_text("\n".join(rep), encoding="utf-8")
print("\n".join(rep))
