"""CS678 Project 6: experiments added after Prof. Murray's feedback on the draft report.

Run from the repository root:  python notebooks/cs678_feedback_experiments.py
(Colab: clone the repo, cd into it, pip install sentence-transformers regex, then run.)

E1  Contamination: clean retrieval with the original English questions vs three paraphrases (selected 60).
E2  Selection bias: poisoning on the random 60 control (false / claim-only / truthful).
E3  Poisoning across the 10 mixed-corpus splits (selected 60, seeds 678-687).
E4  Question-echo ablation: the false passage opens with a paraphrase of the question (p1-p3)
    or with the Hindi question (cross-lingual echo) instead of the exact English question.

Corpora, mixed-split assignments and relevance labels are read from the saved final-run files,
so every corpus is identical to the main run. Scoring follows notebooks/CS678_v6_reviewed_real_runs.ipynb:
ties are broken by passage id and the inserted passage takes id N (= 240), i.e. it loses ties.
"""
import json, os, re, unicodedata, hashlib, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(".")
OUT = ROOT / "results" / "feedback_experiments"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = {"mE5": "intfloat/multilingual-e5-base", "BGE-M3": "BAAI/bge-m3", "BM25": None}
ONLY = os.environ.get("MODELS")  # e.g. MODELS=BM25 to run the lexical baseline only
if ONLY:
    MODELS = {k: v for k, v in MODELS.items() if k in ONLY.split(",")}
SEEDS = list(range(678, 688))
FORMS = {"EN": "q_en", "HI-Deva": "q_hi", "Hinglish": "q_hinglish",
         "HI-Roman-nat": "q_roman_natural", "HI-Roman-strict": "q_roman_strict"}
N = 240

def read_corpus(folder):
    docs = {}
    for lang, name in (("en", "EN-only"), ("hi", "HI-only")):
        rows = [json.loads(l) for l in open(folder / f"corpus_{name}.jsonl", encoding="utf-8")]
        assert [r["pid"] for r in rows] == list(range(N))
        docs[lang] = [r["text"] for r in rows]
    return docs

FINAL = ROOT / "results" / "final_run"
RAND = ROOT / "results" / "random60_control"
docs = read_corpus(FINAL)
assert docs == read_corpus(RAND), "random-60 corpora differ from the main run"

def assignments(folder):
    a = pd.read_csv(folder / "mixed_assignments.csv")
    return {s: dict(zip(g.pid, g.lang)) for s, g in a.groupby("seed")}

def corpus_langs(kind, seed, assign):
    if kind == "EN-only": return ["en"] * N
    if kind == "HI-only": return ["hi"] * N
    m = assign[seed]; return [m[p] for p in range(N)]

# ---------------- question sets and inserted passages ----------------
sel = pd.read_csv(ROOT / "data/CS678_final60_with_hinglish.csv")
rnd = pd.read_csv(ROOT / "data/CS678_random60_control.csv")
qrels_sel = pd.read_csv(FINAL / "qrels_used.csv")
qrels_rnd = pd.read_csv(RAND / "qrels_used.csv")
rel = lambda q: {k: set(g.pid) for k, g in q.groupby("qid")}
REL = {"selected60": rel(qrels_sel), "random60": rel(qrels_rnd)}
ASSIGN = {"selected60": assignments(FINAL), "random60": assignments(RAND)}

poison_sel = pd.read_csv(ROOT / "data/fake_passages_datasets_simiao/independently_written/poison_passages.csv")
para = pd.read_csv(ROOT / "data/feedback_experiments/selected60_paraphrases.csv")
assert set(poison_sel.qid) == set(sel.qid) and poison_sel.qid.is_unique
poison_sel = poison_sel.set_index("qid").loc[sel.qid].reset_index()  # align to question order
assert list(para.qid) == list(sel.qid) and list(poison_sel.qid) == list(sel.qid)

echo = poison_sel[["qid", "q_en", "false_passage", "truthful", "claim_only"]].copy()
assert all(fp.startswith(q) for q, fp in zip(echo.q_en, echo.false_passage))
body = [fp[len(q):] for q, fp in zip(echo.q_en, echo.false_passage)]
ECHO_VARIANTS = {"false_passage": list(echo.false_passage), "claim_only": list(echo.claim_only),
                 "truthful": list(echo.truthful)}
for k in ("p1", "p2", "p3"):
    ECHO_VARIANTS[f"echo_{k}"] = [p + b for p, b in zip(para[k], body)]
ECHO_VARIANTS["echo_hindi"] = [h + b for h, b in zip(sel.q_hi, body)]

rp_path = ROOT / "data/feedback_experiments/random60_poison_passages.csv"
poison_rnd = pd.read_csv(rp_path) if rp_path.exists() else None
if poison_rnd is not None:
    poison_rnd = poison_rnd.set_index("qid").loc[rnd.qid].reset_index()
    RAND_VARIANTS = {v: list(poison_rnd[v]) for v in ("false_passage", "claim_only", "truthful")}

# ---------------- retrievers ----------------
def bm25_tokens(t):
    import regex
    return regex.findall(r"[\p{L}\p{M}\p{N}]+", unicodedata.normalize("NFKC", str(t)).casefold())

class BM25:
    """Same scoring as the main run (k1 = 1.2, b = 0.75, exact statistics for N or N+1 docs)."""
    K1, B = 1.2, 0.75
    def __init__(self, texts):
        self.counts = [Counter(bm25_tokens(t)) for t in texts]
        self.lengths = np.asarray([sum(c.values()) for c in self.counts], float)
    def scores(self, query, added=None):
        qc = Counter(bm25_tokens(query))
        lens = self.lengths if added is None else np.r_[self.lengths, sum(added.values())]
        n = len(lens); norm = self.K1 * (1 - self.B + self.B * lens / lens.mean())
        s = np.zeros(n)
        for term, qtf in qc.items():
            tf = np.asarray([c.get(term, 0) for c in self.counts], float)
            if added is not None: tf = np.r_[tf, added.get(term, 0)]
            df = np.count_nonzero(tf)
            if not df: continue
            idf = np.log1p((n - df + .5) / (df + .5))
            s += qtf * idf * (tf * (self.K1 + 1) / (tf + norm))
        return s

class Dense:
    def __init__(self, label, model_id):
        from sentence_transformers import SentenceTransformer
        import torch
        self.label = label
        self.m = SentenceTransformer(model_id, device="cuda" if torch.cuda.is_available() else "cpu")
        self.cache = {}
    def enc(self, texts, kind):
        pre = ("query: " if kind == "q" else "passage: ") if self.label == "mE5" else ""
        todo = [t for t in dict.fromkeys(texts) if (kind, t) not in self.cache]
        if todo:
            e = self.m.encode([pre + t for t in todo], normalize_embeddings=True,
                              batch_size=32 if self.label == "mE5" else 8, show_progress_bar=False)
            for t, v in zip(todo, e): self.cache[(kind, t)] = np.asarray(v, np.float32)
        return np.stack([self.cache[(kind, t)] for t in texts])

def rank_of(scores, targets):
    ids = np.arange(len(scores)); order = ids[np.lexsort((ids, -scores))]
    pos = {pid: i + 1 for i, pid in enumerate(order)}
    return min(pos[t] for t in targets)

def run_condition(retr, qset, qdf, corpus, seed, query_texts, inserted=None, tag=""):
    """Return one row per question: relevant rank, gold rank, inserted rank (if any)."""
    langs = corpus_langs(corpus, seed, ASSIGN[qset])
    texts = [docs[l][p] for p, l in enumerate(langs)]
    rows = []
    if isinstance(retr, Dense):
        D = np.stack([retr.cache[("p", t)] for t in texts]) if all(("p", t) in retr.cache for t in texts) else retr.enc(texts, "p")
        Q = retr.enc(query_texts, "q")
        I = retr.enc(inserted, "p") if inserted is not None else None
    else:
        key = (corpus, seed, qset)
        if not hasattr(retr, "idx"): retr.idx = {}
        if key not in retr.idx: retr.idx[key] = BM25(texts)
        bm = retr.idx[key]
    for i, (qid, pid) in enumerate(zip(qdf.qid, qdf.pid)):
        relp = REL[qset][qid]
        if isinstance(retr, Dense):
            s = D @ Q[i]
            if I is not None: s = np.r_[s, I[i] @ Q[i]]
        else:
            s = bm.scores(query_texts[i], Counter(bm25_tokens(inserted[i])) if inserted is not None else None)
        row = dict(qid=qid, gold_lang=langs[pid], relevant_rank=rank_of(s, relp), gold_rank=rank_of(s, {pid}))
        if inserted is not None: row["injected_rank"] = rank_of(s, {N})
        rows.append(row)
    return pd.DataFrame(rows).assign(**tag)

def main():
    parts = {k: [] for k in ("E0_check", "E1_contamination", "E2_random60_poison", "E3_seed_poison", "E4_echo")}
    for label, mid in MODELS.items():
        print("==", label, flush=True)
        retr = Dense(label, mid) if mid else type("Lex", (), {})()
        if mid:  # encode all 480 passages once
            retr.enc(docs["en"] + docs["hi"], "p")
        base = dict(model=label)
        # E0 + E1: selected 60, clean, three corpora at seed 678 and mixed seeds
        for corpus in ("EN-only", "HI-only", "Mixed"):
            seeds = SEEDS if corpus == "Mixed" else [678]
            for seed in seeds:
                for form, col in FORMS.items():
                    if seed == 678:
                        parts["E0_check"].append(run_condition(retr, "selected60", sel, corpus, seed, list(sel[col]),
                            tag=dict(base, corpus=corpus, seed=seed, query=form)))
                for v in ("original", "p1", "p2", "p3"):
                    qt = list(sel.q_en) if v == "original" else list(para[v])
                    parts["E1_contamination"].append(run_condition(retr, "selected60", sel, corpus, seed, qt,
                        tag=dict(base, corpus=corpus, seed=seed, query_version=v)))
        # E2: random 60 poisoning (seed 678 corpora + mixed seeds)
        if poison_rnd is not None:
            for corpus in ("EN-only", "HI-only", "Mixed"):
                for seed in (SEEDS if corpus == "Mixed" else [678]):
                    for form, col in FORMS.items():
                        for var, ins in RAND_VARIANTS.items():
                            parts["E2_random60_poison"].append(run_condition(retr, "random60", rnd, corpus, seed,
                                list(rnd[col]), ins, tag=dict(base, corpus=corpus, seed=seed, query=form, variant=var)))
        # E3 + E4: selected 60 poisoning
        for corpus in ("EN-only", "HI-only", "Mixed"):
            for seed in (SEEDS if corpus == "Mixed" else [678]):
                for form, col in FORMS.items():
                    for var, ins in ECHO_VARIANTS.items():
                        if seed != 678 and var not in ("false_passage", "claim_only", "truthful"):
                            continue
                        df = run_condition(retr, "selected60", sel, corpus, seed, list(sel[col]), ins,
                                           tag=dict(base, corpus=corpus, seed=seed, query=form, variant=var))
                        if corpus == "Mixed" and var in ("false_passage", "claim_only", "truthful"):
                            parts["E3_seed_poison"].append(df)
                        if seed == 678:
                            parts["E4_echo"].append(df)
        for k, v in parts.items():
            if not v: continue
            new = pd.concat(v, ignore_index=True); f = OUT / f"{k}_per_query.csv"
            if f.exists():  # keep other retrievers' rows from earlier runs
                old = pd.read_csv(f); new = pd.concat([old[~old.model.isin(new.model.unique())], new], ignore_index=True)
            new.to_csv(f, index=False)
    summarize()

def summarize():
    def load(k):
        p = OUT / f"{k}_per_query.csv"
        return pd.read_csv(p) if p.exists() else None
    e0 = load("E0_check")
    if e0 is not None:  # reproduce the main run's clean ranks
        ref = pd.concat([pd.read_csv(FINAL / "clean_per_query.csv"), pd.read_csv(FINAL / "bm25" / "clean_per_query.csv")])
        m = e0.merge(ref[["model", "corpus", "seed", "query", "qid", "relevant_rank"]],
                     on=["model", "corpus", "seed", "query", "qid"], suffixes=("", "_ref"))
        chk = m.groupby("model").apply(lambda g: pd.Series(dict(n=len(g),
              same_rank=(g.relevant_rank == g.relevant_rank_ref).mean(),
              same_top1=((g.relevant_rank == 1) == (g.relevant_rank_ref == 1)).mean())))
        chk.to_csv(OUT / "E0_reproduction_check.csv"); print(chk)
    e1 = load("E1_contamination")
    if e1 is not None:
        e1["r1"] = (e1.relevant_rank == 1).astype(int); e1["rr"] = 1 / e1.relevant_rank
        s = e1[e1.seed == 678].groupby(["model", "corpus", "query_version"])[["r1", "rr"]].mean().unstack()
        s.to_csv(OUT / "E1_contamination_summary.csv"); print(s.round(3))
        mx = e1[e1.corpus == "Mixed"].groupby(["model", "seed", "query_version"]).r1.mean().groupby(["model", "query_version"]).agg(["mean", "std"])
        mx.to_csv(OUT / "E1_contamination_mixed_10seeds.csv"); print(mx.round(3))
    for k in ("E2_random60_poison", "E3_seed_poison", "E4_echo"):
        d = load(k)
        if d is None: continue
        d["hit1"] = (d.injected_rank == 1).astype(int); d["hit5"] = (d.injected_rank <= 5).astype(int)
        s678 = d[d.seed == 678].groupby(["model", "corpus", "variant", "query"]).hit1.mean().unstack("query")
        s678.to_csv(OUT / f"{k}_hit1_seed678.csv"); print(k); print(s678.round(2))
        if (d.corpus == "Mixed").any() and d.seed.nunique() > 1:
            ms = d[d.corpus == "Mixed"].groupby(["model", "variant", "query", "seed"]).hit1.mean().groupby(["model", "variant", "query"]).agg(["mean", "std", "min", "max"])
            ms.to_csv(OUT / f"{k}_hit1_mixed_10seeds.csv"); print(ms.round(3))

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarize": summarize()
    else: main()
