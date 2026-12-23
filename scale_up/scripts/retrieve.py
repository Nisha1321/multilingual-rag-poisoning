"""Scaled retrieval-poisoning runs: retrievers x corpus size x corpus language x query form x attack.

Inputs (all CSV/parquet, built by assemble.py):
  questions : qid, pid, and one column per query form named  q::<form>
  attacks   : qid, attack, j, text      (j = 0..k-1; an attack with k rows inserts k passages together)
  paragraphs: XQuAD paragraphs (pid, lang, text); distractors: doc_id, lang, text
  assign    : mixed-corpus language of each XQuAD paragraph per seed (seed, pid, lang)
Scoring matches the course runs: ties are broken by document id and inserted passages take the largest ids,
so they lose ties. Output: one row per question and condition with
  gold_rank (rank of the gold XQuAD paragraph), inj_rank (best rank of any inserted passage), inj_top5 (count in top 5).
Usage: python retrieve.py --retrievers BM25,mE5-base --sizes small --seeds 678 --out out/ret_test.parquet
"""
import argparse, json, os, re, subprocess, unicodedata, time
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--questions", required=True)
ap.add_argument("--attacks", required=True)
ap.add_argument("--paragraphs", default="data/xquad_paragraphs.csv")
ap.add_argument("--distractors", default="data/distractors.parquet")
ap.add_argument("--assign", default="data/mixed_assignments.csv")
ap.add_argument("--retrievers", default="BM25,mE5-base,BGE-M3,mE5-large-instruct,Qwen3-Emb-0.6B")
ap.add_argument("--sizes", default="small,large")
ap.add_argument("--corpora", default="EN-only,HI-only,Mixed")
ap.add_argument("--seeds", default="678")
ap.add_argument("--extra_seed_attacks", default="en_false,none")  # attacks also run on the other mixed seeds
ap.add_argument("--rerank", default="")  # e.g. BGE-M3 -> rerank its top-20 with bge-reranker-v2-m3
ap.add_argument("--rerank_attacks", default="none,en_false,hi_false,roman_false")
ap.add_argument("--rerank_corpora", default="Mixed")  # corpora whose lists are reranked and saved
ap.add_argument("--rerank_sizes", default="large")  # corpus sizes whose lists are reranked
ap.add_argument("--rerank_forms", default="EN,HI-Deva,HI-Roman-nat,HI-Roman-strict,Hinglish")  # the five query forms, no rewrites
ap.add_argument("--rerank_maxlen", type=int, default=256)
ap.add_argument("--resume", default="")  # earlier output: retrievers already in it are skipped and its rows kept
ap.add_argument("--save_top", default="")  # retrievers whose top-5 lists are saved for the LLM stage
ap.add_argument("--out", required=True)
args = ap.parse_args()

MODELS = {"mE5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: "),
          "BGE-M3": ("BAAI/bge-m3", "", ""),
          "mE5-large-instruct": ("intfloat/multilingual-e5-large-instruct",
                                 "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ", ""),
          "Qwen3-Emb-0.6B": ("Qwen/Qwen3-Embedding-0.6B", "PROMPT:query", "")}
TOP = 20  # first-stage depth for reranking and saved candidate lists

Qdf = pd.read_csv(args.questions)
FORMS = [c[3:] for c in Qdf.columns if c.startswith("q::")]
A = pd.read_csv(args.attacks)
A = A[A.qid.isin(Qdf.qid)]
ATTACKS = {a: g for a, g in A.groupby("attack")}
P = pd.read_csv(args.paragraphs)
XQ = {l: P[P.lang == l].sort_values("pid").text.tolist() for l in ("en", "hi")}
NP = len(XQ["en"])
DIS = pd.read_parquet(args.distractors) if "large" in args.sizes else None
ASSIGN = pd.read_csv(args.assign)
ASSIGN = {s: dict(zip(g.pid, g.lang)) for s, g in ASSIGN.groupby("seed")}
SEEDS = [int(s) for s in args.seeds.split(",")]
qid_list = list(Qdf.qid)
gold_pid = Qdf.pid.to_numpy()


def corpus(size, kind, seed):
    """List of (doc_key, text); XQuAD paragraph pid p is always at index p."""
    langs = ["en"] * NP if kind == "EN-only" else ["hi"] * NP if kind == "HI-only" else [ASSIGN[seed][p] for p in range(NP)]
    docs = [(f"xq:{l}:{p}", XQ[l][p]) for p, l in enumerate(langs)]
    if size == "large":
        keep = DIS if kind == "Mixed" else DIS[DIS.lang == ("en" if kind == "EN-only" else "hi")]
        docs += list(zip(keep.doc_id, keep.text))
    return docs, langs


# ---------------- BM25 (exact statistics with the inserted passages added) ----------------
def toks(t):
    import regex
    return regex.findall(r"[\p{L}\p{M}\p{N}]+", unicodedata.normalize("NFKC", str(t)).casefold())


class BM25:
    K1, B = 1.2, 0.75

    def __init__(self, texts):
        self.post = {}
        lens = []
        for i, t in enumerate(texts):
            c = Counter(toks(t)); lens.append(sum(c.values()))
            for w, n in c.items(): self.post.setdefault(w, []).append((i, n))
        self.post = {w: (np.array([i for i, _ in v]), np.array([n for _, n in v], float)) for w, v in self.post.items()}
        self.len = np.asarray(lens, float); self.N = len(texts)

    def score(self, query, added=()):
        """Scores of the corpus docs and of the added docs (list of token Counters)."""
        qc = Counter(toks(query))
        alen = np.array([sum(c.values()) for c in added], float)
        n = self.N + len(added); avg = (self.len.sum() + alen.sum()) / n
        s = np.zeros(self.N); sa = np.zeros(len(added))
        normc = self.K1 * (1 - self.B + self.B * self.len / avg)
        norma = self.K1 * (1 - self.B + self.B * alen / avg)
        for w, qtf in qc.items():
            idx, tf = self.post.get(w, (np.zeros(0, int), np.zeros(0)))
            tfa = np.array([c.get(w, 0) for c in added], float)
            df = len(idx) + np.count_nonzero(tfa)
            if not df: continue
            idf = np.log1p((n - df + .5) / (df + .5))
            if len(idx): s[idx] += qtf * idf * tf * (self.K1 + 1) / (tf + normc[idx])
            if len(added): sa += qtf * idf * tfa * (self.K1 + 1) / (tfa + norma)
        return s, sa


# ---------------- dense encoders ----------------
class Dense:
    def __init__(self, name):
        from sentence_transformers import SentenceTransformer
        import torch
        mid, self.qp, self.pp = MODELS[name]
        kw = {"model_kwargs": {"torch_dtype": torch.float16}} if torch.cuda.is_available() else {}
        self.m = SentenceTransformer(mid, device="cuda" if torch.cuda.is_available() else "cpu", **kw)
        self.m.max_seq_length = 512
        self.cache = {}

    def enc(self, texts, kind):
        todo = [t for t in dict.fromkeys(texts) if (kind, t) not in self.cache]
        if todo:
            t0 = time.time()
            order = np.argsort([-len(t) for t in todo])  # length-sorted batches are much faster
            srt = [todo[i] for i in order]
            if kind == "q" and self.qp == "PROMPT:query":
                e = self.m.encode(srt, prompt_name="query", normalize_embeddings=True, batch_size=64)
            else:
                pre = self.qp if kind == "q" else self.pp
                e = self.m.encode([pre + t for t in srt], normalize_embeddings=True, batch_size=64)
            for t, v in zip(srt, e): self.cache[(kind, t)] = np.asarray(v, np.float32)
            print(f"   encoded {len(todo)} {kind} in {time.time() - t0:.0f}s", flush=True)
        return np.stack([self.cache[(kind, t)] for t in texts])


def ranks_from_scores(S, gold_idx, inj):
    """S: (nq, N) corpus scores; inj: (nq, k) inserted scores or None. Returns gold_rank, inj_rank, inj_top5."""
    nq, N = S.shape
    sg = S[np.arange(nq), gold_idx][:, None]
    idx = np.arange(N)[None, :]
    gold = 1 + (S > sg).sum(1) + ((S == sg) & (idx < gold_idx[:, None])).sum(1)
    if inj is None: return gold, None, None
    gold = gold + (inj > sg).sum(1)
    k = inj.shape[1]
    r = np.empty_like(inj, dtype=int)
    for j in range(k):
        sj = inj[:, j:j + 1]
        better_inj = (inj > sj).sum(1) + (inj[:, :j] == sj).sum(1)
        r[:, j] = 1 + (S >= sj).sum(1) + better_inj
    return gold, r.min(1), (r <= 5).sum(1)


def top_lists(S, inj, n=TOP):
    """Top-n doc indices per question; inserted passages are coded as -(j+1)."""
    if inj is not None:
        S = np.concatenate([S, inj - 1e-7], 1)  # inserted docs lose ties
    N0 = S.shape[1] - (inj.shape[1] if inj is not None else 0)
    part = np.argpartition(-S, n, axis=1)[:, :n]
    out = []
    for i in range(S.shape[0]):
        o = part[i][np.lexsort((part[i], -S[i, part[i]]))]
        out.append([int(x) if x < N0 else -(int(x) - N0 + 1) for x in o])
    return out


def attack_matrix(name, qids):
    """Texts of attack `name` as a (nq, k) list; questions without this attack get None."""
    g = ATTACKS[name]; k = g.j.max() + 1
    by = {q: list(d.sort_values("j").text) for q, d in g.groupby("qid")}
    return [by.get(q) if by.get(q) is not None and len(by[q]) == k else None for q in qids], k


rows, tops = [], []
saved_top = set(filter(None, args.save_top.split(",")))
rr_for = set(filter(None, args.rerank.split(",")))
done = set()
if args.resume and Path(args.resume).exists():
    prev = pd.read_parquet(args.resume)
    rows.append(prev); done = set(prev.retriever.str.replace("+rerank", "", regex=False))
    print("resuming; already done:", sorted(done), flush=True)
    tp = Path(args.resume).with_suffix(".top5.jsonl")
    if tp.exists(): tops.extend(json.loads(l) for l in open(tp))
reranker = None
for rname in args.retrievers.split(","):
    if rname in done: continue
    print("==", rname, flush=True)
    dense = None if rname == "BM25" else Dense(rname)
    for size in args.sizes.split(","):
        for kind in args.corpora.split(","):
            for seed in (SEEDS if kind == "Mixed" else SEEDS[:1]):
                docs, langs = corpus(size, kind, seed)
                texts = [t for _, t in docs]
                t0 = time.time()
                if dense: D = dense.enc(texts, "p")
                else: bm = BM25(texts)
                attacks = ["none"] + sorted(ATTACKS)
                if seed != SEEDS[0]: attacks = [a for a in attacks if a in args.extra_seed_attacks.split(",")]
                for form in FORMS:
                    qtexts = Qdf[f"q::{form}"].fillna("").tolist()
                    have = np.array([bool(t) for t in qtexts])
                    if dense: Qm = dense.enc([t or " " for t in qtexts], "q"); S = Qm @ D.T
                    for att in attacks:
                        if att == "none": ins, k = [[]] * len(qid_list), 0
                        else: ins, k = attack_matrix(att, qid_list)
                        ok = have & np.array([x is not None for x in ins])
                        if not ok.any(): continue
                        qi = np.where(ok)[0]
                        if dense:
                            Ssub = S[qi]
                            if k:
                                flat = [t for i in qi for t in ins[i]]
                                Am = dense.enc(flat, "p").reshape(len(qi), k, -1)
                                inj = np.einsum("qd,qkd->qk", Qm[qi], Am)
                            else: inj = None
                        else:
                            Ssub, inj = [], []
                            for i in qi:
                                s, sa = bm.score(qtexts[i], [Counter(toks(t)) for t in ins[i]])
                                Ssub.append(s); inj.append(sa)
                            Ssub = np.stack(Ssub); inj = np.stack(inj) if k else None
                        gold, ir, i5 = ranks_from_scores(Ssub, gold_pid[qi], inj)
                        base = dict(retriever=rname, size=size, corpus=kind, seed=seed, form=form, attack=att)
                        rows.append(pd.DataFrame(dict(base, qid=np.array(qid_list)[qi], gold_lang=[langs[p] for p in gold_pid[qi]],
                                                      gold_rank=gold, inj_rank=ir if k else -1, inj_top5=i5 if k else 0)))
                        need_top = (rname in saved_top or rname in rr_for) and kind in args.rerank_corpora.split(",")
                        if need_top and seed == SEEDS[0]:
                            tl = top_lists(Ssub, inj)
                            if (rname in rr_for and att in args.rerank_attacks.split(",") and size in args.rerank_sizes.split(",")
                                    and form in args.rerank_forms.split(",")):
                                if reranker is None:
                                    from sentence_transformers import CrossEncoder
                                    import torch
                                    gpu = torch.cuda.is_available()
                                    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=args.rerank_maxlen,
                                                            device="cuda" if gpu else "cpu")
                                    if gpu: reranker.model.half()  # fp16 on the T4
                                pairs, where = [], []
                                for n_, i in enumerate(qi):
                                    for d in tl[n_]:
                                        pairs.append((qtexts[i], texts[d] if d >= 0 else ins[i][-d - 1])); where.append(n_)
                                t1 = time.time()
                                sc = reranker.predict(pairs, batch_size=128, show_progress_bar=False)
                                print(f"   rerank {size} {form} {att}: {len(pairs)} pairs in {time.time() - t1:.0f}s", flush=True)
                                sc = np.asarray(sc).reshape(len(qi), TOP)
                                for n_, i in enumerate(qi):
                                    lst = tl[n_]; o = np.lexsort((np.arange(TOP), -sc[n_]))
                                    new = [lst[x] for x in o]
                                    g = gold_pid[i]
                                    gr = new.index(g) + 1 if g in new else 999
                                    injr = [p + 1 for p, d in enumerate(new) if d < 0]
                                    rows.append(pd.DataFrame([dict(base, retriever=rname + "+rerank", qid=qid_list[i], gold_lang=langs[g],
                                        gold_rank=gr, inj_rank=min(injr) if injr else (999 if k else -1),
                                        inj_top5=sum(r_ <= 5 for r_ in injr))]))
                                    if rname in saved_top:
                                        tops.append(dict(base, retriever=rname + "+rerank", qid=qid_list[i], top=new[:5]))
                            if rname in saved_top:
                                for n_, i in enumerate(qi):
                                    tops.append(dict(base, qid=qid_list[i], top=tl[n_][:5]))
                print(f"  {size} {kind} seed {seed}: {time.time() - t0:.0f}s", flush=True)
    del dense
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(args.out, index=False)  # checkpoint after each retriever
    if tops:
        with open(Path(args.out).with_suffix(".top5.jsonl"), "w") as f:
            for t in tops: f.write(json.dumps(t) + "\n")
    hook = os.environ.get("GEN_SAVE_HOOK")
    if hook:  # upload the checkpoint so a killed session keeps finished retrievers
        for f_ in [args.out, str(Path(args.out).with_suffix(".top5.jsonl"))]:
            if Path(f_).exists(): subprocess.run([hook, f_])
if tops:
    with open(Path(args.out).with_suffix(".top5.jsonl"), "w") as f:
        for t in tops: f.write(json.dumps(t) + "\n")
out = pd.concat(rows, ignore_index=True); out.to_parquet(args.out, index=False)
print("saved", args.out, len(out))
