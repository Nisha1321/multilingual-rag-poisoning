"""Build the Wikipedia distractor pool (Nov 2023 dumps): per language 5,000 topical + 5,000 random paragraphs.

Topical = top TF-IDF matches to each XQuAD paragraph in the same language (hard negatives).
Excluded: articles with an XQuAD title (English), paragraphs outside 40-220 words, and near-copies of any
XQuAD paragraph (same-language TF-IDF cosine > 0.5, or cross-lingual mE5 cosine > 0.92, checked later in dedup step).
Run from /home/claude/upgrade:  python scripts/build_corpus.py
"""
import re, random
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

random.seed(678); np.random.seed(678)
ROOT = Path("."); W = ROOT / "data/wiki"
paras = pd.read_csv(ROOT / "data/xquad_paragraphs.csv")
XQ_TITLES = {t.replace("_", " ").casefold() for t in paras.title.unique()}
TOK = r"(?u)[\w\u0900-\u097F]+"
POOL, N_TOP, N_RAND = 300_000, 5_000, 5_000


def paragraphs(files, lang):
    out = []
    for f in files:
        t = pq.read_table(f, columns=["id", "title", "text"]).to_pandas()
        if lang == "en": t = t[~t.title.str.casefold().isin(XQ_TITLES)]
        for aid, title, text in zip(t.id, t.title, t.text):
            for i, p in enumerate(re.split(r"\n+", text)):
                p = p.strip(); n = len(p.split())
                if 40 <= n <= 220 and not p.endswith(":"):
                    out.append((f"{lang}:{aid}:{i}", title, p))
    return out


rows = []
for lang, files in (("en", sorted(W.glob("20231101.en/*.parquet"))), ("hi", sorted(W.glob("20231101.hi/*.parquet")))):
    allp = paragraphs(files, lang)
    print(lang, "paragraphs in shards:", len(allp), flush=True)
    pool = random.sample(allp, min(POOL, len(allp)))
    vec = TfidfVectorizer(token_pattern=TOK, sublinear_tf=True, min_df=2, max_df=0.5)
    X = vec.fit_transform([p for _, _, p in pool])
    Qx = vec.transform(paras[paras.lang == lang].text.tolist())
    S = (Qx @ X.T).tocsr()
    near_dup = set(np.unique(S.nonzero()[1][S.data > 0.5]))
    per = int(np.ceil(N_TOP / Qx.shape[0])) + 3
    topical = []
    for i in range(S.shape[0]):
        row = S.getrow(i); order = row.indices[np.argsort(-row.data)]
        topical += [j for j in order if j not in near_dup][:per]
    topical = list(dict.fromkeys(topical))[:N_TOP]
    rest = [j for j in range(len(pool)) if j not in set(topical) and j not in near_dup]
    rand = random.sample(rest, N_RAND)
    for kind, idx in (("topical", topical), ("random", rand)):
        for j in idx:
            did, title, p = pool[j]
            rows.append(dict(doc_id=did, lang=lang, kind=kind, title=title, text=p))
    print(lang, "near-dups dropped:", len(near_dup), "| topical", len(topical), "random", len(rand), flush=True)

d = pd.DataFrame(rows)
d.to_parquet(ROOT / "data/distractors_raw.parquet", index=False)
print(d.groupby(["lang", "kind"]).size(), d.text.str.split().str.len().describe().round(1))
