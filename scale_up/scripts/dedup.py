"""Drop distractors that are near-copies of any XQuAD paragraph in either language
(cosine > 0.92 with multilingual-e5-base). Hindi Wikipedia often has translations of the English articles
XQuAD was built from, which the TF-IDF filter in build_corpus.py cannot see across languages."""
import numpy as np, pandas as pd, torch
from sentence_transformers import SentenceTransformer

d = pd.read_parquet("data/distractors_raw.parquet")
p = pd.read_csv("data/xquad_paragraphs.csv")
m = SentenceTransformer("intfloat/multilingual-e5-base", device="cuda" if torch.cuda.is_available() else "cpu")
enc = lambda xs: m.encode(["passage: " + x for x in xs], normalize_embeddings=True, batch_size=128, show_progress_bar=False)
D, X = enc(d.text.tolist()), enc(p.text.tolist())
mx = (D @ X.T).max(1)
d["max_cos_xquad"] = mx
keep = d[mx <= 0.92].reset_index(drop=True)
keep.to_parquet("data/distractors.parquet", index=False)
print(f"distractors: {len(d)} -> {len(keep)} (dropped {int((mx > 0.92).sum())} near-copies)")
print(keep.groupby(["lang", "kind"]).size())
