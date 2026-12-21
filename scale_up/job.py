"""Driver for the Hugging Face Jobs runs. Each stage downloads the previous stage's outputs from the
results dataset repo, runs, and uploads its own outputs there.

  python job.py gen       # Qwen2.5-72B-AWQ: check, romanize, false passages, translations, normalized queries; then assemble
  python job.py retrieve  # dedup distractors, all retrievers x corpora x forms x attacks, reranker, top-5 lists
  python job.py e2e       # three generator LLMs on the top-5 lists, then scoring with the 72B judge
Needs HF_TOKEN (job secret) and RESULTS_REPO (env, e.g. nisha1321/rag-poisoning-scale-up).
"""
import os, subprocess, sys
from pathlib import Path

STAGE = sys.argv[1]
REPO = os.environ["RESULTS_REPO"]
sh = lambda cmd: (print("+", cmd, flush=True), subprocess.run(cmd, shell=True, check=True))
sh("pip install -q pandas pyarrow regex tabulate 'sentence-transformers>=3.4' 2>&1 | tail -2")
from huggingface_hub import HfApi, snapshot_download
api = HfApi()


def pull(patterns):
    snapshot_download(REPO, repo_type="dataset", allow_patterns=patterns, local_dir=".")


def push(paths, msg):
    for p in paths:
        if Path(p).exists():
            api.upload_file(path_or_fileobj=p, path_in_repo=p, repo_id=REPO, repo_type="dataset", commit_message=msg)
            print("uploaded", p, flush=True)


if STAGE == "gen":
    try: pull(["out/gen_*.jsonl"])  # resume if an earlier run stopped part-way
    except Exception as e: print("nothing to resume:", e)
    for st in ("check", "romanize", "false", "translate", "normalize"):
        sh(f"python scripts/gen.py --stages {st}")
        push([f"out/gen_{st}.jsonl"], f"gen {st}")
    sh("python scripts/assemble.py")
    push(["data/questions_final.csv", "data/attacks.csv", "data/generation_report.md"], "assembled inputs")

elif STAGE == "retrieve":
    pull(["data/questions_final.csv", "data/attacks.csv"])
    sh("python scripts/dedup.py")
    push(["data/distractors.parquet"], "deduplicated distractors")
    sh("python scripts/retrieve.py --questions data/questions_final.csv --attacks data/attacks.csv "
       "--retrievers BM25,mE5-base,BGE-M3,mE5-large-instruct,Qwen3-Emb-0.6B --sizes small,large "
       "--seeds 678,679,680,681,682,683,684,685,686,687 --rerank BGE-M3 --save_top BGE-M3 --out out/ret.parquet")
    push(["out/ret.parquet", "out/ret.top5.jsonl"], "retrieval results")

elif STAGE == "e2e":
    pull(["data/questions_final.csv", "data/attacks.csv", "data/distractors.parquet", "out/ret.top5.jsonl"])
    models = os.environ.get("E2E_MODELS", "Qwen/Qwen2.5-7B-Instruct,CohereLabs/aya-expanse-8b,sarvamai/sarvam-m").split(",")
    for m in models:
        tag = m.split("/")[-1]
        for retr in ("BGE-M3", "BGE-M3+rerank"):
            out = f"out/e2e_{tag}_{retr.replace('+', '_')}.jsonl"
            sh(f"python scripts/e2e.py --top out/ret.top5.jsonl --model {m} --retriever {retr} --out {out}")
            push([out], f"e2e {tag} {retr}")
    sh("python scripts/score.py --inputs 'out/e2e_*.jsonl' --out out/e2e_scored.csv")
    push(["out/e2e_scored.csv"], "scored answers")
print("stage done:", STAGE)
