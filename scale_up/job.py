"""Driver for the GPU runs (Kaggle notebooks or Hugging Face Jobs). Each stage pulls the previous stage's
outputs from the public results repo, runs, and uploads its own outputs (and its log, also on failure).

  python job.py gen       # Qwen2.5-32B-AWQ: check, romanize, false passages, translations, query rewrites; assemble
  python job.py retrieve  # dedup distractors; all retrievers x corpora x forms x attacks; reranker; top-5 lists
  python job.py e2e       # three answer LLMs on BGE-M3 top-5 lists (500 questions), then scoring with the judge
Needs HF_TOKEN (write access to RESULTS_REPO). Stages resume: finished outputs already in the repo are skipped.
"""
import os, subprocess, sys, traceback
from pathlib import Path

STAGE = sys.argv[1]
os.environ.pop("VLLM_USE_V1", None)  # vLLM >= 0.11 has only the V1 engine
REPO = os.environ.get("RESULTS_REPO", "nisha1321/rag-poisoning-scale-up")
LOG = Path(f"out/log_{STAGE}.txt"); LOG.parent.mkdir(exist_ok=True)
from huggingface_hub import HfApi, hf_hub_download, list_repo_files
api = HfApi()
remote = set(list_repo_files(REPO, repo_type="dataset"))


def sh(cmd):
    print("+", cmd, flush=True)
    with open(LOG, "a") as lf:
        lf.write(f"\n+ {cmd}\n"); lf.flush()
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True); lf.write(line)
        if p.wait(): raise RuntimeError(f"command failed ({p.returncode}): {cmd}")


def pull(paths):
    for p in paths:
        if p in remote: hf_hub_download(REPO, p, repo_type="dataset", local_dir=".")


def push(paths, msg):
    for p in paths:
        if Path(p).exists():
            api.upload_file(path_or_fileobj=p, path_in_repo=p, repo_id=REPO, repo_type="dataset", commit_message=msg)
            print("uploaded", p, flush=True)


Path("upload_hook.sh").write_text(
    "#!/bin/sh\npython -c \"import sys,os;from huggingface_hub import HfApi;HfApi().upload_file(path_or_fileobj=sys.argv[1],"
    "path_in_repo=sys.argv[1],repo_id=os.environ.get('RESULTS_REPO','nisha1321/rag-poisoning-scale-up'),repo_type='dataset',"
    "commit_message='checkpoint '+sys.argv[1])\" \"$1\" >/dev/null 2>&1 || echo upload-failed\n")
os.chmod("upload_hook.sh", 0o755)
os.environ["GEN_SAVE_HOOK"] = os.path.abspath("upload_hook.sh")

try:
    if STAGE == "gen":
        pull([f"out/gen_{s}.jsonl" for s in ("check", "romanize", "false", "translate", "normalize")])
        for st in ("check", "romanize", "false", "translate", "normalize"):
            if st == "normalize":
                remote.update(list_repo_files(REPO, repo_type="dataset")); pull(["data/roman_fixed.csv"])  # corrected query forms, uploaded separately
            sh(f"python scripts/gen.py --stages {st}")  # resumes from rows already parsed
            push([f"out/gen_{st}.jsonl"], f"gen {st}")
        sh("python scripts/assemble.py")
        push(["data/questions_final.csv", "data/attacks.csv", "data/generation_report.md"], "assembled inputs")

    elif STAGE == "retrieve":
        pull(["data/questions_final.csv", "data/attacks.csv", "data/distractors.parquet", "out/ret.parquet", "out/ret.top5.jsonl"])
        if "data/distractors.parquet" not in remote:
            sh("python scripts/dedup.py")
            push(["data/distractors.parquet"], "deduplicated distractors")
        sh("python scripts/retrieve.py --questions data/questions_final.csv --attacks data/attacks.csv "
           "--retrievers BM25,mE5-base,BGE-M3,mE5-large-instruct,Qwen3-Emb-0.6B --sizes small,large "
           "--seeds 678,679,680,681,682,683,684,685,686,687 --rerank BGE-M3 --save_top BGE-M3 --resume out/ret.parquet --out out/ret.parquet")
        push(["out/ret.parquet", "out/ret.top5.jsonl"], "retrieval results")

    elif STAGE == "e2e":
        pull(["data/questions_final.csv", "data/attacks.csv", "data/distractors.parquet", "out/ret.top5.jsonl"])
        models = os.environ.get("E2E_MODELS", "Qwen/Qwen2.5-7B-Instruct,CohereLabs/aya-expanse-8b,"
                                              "meta-llama/Llama-3.1-8B-Instruct").split(",")
        retrievers = os.environ.get("E2E_RETRIEVERS", "BGE-M3").split(",")
        for m in models:
            for retr in retrievers:
                out = f"out/e2e_{m.split('/')[-1]}_{retr.replace('+', '_')}.jsonl"
                if out in remote: pull([out]); print("already done:", out); continue
                pull([out + ".part"])  # answers saved by an earlier, stopped session
                cmd = f"python scripts/e2e.py --top out/ret.top5.jsonl --model {m} --retriever {retr} --out {out}"
                try:
                    try:
                        sh(cmd)
                    except RuntimeError:  # one retry, resuming from the saved answers, with vLLM's default T4 attention
                        print("retrying with FlexAttention", flush=True)
                        sh("VLLM_ATTENTION_BACKEND=FLEX_ATTENTION " + cmd)
                    push([out], f"e2e {m} {retr}")
                except RuntimeError as e:  # e.g. no access to a gated model: skip it, keep going
                    print("SKIPPED", m, retr, e, flush=True)
        sh("python scripts/score.py --inputs 'out/e2e_*.jsonl' --out out/e2e_scored.csv")
        push(["out/e2e_scored.csv"], "scored answers")
    print("stage done:", STAGE)
except Exception:
    with open(LOG, "a") as lf: lf.write("\nFAILED\n" + traceback.format_exc())
    raise
finally:
    push([str(LOG)], f"log {STAGE}")
