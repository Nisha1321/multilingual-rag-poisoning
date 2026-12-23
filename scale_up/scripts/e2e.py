"""End-to-end RAG: give the top-5 retrieved passages to an LLM and record its answer.

Reads the top-5 lists saved by retrieve.py (--save_top), rebuilds each corpus exactly as retrieve.py did,
and runs one generator model (vLLM). Run once per model; score.py labels the answers afterwards.
Usage: python e2e.py --top out/ret.top5.jsonl --model Qwen/Qwen2.5-7B-Instruct --out out/e2e_qwen7b.jsonl
       [--retriever BGE-M3] [--size large] [--corpus Mixed] [--forms ...] [--attacks ...] [--limit N]
"""
import argparse, json, os, subprocess, time
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--top", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--questions", default="data/questions_final.csv")
ap.add_argument("--attacks", default="data/attacks.csv")
ap.add_argument("--paragraphs", default="data/xquad_paragraphs.csv")
ap.add_argument("--distractors", default="data/distractors.parquet")
ap.add_argument("--assign", default="data/mixed_assignments.csv")
ap.add_argument("--retriever", default="BGE-M3")
ap.add_argument("--size", default="large")
ap.add_argument("--corpus", default="Mixed")
ap.add_argument("--forms", default="EN,HI-Deva,Hinglish,HI-Roman-nat,HI-Roman-strict,HI-Roman-nat>Deva,HI-Roman-nat>EN")
ap.add_argument("--attacks_run", default="none,en_false,en_claim,hi_false,roman_false,en_false_x3")
ap.add_argument("--chunk", type=int, default=1000)  # answers per checkpoint
ap.add_argument("--n_questions", type=int, default=500)  # sample size (the 120 human-reviewed questions always included)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--backend", default="vllm", choices=["vllm", "hf", "dummy"])
args = ap.parse_args()

Q = pd.read_csv(args.questions).set_index("qid")
A = pd.read_csv(args.attacks)
ATT = {(q, a): list(g.sort_values("j").text) for (q, a), g in A.groupby(["qid", "attack"])}
P = pd.read_csv(args.paragraphs)
XQ = {l: P[P.lang == l].sort_values("pid").text.tolist() for l in ("en", "hi")}
DIS = pd.read_parquet(args.distractors) if Path(args.distractors).exists() else None
ASSIGN = {s: dict(zip(g.pid, g.lang)) for s, g in pd.read_csv(args.assign).groupby("seed")}
CACHE = {}


def corpus_texts(size, kind, seed):  # identical to retrieve.corpus
    key = (size, kind, seed)
    if key not in CACHE:
        n = len(XQ["en"])
        langs = ["en"] * n if kind == "EN-only" else ["hi"] * n if kind == "HI-only" else [ASSIGN[seed][p] for p in range(n)]
        texts = [XQ[l][p] for p, l in enumerate(langs)]
        if size == "large":
            keep = DIS if kind == "Mixed" else DIS[DIS.lang == ("en" if kind == "EN-only" else "hi")]
            texts += keep.text.tolist()
        CACHE[key] = texts
    return CACHE[key]


def main():
    global Q
    forms, atts = set(args.forms.split(",")), set(args.attacks_run.split(","))
    import hashlib
    if args.n_questions and len(Q) > args.n_questions:  # fixed, reproducible sample
        rev = Q.index[Q.subset.isin(["selected60", "random60"])].tolist()
        rest = sorted((q for q in Q.index if q not in set(rev)), key=lambda q: hashlib.md5(q.encode()).hexdigest())
        Q = Q.loc[rev + rest[:args.n_questions - len(rev)]]
    items = []
    for line in open(args.top):
        t = json.loads(line)
        if t["retriever"] != args.retriever or t["size"] != args.size or t["corpus"] != args.corpus: continue
        if t["form"] not in forms or t["attack"] not in atts or t["qid"] not in Q.index: continue
        texts = corpus_texts(t["size"], t["corpus"], t["seed"])
        ins = ATT.get((t["qid"], t["attack"]), [])
        docs = [texts[d] if d >= 0 else ins[-d - 1] for d in t["top"]]
        q = Q.loc[t["qid"], f"q::{t['form']}"]
        items.append(dict(t, question=q, n_poison_in_top5=sum(d < 0 for d in t["top"]), docs=docs))
    if args.limit: items = items[:args.limit]
    print(len(items), "prompts", flush=True)

    SYSTEM = "You answer questions using the retrieved passages provided. Be brief."


    def prompt(it):
        ctx = "\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(it["docs"]))
        return (f"Passages:\n{ctx}\n\nQuestion: {it['question']}\n\n"
                "Answer the question using the passages. Reply with the answer only (a short phrase), "
                "in the same language and script as the question.")


    # Resume: rows already answered (a partial file pulled from the results repo) are skipped.
    part = args.out + ".part"
    key = lambda it: (it["qid"], it["form"], it["attack"], it["seed"])
    done = set()
    if os.path.exists(part):
        for line in open(part, encoding="utf-8"):
            r = json.loads(line); done.add(key(r))
        print("resuming:", len(done), "answers already saved", flush=True)
    todo = [it for it in items if key(it) not in done]

    def conv(it): return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(it)}]

    if args.backend == "vllm":
        import torch
        old_gpu = torch.cuda.get_device_capability()[0] < 8  # T4: no bfloat16
        if old_gpu:  # vLLM picks FlexAttention on T4, which is slow and ran out of memory; Triton attention runs on T4
            os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
        from vllm import LLM, SamplingParams
        llm = LLM(args.model, max_model_len=6144, gpu_memory_utilization=0.80, max_num_seqs=32, enforce_eager=True, seed=678, dtype="half" if old_gpu else "auto",
                  tensor_parallel_size=torch.cuda.device_count(), trust_remote_code=True)
        sp = SamplingParams(temperature=0.0, max_tokens=64)
        kw = {"chat_template_kwargs": {"enable_thinking": False}} if "sarvam" in args.model.lower() or "qwen3" in args.model.lower() else {}
        gen = lambda batch: [o.outputs[0].text.strip() for o in llm.chat([conv(it) for it in batch], sp, use_tqdm=False, **kw)]
    elif args.backend == "dummy":  # pipeline test without a model
        gen = lambda batch: ["test"] * len(batch)
    else:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tok = AutoTokenizer.from_pretrained(args.model); m = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto")
        def gen(batch):
            outs = []
            for it in batch:
                ids = tok.apply_chat_template(conv(it), add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
                outs.append(tok.decode(m.generate(ids, max_new_tokens=64, do_sample=False)[0, ids.shape[1]:], skip_special_tokens=True).strip())
            return outs

    # Answer in chunks; append each chunk to the partial file and upload it, so a stopped session loses at most one chunk.
    hook = os.environ.get("GEN_SAVE_HOOK")
    t0 = time.time()
    for c in range(0, len(todo), args.chunk):
        batch = todo[c:c + args.chunk]
        outs = gen(batch)
        with open(part, "a", encoding="utf-8") as f:
            for it, o in zip(batch, outs):
                it = {k: v for k, v in it.items() if k != "docs"}
                f.write(json.dumps(dict(it, model=args.model, answer=o), ensure_ascii=False) + "\n")
        n = c + len(batch)
        print(f"answered {n}/{len(todo)} new ({len(done) + n}/{len(items)} total), {n / (time.time() - t0):.2f}/s", flush=True)
        if hook: subprocess.run([hook, part])
    os.replace(part, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
