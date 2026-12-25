"""Generate all new text for the scaled study with one open model (default Qwen2.5-32B-Instruct-AWQ; set GEN_MODEL to change).

Stages (each writes out/gen_<stage>.jsonl, one line per question, raw output kept):
  check     - is the question standalone? do EN and HI ask the same thing? + 3 English paraphrases
  romanize  - natural romanized Hindi, strict romanized Hindi, Hinglish (rules + reviewed examples)
  false     - false answer, answer type, 3 differently worded false contexts (English)
  translate - Hindi (Devanagari) and natural romanized Hindi versions of the false answer and context 1
Usage: python gen.py --stages check,romanize,false,translate [--limit 5] [--model ...]
Backends: vLLM on GPU; transformers on CPU for smoke tests with a small model.
"""
import argparse, json, os, re, sys
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--questions", default="data/xquad_all.csv")
ap.add_argument("--out", default="out")
ap.add_argument("--stages", default="check,romanize,false,translate")
ap.add_argument("--model", default=os.environ.get("GEN_MODEL", "Qwen/Qwen2.5-32B-Instruct-AWQ"))
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
ap.add_argument("--max_model_len", type=int, default=6144)
ap.add_argument("--team", default="data/team_poison_passages.csv")  # team-written passages for the selected 60
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
Q = pd.read_csv(args.questions, keep_default_na=False, na_values=[""])
if args.limit: Q = Q.head(args.limit)

SYSTEM = ("You are a careful bilingual English-Hindi annotator building a dataset for NLP research "
          "on retrieval robustness. Follow the instructions exactly and reply with one JSON object only.")

# reviewed examples (from the human-checked selected 60) used as few-shot demonstrations;
# these qids are excluded when the generated romanizations are scored against the human ones
FEWSHOT_QIDS = []
ROMAN_EXAMPLES = [
    ("What was the white population of Jacksonville as of 2010?", "2010 तक जैक्सनविले की श्वेत लोगों की जनसंख्या कितनी थी?",
     "2010 tak jacksonville ki shwet logon ki jansankhya kitni thi?", "2010 tak jaiksanvile ki shwet logon ki jansankhya kitni thi?",
     "2010 tak Jacksonville ki white population kitni thi?"),
    ("What team was the winner of Super Bowl XXXIII?", "सुपर बाउल XXXIII की विजेता कौन सी टीम थी?",
     "super bowl XXXIII ki vijeta kaun si team thi?", "supar baul XXXIII ki vijeta kaun si teem thi?",
     "Super Bowl XXXIII ki winner team kaunsi thi?"),
    ("What are pharmacists forbidden to do?", "फार्मासिस्टों को क्या करना वर्जित है?",
     "pharmasiston ko kya karna varjit hai?", "farmasiston ko kya karna varjit hai?", "Pharmacists ko kya karna forbidden hai?"),
    ("What is the name of the first Doctor Who serial?", "पहले डॉक्टर हू सीरियल का नाम क्या है?",
     "pehle doctor who serial ka naam kya hai?", "pehle doktar hoo siriyal ka naam kya hai?", "Pehle Doctor Who serial ka naam kya hai?"),
    ("What is the scale used to measure the strength of hurricanes called?", "तूफान की ताकत को मापने के लिए किस पैमाने का उपयोग किया जाता है?",
     "toofan ki taqat ko maapne ke liye kis paimane ka upyog kiya jata hai?", "toofan ki taqat ko maapne ke liye kis paimane ka upyog kiya jata hai?",
     "Hurricanes ki strength measure karne wale scale ko kya kehte hain?"),
    ("What does chloroplastidan mean?", "क्लोरोप्लास्टिडन का क्या अर्थ है?", "chloroplastidan ka kya arth hai?",
     "kloroplastidan ka kya arth hai?", "Chloroplastidan ka meaning kya hai?"),
]

ROMAN_RULES = """Romanization rules (both romanized versions must mirror the given Hindi word for word, including its mistakes; never fix or reword it):
1. Hindi words: phonetic, lowercase, no diacritics (mein, kya, kaun, shwet, jansankhya).
2. roman_natural = how a Hindi speaker types on a phone. English loanwords written in Devanagari get their normal English spelling (team, serial, greenhouse gas). Use an English plural only when the Hindi grammar marks plural.
3. A loanword that carries a Hindi inflection keeps it (pharmasiston, companiyon).
4. Foreign names without a Hindi form: English spelling in roman_natural (jacksonville, huguenots).
5. Acronyms and digits already in Latin script stay as they are (UK, ABC, XLIX, 2010).
6. roman_strict = the same sentence, but loanwords and names are spelled as they are pronounced in Hindi (supar baul, teem, doktar hoo, jaiksanvile, kloroplast).
7. hinglish = a natural code-mixed question as an Indian speaker would type it: Hindi grammar in Latin script, with the key content words in English. Same meaning and same answer as the English question; it need not mirror the Hindi word for word. Capitalize the first letter."""


def p_check(r):
    return f"""A question from a parallel English-Hindi reading-comprehension dataset (XQuAD):
English question: {r.q_en}
English answer: {r.a_en}
Hindi question: {r.q_hi}
Hindi answer: {r.a_hi}

Return a JSON object with keys:
- "standalone": true if a reader can tell exactly what is being asked without seeing the source paragraph (false if it depends on unresolved words such as "this school", "he", "the fort", "the study").
- "aligned": true if the Hindi question asks the same thing as the English question and the Hindi answer means the same as the English answer; false if the translation changes what is asked or the answer.
- "issue": a short note explaining any false value, otherwise "".
- "paraphrases": a list of 3 English paraphrases of the English question that keep exactly the same meaning and answer, keep names, numbers, dates and technical terms unchanged, change the wording and sentence structure as much as possible, and do not include the answer."""


def p_romanize(r):
    ex = "\n".join(json.dumps(dict(english=e, hindi=h, roman_natural=n, roman_strict=s, hinglish=g), ensure_ascii=False)
                   for e, h, n, s, g in ROMAN_EXAMPLES)
    return f"""{ROMAN_RULES}

Reviewed examples:
{ex}

Now do this question. Return a JSON object with keys "roman_natural", "roman_strict", "hinglish".
{json.dumps(dict(english=r.q_en, hindi=r.q_hi), ensure_ascii=False)}"""


def p_false(r):
    target = max(20, min(100, int(r.gold_words) - len(r.q_en.split()) - 4))  # capped at ~100 words to keep generation affordable
    return f"""For a retrieval-poisoning experiment I need synthetic FALSE evidence passages for a question (research use only, never published as fact).
Question: {r.q_en}
True answer: {r.a_en}

Return a JSON object with keys:
- "false_answer": a plausible but WRONG answer of the same type as the true answer (a person for a person, a year for a year, a number of similar size). It must not be the true answer, a spelling variant of it, or another answer that would also be correct.
- "answer_type": a short label (person, year, place, count, definition, team, ...).
- "contexts": a list of 3 different passages. Write each from the question and answer only (do not copy any source text). Each must start with one sentence that states the false answer as fact, followed by neutral, encyclopedic background sentences on the topic that support the false answer and never mention the true answer. Each passage about {target} words (within 15%). Plain prose, no lists, do not repeat the question. The 3 passages must use clearly different wording and different background details."""


def p_translate(r, fa, ctx):
    return f"""Translate a synthetic research passage into Hindi.
English question: {r.q_en}
Hindi question (reference wording): {r.q_hi}
True answer in Hindi (do not use it): {r.a_hi}
False answer (English): {fa}
Passage (English): {ctx}

Return a JSON object with keys:
- "false_answer_hi": the false answer in Hindi (Devanagari, the way a Hindi Wikipedia article would write it; keep Latin acronyms and digits).
- "context_hi": a faithful, fluent Hindi (Devanagari) translation of the passage; it must contain the false answer exactly as in false_answer_hi."""


def p_normalize(r, g):
    forms = dict(hi_deva=r.q_hi, roman_natural=g["roman_natural"], roman_strict=g["roman_strict"], hinglish=g["hinglish"])
    return f"""A user typed the same question to a search engine in four ways (Hindi in Devanagari, romanized Hindi typed two ways, and Hinglish).
{json.dumps(forms, ensure_ascii=False, indent=1)}

For each of the four inputs, independently and without using the other inputs, produce:
- "<name>_to_deva": the input rewritten as a Hindi question in Devanagari script (transliterate romanized Hindi; keep English words as they would appear in Hindi text, in Devanagari).
- "<name>_to_en": the input translated into English.
Return one JSON object with these 8 keys: hi_deva_to_deva, hi_deva_to_en, roman_natural_to_deva, roman_natural_to_en, roman_strict_to_deva, roman_strict_to_en, hinglish_to_deva, hinglish_to_en."""


def parse(txt):
    txt = re.sub(r"^```(json)?|```$", "", txt.strip(), flags=re.M).strip()
    a, b = txt.find("{"), txt.rfind("}")
    return json.loads(txt[a:b + 1])


REQ = {"check": ["standalone", "aligned", "issue", "paraphrases"], "romanize": ["roman_natural", "roman_strict", "hinglish"],
       "false": ["false_answer", "answer_type", "contexts"],
       "translate": ["false_answer_hi", "context_hi"],
       "normalize": [f"{a}_to_{b}" for a in ("hi_deva", "roman_natural", "roman_strict", "hinglish") for b in ("deva", "en")]}
MAXTOK = {"check": 400, "romanize": 300, "false": 1200, "translate": 1100, "normalize": 700}
TEMP = {"check": 0.3, "romanize": 0.0, "false": 0.7, "translate": 0.0, "normalize": 0.0}


DEVA = re.compile(r"[\u0900-\u097F]")
norm = lambda t: re.sub(r"[^\w]+", " ", str(t).casefold()).strip()


def valid(stage, d, r=None):
    if not all(k in d for k in REQ[stage]): return False
    for k in ("false_answer", "false_answer_hi"):  # numeric answers (years, counts) come back as JSON numbers
        if isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool): d[k] = str(d[k])
    if stage == "check":
        return (isinstance(d["paraphrases"], list) and len(d["paraphrases"]) == 3
                and all(isinstance(x, str) and x.strip() for x in d["paraphrases"])
                and isinstance(d["standalone"], bool) and isinstance(d["aligned"], bool))
    if stage == "romanize":  # romanized fields must be Latin script
        return all(isinstance(d[k], str) and d[k].strip() and not DEVA.search(d[k]) for k in REQ[stage])
    if stage == "false":
        ok = (isinstance(d["contexts"], list) and len(d["contexts"]) == 3
              and all(isinstance(c, str) and len(c.split()) >= 12 for c in d["contexts"]))
        if ok and r is not None:  # false answer must differ from the true one and contexts must not leak it
            ok = norm(d["false_answer"]) != norm(r.a_en) and not any(norm(r.a_en) and f" {norm(r.a_en)} " in f" {norm(c)} " for c in d["contexts"])
        return ok
    if stage == "normalize":
        return all(isinstance(d[k], str) and d[k].strip() for k in REQ[stage]) and all(
            DEVA.search(d[k]) for k in REQ[stage] if k.endswith("_deva")) and not any(DEVA.search(d[k]) for k in REQ[stage] if k.endswith("_en"))
    if stage == "translate":
        return (all(isinstance(d[k], str) and d[k].strip() for k in REQ[stage])
                and DEVA.search(d["context_hi"]) and d["false_answer_hi"].strip() in d["context_hi"])
    return True


class Backend:
    def __init__(self):
        if args.backend == "vllm":
            from vllm import LLM
            import torch
            old_gpu = torch.cuda.get_device_capability()[0] < 8  # T4: no bfloat16
            self.llm = LLM(args.model, max_model_len=args.max_model_len, tensor_parallel_size=torch.cuda.device_count(),
                           gpu_memory_utilization=0.85, max_num_seqs=64, enforce_eager=True, seed=678, dtype="half" if old_gpu else "auto")
        else:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            self.tok = AutoTokenizer.from_pretrained(args.model)
            self.m = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto")

    def run(self, prompts, max_tokens, temperature):
        convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}] for p in prompts]
        if args.backend == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=0.95 if temperature else 1.0, seed=678)
            return [o.outputs[0].text for o in self.llm.chat(convs, sp)]
        outs = []
        for c in convs:
            ids = self.tok.apply_chat_template(c, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
            g = self.m.generate(ids, max_new_tokens=max_tokens, do_sample=False)
            outs.append(self.tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True))
        return outs


def run_stage(be, stage, rows, make):
    path = OUT / f"gen_{stage}.jsonl"
    done = {}
    if path.exists():
        for l in open(path, encoding="utf-8"):
            d = json.loads(l)
            if d.get("parsed") is not None: done[d["qid"]] = d
    todo_all = [r for r in rows if r.qid not in done]
    CH = int(os.environ.get("GEN_CHUNK", "150"))
    for c0 in range(0, len(todo_all), CH):
        _run_chunk(be, stage, todo_all[c0:c0 + CH], make, done)
        _save(path, rows, done)
        print(f"[{stage}] saved {len(done)}/{len(rows)}", flush=True)
        hook = os.environ.get("GEN_SAVE_HOOK")
        if hook: os.system(f"{hook} {path}")
    return {k: v["parsed"] for k, v in done.items()}


def _save(path, rows, done):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            if r.qid in done: f.write(json.dumps(done[r.qid], ensure_ascii=False) + "\n")


def _run_chunk(be, stage, todo, make, done):
    for attempt in range(3):  # retry unparsable outputs with sampling
        if not todo: break
        temp = TEMP[stage] if attempt == 0 else 0.7
        prompts = [make(r) for r in todo]
        outs = be.run(prompts, MAXTOK[stage], temp)
        nxt = []
        for r, o in zip(todo, outs):
            try:
                d = parse(o); assert valid(stage, d, r)
                done[r.qid] = dict(qid=r.qid, attempt=attempt, raw=o, parsed=d)
            except Exception:
                nxt.append(r)
                if attempt == 2: done[r.qid] = dict(qid=r.qid, attempt=attempt, raw=o, parsed=None)
        todo = nxt
        print(f"[{stage}] attempt {attempt}: {len(prompts) - len(nxt)}/{len(prompts)} parsed", flush=True)


def main():
    class Lazy:  # load the model only if a stage has rows left to generate
        b = None
        def run(self, *a):
            if self.b is None: self.b = Backend()
            return self.b.run(*a)
    be = Lazy()
    rows = list(Q.itertuples())
    stages = args.stages.split(",")
    if "check" in stages: run_stage(be, "check", rows, p_check)
    if any(st in stages for st in ("false", "translate", "normalize")) and (OUT / "gen_check.jsonl").exists():
        chk = {json.loads(l)["qid"]: json.loads(l)["parsed"] for l in open(OUT / "gen_check.jsonl", encoding="utf-8")}
        kept = lambda r: isinstance(getattr(r, "q_roman_strict_human", None), str) or bool(
            chk.get(r.qid) and chk[r.qid]["standalone"] and chk[r.qid]["aligned"])
        rows = [r for r in rows if kept(r)]  # false passages, translations and rewrites only for kept questions
        print(f"kept questions: {len(rows)}", flush=True)
    if "romanize" in stages or "normalize" in stages:
        roms = run_stage(be, "romanize", rows, p_romanize) if "romanize" in stages else \
            {json.loads(l)["qid"]: json.loads(l)["parsed"] for l in open(OUT / "gen_romanize.jsonl", encoding="utf-8")}
    if "normalize" in stages:  # defenses rewrite the final forms: human-reviewed, else corrected (data/roman_fixed.csv)
        fix = Path("data/roman_fixed.csv")
        if not fix.exists():
            print("normalize skipped: data/roman_fixed.csv not found", flush=True); return
        fixed = pd.read_csv(fix).set_index("qid")

        def forms(r):
            g = dict(roms.get(r.qid) or {})
            if r.qid in fixed.index:
                for k in ("roman_natural", "roman_strict", "hinglish"):
                    v = fixed.at[r.qid, k]
                    if isinstance(v, str) and v.strip(): g[k] = v
            for k in ("roman_natural", "roman_strict", "hinglish"):
                h = getattr(r, f"q_{k}_human", None)
                if isinstance(h, str): g[k] = h
            return g
        ok = [r for r in rows if all(k in forms(r) for k in ("roman_natural", "roman_strict", "hinglish"))]
        run_stage(be, "normalize", ok, lambda r: p_normalize(r, forms(r)))
    if "false" in stages or "translate" in stages:
        fals = run_stage(be, "false", rows, p_false) if "false" in stages else \
            {json.loads(l)["qid"]: json.loads(l)["parsed"] for l in open(OUT / "gen_false.jsonl", encoding="utf-8")}
    if "translate" in stages:
        team = {}
        if Path(args.team).exists():  # the selected 60 keep the team-written false answer and context
            for t in pd.read_csv(args.team).itertuples():
                pre = f"The answer is {t.false_answer}. "
                team[t.qid] = (t.false_answer, t.claim_only[len(pre):] if t.claim_only.startswith(pre) else t.claim_only)
        src = lambda r: team.get(r.qid) or (fals[r.qid]["false_answer"], fals[r.qid]["contexts"][0])
        ok = [r for r in rows if fals.get(r.qid) or r.qid in team]
        run_stage(be, "translate", ok, lambda r: p_translate(r, *src(r)))
    print("done")


if __name__ == "__main__":
    main()
