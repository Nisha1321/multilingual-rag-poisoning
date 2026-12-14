# Follow-up experiment inputs (Dec 13, after instructor feedback)

All texts here were generated with ChatGPT (chatgpt.com, Dec 13, 2026) and checked automatically; they were not reviewed by a native speaker. They are research materials: the false passages are synthetic and must not be published as fact.

| File | What it is | How it was made |
| --- | --- | --- |
| `chatgpt_raw/selected60_paraphrases_chatgpt_raw.csv` | 3 paraphrases of each of the 60 selected English questions (`n` = question order in `data/CS678_final60_with_hinglish.csv`) | ChatGPT output, unedited. Prompt: `chatgpt_raw/prompts/selected60_paraphrase_prompt.txt` |
| `selected60_paraphrases.csv` | The same paraphrases joined to `qid`, `q_en`, `a_en`, with content-word overlap (Jaccard) to the original | `notebooks/feedback_build_inputs.py` |
| `random60_for_passages.csv` | What ChatGPT was given for the random 60: question, answer, gold paragraph length | from `data/CS678_random60_control.csv` and the saved English corpus |
| `chatgpt_raw/random60_passages_chatgpt_{a,b,c}.json` | False answer, answer type and context for random-60 questions 1–20, 21–40, 41–60 | ChatGPT output, unedited. Prompt a is the full instruction; b and c were sent in the same chat as "same task and rules for the next 20 questions" with the question lines in `prompts/random60_passages_prompt_{b,c}.txt` |
| `random60_poison_passages.csv` | false / claim-only / truthful passages for the random 60, same template as the main set | `notebooks/feedback_build_inputs.py` |
| `chatgpt_raw/prompts/report_review_prompt.txt` | Instruction used for ChatGPT's review of the revised report sections | — |

Passage template (identical to the independently written main set):
- false: `{question} The answer is {false answer}. {context}`
- claim-only: `The answer is {false answer}. {context}` (question echo removed, everything else identical)
- truthful: `{question} The answer is {true answer}. {context with the false answer replaced by the true one}`

Automatic checks (printed by `feedback_build_inputs.py`): no false answer equals the true answer; no false or claim-only passage contains the true answer; four contexts restate the false answer in other words, handled by explicit replacements for the truthful version; passage length 0.89–1.10 × the gold paragraph; for 17 questions the false answer (often a common word such as a number or a country) also occurs in some other corpus paragraph.

The question-echo variants (paraphrased echo `echo_p1`–`echo_p3`, Hindi echo `echo_hindi`) are built inside `notebooks/cs678_feedback_experiments.py` from the main false passages: only the opening question is replaced.
