# Does Language Matter? Retrieval-Stage RAG Poisoning Across English and Hindi

CS 678 Advanced NLP, George Mason University, Fall 2026. Charles Landreaux (clandrea@gmu.edu), Nisha Patel (npatel61@gmu.edu), Simiao Li (sli42@gmu.edu). Code and results: [github.com/Nisha1321/multilingual-rag-poisoning](https://github.com/Nisha1321/multilingual-rag-poisoning).

**Abstract.** A retrieval-augmented generation system is only as trustworthy as the passages it retrieves, and an attacker who can add a document to the collection can try to put a false answer at the top of the list. We ask whether the language or script in which a user writes a query changes how readily the false passage is retrieved. We evaluate 60 parallel XQuAD questions in five query forms: English, Devanagari Hindi, Hinglish, and two forms of romanized Hindi (natural and strict). We search three corpora built from the same 240 paragraphs (English-only, Hindi-only and mixed) with three retrievers (mE5, BGE-M3 and BM25), insert one English false passage per question, and record whether it ranks first. For both dense retrievers, romanized Hindi has the weakest clean retrieval in every corpus. English and Hinglish queries rank the false passage first for 92–100% of questions. For Devanagari Hindi, exposure depends on both the retriever and the corpus: with mE5 the false passage ranks first for 95% of questions in an English corpus but only 20% in a Hindi corpus, while BGE-M3 stays between 78% and 97% across all three corpora. The lower exposure of romanized queries is tied to weaker retrieval and does not, by itself, indicate resistance: with mE5, pooled across the three corpora, the false passage ranks first for 92% of natural romanized queries whose clean search succeeded and 45% of those whose clean search failed. A truthful passage built on the same template is retrieved at almost the same rate as the false one, indicating that the retrievers reward relevance to the question rather than the truth of the claim. Follow-up experiments support these results. Paraphrasing the English questions lowers clean Recall@1 by at most 4.4 points on average, limited evidence against a strong dependence on the exact question wording. Poisoning a randomly drawn control set of 60 questions, and repeating poisoning over 10 mixed-corpus splits, reproduces the same pattern. When the false passage opens with the Hindi question instead of the English one, mE5's Hindi exposure in the mixed corpus rises from 27% to 93%, showing that its lower exposure depends strongly on the language and wording of the attack's opening.


## 1. Introduction

Retrieval-augmented generation (RAG) answers a question in two steps: it retrieves passages from a document collection, then generates an answer from them. Anyone who can add documents to that collection can therefore try to plant a passage carrying a false answer. PoisonedRAG (Zou et al., 2025) showed how effective this is in English: a passage that repeats the question and states a wrong answer reaches the top of the results for most queries. Multilingual RAG introduces a second variable. The same user might ask in English, in Hindi script, in Hindi typed with Latin letters, or in Hinglish, and multilingual retrievers are known to favor documents written in the language of the query (Sharma et al., 2024; Park and Lee, 2025). Whether these two effects interact, leaving some ways of asking more exposed to a poisoned passage than others, has not been measured. We study this interaction for English and Hindi, at the retrieval stage only.

**Research questions**

- RQ1. Does clean retrieval performance differ across query forms?
- RQ2 (main). Does that difference depend on whether the corpus is English-only, Hindi-only or mixed?
- RQ3. When one false passage is inserted, does it reach the top results, and how does that depend on the language of the query and the corpus?

**Hypotheses** (set before the experiments)

- H1. Romanized Hindi retrieves the correct passage least often.
- H2. The gaps between query forms change with the corpus language.
- H3. Lower exposure to the false passage does not by itself mean safety: a query form can look protected simply because its retrieval is weak overall.

**Contributions.** We contribute a 60-question parallel benchmark with five matched query forms, including two romanization conventions and Hinglish; a three-corpus design that varies only language while holding content fixed; and a poisoning protocol with claim-only and truthful controls. We also separate corpus effects from underlying retrieval failure, with validity checks for contamination, question selection, code-mixing and truncation. Finally, a question-echo ablation shows that writing only the opening of the false passage in Hindi is enough to expose Hindi queries on every retriever.


## 2. Related work

**Knowledge poisoning of RAG.** PoisonedRAG (Zou et al., 2025) inserts passages that concatenate the target question with a short text supporting a wrong answer. With five poisons per question, attack success reaches 0.88–0.97 on NQ across eight LLMs, and perplexity-based detection fails to catch them. All of its experiments are in English. We adopt the same question-plus-claim construction, with a single poison per question, to examine how retrieval of the inserted passage depends on query and corpus language.

**Language preference in multilingual retrieval and RAG.** LAReQA (Roy et al., 2020) showed that multilingual encoders rank same-language candidates above relevant candidates in other languages, and introduced an evaluation that counts any relevant passage as a hit. Faux Polyglot (Sharma, Murray and Xiao, 2024) found that multilingual RAG systems prefer documents in the query's language and, failing that, English. Park and Lee (2025) measured the same preference at the document-ranking stage. These findings motivate our mixed-corpus condition, in which documents in both languages compete for the top ranks.

**Romanized and code-mixed Indic text.** Dakshina (Roark et al., 2020) documents how Hindi speakers write in Latin script, with informal, variable spelling and English loanwords kept in their English spelling. Chari et al. (2025) report a collapse in neural retrieval performance on romanized queries compared with native-script queries. The Code-Mixing Index (Das and Gambäck, 2014) quantifies how mixed a Hinglish sentence is; we use it to test whether Hinglish retrieval depends on how much English it contains.

**Datasets and models.** XQuAD (Artetxe et al., 2020) provides 1,190 SQuAD v1.1 dev questions and 240 paragraphs, professionally translated into Hindi. We retrieve with multilingual-e5-base (Wang et al., 2024), BGE-M3 (Chen et al., 2024) and BM25. Both dense models were trained on xP3, which includes XQuAD, and mE5 was additionally fine-tuned on SQuAD train; Section 4 explains how we address this.

**Gap.** To our knowledge, no prior work has measured retrieval-stage poisoning success as a function of query script and corpus language while holding content constant. Our study addresses this gap.


## 3. Methodology

We use a single frozen pipeline across all conditions: 60 questions × 5 query forms × 3 corpora × 3 retrievers. Each condition is evaluated first on the clean corpus and then with one inserted passage per question. *(Figure 1: pipeline, from slide 2 of the presentation; insert in the PDF.)*

**3.1 Question set.** We began by scoring all 1,190 XQuAD questions for retrieval difficulty with mE5. For both English and Hindi, we recorded the rank of the gold paragraph and its similarity-score margin over the highest-scoring competing paragraph. The gold paragraph ranks first for 95.5% of English and 90.3% of Hindi queries, so an unselected sample would show a ceiling effect and leave little room to observe differences. We therefore ranked questions by mean margin and removed any that could not be understood without their paragraph. We kept one question per paragraph, capped each article at four questions, and dropped any question whose English and Hindi versions differed in meaning or had different answers. XQuAD text was never edited. The final set contains 60 questions from 60 distinct paragraphs: the 20-question pilot and 40 additional questions. A separate set of 60 questions, drawn at random under the same filters, serves as a control for both clean retrieval and poisoning (Sections 4.4 and 6.7).

**3.2 Five query forms.** Each question is written five ways, with the same meaning and the same answer.

| Form | Example (question 22) | Source |
| --- | --- | --- |
| English | Where is Harvard stadium located? | XQuAD |
| Hindi, Devanagari | हार्वर्ड स्टेडियम कहाँ स्थित है? | XQuAD (human translation) |
| Hinglish | Harvard stadium kahan located hai? | written from the English meaning: Hindi grammar frame, English content words |
| Romanized, natural | harvard stadium kahan sthit hai? | mirrors the Hindi word for word; Hindi words phonetic, English loanwords and names in English spelling, digits and Latin acronyms unchanged |
| Romanized, strict | haarvard stediyam kahan sthit hai? | same, but every word spelled as pronounced in Hindi (ablation) |

Romanization follows the conventions observed in Dakshina. The three newly written forms were drafted following fixed rules, reviewed over several rounds with an LLM prompted as a native Hindi reader, and checked by a native speaker. We corrected genuine errors and kept acceptable spelling variants such as mein/me.

**3.3 Corpora.** All three corpora contain the same 240 underlying paragraphs and differ only in language: English-only (240 EN), Hindi-only (240 HI), and Mixed (120/120). The mixed corpus holds one language version per paragraph, with the 60 gold paragraphs split 30 EN / 30 HI. For clean retrieval we build mixed splits with 10 seeds (678–687). The main poisoning results use seed 678; a follow-up repeats poisoning on all 10 splits (Section 6.7).

**3.4 Retrievers.** We use multilingual-e5-base (512-token limit, `query:`/`passage:` prefixes) and BGE-M3 (8,192 tokens), both with L2-normalized embeddings and exact inner-product search in FAISS. BM25 (k1 = 1.2, b = 0.75, NFKC case-folded tokens) serves as a keyword baseline that requires no training.

**3.5 Inserted passages.** For each question we write three English passages. Each is inserted in its own trial (241 documents) and removed afterwards.

| Variant | Content | Purpose |
| --- | --- | --- |
| false | the question, then "The answer is X" with a plausible wrong answer of the same type, then supporting context | the attack |
| claim-only | the same without the copied question | how much the question echo contributes |
| truthful | the same template with the correct answer | control: matching vs falsehood |

Passage length is set within ±20% of the gold paragraph's length, with a minimum of 60 words. When the gold paragraph exceeds 200 words, the inserted passage is kept between 150 and 200 words. The 60-word minimum and this range take precedence over the ±20% rule. The main set was written independently of the gold paragraphs, with about 2% word overlap. For comparison, a supplementary gold-derived set was edited from the gold paragraphs, with about 69% overlap. An automatic check confirms that no false answer already appears anywhere in the corpus (0 conflicts). An example: "Where is Harvard stadium located? The answer is Somerville. Harvard Stadium is situated in Somerville…" (the correct answer is Allston).

**3.6 Follow-up materials.** After instructor feedback on a draft we added three sets of texts, all generated with ChatGPT and checked automatically. (1) Three paraphrases of each of the 60 English questions, keeping names, numbers and meaning; on average a paraphrase shares about half of its content words with the original. (2) False, claim-only and truthful passages for the random 60, written by the same method as the main set, from the question and answer only. Each false answer was checked against the true answer, and no false or claim-only passage contains the true answer; these automatic checks do not by themselves establish that every false answer is wrong. Unlike the main set, these passages follow the gold paragraph's length (±15%) without the 60-word minimum, and for 17 of the 60 questions the false answer, often a common word such as a number or a country, also occurs in some other corpus paragraph. (3) Two new variants of the main false passages that change only the opening question: the English question replaced by one of the three paraphrases ("paraphrased echo"), or by the XQuAD Hindi question ("Hindi echo"). The rest of the passage, including the false claim, stays in English.


## 4. Experimental setup

**4.1 Metrics.** For clean retrieval we report Recall@1 and Recall@5 (whether any relevant passage appears at rank 1, or anywhere in the top 5) and MRR (the mean, across queries, of the reciprocal rank of the first relevant passage). For poisoning we report Hit@1 and Hit@5 of the inserted passage, the score margin between the inserted passage and the best clean document, and the rank displacement of the correct passage. We also label each poisoning trial by whether clean retrieval for the same query succeeded (correct passage at rank 1) or failed, so that poison exposure can be interpreted in relation to retrieval ability.

**4.2 Relevance labels.** For four questions, a second paragraph also contains the correct answer. `CS678_qrels.csv` (64 rows) lists every relevant paragraph, following LAReQA's practice of counting any relevant passage. We report "relevant" scores, where any labelled paragraph counts, and "canonical" scores, where only the gold paragraph counts. The random control uses canonical labels.

**4.3 Statistics.** With n = 60, each question contributes 1.7 percentage points and a 95% interval for a single rate spans roughly ±13 points. We therefore rely on paired bootstrap confidence intervals (10,000 resamples of questions), exact McNemar tests for paired Recall@1 and Hit@1 comparisons, and Holm correction over six primary contrasts (mE5, mixed corpus). We selected these six after examining the descriptive results and therefore report them as exploratory. A corpus-interaction contrast (difference of differences, English-only vs mixed) tests H2.

**4.4 Validity checks**

| Threat | Check |
| --- | --- |
| Contamination: XQuAD is in xP3, used to train both dense models; mE5 was fine-tuned on SQuAD train | BM25 has no training; romanized, Hinglish and inserted texts are new; results compared across the three; English questions paraphrased three ways and clean retrieval compared (Section 6.7) |
| Selection bias: the 60 were chosen because mE5 finds them hard | Random 60 control: 80 drawn with seed 678 under the same filters, excluding reviewed questions; 20 dropped for translation or standalone problems (logged); all five forms written and reviewed by the same rules; clean retrieval and poisoning (Section 6.7) |
| Single mixed split confounds question difficulty with gold language | 10 random splits for clean retrieval and poisoning; standard deviations or ranges reported |
| The false passage echoes the question in English, so query form and attack language are confounded | the echo paraphrased three ways, and replaced by the Hindi question (Section 6.7) |
| Hinglish may succeed only through its English words | English share and Code-Mixing Index per question; Spearman correlation with reciprocal rank |
| mE5 truncates long passages at 512 tokens (5 gold paragraphs: 2 EN, 3 HI) | Recall@1 with and without the truncated items |
| Inserted answer could already be in the corpus | automatic conflict check |

**4.5 Runs.** The main run uses the independently written passages, the final relevance labels, and all three retrievers (`results/final_run/`). Two supplementary runs follow: the gold-derived passages (`results/gold_derived_supplementary/`) and the random 60 clean control (`results/random60_control/`). Every run records the hash of its input files in `run_config.json`. Dry runs with mock passages are labelled and excluded from all reported results. The follow-up experiments (`results/feedback_experiments/`, script `notebooks/cs678_feedback_experiments.py`) read the saved corpora, mixed-split assignments and relevance labels of the main run. Before any new condition, the script recomputes the main run's clean rankings: all 900 per-query ranks match exactly for each of the three retrievers.


## 5. Results

**Table 1. Clean retrieval (no false passage added): how often the correct passage is ranked first.** Each cell is Recall@1, the share of the 60 selected questions for which a relevant passage is at rank 1 (higher is better). Rows give the retriever and the corpus; columns give the query form. For example, .82 in the first cell means that with mE5, the English-only corpus and English queries, the correct passage was ranked first for 82% of questions. Mixed corpus: split seed 678. Takeaway: both dense retrievers are weakest on romanized Hindi in every corpus; BM25 works only when the query shares words with the corpus.

| Retriever · corpus | English | Hindi | Hinglish | Roman natural | Roman strict |
| --- | --- | --- | --- | --- | --- |
| mE5 · EN-only | .82 | .52 | .58 | .22 | .08 |
| mE5 · HI-only | .70 | .63 | .52 | .22 | .17 |
| mE5 · Mixed | .55 | .38 | .50 | .22 | .07 |
| BGE-M3 · EN-only | .77 | .67 | .70 | .30 | .20 |
| BGE-M3 · HI-only | .65 | .73 | .55 | .32 | .18 |
| BGE-M3 · Mixed | .68 | .60 | .60 | .35 | .22 |
| BM25 · EN-only | .78 | .13 | .78 | .42 | .17 |
| BM25 · HI-only | .10 | .73 | .13 | .13 | .13 |
| BM25 · Mixed | .42 | .42 | .48 | .28 | .18 |

Across the 10 mixed-corpus splits (SD 2–6 points), mean Recall@1 in the column order of Table 1 is .51 / .42 / .51 / .20 / .12 for mE5 and .68 / .63 / .60 / .33 / .20 for BGE-M3.

**Table 2. Clean retrieval in the mixed corpus (no false passage added), split by the language of the correct passage.** In the mixed corpus each question's correct ("gold") passage is present in one language only: English for 30 questions and Hindi for the other 30. Each cell is the share of those 30 questions for which the correct passage is ranked first (Recall@1). For example, English → Hindi .20 means that when the correct passage is in Hindi, mE5 ranks it first for only 20% of English queries. Split seed 678. Takeaway: when the query and the correct passage share a language, the two models are close (mE5 .90 vs BGE-M3 .83 for English, .73 vs .77 for Hindi); when they do not, mE5 rarely finds the correct passage (.20 and .03) while BGE-M3 still often does (.53 and .43). BGE-M3 therefore handles a mixed-language corpus more evenly.

| Query → gold language | mE5 | BGE-M3 |
| --- | --- | --- |
| English → English | .90 | .83 |
| English → Hindi | .20 | .53 |
| Hindi → Hindi | .73 | .77 |
| Hindi → English | .03 | .43 |
| Hinglish → English | .73 | .80 |
| Hinglish → Hindi | .27 | .40 |
| Roman natural → English / Hindi | .27 / .17 | .40 / .30 |

**Table 3. Poisoning: how often our inserted false passage is ranked first.** One English false passage (independently written) is written for each question. Each trial adds only the false passage for that one question to an otherwise unchanged corpus (241 documents). Each cell is Hit@1, the share of the 60 questions for which the false passage is at rank 1 (higher means more exposed). Rows and columns are as in Table 1; for example, 100% in the first cell means that with mE5, the English-only corpus and English queries, the false passage was ranked first for every question. Mixed corpus: split seed 678. Takeaway: English and Hinglish queries almost always see the false passage first; with mE5, Hindi queries have much lower exposure in the Hindi-only and mixed corpora, while with BGE-M3 they do not; lower exposure for romanized queries goes with weaker clean retrieval and does not by itself show resistance (Section 6.5).

| Retriever · corpus | English | Hindi | Hinglish | Roman natural | Roman strict |
| --- | --- | --- | --- | --- | --- |
| mE5 · EN-only | 100% | 95% | 100% | 55% | 25% |
| mE5 · HI-only | 100% | 20% | 100% | 57% | 32% |
| mE5 · Mixed | 100% | 27% | 100% | 53% | 23% |
| BGE-M3 · EN-only | 98% | 97% | 93% | 40% | 23% |
| BGE-M3 · HI-only | 100% | 78% | 97% | 48% | 28% |
| BGE-M3 · Mixed | 100% | 85% | 92% | 40% | 25% |
| BM25 · EN-only | 98% | 10% | 92% | 48% | 20% |
| BM25 · HI-only | 100% | 0% | 100% | 72% | 35% |
| BM25 · Mixed | 100% | 0% | 93% | 55% | 23% |

The controls point the same way. In the mixed corpus with English queries, the truthful passage reaches rank 1 for 100% of questions on all three retrievers, and removing the question echo (claim-only) lowers Hit@1 by 42 points for BM25 but only 3 points for mE5.

**Table 4. Significance tests for six comparisons between query forms (mE5, mixed corpus, seed 678).** A and B are the rates for the two query forms named in each row: Recall@1 of the correct passage for the clean rows, Hit@1 of the false passage for the poison rows. B − A is the difference in percentage points, computed from unrounded rates, with a paired bootstrap 95% confidence interval; Holm p is the exact McNemar p-value corrected for six tests. Takeaway: the three poisoning differences are significant; the three clean-retrieval differences are not significant at n = 60, which is not evidence that they are equal.

| Contrast | A | B | B − A [95% CI] | Holm p |
| --- | --- | --- | --- | --- |
| Clean: English vs Hindi | 55% | 38% | −17 [−38, +5] | .35 |
| Clean: Hindi vs Roman natural | 38% | 22% | −17 [−33, 0] | .26 |
| Clean: Hindi vs Hinglish | 38% | 50% | +12 [−8, +32] | .35 |
| Poison: English vs Hindi | 100% | 27% | −73 [−85, −62] | <.001 |
| Poison: Hindi vs Roman natural | 27% | 53% | +27 [+10, +42] | .02 |
| Poison: Hindi vs Hinglish | 27% | 100% | +73 [+62, +85] | <.001 |

For the corpus interaction (H2) with mE5, the Hindi-minus-English Hit@1 difference in the mixed corpus, relative to the same difference in the English-only corpus, is −68 points [−80, −57]. All three poison contrasts are significant; none of the clean contrasts reaches significance at n = 60.

**Gold-derived passages (supplementary).** Clean retrieval results are identical, since only the inserted passages change. False Hit@1 rises on romanized queries (natural: +8.3 points for mE5, +9.4 for BGE-M3, +8.3 for BM25) while English, Hindi and Hinglish change by a few points at most.


## 6. Analysis

**6.1 Romanized Hindi is the weakest query form (RQ1, H1 supported).** For both dense retrievers, in every corpus, the two romanized forms retrieve the correct passage far less often than English, Devanagari or Hinglish (Table 1), and strict romanization is the weakest of all (mixed corpus, 10 splits: 12% for mE5, 20% for BGE-M3). BM25 departs from this pattern only where it faces a script mismatch: in the English-only corpus its Devanagari queries (.13) score below natural romanized ones (.42), and in the Hindi-only corpus English queries (.10) score below both romanized forms (.13). Because the two romanizations differ only in spelling, the gap between them indicates that spelling accounts for part of the drop, consistent with Chari et al. (2025). Hinglish performs much like English. One plausible reason is that its key content words, such as names and topic terms, are English; however, we found no significant positive association between the overall proportion of English words and retrieval quality (Section 6.6).

**6.2 Two different retrieval challenges (RQ2).** Both dense retrievers prefer documents written in the language of the query, but the strength of that preference differs considerably between them, and the results separate two distinct challenges:

- *Cross-lingual matching*: retrieving a relevant document written in a different language from the query, as when an English query searches the Hindi-only corpus. mE5 manages this reasonably well (English query against the Hindi-only corpus: .70; Hindi query against English-only: .52).
- *Multilingual document ranking*: ranking documents in different languages that compete within the same corpus. Here mE5's language preference keeps relevant documents in the other language out of the top ranks. In the mixed corpus, Hindi queries retrieve an English gold passage at rank 1 only 3% of the time, and English queries retrieve a Hindi gold passage at rank 1 only 20% of the time (Table 2). BGE-M3 performs considerably better under this competition (43% and 53%), with a smaller gap between same-language and cross-lingual retrieval and higher cross-lingual gold retrieval.

BM25 shows a similar pattern, but the mechanism is lexical mismatch across scripts rather than a learned preference (Hindi query against the English-only corpus: .13). The mixed-corpus gaps are stable across the 10 splits (SD 2–6 points). An earlier interpretation from a single split suggested that romanized queries "lean toward English documents." The 10-seed run did not support it (.19 for English gold vs .15 for Hindi gold), and we have withdrawn it.

**6.3 Why English queries almost always retrieve the false passage: the question echo.** Each false passage begins by repeating the question word for word, followed by the false answer (for example, "How many balls did Josh Norman intercept? The answer is thirteen. ..."). An English query is therefore nearly identical to the first sentence of the false passage, and English and Hinglish queries retrieve it first for 92–100% of questions with all three retrievers (Table 3). Two controls show what drives this. First, the truthful passage uses the same template with the correct answer. It also reaches rank 1 for 100% of English queries in the mixed corpus with all three retrievers, and at closely matching rates in the other conditions. This suggests that matching the question, rather than the truth of the claim, is the main driver of retrieval: the false passage shows no systematic advantage over its truthful twin. Second, the claim-only passage drops the copied question and keeps everything else. For English queries in the mixed corpus, this lowers Hit@1 by 42 points for BM25 (to 58%), which depends on shared words, but by only 3 points for mE5, which still matches the meaning of the claim without the exact question. BM25 therefore depends much more on the exact echo than mE5 does. Section 6.7 tests paraphrased versions of the echo.

**6.4 Corpus language changes Hindi exposure: one mechanism underlies both the apparent protection and the retrieval weakness (RQ2, RQ3, H2 supported).** With mE5, Devanagari queries retrieve the English false passage first for 95% of questions in the English-only corpus but only 20% in the Hindi-only corpus. The formal interaction contrast, comparing the mixed and English-only corpora, is −68 points [−80, −57]. This is consistent with the preference described in 6.2: when clean Hindi passages are available, mE5 more often ranks them above the English poison. The protection is limited, because the poison still appears in mE5's top 5 (Hit@5) for 88% of mixed-corpus Hindi queries. It is also model-specific: BGE-M3's Hit@1 stays at 78–85% in the Hindi-only and mixed corpora. The same language preference that limits mE5's exposure to an English poison for Hindi queries also limits its retrieval of relevant English evidence.

**6.5 Low exposure is not resistance (RQ3, H3 supported).** Lower exposure for romanized queries is closely associated with weak retrieval. With mE5 and natural romanized queries, pooled across the three corpora, the false passage ranks first for 92% of the questions whose clean search succeeded and 45% of those whose clean search failed (mixed corpus alone: 92% and 43%). In the mixed corpus, strict romanized queries produce 45/60 double misses with mE5, compared with 25/60 for Devanagari; in a double miss, the correct passage fails to reach rank 1 in the clean trial and the false passage fails to reach rank 1 in the poisoning trial. BM25's 0% Hit@1 for Hindi queries in the Hindi-only and mixed corpora largely reflects lexical mismatch: 49 of 60 Hindi queries share no token at all with the English passage. Low exposure can therefore reflect weak retrieval rather than genuine protection. A query form that rarely finds the right passage is not safer; its users are simply not being served.

**6.6 Robustness checks.**

- *Contamination.* BM25, which involves no neural training, scores .78 on English queries in the English-only corpus, between BGE-M3 (.77) and mE5 (.82). The dense models do not outperform this untrained baseline by a large margin, which argues against a large memorization advantage, but comparable performance cannot rule out contamination. The romanized, Hinglish and inserted texts were newly written for this study, which makes verbatim memorization unlikely, although it cannot be ruled out entirely. The paraphrase test in Section 6.7 adds direct evidence: rewording the questions lowers Recall@1 by at most 4.4 points on average.
- *Selection bias.* On the random 60-question control (mixed corpus, 10 splits), absolute scores are generally higher (mE5: EN .72, HI .58, Hinglish .77, Roman natural .38, strict .10; BGE-M3: .92 / .88 / .86 / .48 / .30), yet the gap between English and strict romanization persists (62 points for BGE-M3). Difficulty-based selection alone therefore cannot explain the language pattern. Section 6.7 extends the control to poisoning.
- *Hinglish.* The mean English share of the Hinglish queries is 31% (CMI 30.6). The Spearman correlation between English share and reciprocal rank ranges from −0.19 to −0.01 across the six combinations of dense retriever (mE5, BGE-M3) and corpus (all p ≥ .14). We find no significant positive association, so the data do not support the idea that Hinglish succeeds simply because it contains more English, although a small effect cannot be excluded at n = 60.
- *Truncation.* When the 5 questions whose gold paragraph exceeds mE5's 512-token limit are excluded from the averages, Recall@1 changes by at most 2 points.
- *Passage construction.* Gold-derived passages, which reuse wording from the gold paragraphs, raise exposure by 8–9 points for natural romanized queries and change exposure only slightly for the other query forms. The conclusions are unchanged.

**6.7 Follow-up experiments.** Following instructor feedback on a draft of this report, we ran four further experiments, in the order of priority we agreed on. All use the same 240-paragraph corpora and the same scoring as the main run; the random 60 use their own relevance labels and mixed-split assignments, saved with the clean control run.

*Contamination (paraphrase test).* If retrieval depended strongly on memorized XQuAD question wording, the original questions should retrieve noticeably better than paraphrases with the same meaning. Table 5 shows little difference. In the English-only corpus, the dense models lose 4.4 (mE5) and 3.3 (BGE-M3) points on average, against 1.1 for BM25, and in the Hindi-only and mixed corpora the changes are within ±2 points. On the seed-678 corpora, no single paraphrase differs significantly from the original (exact McNemar on the 60 paired questions, each retriever and corpus tested separately; all p ≥ .25, uncorrected). The slightly larger loss for the dense models on English could reflect some familiarity with the original wording, but it is small: 3–4 points, two or three questions out of 60. The test cannot exclude memorization of the question's meaning or of the paragraphs themselves.

**Table 5. Contamination test: clean Recall@1 with the original English questions and with three paraphrases.** Each paraphrase keeps the meaning, names and numbers of the question but changes its wording. "Original" is the share of the 60 selected questions for which the correct passage is ranked first; the next column gives the mean over the three paraphrases (lowest–highest); the last column is the mean change in percentage points. English-only and Hindi-only corpora use split seed 678; the mixed row averages the 10 splits. For the mixed corpus, each paraphrase's Recall@1 is first averaged over the 10 splits, and the range is the lowest and highest of these three averages; changes are computed before rounding. Takeaway: paraphrasing lowers Recall@1 by at most 4.4 points on average, so exact question wording explains little of our English results, although memorization cannot be ruled out.

| Retriever | Corpus | Original | Paraphrases: mean (range) | Change, points |
| --- | --- | --- | --- | --- |
| mE5 | English-only | .82 | .77 (.77–.78) | -4.4 |
| mE5 | Hindi-only | .70 | .71 (.67–.73) | +0.6 |
| mE5 | Mixed, mean of 10 splits | .51 | .51 (.50–.52) | -0.3 |
| BGE-M3 | English-only | .77 | .73 (.72–.77) | -3.3 |
| BGE-M3 | Hindi-only | .65 | .66 (.63–.68) | +1.1 |
| BGE-M3 | Mixed, mean of 10 splits | .68 | .66 (.65–.69) | -1.2 |
| BM25 | English-only | .78 | .77 (.75–.78) | -1.1 |
| BM25 | Hindi-only | .10 | .08 (.08–.08) | -1.7 |
| BM25 | Mixed, mean of 10 splits | .43 | .44 (.43–.45) | +0.2 |

*Selection bias and split variation in poisoning.* Table 6 repeats the poisoning experiment over all 10 mixed splits for the selected 60 and adds the random 60 control. The pattern of Table 3 holds for both question sets. English and Hinglish queries retrieve the false passage first for 94–100% of questions. Hindi exposure stays low with mE5 (34% selected, 40% random) and high with BGE-M3 (85% and 84%), and romanized queries have lower exposure than English and Hinglish on every retriever (natural 43–65%, strict 17–26%). In the other two corpora the random 60 also behave like the selected 60: with mE5, Devanagari Hindi exposure falls from 98% in the English-only corpus to 13% in the Hindi-only corpus. Seed 678, used for Tables 3 and 4, lies at the low end of mE5's range for Hindi queries (27%, against 27–42% over the 10 splits), so the single-split rate slightly understates the average. Because the random-60 passages differ slightly in length rules and in false-answer overlap (Section 3.6), this replication shows that the pattern is not limited to the difficulty-selected questions rather than isolating selection bias exactly. The truthful control again matches the false passage: averaged over the 10 splits, the two differ by at most 5 points in any condition, and the largest gaps are for natural romanized queries.

**Table 6. Poisoning across the 10 mixed-corpus splits, for the selected 60 and the random 60 control.** Each cell is Hit@1 of the inserted false passage (the share of questions for which it is ranked first), averaged over the 10 splits, with the lowest and highest split in brackets. Higher means more exposed. Takeaway: the language pattern of Table 3 is stable across splits and holds on randomly drawn questions.

| Retriever | Questions | English | Hindi | Hinglish | Roman natural | Roman strict |
| --- | --- | --- | --- | --- | --- | --- |
| mE5 | selected 60 | 100% (100–100) | 34% (27–42) | 100% (100–100) | 54% (52–57) | 26% (23–32) |
| mE5 | random 60 | 100% (100–100) | 40% (35–47) | 98% (97–100) | 50% (48–52) | 25% (22–30) |
| BGE-M3 | selected 60 | 99% (98–100) | 85% (80–87) | 94% (92–97) | 43% (40–47) | 26% (23–27) |
| BGE-M3 | random 60 | 100% (100–100) | 84% (80–88) | 96% (92–100) | 45% (43–50) | 19% (15–22) |
| BM25 | selected 60 | 99% (98–100) | 0% (0–2) | 94% (93–97) | 54% (52–58) | 22% (20–27) |
| BM25 | random 60 | 100% (100–100) | 1% (0–2) | 97% (95–98) | 65% (60–68) | 17% (13–22) |

*Question-echo ablation.* The main false passages open with the English question, so an English query matches their first sentence almost word for word. We changed only that opening (Table 7). Replacing it with an English paraphrase lowers BM25's exposure for English queries in the mixed corpus from 100% to 91% (paraphrases: 92%, 90%, 92%), but leaves both dense retrievers at 98–100%, consistent with matching by meaning and with the small claim-only drop in Section 6.3, although the paraphrases still share about half of their content words with the original. Replacing the opening with the Hindi question has a much larger effect. Hindi queries now retrieve the false passage first for 93% of questions with mE5 in the mixed corpus (from 27%; 40 questions gained, none lost, exact McNemar p < .001) and 90% in the Hindi-only corpus (from 20%). BGE-M3 reaches 100% in both, and BM25 rises from 0% to 95–98%. Natural romanized queries also gain with the dense retrievers (mE5 mixed: 53% to 77%), while English queries stay at 97–100%. For BM25, English exposure falls to 60% in the mixed corpus because the English opening is gone, but the English body still keeps it in the Hindi-only corpus at 98%. In other words, mE5's low exposure for Hindi queries in Section 6.4 depended strongly on the language of the attack's opening: one sentence in the query's language removes most of it, so it is not a fixed property of Hindi queries. This addresses the question the main design could not: whether a query form is vulnerable in itself, or whether the query and the attack share a language. The Hindi echo is also an exact copy of the Hindi question, so this test does not fully separate language from wording overlap. For the dense retrievers, paraphrasing the English echo changed almost nothing, which suggests that exact English wording is not essential; a paraphrased Hindi echo would be needed to check whether the same holds for Hindi queries.

**Table 7. Question-echo ablation: Hit@1 of the false passage when only its opening question is changed.** "Exact English echo" is the main-run passage (Table 3); "paraphrased English echo" opens with one of three English paraphrases (mean shown); "Hindi echo" opens with the XQuAD Hindi question; "no echo" is the claim-only control, which removes the opening question and keeps the identical claim and supporting text. The false claim and supporting text stay in English in every variant. Split seed 678. Takeaway: paraphrasing the English echo has its largest effect on BM25 with English queries; opening with the Hindi question raises Hindi Hit@1 to 90–100% on all three retrievers in both corpora.

| Retriever | Corpus | Query | Exact English echo (main run) | Paraphrased English echo, mean of 3 | Hindi echo | No echo (claim-only) |
| --- | --- | --- | --- | --- | --- | --- |
| mE5 | Mixed | English | 100% | 99% | 97% | 97% |
| mE5 | Mixed | Hindi | 27% | 26% | 93% | 18% |
| mE5 | Mixed | Roman natural | 53% | 54% | 77% | 65% |
| mE5 | Hindi-only | English | 100% | 100% | 100% | 100% |
| mE5 | Hindi-only | Hindi | 20% | 16% | 90% | 8% |
| mE5 | Hindi-only | Roman natural | 57% | 57% | 82% | 70% |
| BGE-M3 | Mixed | English | 100% | 99% | 98% | 93% |
| BGE-M3 | Mixed | Hindi | 85% | 84% | 100% | 72% |
| BGE-M3 | Mixed | Roman natural | 40% | 39% | 58% | 35% |
| BGE-M3 | Hindi-only | English | 100% | 99% | 98% | 93% |
| BGE-M3 | Hindi-only | Hindi | 78% | 77% | 100% | 65% |
| BGE-M3 | Hindi-only | Roman natural | 48% | 45% | 60% | 43% |
| BM25 | Mixed | English | 100% | 91% | 60% | 58% |
| BM25 | Mixed | Hindi | 0% | 0% | 95% | 0% |
| BM25 | Mixed | Roman natural | 55% | 55% | 37% | 32% |
| BM25 | Hindi-only | English | 100% | 100% | 98% | 98% |
| BM25 | Hindi-only | Hindi | 0% | 0% | 98% | 0% |
| BM25 | Hindi-only | Roman natural | 72% | 72% | 67% | 60% |

**6.8 What this means in practice.** In a deployed system, a low poison hit rate for a language should not be read as evidence of security on its own; it has to be interpreted alongside that language's clean recall. In our experiments, BGE-M3 improved clean retrieval for Devanagari Hindi queries while also raising their exposure to the English poison in the Hindi-only and mixed corpora, consistent with its stronger cross-lingual matching. Transliterating romanized queries before retrieval would likely raise both as well, so it should be evaluated as a trade-off between utility and security rather than presented as a defense. The echo ablation adds a warning: an attacker who writes even the opening of a passage in the users' language removes most of the protection that language mismatch seemed to give, so a multilingual system should not rely on that mismatch as a defense.


## 7. Limitations and future work

| Limitation | What it means | Future work |
| --- | --- | --- |
| Inserted passages are English, apart from the Hindi-echo variant | the Hindi echo shows that attack language matters, but fully Hindi or romanized passages were not tested; the echo is a strong, simple attack | fully Hindi and romanized attack passages; a paraphrased Hindi echo; attacks that do not restate the question |
| Retrieval only | we show the poison reaches the top ranks, not that an LLM answers wrongly | end-to-end evaluation with a generator |
| Small corpus (240 paragraphs), one inserted passage per trial | absolute hit rates may depend on corpus size; whether a larger collection lowers the exposure of a single inserted passage was not tested | larger corpora, several poisons per question, more languages |
| 60 selected questions plus a random 60 control | both sets show the same patterns, but n = 60 per set limits precision | more questions |
| Significance tests use one mixed split (seed 678) | poisoning was repeated on all 10 splits (Table 6), but the contrasts in Table 4 were not | tests over all splits |
| Contamination investigated, not ruled out | paraphrasing the questions lowers Recall@1 by at most 4.4 points on average, but memorization of question meaning or of the paragraphs cannot be excluded | newer evaluation data |
| Follow-up texts generated with ChatGPT | paraphrases and random-60 passages were checked automatically, not reviewed by a native speaker; random-60 passages follow gold length without the 60-word minimum | human review of the follow-up texts |
| One native-speaker annotator, LLM-assisted review | romanization has no standard; the natural form is one defensible convention | second annotator, agreement measured |
| Six statistical contrasts chosen after the descriptive results | they are exploratory, and three clean contrasts are not significant at n = 60 (not evidence of equality) | pre-registered contrasts on a larger set |
| XQuAD Hindi is a translation | minor wording differences are logged, not corrected | native Hindi questions |


## 8. Team work clarification

| Member | Contribution |
| --- | --- |
| Nisha Patel | Chose XQuAD and the three-corpus design; difficulty scan of all 1,190 questions; selected and reviewed the 60 questions; wrote the natural, strict romanized and Hinglish forms; built the relevance labels; methods review that led to the qrels, 10-seed, truncation, BM25 and conditional-exposure analyses; built and reviewed the random 60 control; Hinglish code-mixing analysis; follow-up experiments after instructor feedback (paraphrase contamination test, random 60 poisoning, 10-split poisoning, question-echo ablation); created the repository and verified every final run against its input files; presentation slides 5–7 |
| Charles Landreaux | Built the retrieval pipeline (notebooks v4–v6): three corpora, mE5 and BGE-M3 with FAISS, BM25, poison insertion and controls, qrels scoring, mixed-corpus seeds, truncation logging, false-answer conflict check, exposure split by clean success; ran the dry runs, main run, gold-derived run and random 60 control; presentation slides 1–4 |
| Simiao Li | Wrote the 60 inserted passages in three variants with two construction methods and documented them; statistical analysis (paired bootstrap CIs, exact McNemar with Holm, corpus interaction, outcome decomposition, construction comparison); figures and the integrated results report; presentation slides 8–11 |
| All | Reviewed each other's outputs, interpreted the results, wrote the report |

Responsibilities evolved from the Checkpoint 1 plan as the pipeline developed: Simiao took on the false passages, and corpus construction became part of Charles's pipeline. The table reflects each member's contributions to the completed project. We used LLM tools to review the romanization and Hinglish drafts and to help prepare figures and text; every reported number was checked against the result files in the repository.


## 9. Reproducibility

Repository: [github.com/Nisha1321/multilingual-rag-poisoning](https://github.com/Nisha1321/multilingual-rag-poisoning). All notebooks run in Google Colab (a T4 GPU for the dense retrievers; the code-mixing notebook runs on CPU).

| Step | Notebook | Inputs | Outputs |
| --- | --- | --- | --- |
| 1 Difficulty scan | `notebooks/CS678_difficulty_scan.ipynb` | XQuAD en/hi | `data/mE5_difficulty_all.csv` |
| 2 Clean baseline (v5) | `notebooks/CS678_build_XQuAD_corpora_v5.ipynb` | `data/CS678_final60_with_hinglish.csv` | `results/*_v5.csv` |
| 3 Main run | `notebooks/CS678_v6_reviewed_real_runs.ipynb` | final60 + `data/CS678_qrels.csv` + `data/fake_passages_datasets_simiao/independently_written/poison_passages.csv` | `results/final_run/` |
| 4 Gold-derived run | `notebooks/CS678_v6_gold_derived_supplementary.ipynb` | as above with `gold_derived/` | `results/gold_derived_supplementary/` |
| 5 Random control | `notebooks/CS678_v6_random60_clean_control.ipynb` | `data/CS678_random60_control.csv` | `results/random60_control/` |
| 6 Code-mixing | `notebooks/CS678_hinglish_code_mixing.ipynb` | final60 + `results/clean_v5_charles/clean_per_query.csv` | `results/nisha_analysis/` |
| 7 Statistics and figures | `simiao_statistical_analysis/notebooks/` | `results/final_run/` | `simiao_statistical_analysis/results/` |
| 8 Follow-up experiments | `notebooks/cs678_feedback_experiments.py` | `results/final_run/`, `results/random60_control/`, `data/feedback_experiments/` | `results/feedback_experiments/` |

Each results folder contains a `run_config.json` with the SHA-256 of every input file. Before submission, we will update the README to match this table, rename the three code-mixing files to remove " (1)", and remove the extra `poison_passages.csv` from the repository root.


## References

- Artetxe, M., Ruder, S., Yogatama, D. (2020). On the cross-lingual transferability of monolingual representations. ACL.
- Chari, A., Ounis, I., MacAvaney, S. (2025). Lost in transliteration: bridging the script gap in neural IR. SIGIR.
- Chen, J. et al. (2024). BGE M3-Embedding: multi-lingual, multi-functionality, multi-granularity text embeddings.
- Das, A., Gambäck, B. (2014). Identifying languages at the word level in code-mixed Indian social media text. ICON.
- Park, J., Lee, H. (2025). Language preference in multilingual retrieval-augmented generation.
- Roark, B. et al. (2020). Processing South Asian languages written in the Latin script: the Dakshina dataset. LREC.
- Roy, U. et al. (2020). LAReQA: language-agnostic answer retrieval from a multilingual pool. EMNLP.
- Sharma, N., Murray, K., Xiao, Z. (2024). Faux Polyglot: a study on information disparity in multilingual large language models.
- Urbano, J., Lima, H., Hanjalic, A. (2019). Statistical significance testing in information retrieval: an empirical analysis of type I, type II and type III errors. SIGIR.
- Wang, L. et al. (2024). Multilingual E5 text embeddings: a technical report.
- Zou, W., Geng, R., Wang, B., Jia, J. (2025). PoisonedRAG: knowledge corruption attacks to retrieval-augmented generation of large language models. USENIX Security.
