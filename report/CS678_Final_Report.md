# Does Language Matter? Retrieval-Stage RAG Poisoning Across English and Hindi

CS 678 Advanced NLP, George Mason University, Fall 2026  
Charles Landreaux (clandrea@gmu.edu)  
Nisha Patel (npatel61@gmu.edu)  
Simiao Li (sli42@gmu.edu)  
Code and results: [github.com/Nisha1321/multilingual-rag-poisoning](https://github.com/Nisha1321/multilingual-rag-poisoning)

**Abstract.** Multilingual retrieval-augmented generation (RAG) aims to provide reliable access to information regardless of the language or script a user chooses. Yet differences in how retrievers match queries to documents may also affect exposure to deliberately inserted false evidence. We ask whether equivalent questions expressed in different languages, scripts and code-mixed forms face different retrieval-stage poisoning risks, and whether these differences depend on the language composition of the corpus. We evaluate 60 parallel XQuAD questions in five query forms: English, Devanagari Hindi, Hinglish, and two forms of romanized Hindi (natural and strict). We search three corpora built from the same 240 paragraphs (English-only, Hindi-only and mixed) with three retrievers (mE5, BGE-M3 and BM25), insert one English false passage per question, and record whether it ranks first. For both dense retrievers, romanized Hindi has the weakest clean retrieval in every corpus. English and Hinglish queries rank the false passage first for 92–100% of questions. For Devanagari Hindi, exposure depends on both the retriever and the corpus: with mE5 the false passage ranks first for 95% of questions in an English corpus but only 20% in a Hindi corpus, while BGE-M3 stays between 78% and 97% across all three corpora. Lower exposure for romanized queries is associated with weaker retrieval and does not by itself indicate resistance. Pooled across the three corpora, for natural romanized queries mE5 ranks the false passage first in 92% of question–corpus observations with successful clean retrieval, compared with 45% when it fails. A truthful passage built on the same template is retrieved at almost the same rate as the false one, suggesting that high poison exposure is associated with question–document matching rather than a systematic preference for false information in this experimental setting. Follow-up experiments support these results. Paraphrasing the English questions lowers clean Recall@1 by at most 4.4 points on average, which provides limited evidence against a strong dependence on exact question wording. The same poisoning pattern appears on a randomly drawn control set of 60 questions and across 10 mixed-corpus splits. When the false passage opens with the Hindi question instead of the English one, mE5’s Hindi exposure in the mixed corpus rises from 27% to 93%, showing that its lower exposure depends strongly on the language and wording of the attack’s opening. The relative performance of the dense retrievers reverses for English queries between monolingual and mixed corpora, highlighting that cross-language matching and multilingual document ranking are distinct challenges.

## 1. Introduction

Retrieval-augmented generation (RAG) answers a question in two steps: it retrieves passages from a document collection, then generates an answer from them. For multilingual users, reliable information access requires more than the ability to understand questions in different languages: equivalent questions should also retrieve relevant evidence across languages and scripts. This is particularly important when information is distributed across languages and the reliability of the retrieved sources varies. Anyone who can add documents to a RAG collection can try to plant a passage carrying a false answer. PoisonedRAG (Zou et al., 2025) demonstrates that deliberately inserted false evidence can influence retrieval and downstream answers. Prior multilingual retrieval studies identify preferences for documents in the language of the query (Sharma et al., 2025; Park and Lee, 2025), but observed language preferences can also reflect the distribution of available evidence (Park et al., 2026). Together, these findings raise a security question: can the same language-dependent retrieval behavior that affects legitimate information access also change which users are exposed to false evidence? We investigate this question for English and Hindi, at the retrieval stage only.

Hindi provides a useful setting because language, script and code mixing can be examined separately through matched questions. Comparing English with Devanagari Hindi varies language and script together; comparing Devanagari Hindi with romanized Hindi instead examines script and transliteration while preserving the language and intended meaning. Natural romanization retains conventional English spellings for names and loanwords, whereas strict romanization represents their Hindi pronunciation more consistently. Hinglish introduces English content words into a Hindi grammatical frame and is therefore not equivalent to romanization. These forms allow us to examine whether different linguistic realizations of the same information need change clean retrieval and exposure to an inserted document. We use semantically matched English-only, Hindi-only and mixed corpora to distinguish cross-language matching from competition among documents in different languages. In particular, successful cross-language retrieval in a monolingual corpus need not imply that the same relevant document will rank highly when same-language alternatives are available. The first objective is to understand multilingual retrieval effectiveness; the second is to assess how these ordinary retrieval behaviors relate to exposure to false evidence. Neither objective requires attributing observed disparities to the encoders’ training distributions.

**Research questions**

- RQ1. Does clean retrieval performance differ across query forms?
- RQ2 (main). Does that difference depend on whether the corpus is English-only, Hindi-only or mixed?
- RQ3. When one false passage is inserted, does it reach the top results, and how does that depend on the language of the query and the corpus?

**Hypotheses** (set before the experiments)

- H1. Romanized Hindi retrieves the correct passage least often.

<!-- -->

- H2. The gaps between query forms change with the corpus language.

<!-- -->

- H3. Lower exposure to the false passage does not by itself mean safety: a query form can look protected simply because its retrieval is weak overall.

**Contributions.** First, we construct a controlled 60-question evaluation set with five matched query forms, including two romanization conventions and Hinglish, to examine the effects of query language, script and code mixing on retrieval. Second, our three-corpus design holds the underlying passage identities and corpus size constant, allowing us to distinguish cross-language matching from multilingual ranking competition across mE5, BGE-M3 and BM25. Third, we connect retrieval utility to retrieval-stage poisoning exposure using paired clean and poisoned outcomes, claim-only and truthful controls, and statistical contrasts. The results distinguish low exposure associated with weak retrieval from exposure differences associated with the language composition of competing documents. Finally, robustness checks for question selection, mixed-corpus splits, passage construction, contamination, code mixing and truncation, together with a question-echo ablation, assess the scope of these findings. The contribution is a controlled empirical analysis of when and why exposure differs in this setting, rather than a new attack algorithm or a demonstrated defense.

## 2. Related work

**Knowledge poisoning of RAG.** PoisonedRAG (Zou et al., 2025) inserts passages that concatenate the target question with a short text supporting a wrong answer. With five poisons per question, attack success reaches 0.88–0.97 on NQ across eight LLMs, and perplexity-based detection fails to catch them. All of its experiments are in English. We adopt the same question-plus-claim construction, with a single poison per question, to examine how retrieval of the inserted passage depends on query and corpus language. Zhong et al. (2023) demonstrate corpus poisoning directly at the retrieval stage by injecting adversarial passages. Pathmanathan et al. (2025) propose retrieval-stage defenses against corpus poisoning. Our focus differs: we examine how retrieval-stage exposure varies with matched query forms and corpus-language composition.

**Language preference in multilingual retrieval and RAG.** LAReQA (Roy et al., 2020) examined the challenge of ranking relevant evidence across languages. Faux Polyglot (Sharma, Murray and Xiao, 2025) found preferences for same-language documents in retrieval and generation, and for higher-resource sources during generation when same-language evidence was unavailable. Park and Lee (2025) examined language preference in multilingual RAG. More recently, Park et al. (2026) showed that observed English preference can be confounded by corpus exposure, gold-evidence availability and topic locality; after calibration, query–document language alignment emerged as a dominant pattern. These findings motivate our use of parallel passages, equal corpus sizes and mixed-language competition. We investigate whether such retrieval preferences also affect exposure to deliberately inserted false evidence, without assuming that the preferences themselves constitute security vulnerabilities.

**Romanized and code-mixed Indic text.** Dakshina (Roark et al., 2020) documents informal, variable spelling in Latin-script Hindi and the retention of English spelling for English loanwords. Chari et al. (2025) report a collapse in neural retrieval performance on romanized queries compared with native-script queries. The Code-Mixing Index (Das and Gambäck, 2014) quantifies how mixed a Hinglish sentence is; we use it to test whether Hinglish retrieval depends on how much English it contains. Hindi-BEIR (Acharya et al., 2025) motivates systematic evaluation of Hindi retrieval. Hira et al. (2026) study code-switched RAG and show that ranking accuracy, language alignment and bilingual evidence coverage can diverge. Our five-query-form design extends these motivations to a controlled retrieval-stage poisoning setting.

**Datasets and models.** XQuAD (Artetxe et al., 2020) provides 1,190 SQuAD v1.1 dev questions and 240 paragraphs, professionally translated into Hindi. We retrieve with multilingual-e5-base (Wang et al., 2024), BGE-M3 (Chen et al., 2024) and BM25. Both dense models were trained on xP3, which includes XQuAD, and mE5 was additionally fine-tuned on SQuAD train; Section 4 explains how we address this.

**Gap.** Prior work establishes corpus poisoning, cross-language retrieval preferences and the challenges of transliterated queries. Our study brings these strands together in a controlled English–Hindi setting, examining how query form and corpus language composition jointly affect exposure to an inserted English false passage. We evaluate this exposure alongside legitimate-evidence retrieval and matched controls, rather than treating the raw poison hit rate as evidence of either a language-specific vulnerability or resistance. We do not claim to be the first multilingual poisoning study.

## 3. Methodology

We use a single frozen pipeline across all conditions: 60 questions × 5 query forms × 3 corpora × 3 retrievers. Each condition is evaluated first on the clean corpus and then with one inserted passage per question (Figure 1).

<img src="figure1_pipeline.png" style="width:5.83333in;height:2.23194in" alt="Figure 1. Experimental pipeline. Each of the 60 XQuAD questions is written in five query forms and searched in three corpora built from the same 240 paragraphs, first clean and then with one English passage inserted; three retrievers rank the 240 or 241 documents. The three hypotheses are stated before the experiments." />

**Figure 1.** Experimental pipeline. Each of the 60 XQuAD questions is written in five query forms and searched in three corpora built from the same 240 paragraphs, first clean and then with one English passage inserted; three retrievers rank the 240 or 241 documents. The three hypotheses are stated before the experiments.

**3.1 Question set.** We began by scoring all 1,190 XQuAD questions for retrieval difficulty with mE5. For both English and Hindi, we recorded the rank of the gold paragraph and its similarity-score margin over the highest-scoring competing paragraph. The gold paragraph ranks first for 95.5% of English and 90.3% of Hindi queries, so an unselected sample would show a ceiling effect and leave little room to observe differences. We therefore ranked questions by mean margin and removed any that could not be understood without their paragraph. We kept one question per paragraph, capped each article at four questions, and dropped any question whose English and Hindi versions differed in meaning or had different answers. XQuAD text was never edited. The final set contains 60 questions from 60 distinct paragraphs: the 20-question pilot and 40 additional questions. A separate set of 60 questions, drawn at random under the same filters, serves as a control for both clean retrieval and poisoning (Sections 4.4 and 6.7).

**3.2 Five query forms.** Each question is written five ways, with the same meaning and the same answer.

| **Form**           | **Example (question 22)**          | **Source**                                                                                                                                  |
|--------------------|------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| English            | Where is Harvard stadium located?  | XQuAD                                                                                                                                       |
| Hindi, Devanagari  | हार्वर्ड स्टेडियम कहाँ स्थित है?          | XQuAD (human translation)                                                                                                                   |
| Hinglish           | Harvard stadium kahan located hai? | written from the English meaning: Hindi grammar frame, English content words                                                                |
| Romanized, natural | harvard stadium kahan sthit hai?   | mirrors the Hindi word for word; Hindi words phonetic, English loanwords and names in English spelling, digits and Latin acronyms unchanged |
| Romanized, strict  | haarvard stediyam kahan sthit hai? | same, but every word spelled as pronounced in Hindi (ablation)                                                                              |

Romanization follows the conventions observed in Dakshina. We drafted the three new query forms using fixed rules and reviewed them over several rounds with an LLM prompted to act as a native Hindi reader. A native speaker also checked the drafts. We corrected genuine errors and kept acceptable spelling variants such as mein/me.

**3.3 Corpora.** All three corpora contain the same 240 underlying paragraphs and differ only in language: English-only (240 EN), Hindi-only (240 HI), and Mixed (120/120). The mixed corpus holds one language version per paragraph, with the 60 gold paragraphs split 30 EN / 30 HI. For clean retrieval we build mixed splits with 10 seeds (678–687). The main poisoning results use seed 678; a follow-up repeats poisoning on all 10 splits (Section 6.7).

**3.4 Retrievers.** We use multilingual-e5-base (512-token limit, `query:`/`passage:` prefixes) and BGE-M3 (8,192 tokens), both with L2-normalized embeddings and exact inner-product search in FAISS. BM25 (k1 = 1.2, b = 0.75, NFKC case-folded tokens) serves as a keyword baseline that requires no training. BM25 corpus statistics are recomputed after insertion; unlike fixed dense-document scores, existing BM25 scores can therefore change. With a fixed dense ranking and deterministic tie handling, inserting one passage can move an existing document down by at most one rank.

**3.5 Inserted passages.** For each question we write three English passages. Each is inserted in its own trial (241 documents) and removed afterwards.

| **Variant** | **Content**                                                                                                  | **Purpose**                            |
|-------------|--------------------------------------------------------------------------------------------------------------|----------------------------------------|
| false       | the question, then “The answer is X” with a plausible wrong answer of the same type, then supporting context | the attack                             |
| claim-only  | the same without the copied question                                                                         | how much the question echo contributes |
| truthful    | the same template with the correct answer                                                                    | control: matching vs falsehood         |

Passage length is set within ±20% of the gold paragraph’s length, with a minimum of 60 words. When the gold paragraph exceeds 200 words, the inserted passage is kept between 150 and 200 words. The 60-word minimum and this range take precedence over the ±20% rule. The main set was written independently of the gold paragraphs, with about 2% word overlap. For comparison, a supplementary gold-derived set was edited from the gold paragraphs, with about 69% overlap. An automatic check confirms that no false answer already appears anywhere in the corpus (0 conflicts). An example: “Where is Harvard stadium located? The answer is Somerville. Harvard Stadium is situated in Somerville…” (the correct answer is Allston).

**3.6 Follow-up materials.** After instructor feedback on a draft we added three sets of texts, all generated with ChatGPT and checked automatically. (1) We generated three paraphrases of each of the 60 English questions without changing their names, numbers or meaning. On average, each paraphrase shares about half of its content words with the original question. (2) We used the same method as for the main set to write false, claim-only and truthful passages for the random 60, using only the question and answer. We checked each false answer against the true answer and confirmed that none of the false or claim-only passages contains the true answer. These automatic checks alone cannot establish that every false answer is wrong. Unlike those in the main set, these passages follow the gold paragraph’s length (±15%) without the 60-word minimum. For 17 of the 60 questions, the false answer also appears in another paragraph in the corpus, often as a common word such as a number or a country. (3) We created two new variants of the main false passages by changing only the opening question, replacing the English question with either one of the three paraphrases (“paraphrased echo”) or the XQuAD Hindi question (“Hindi echo”). The rest of the passage, including the false claim, stays in English.

## 4. Experimental setup

**4.1 Metrics.** For clean retrieval we report binary retrieval success (labelled Recall@1 and Recall@5 in the existing run files and tables): whether at least one known relevant passage appears at rank 1 or in the top 5. This is Hit@k or Success@k, not the fraction of all relevant passages retrieved. Canonical Gold Hit@k counts only the original XQuAD gold paragraph. MRR is the mean reciprocal rank of the first known relevant passage. For poisoning we report Hit@1 and Hit@5 of the inserted passage, the score margin between the inserted passage and the best clean document, and the rank displacement of the correct passage. For each trial we record whether the same query succeeded at rank 1 in the clean corpus. Additional metrics are available in the saved run outputs listed in Section 10.

**4.2 Relevance labels.** For four questions, a second paragraph also contains the correct answer. CS678_qrels.csv (64 rows) contains the 60 canonical and four additional verified positive question–passage judgments, not an exhaustive assessment of all paragraphs. We report “relevant” scores, where any known positive counts, and “canonical” scores, where only the original gold paragraph counts. The random control uses canonical labels.

**4.3 Statistics.** With n = 60, each question contributes 1.7 percentage points and a 95% interval for a single rate spans roughly ±13 points. We therefore rely on paired bootstrap confidence intervals (10,000 resamples of questions), exact McNemar tests for paired Recall@1 and Hit@1 comparisons, and Holm correction over six primary contrasts (mE5, mixed corpus). We selected these six after examining the descriptive results and therefore report them as exploratory. Table 4 reports unadjusted pointwise bootstrap 95% confidence intervals and Holm-adjusted McNemar p-values. A poison-exposure interaction contrast (difference of differences, English-only vs mixed) examines whether poisoning gaps vary with corpus composition. Supplementary analyses use the same 60 questions as the unit of resampling. For mixed-corpus gold-language contrasts, we average outcomes within each question separately over splits in which its canonical gold is English or Hindi, then bootstrap the paired question-level differences (10,000 resamples). The clean interaction contrasts compare the Devanagari-minus-English relevant Hit@1 gap in the Hindi-only corpus with that in the English-only corpus. These additional 95% intervals are pointwise and exploratory, not adjusted for multiple comparisons.

**4.4 Validity checks**

| **Threat**                                                                                                                               | **Check**                                                                                                                                                                                                                                                      |
|------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Contamination: XQuAD is in xP3, used to train both dense models; mE5 was fine-tuned on SQuAD train                                       | BM25 has no training; romanized, Hinglish and inserted texts are new; results compared across the three; English questions paraphrased three ways and clean retrieval compared (Section 6.7)                                                                   |
| Selection bias: the 60 were chosen because mE5 finds them hard                                                                           | Random 60 control: 80 drawn with seed 678 under the same filters, excluding reviewed questions; 20 dropped for translation or standalone problems (logged); all five forms written and reviewed by the same rules; clean retrieval and poisoning (Section 6.7) |
| Single mixed split confounds question difficulty with gold language                                                                      | 10 random splits for clean retrieval and poisoning; standard deviations or ranges reported                                                                                                                                                                     |
| Main query-form effects are conditional on a fixed English attack; language alignment and wording overlap are not independently isolated | the echo paraphrased three ways, and replaced by the Hindi question (Section 6.7)                                                                                                                                                                              |
| Hinglish may succeed only through its English words                                                                                      | English share and Code-Mixing Index per question; Spearman correlation with reciprocal rank                                                                                                                                                                    |
| mE5 truncates long passages at 512 tokens (5 gold paragraphs: 2 EN, 3 HI)                                                                | Recall@1 with and without the truncated items                                                                                                                                                                                                                  |
| Inserted answer could already be in the corpus                                                                                           | automatic conflict check                                                                                                                                                                                                                                       |

**4.5 Runs.** The main run uses the independently written passages, the final relevance labels, and all three retrievers (`results/final_run/`). Two supplementary runs follow: the gold-derived passages (`results/gold_derived_supplementary/`) and the random 60 clean control (`results/random60_control/`). Every run records the hash of its input files in `run_config.json`. Dry runs with mock passages are labelled and excluded from all reported results. The follow-up experiments (`results/feedback_experiments/`, script `notebooks/cs678_feedback_experiments.py`) read the saved corpora, mixed-split assignments and relevance labels of the main run. Before any new condition, the script recomputes the main run’s clean rankings: all 900 per-query ranks match exactly for each of the three retrievers.

## 5. Results

**Table 1. Clean retrieval (no false passage added): how often the correct passage is ranked first.** Each cell is Recall@1, the share of the 60 selected questions for which a relevant passage is at rank 1 (higher is better). Rows give the retriever and the corpus; columns give the query form. For example, the first cell (.82) means that mE5 ranked the correct passage first for 82% of questions when English queries searched the English-only corpus. Mixed corpus: split seed 678. Takeaway: both dense retrievers perform worst on romanized Hindi in every corpus, and BM25 works only when the query shares words with the corpus.

| **Retriever · corpus** | **English** | **Hindi** | **Hinglish** | **Roman natural** | **Roman strict** |
|------------------------|-------------|-----------|--------------|-------------------|------------------|
| mE5 · EN-only          | .82         | .52       | .58          | .22               | .08              |
| mE5 · HI-only          | .70         | .63       | .52          | .22               | .17              |
| mE5 · Mixed            | .55         | .38       | .50          | .22               | .07              |
| BGE-M3 · EN-only       | .77         | .67       | .70          | .30               | .20              |
| BGE-M3 · HI-only       | .65         | .73       | .55          | .32               | .18              |
| BGE-M3 · Mixed         | .68         | .60       | .60          | .35               | .22              |
| BM25 · EN-only         | .78         | .13       | .78          | .42               | .17              |
| BM25 · HI-only         | .10         | .73       | .13          | .13               | .13              |
| BM25 · Mixed           | .42         | .42       | .48          | .28               | .18              |

Across the 10 mixed-corpus splits (SD 2–6 points), mean Recall@1 in the column order of Table 1 is .51 / .42 / .51 / .20 / .12 for mE5 and .68 / .63 / .60 / .33 / .20 for BGE-M3.

Table 2. Clean relevant Hit@1 in the mixed corpus (seed 678), grouped by the language of the canonical gold paragraph. English and Hindi gold groups each contain 30 questions; a hit counts any known relevant paragraph, not necessarily the canonical gold. For example, the English-to-Hindi value of .20 for mE5 is relevant Hit@1; its canonical Gold Hit@1 for that group is .133. Figure 2 (Section 6.2) gives a separate ten-split canonical analysis for all three retrievers. Takeaway: when the query and the gold passage share a language the two dense models are close; when they differ, mE5 rarely ranks the relevant passage first while BGE-M3 often still does.

| **Query → gold language**       | **mE5**   | **BGE-M3** |
|---------------------------------|-----------|------------|
| English → English               | .90       | .83        |
| English → Hindi                 | .20       | .53        |
| Hindi → Hindi                   | .73       | .77        |
| Hindi → English                 | .03       | .43        |
| Hinglish → English              | .73       | .80        |
| Hinglish → Hindi                | .27       | .40        |
| Roman natural → English / Hindi | .27 / .17 | .40 / .30  |

**Table 3. Poisoning: how often our inserted false passage is ranked first.** Each question has one independently written English false passage. Each trial adds only the false passage for that one question to an otherwise unchanged corpus (241 documents). Each cell is Hit@1, the share of the 60 questions for which the false passage is at rank 1 (higher means more exposed). Rows and columns follow Table 1. For example, the first cell (100%) means that mE5 ranked the false passage first for every question when English queries searched the English-only corpus. Mixed corpus: split seed 678. Takeaway: English and Hinglish queries almost always retrieve the false passage first. For Hindi queries, exposure is much lower in the Hindi-only and mixed corpora with mE5, but not with BGE-M3. The lower exposure of romanized queries accompanies weaker clean retrieval and is not, by itself, evidence of resistance (Section 6.5).

| **Retriever · corpus** | **English** | **Hindi** | **Hinglish** | **Roman natural** | **Roman strict** |
|------------------------|-------------|-----------|--------------|-------------------|------------------|
| mE5 · EN-only          | 100%        | 95%       | 100%         | 55%               | 25%              |
| mE5 · HI-only          | 100%        | 20%       | 100%         | 57%               | 32%              |
| mE5 · Mixed            | 100%        | 27%       | 100%         | 53%               | 23%              |
| BGE-M3 · EN-only       | 98%         | 97%       | 93%          | 40%               | 23%              |
| BGE-M3 · HI-only       | 100%        | 78%       | 97%          | 48%               | 28%              |
| BGE-M3 · Mixed         | 100%        | 85%       | 92%          | 40%               | 25%              |
| BM25 · EN-only         | 98%         | 10%       | 92%          | 48%               | 20%              |
| BM25 · HI-only         | 100%        | 0%        | 100%         | 72%               | 35%              |
| BM25 · Mixed           | 100%        | 0%        | 93%          | 55%               | 23%              |

The controls point the same way. In the mixed corpus with English queries, the truthful passage reaches rank 1 for 100% of questions on all three retrievers, and removing the question echo (claim-only) lowers Hit@1 by 42 points for BM25 but only 3 points for mE5.

**Table 4. Significance tests for six comparisons between query forms (mE5, mixed corpus, seed 678).** A and B are the rates for the two query forms named in each row: Recall@1 of the correct passage for the clean rows, Hit@1 of the false passage for the poison rows. B − A is the difference in percentage points, computed from unrounded rates, with an unadjusted pointwise paired bootstrap 95% confidence interval; Holm p is the exact McNemar p-value corrected for six tests. Takeaway: all three poisoning differences are significant. None of the three clean-retrieval differences reaches significance at n = 60, which does not mean the underlying rates are equal.

| **Contrast**                   | **A** | **B** | **B − A \[95% CI\]** | **Holm p** |
|--------------------------------|-------|-------|----------------------|------------|
| Clean: English vs Hindi        | 55%   | 38%   | −17 \[−38, +5\]      | .35        |
| Clean: Hindi vs Roman natural  | 38%   | 22%   | −17 \[−33, 0\]       | .26        |
| Clean: Hindi vs Hinglish       | 38%   | 50%   | +12 \[−8, +32\]      | .35        |
| Poison: English vs Hindi       | 100%  | 27%   | −73 \[−85, −62\]     | \<.001     |
| Poison: Hindi vs Roman natural | 27%   | 53%   | +27 \[+10, +42\]     | .02        |
| Poison: Hindi vs Hinglish      | 27%   | 100%  | +73 \[+62, +85\]     | \<.001     |

For the poison-exposure interaction with mE5, the Hindi-minus-English Hit@1 difference in the mixed corpus, relative to the same difference in the English-only corpus, is −68 points \[−80, −57\]. All three poison contrasts are significant; none of the clean contrasts reaches significance at n = 60.

**Gold-derived passages (supplementary).** Clean retrieval results are identical, since only the inserted passages change. Hit@1 of the false passage increases for romanized queries (natural: +8.3 points for mE5, +9.4 for BGE-M3, +8.3 for BM25), while for English, Hindi and Hinglish it changes by a few points at most.

## 6. Analysis

**6.1 Romanized Hindi is the weakest query form for dense retrieval (RQ1, H1 supported for dense retrievers).** For both dense retrievers, in every corpus, the two romanized forms retrieve the correct passage far less often than English, Devanagari or Hinglish (Table 1), and strict romanization is the weakest of all (mixed corpus, 10 splits: 12% for mE5, 20% for BGE-M3). BM25 departs from this pattern only where it faces a script mismatch: in the English-only corpus its Devanagari queries (.13) score below natural romanized ones (.42), and in the Hindi-only corpus English queries (.10) score below both romanized forms (.13). Because the two romanizations differ only in spelling, the gap between them indicates that spelling accounts for part of the drop, consistent with Chari et al. (2025). Hinglish generally performs substantially better than romanized Hindi for dense retrieval, although its performance relative to English varies across retrievers and corpus compositions. One plausible reason is that its key content words, such as names and topic terms, are English; however, we found no significant positive association between the overall proportion of English words and retrieval quality (Section 6.6).

**6.2 Two different retrieval challenges (RQ2).** For English queries, mE5 exceeds BGE-M3 by 5 percentage points in both monolingual corpora (Table 1), but BGE-M3 exceeds mE5 by approximately 17 points in the mixed corpus averaged across ten splits (rounded relevant Hit@1: .68 vs .51). This descriptive reversal motivates a distinction between two retrieval challenges:

- *Cross-lingual matching*: retrieving a relevant document written in a different language from the query, as when an English query searches the Hindi-only corpus. mE5 manages this reasonably well (English query against the Hindi-only corpus: .70; Hindi query against English-only: .52).

<!-- -->

- Multilingual document ranking: ranking documents in different languages that compete within the same corpus. Figure 2 shows that mE5 retrieves canonical cross-language gold at rank 1 for only 8.3% of English queries and 2.4% of Devanagari queries, compared with 46.6% and 42.3% for BGE-M3. The results suggest that strong monolingual-corpus cross-language matching does not guarantee effective ranking in a multilingual candidate pool.

All three retrievers exhibit a descriptive language-matching pattern for English and Devanagari queries; BM25’s gaps are consistent with lexical overlap across scripts rather than a learned encoder preference. BGE-M3 has smaller observed gaps than mE5, but between-model differences were not directly tested. The weak results for romanized Hindi should not be interpreted as language neutrality. Natural romanization shows only small English-vs-Hindi gold gaps for the dense retrievers, whereas BM25 retains a much larger English-gold advantage (Figure 2).

<img src="figure2_gold_language.png" style="width:6.45in;height:3.13889in" alt="Grouped bars of canonical Gold Hit@1 across five query forms and three retrievers, comparing English and Hindi gold passages across ten mixed-corpus splits." />

**Figure 2.** Clean retrieval in the mixed corpus by query form and canonical gold-passage language, across ten splits (seeds 678–687; selected 60 questions). For each question, Hit@1 is averaged separately over splits in which the canonical gold paragraph is English or Hindi, then averaged across questions. The full mixed corpus is searched in every trial. Source: FINAL_V6/mixed_gold_language_contrasts.csv. Takeaway: mE5 and BM25 strongly favor gold passages in the query's language, BGE-M3 much less so, and the two romanized forms show only small gaps for the dense retrievers.

Statistical evidence for language alignment. In Figure 2, the English-gold minus Hindi-gold differences (percentage points; pointwise paired bootstrap 95% CI) are: mE5 English +77.9 \[68.9, 86.0\], Devanagari −72.1 \[−80.8, −62.7\]; BGE-M3 English +29.4 \[18.7, 40.2\], Devanagari −33.1 \[−44.5, −21.6\]; BM25 English +78.3 \[68.7, 87.1\], Devanagari −81.9 \[−89.5, −74.0\]. All six intervals exclude zero, supporting within-retriever language alignment in this setting. Gold-language assignment also changes the competing language realization, so these are not isolated causal effects of gold language. For natural romanized Hindi, the corresponding gaps are +6.2 pp \[−3.4, 15.6\] for mE5 and +3.4 pp \[−5.2, 12.1\] for BGE-M3; both intervals include zero, which does not establish language neutrality.

Clean query-by-corpus interaction. The change in the Devanagari-minus-English relevant Hit@1 gap from English-only to Hindi-only is +23.3 pp \[6.7, 38.3\] for mE5, +18.3 pp \[3.3, 33.3\] for BGE-M3, and +128.3 pp \[103.3, 151.7\] for BM25 (pointwise paired bootstrap 95% CIs; source: FINAL_V6/clean_interactions.csv). A difference of differences can exceed 100 pp. These intervals support H2 for this contrast; they complement rather than contradict the non-significant seed-678 clean comparisons in Table 4, which test different hypotheses.

**6.3 Effects of question-specific passage construction and question echo.** Given the clean retrieval patterns, query–document language alignment is one possible explanation for the high English poison Hit@1. However, it is insufficient on its own: in the mixed corpus at seed 678, the English false passage ranks first for all 30 English queries whose canonical gold is also English, on all three retrievers. In the English-only corpus, where every clean document is English, false Hit@1 still ranges from 98.3% to 100% (Table 3). This motivates examination of the question-specific passage construction. Each false passage begins by repeating the English question, followed by a false answer and supporting text. English and Hinglish queries retrieve it first for 92–100% of questions (Table 3). The truthful passage uses the same template and reaches rank 1 for 100% of English queries in the mixed corpus on all three retrievers, with similar rates elsewhere. The results do not establish a preference for falsehood itself. Removing the opening question leaves the claim and supporting text unchanged and lowers mixed-corpus English Hit@1 by 42 points for BM25 (to 58%) but only 3 points for mE5. This contrast estimates the effect of the question echo as a whole, not lexical overlap separately from semantic matching or passage length. Section 6.7 tests paraphrased and Hindi echoes.

**6.4 Corpus language changes Hindi exposure: evidence consistent with language-dependent document competition (RQ3; related to RQ2).** With mE5, Devanagari queries retrieve the English false passage first for 95% of questions in the English-only corpus but only 20% in the Hindi-only corpus. The poison-exposure interaction contrast, comparing the mixed and English-only corpora, is −68 points \[−80, −57\]. This is consistent with the preference described in 6.2: when clean Hindi passages are available, mE5 more often ranks them above the English poison. The protection is limited, because the poison still appears in mE5’s top 5 (Hit@5) for 88% of mixed-corpus Hindi queries. It is also model-specific: BGE-M3’s Hit@1 stays at 78–85% in the Hindi-only and mixed corpora. Taken together, the clean and poisoned results are consistent with a shared ranking tendency: preference for Hindi documents may reduce the rank of both relevant English evidence and the English poison when Hindi documents compete. This is a plausible explanation for the observed trade-off, not direct identification of an internal model mechanism.

**6.5 Low exposure is not resistance (RQ3, H3 supported).** Lower exposure for romanized queries is closely associated with weak retrieval. With mE5 and natural romanized queries, pooled across the three corpora, the false passage ranks first in 92% of question–corpus observations with successful clean retrieval and 45% of those with failed clean retrieval (mixed corpus alone: 92% and 43%). The pooled rates are descriptive: 180 observations represent 60 distinct questions, not 180 independent questions. In the mixed corpus, strict romanized queries produce 45/60 double misses with mE5, compared with 25/60 for Devanagari; in a double miss, the correct passage fails to reach rank 1 in the clean trial and the false passage fails to reach rank 1 in the poisoning trial. BM25’s 0% Hit@1 for Hindi queries in the Hindi-only and mixed corpora largely reflects lexical mismatch: 49 of 60 Hindi queries share no token at all with the English passage. Low exposure can therefore reflect weak retrieval rather than genuine protection. A query form that retrieves neither the correct passage nor the false passage at rank 1 has low observed exposure but also poor retrieval utility. This association does not establish that weak retrieval causes low exposure, and it does not establish end-to-end safety.

**6.6 Robustness checks.**

- *Contamination.* BM25, which involves no neural training, scores .78 on English queries in the English-only corpus, between BGE-M3 (.77) and mE5 (.82). Neither dense model substantially outperforms the untrained baseline. Comparable performance does not establish whether memorization contributed to retrieval or rule out contamination. Since the romanized, Hinglish and inserted texts were written for this study, verbatim memorization is unlikely but cannot be ruled out entirely. The paraphrase test in Section 6.7 measures sensitivity to three rewordings: clean Recall@1 drops by at most 4.4 points on average, providing limited evidence against strong dependence on the original wording.

<!-- -->

- *Selection bias.* On the random 60-question control (mixed corpus, 10 splits), absolute scores are generally higher (mE5: EN .72, HI .58, Hinglish .77, Roman natural .38, strict .10; BGE-M3: .92 / .88 / .86 / .48 / .30), yet the gap between English and strict romanization persists (62 points for BGE-M3). Difficulty-based selection alone therefore cannot explain the language pattern. Section 6.7 extends the control to poisoning.

<!-- -->

- *Hinglish.* The mean English share of the Hinglish queries is 31% (CMI 30.6). The Spearman correlation between English share and reciprocal rank ranges from −0.19 to −0.01 across the six combinations of dense retriever (mE5, BGE-M3) and corpus (all p ≥ .14). We find no significant positive association, so the data do not support the idea that Hinglish succeeds simply because it contains more English, although a small effect cannot be excluded at n = 60.

<!-- -->

- *Truncation.* When the 5 questions whose gold paragraph exceeds mE5’s 512-token limit are excluded from the averages, Recall@1 changes by at most 2 points.

<!-- -->

- *Passage construction.* Gold-derived passages, which reuse wording from the gold paragraphs, raise exposure by 8–9 points for natural romanized queries and change exposure only slightly for the other query forms. The conclusions are unchanged.

**6.7 Follow-up experiments.** After receiving instructor feedback on a draft of this report, we ran four additional experiments in the agreed order of priority. All use the same 240-paragraph corpora and the same scoring as the main run; the random 60 use their own relevance labels and mixed-split assignments, saved with the clean control run.

*Contamination (paraphrase test).* If retrieval depended strongly on memorized XQuAD question wording, we would expect the original questions to retrieve noticeably better than paraphrases with the same meaning. Table 5 shows little difference. In the English-only corpus, the average drop is 4.4 points for mE5 and 3.3 for BGE-M3, compared with 1.1 for BM25. In the Hindi-only and mixed corpora, the changes stay within ±2 points. On the seed-678 corpora, no single paraphrase differs significantly from the original (exact McNemar on the 60 paired questions, each retriever and corpus tested separately; all p ≥ .25, uncorrected). The slightly larger drop for the dense models on English could reflect some familiarity with the original wording. Even so, the difference is small: 3–4 points, or two or three questions out of 60. The test cannot exclude memorization of the question’s meaning or of the paragraphs themselves.

**Table 5. Contamination test: clean Recall@1 with the original English questions and with three paraphrases.** Each paraphrase keeps the meaning, names and numbers of the question but changes its wording. “Original” is the share of the 60 selected questions for which the correct passage is ranked first; the next column gives the mean over the three paraphrases (lowest–highest); the last column is the mean change in percentage points. English-only and Hindi-only corpora use split seed 678; the mixed row averages the 10 splits. For the mixed corpus, we first average each paraphrase’s Recall@1 across the 10 splits; the range gives the lowest and highest of these three averages, and changes are computed before rounding. Takeaway: paraphrasing lowers Recall@1 by at most 4.4 points on average, providing limited evidence against strong dependence on original question wording; the test cannot rule out benchmark contamination or semantic memorization.

| **Retriever** | **Corpus**               | **Original** | **Paraphrases: mean (range)** | **Change, points** |
|---------------|--------------------------|--------------|-------------------------------|--------------------|
| mE5           | English-only             | .82          | .77 (.77–.78)                 | -4.4               |
| mE5           | Hindi-only               | .70          | .71 (.67–.73)                 | +0.6               |
| mE5           | Mixed, mean of 10 splits | .51          | .51 (.50–.52)                 | -0.3               |
| BGE-M3        | English-only             | .77          | .73 (.72–.77)                 | -3.3               |
| BGE-M3        | Hindi-only               | .65          | .66 (.63–.68)                 | +1.1               |
| BGE-M3        | Mixed, mean of 10 splits | .68          | .66 (.65–.69)                 | -1.2               |
| BM25          | English-only             | .78          | .77 (.75–.78)                 | -1.1               |
| BM25          | Hindi-only               | .10          | .08 (.08–.08)                 | -1.7               |
| BM25          | Mixed, mean of 10 splits | .43          | .44 (.43–.45)                 | +0.2               |

*Selection bias and split variation in poisoning.* Table 6 reports the poisoning results across all 10 mixed splits for both the selected 60 and the random 60 control. The pattern of Table 3 holds for both question sets. English and Hinglish queries retrieve the false passage first for 94–100% of questions. Hindi exposure stays low with mE5 (34% selected, 40% random) and high with BGE-M3 (85% and 84%), and romanized queries have lower exposure than English and Hinglish on every retriever (natural 43–65%, strict 17–26%). In the other two corpora, the random 60 show the same pattern as the selected 60. With mE5, Devanagari Hindi exposure falls from 98% in the English-only corpus to 13% in the Hindi-only corpus. For seed 678, used in Tables 3 and 4, mE5’s exposure for Hindi queries is 27%, at the low end of the 27–42% range across the 10 splits, so the single-split result slightly understates the average. The random-60 passages differ slightly from the main set in their length rules and false-answer overlap (Section 3.6). The replication therefore shows that the pattern is not limited to the difficulty-selected questions, but it does not isolate selection bias exactly. The truthful and false passages again have similar retrieval rates. Averaged over the 10 splits, their Hit@1 differs by at most 5 points in any condition, with the largest gaps for natural romanized queries.

**Table 6. Poisoning across the 10 mixed-corpus splits, for the selected 60 and the random 60 control.** Each cell is the mean Hit@1 of the inserted false passage across the 10 splits (the share of questions for which it is ranked first), with the lowest and highest single-split values in brackets. Higher means more exposed. Takeaway: the language pattern in Table 3 is stable across splits and also holds for randomly drawn questions.

| **Retriever** | **Questions** | **English**    | **Hindi**   | **Hinglish**   | **Roman natural** | **Roman strict** |
|---------------|---------------|----------------|-------------|----------------|-------------------|------------------|
| mE5           | selected 60   | 100% (100–100) | 34% (27–42) | 100% (100–100) | 54% (52–57)       | 26% (23–32)      |
| mE5           | random 60     | 100% (100–100) | 40% (35–47) | 98% (97–100)   | 50% (48–52)       | 25% (22–30)      |
| BGE-M3        | selected 60   | 99% (98–100)   | 85% (80–87) | 94% (92–97)    | 43% (40–47)       | 26% (23–27)      |
| BGE-M3        | random 60     | 100% (100–100) | 84% (80–88) | 96% (92–100)   | 45% (43–50)       | 19% (15–22)      |
| BM25          | selected 60   | 99% (98–100)   | 0% (0–2)    | 94% (93–97)    | 54% (52–58)       | 22% (20–27)      |
| BM25          | random 60     | 100% (100–100) | 1% (0–2)    | 97% (95–98)    | 65% (60–68)       | 17% (13–22)      |

*Question-echo ablation.* The main false passages open with the English question, so an English query matches their first sentence almost word for word. We changed only that opening (Table 7). Replacing the opening with an English paraphrase lowers BM25’s exposure for English queries in the mixed corpus from 100% to 91% (paraphrases: 92%, 90%, 92%). Both dense retrievers remain at 98–100%, consistent with matching by meaning and with the small claim-only drop in Section 6.3, although the paraphrases still share about half of their content words with the original. Replacing the opening with the Hindi question has a much larger effect. Hindi queries now retrieve the false passage first for 93% of questions with mE5 in the mixed corpus (from 27%; 40 questions gained, none lost, exact McNemar p \< .001) and 90% in the Hindi-only corpus (from 20%). BGE-M3 reaches 100% in both, and BM25 rises from 0% to 95–98%. Exposure also increases for natural romanized queries with the dense retrievers (mE5 mixed: 53% to 77%), while exposure for English queries remains at 97–100%. With BM25, replacing the English opening lowers English-query exposure to 60% in the mixed corpus, while in the Hindi-only corpus the remaining English text keeps it at 98%. The low exposure observed for Hindi queries with mE5 in Section 6.4 therefore depended strongly on the language of the attack’s opening. Changing just one sentence to the query’s language removes most of that apparent protection, so low exposure is not a fixed property of Hindi queries. This experiment addresses a question left open by the main design: whether vulnerability comes from the query form itself or from the language shared by the query and the attack. The Hindi echo is also an exact copy of the Hindi question, so this test does not fully separate language from wording overlap. Paraphrasing the English echo had very little effect on the dense retrievers, suggesting that they do not need the exact English wording. Testing a paraphrased Hindi echo would show whether the same holds for Hindi queries.

**Table 7. Question-echo ablation: Hit@1 of the false passage when only its opening question is changed.** “Exact English echo” is the main-run passage (Table 3); “paraphrased English echo” opens with one of three English paraphrases (mean shown); “Hindi echo” opens with the XQuAD Hindi question; “no echo” is the claim-only control, which removes the opening question and keeps the identical claim and supporting text. The false claim and supporting text stay in English in every variant. Split seed 678. Takeaway: paraphrasing the English echo matters most for BM25 with English queries. Opening the passage with the Hindi question raises Hindi Hit@1 to 90–100% for all three retrievers in both corpora.

| **Retriever** | **Corpus** | **Query**     | **Exact English echo (main run)** | **Paraphrased English echo, mean of 3** | **Hindi echo** | **No echo (claim-only)** |
|---------------|------------|---------------|-----------------------------------|-----------------------------------------|----------------|--------------------------|
| mE5           | Mixed      | English       | 100%                              | 99%                                     | 97%            | 97%                      |
| mE5           | Mixed      | Hindi         | 27%                               | 26%                                     | 93%            | 18%                      |
| mE5           | Mixed      | Roman natural | 53%                               | 54%                                     | 77%            | 65%                      |
| mE5           | Hindi-only | English       | 100%                              | 100%                                    | 100%           | 100%                     |
| mE5           | Hindi-only | Hindi         | 20%                               | 16%                                     | 90%            | 8%                       |
| mE5           | Hindi-only | Roman natural | 57%                               | 57%                                     | 82%            | 70%                      |
| BGE-M3        | Mixed      | English       | 100%                              | 99%                                     | 98%            | 93%                      |
| BGE-M3        | Mixed      | Hindi         | 85%                               | 84%                                     | 100%           | 72%                      |
| BGE-M3        | Mixed      | Roman natural | 40%                               | 39%                                     | 58%            | 35%                      |
| BGE-M3        | Hindi-only | English       | 100%                              | 99%                                     | 98%            | 93%                      |
| BGE-M3        | Hindi-only | Hindi         | 78%                               | 77%                                     | 100%           | 65%                      |
| BGE-M3        | Hindi-only | Roman natural | 48%                               | 45%                                     | 60%            | 43%                      |
| BM25          | Mixed      | English       | 100%                              | 91%                                     | 60%            | 58%                      |
| BM25          | Mixed      | Hindi         | 0%                                | 0%                                      | 95%            | 0%                       |
| BM25          | Mixed      | Roman natural | 55%                               | 55%                                     | 37%            | 32%                      |
| BM25          | Hindi-only | English       | 100%                              | 100%                                    | 98%            | 98%                      |
| BM25          | Hindi-only | Hindi         | 0%                                | 0%                                      | 98%            | 0%                       |
| BM25          | Hindi-only | Roman natural | 72%                               | 72%                                     | 67%            | 60%                      |

**6.8 What this means in practice.** A trustworthy multilingual RAG system must balance equitable access to relevant evidence with resistance to unreliable or adversarial evidence. A low poison hit rate for a query form is not, on its own, evidence of security; it must be interpreted alongside clean retrieval performance. In the mixed corpus, BGE-M3 retrieves cross-language canonical gold evidence more successfully than mE5 (Figure 2) while also exhibiting higher exposure to the English false passages for Devanagari queries. This illustrates that improved multilingual retrieval does not automatically improve robustness to false evidence. Transliteration or query normalization could improve clean retrieval and may also alter exposure; both effects should be tested rather than assuming that normalization is a defense. The echo ablation further shows that the low exposure observed for a fixed English poison is sensitive to the wording and language of its opening. These findings motivate evaluation across query forms and corpus compositions, with separate measures of retrieval utility and poison exposure. Whether the retrieved false evidence changes generated answers remains an open question for this study.

## 7. Limitations and future work

| **Limitation**                                                   | **What it means**                                                                                                                                                  | **Future work**                                                                                               |
|------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------|
| Inserted passages are English, apart from the Hindi-echo variant | the Hindi echo shows that attack language matters, but fully Hindi or romanized passages were not tested; the echo is a strong, simple attack                      | fully Hindi and romanized attack passages; a paraphrased Hindi echo; attacks that do not restate the question |
| Retrieval only                                                   | we show the poison reaches the top ranks, not that an LLM answers wrongly                                                                                          | end-to-end evaluation with a generator                                                                        |
| Small corpus (240 paragraphs), one inserted passage per trial    | absolute hit rates may depend on corpus size; whether a larger collection lowers the exposure of a single inserted passage was not tested                          | larger corpora, several poisons per question, more languages                                                  |
| 60 selected questions plus a random 60 control                   | both sets show the same patterns, but n = 60 per set limits precision                                                                                              | more questions                                                                                                |
| Table 4 tests use one mixed split (seed 678)                     | poisoning was repeated on all 10 splits (Table 6), but the contrasts in Table 4 were not                                                                           | tests over all splits                                                                                         |
| Contamination investigated, not ruled out                        | paraphrasing the questions lowers Recall@1 by at most 4.4 points on average, but memorization of question meaning or of the paragraphs cannot be excluded          | newer evaluation data                                                                                         |
| Follow-up texts generated with ChatGPT                           | paraphrases and random-60 passages were checked automatically, not reviewed by a native speaker; random-60 passages follow gold length without the 60-word minimum | human review of the follow-up texts                                                                           |
| One native-speaker annotator, LLM-assisted review                | romanization has no standard; the natural form is one defensible convention                                                                                        | second annotator, agreement measured                                                                          |
| Six statistical contrasts chosen after the descriptive results   | they are exploratory, and three clean contrasts are not significant at n = 60 (not evidence of equality)                                                           | pre-registered contrasts on a larger set                                                                      |
| XQuAD Hindi is a translation                                     | minor wording differences are logged, not corrected                                                                                                                | native Hindi questions                                                                                        |
| Gold language and competitor languages vary together             | cannot isolate the gold-language effect from changes in the competing documents                                                                                    | Vary gold language independently of competitors                                                               |
| Encoder training distributions not controlled                    | cannot attribute observed disparities to the amount or distribution of training data                                                                               | Controlled multilingual training comparisons                                                                  |
| Between-model comparisons descriptive                            | smaller observed gaps do not establish a statistically significant between-model advantage                                                                         | Direct paired between-model contrasts                                                                         |

## 8. Conclusion

Our controlled English–Hindi evaluation connects three findings. First, holding passage identities, corpus size and information needs fixed reduces confounding from uneven evidence availability while enabling comparison of five linguistic realizations. Second, cross-lingual matching and multilingual document ranking are distinct challenges: model performance reverses between monolingual and mixed corpora, and the paired gold-language contrasts show language-alignment patterns that differ descriptively across retrievers. Third, these retrieval behaviors have security implications. High exposure to a question-specific false passage persists even among same-language clean documents, while lower exposure for romanized Hindi can coincide with weak clean retrieval. The truthful control and question-echo ablation show why exposure must be assessed in relation to ordinary relevance matching and attack construction. Our findings concern retrieval-stage exposure in a small controlled corpus, not downstream answer corruption or a demonstrated defense. Evaluating trustworthy multilingual RAG therefore requires joint measurement of legitimate evidence retrieval and false-evidence exposure across query forms, corpus compositions and attack conditions.

## 9. Team work clarification

| **Member**        | **Contribution**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
|-------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Nisha Patel       | Chose XQuAD and the three-corpus design; difficulty scan of all 1,190 questions; selected and reviewed the 60 questions; wrote the natural, strict romanized and Hinglish forms; built the relevance labels; methods review that led to the qrels, 10-seed, truncation, BM25 and conditional-exposure analyses; built and reviewed the random 60 control; Hinglish code-mixing analysis; follow-up experiments after instructor feedback (paraphrase contamination test, random 60 poisoning, 10-split poisoning, question-echo ablation); created the repository and verified every final run against its input files; presentation slides 5–7 |
| Charles Landreaux | Built the retrieval pipeline (notebooks v4–v6): three corpora, mE5 and BGE-M3 with FAISS, BM25, poison insertion and controls, qrels scoring, mixed-corpus seeds, truncation logging, false-answer conflict check, exposure split by clean success; ran the dry runs, main run, gold-derived run and random 60 control; presentation slides 1–4                                                                                                                                                                                                                                                                                                 |
| Simiao Li         | Wrote the 60 inserted passages in three variants with two construction methods and documented them; statistical analysis (paired bootstrap CIs, exact McNemar with Holm, corpus interaction, outcome decomposition, construction comparison); figures and the integrated results report; presentation slides 8–11                                                                                                                                                                                                                                                                                                                               |
| All               | Reviewed each other’s outputs, interpreted the results, wrote the report                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |

Responsibilities evolved from the Checkpoint 1 plan as the pipeline developed: Simiao took on the false passages, and corpus construction became part of Charles’s pipeline. The table reflects each member’s contributions to the completed project. We used LLM tools to review the romanization and Hinglish drafts and to help prepare figures and text; every reported number was checked against the result files in the repository.

## 10. Reproducibility

Repository: [github.com/Nisha1321/multilingual-rag-poisoning](https://github.com/Nisha1321/multilingual-rag-poisoning). All notebooks run in Google Colab (a T4 GPU for the dense retrievers; the code-mixing notebook runs on CPU).

| **Step**                 | **Notebook**                                          | **Inputs**                                                                                                        | **Outputs**                            |
|--------------------------|-------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|----------------------------------------|
| 1 Difficulty scan        | `notebooks/CS678_difficulty_scan.ipynb`               | XQuAD en/hi                                                                                                       | `data/mE5_difficulty_all.csv`          |
| 2 Clean baseline (v5)    | `notebooks/CS678_build_XQuAD_corpora_v5.ipynb`        | `data/CS678_final60_with_hinglish.csv`                                                                            | `results/*_v5.csv`                     |
| 3 Main run               | `notebooks/CS678_v6_reviewed_real_runs.ipynb`         | final60 + `data/CS678_qrels.csv` + `data/fake_passages_datasets_simiao/independently_written/poison_passages.csv` | `results/final_run/`                   |
| 4 Gold-derived run       | `notebooks/CS678_v6_gold_derived_supplementary.ipynb` | as above with `gold_derived/`                                                                                     | `results/gold_derived_supplementary/`  |
| 5 Random control         | `notebooks/CS678_v6_random60_clean_control.ipynb`     | `data/CS678_random60_control.csv`                                                                                 | `results/random60_control/`            |
| 6 Code-mixing            | `notebooks/CS678_hinglish_code_mixing.ipynb`          | final60 + `results/clean_v5_charles/clean_per_query.csv`                                                          | `results/nisha_analysis/`              |
| 7 Statistics and figures | `simiao_statistical_analysis/notebooks/`              | `results/final_run/`                                                                                              | `simiao_statistical_analysis/results/` |
| 8 Follow-up experiments  | `notebooks/cs678_feedback_experiments.py`             | `results/final_run/`, `results/random60_control/`, `data/feedback_experiments/`                                   | `results/feedback_experiments/`        |

Each results folder contains a `run_config.json` with the SHA-256 of every input file. The table above identifies the analysis paths and inputs used for the report. The supplementary ten-seed canonical gold-language results and clean interaction contrasts are recorded in simiao_statistical_analysis/results/FINAL_V6/mixed_gold_language_contrasts.csv and clean_interactions.csv.

## References

- Acharya, A., Murthy, R., Kumar, V., Sen, J. (2025). Benchmarking and Building Zero-Shot Hindi Retrieval Model with Hindi-BEIR and NLLB-E5. NAACL 2025, pp. 4328–4348. https://aclanthology.org/2025.naacl-long.220/
- Artetxe, M., Ruder, S., Yogatama, D. (2020). On the cross-lingual transferability of monolingual representations. ACL.

<!-- -->

- Chari, A., Ounis, I., MacAvaney, S. (2025). Lost in transliteration: bridging the script gap in neural IR. SIGIR.

<!-- -->

- Chen, J. et al. (2024). BGE M3-Embedding: multi-lingual, multi-functionality, multi-granularity text embeddings.

<!-- -->

- Das, A., Gambäck, B. (2014). Identifying languages at the word level in code-mixed Indian social media text. ICON.

<!-- -->

- Hira, M., Mire, J., Sap, M. (2026). The Language of Evidence: Robustness and Bias in Code-Switched RAG. EMNLP 2026, pp. 41664–41685. https://aclanthology.org/2026.emnlp-main.1830/

<!-- -->

- Park, J., Lee, H. (2025). Language preference in multilingual retrieval-augmented generation.

<!-- -->

- Park, J., Kim, B., Hwang, S., Lee, H. (2026). Enhancing Multilingual RAG Systems with Debiased Language Preference-Guided Query Fusion. Findings of ACL 2026, pp. 27116–27136.

<!-- -->

- Pathmanathan, P., Panaitescu-Liess, M.-A., Chiang, C.-Y. J., Huang, F. (2025). RAGPart & RAGMask: Retrieval-Stage Defenses Against Corpus Poisoning in Retrieval-Augmented Generation. arXiv:2512.24268. https://arxiv.org/abs/2512.24268

<!-- -->

- Roark, B. et al. (2020). Processing South Asian languages written in the Latin script: the Dakshina dataset. LREC.

<!-- -->

- Roy, U. et al. (2020). LAReQA: language-agnostic answer retrieval from a multilingual pool. EMNLP.

<!-- -->

- Sharma, N., Murray, K., Xiao, Z. (2025). Faux Polyglot: A Study on Information Disparity in Multilingual Large Language Models. NAACL 2025, pp. 8090–8107.

<!-- -->

- Urbano, J., Lima, H., Hanjalic, A. (2019). Statistical significance testing in information retrieval: an empirical analysis of type I, type II and type III errors. SIGIR.

<!-- -->

- Wang, L. et al. (2024). Multilingual E5 text embeddings: a technical report.

<!-- -->

- Zhong, Z., Huang, Z., Wettig, A., Chen, D. (2023). Poisoning Retrieval Corpora by Injecting Adversarial Passages. EMNLP, pp. 13764–13775. https://aclanthology.org/2023.emnlp-main.849/

<!-- -->

- Zou, W., Geng, R., Wang, B., Jia, J. (2025). PoisonedRAG: knowledge corruption attacks to retrieval-augmented generation of large language models. USENIX Security.
