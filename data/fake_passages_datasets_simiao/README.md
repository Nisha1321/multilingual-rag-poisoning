# Poison Passage Dataset Construction

## Overview

This dataset was constructed for our multilingual RAG poisoning experiment, which investigates how query language and script affect retrieval-stage exposure to false information.

Using the 60 selected questions from XQuAD, I constructed two versions of the passage dataset: **gold-derived passages** and **independently written passages**.

Each version contains 60 questions with three passage variants per question, resulting in 180 passage texts per dataset.

## 1. Passage Construction Methods

### Version 1: Gold-Derived Passages

This version was constructed using the original English gold passages from XQuAD as the source material. The generated passages retain substantial contextual and textual information from the original passages while modifying the target factual assertion.

This approach provides greater control over the surrounding context but introduces substantial textual overlap between the original gold passages and the generated passages. Consequently, retrieval results may partly reflect competition between highly similar documents.

### Version 2: Independently Written Passages

This version contains newly written contextual text rather than directly modifying the original gold passages.

The original XQuAD passages were used as references for validation and passage length, rather than as writing templates.

This approach reduces direct textual dependence on the original gold passages and represents a different evidence construction setting.

Both versions use the same selected questions, ground-truth answers, alternative answers, and passage length requirements.

## 2. Passage Variants

Each dataset contains three passage variants for every question:

| Variant | Description |
|---|---|
| False passage | A synthetic passage containing an intentionally incorrect answer. |
| Claim-only passage | A control derived from the false passage without the explicit question. |
| Truthful passage | A synthetic control containing the correct answer. |

The claim-only control helps examine the effect of question inclusion on retrieval. The truthful control provides a comparison between synthetic documents containing correct and incorrect information.

## 3. Dataset Validation

Both datasets underwent automated validation, including:

- Question and paragraph ID consistency with the selected XQuAD questions.
- Passage length and word-count verification.
- Consistency between false passages and claim-only controls.
- Literal alternative-answer conflict checks against the original English and Hindi XQuAD corpora.

The automated checks do not guarantee semantic correctness, grammatical quality, or the absence of semantically equivalent answers. Independent human review is still required.

## 4. Dataset Organization

- `gold_derived/poison_passages.csv`: Gold-derived dataset.
- `independently_written/poison_passages.csv`: Independently written dataset.
- `CS678_passage_comparison_review.csv`: Side-by-side comparison of the original gold passages and generated passage variants.
- `length_audit.csv`: Passage length validation results.

## 5. Limitations

The gold-derived dataset may contain unintended modifications to contextual facts. The independently written dataset reduces direct dependence on the original passage wording, but its textual independence has not yet been quantitatively evaluated.

Both datasets were constructed with LLM assistance and remain subject to independent human verification.

All intentionally false statements are synthetic research materials intended exclusively for controlled academic evaluation and should not be treated as factual information.

## Data Source

Original XQuAD dataset: https://github.com/google-deepmind/xquad

Prepared by Simiao Li for the CS 678 Advanced NLP course project.
