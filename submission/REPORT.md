# A1: Name That LLM

**Roll number / Kaggle team:** 24bcs10020 · **Kaggle user:** anisha1506
**Task:** given one paragraph, predict which of 18 LLMs wrote it. **Metric:** balanced accuracy (mean per-model recall). Random guessing scores 1/18 ≈ 0.056.

Every number below comes from my notebooks or my Kaggle submissions:
- **NB1** `name-that-llm-tfidf-logreg` (version 3): the TF-IDF experiments E1–E7 and their analysis.
- **NB2** `name-that-llm-deberta-tfidf-blend` (version 5, my best leaderboard score, = `notebook.ipynb`): DeBERTa, the blend and the one-model-per-prompt step. One row of the submissions table quotes NB2 version 4, which is the version behind that submission; its log is in the GitHub repo under `results/`.
- **NB3** `name-that-llm-tfidf-assign` (version 1): E7 + one-model-per-prompt without DeBERTa (submission 4).
- NB2 **version 6** (submission 5) changed only DeBERTa's training (learning rate 2e-5, 6 epochs, retry with a new seed if a run fails to learn). Its log is in `results/`.

## 1. Data and validation

- `train.csv` has 2,699 passages answering 150 prompts. Each prompt was answered by all 18 models, giving about 150 passages per model. The hidden test set has about 4,000 passages, and **its prompts never appear in train**.
- So I validate with **5-fold `GroupKFold` grouped on `prompt_id`**, which holds out whole prompts. A random split would put answers to the same prompt in both train and validation, letting the model match topic words instead of style and overstating the score. All experiments use the same 5 folds.
- The local CV score was a good guide to the leaderboard: NB1's best model scored 0.3500 CV and 0.333 on the public leaderboard (see the submissions table).

## 2. Approach

**Model A: sparse style model (NB1).** TF-IDF over word 1–2-grams and character n-grams, fed to multinomial logistic regression. Two changes mattered:
1. **Keeping case and punctuation.** In the "cased" variants the word tokenizer keeps each punctuation mark as its own token, and the character n-grams run on the raw cased text. Labs differ in punctuation habits, like em dashes, semicolons and curly quotes (see §4), and lowercasing with `char_wb` throws part of that away.
2. **23 hand-made style statistics,** standardised and appended to the TF-IDF matrix. They cover length, words per sentence, em/en dash rate, semicolon, colon and comma rate, quote styles, markdown marks, upper-case and digit ratios, and type-token ratio.

**Model B: fine-tuned DeBERTa-v3-base (NB2).** An 18-way classification head on `deberta-v3-base`, loaded offline as a Kaggle Model. Settings: max length 384 (no passage is longer than 316 tokens, so nothing is cut), batch 16, learning rate 3e-5 with a cosine schedule and 10% warmup, 5 epochs, fp16 on a T4.

**Blend.** `p = w·p_DeBERTa + (1−w)·p_TF-IDF`, with w chosen on out-of-fold probabilities from 0, 0.1, … 1.

**One model per prompt (post-processing).** In train, every prompt was answered exactly once by each of the 18 models, so passages that answer the same prompt should get different labels. Test prompt IDs aren't given, so I recover them:
1. **Group passages by topic:** TF-IDF on lowercase content words (English stop words removed, so style doesn't drive the grouping), cosine distance, average-linkage clustering with distance threshold 0.92. This uses no labels.
2. **Assign labels inside each group with the Hungarian algorithm** (`scipy.optimize.linear_sum_assignment` on −log p), so each model is used at most once per group. A group larger than 18 lets each model be used ⌈n/18⌉ times.

The threshold was chosen in a quick check on train out-of-fold TF-IDF probabilities. NB2 reports how well the resulting groups match the true prompts.

## 3. Experiments

5-fold grouped CV, balanced accuracy. Each row changes one thing from an earlier row.

| ID | Change | CV bal. acc | Fold std |
|----|--------|-----------:|---------:|
| E1 | word 1–2-gram TF-IDF, lowercase, LR (C=10) | 0.2734 | 0.0119 |
| E2 | char_wb 2–5-gram, lowercase | 0.3067 | 0.0207 |
| E3 | E1 + E2 features together | 0.3163 | 0.0168 |
| E4 | E3 + 23 style statistics | 0.3456 | 0.0134 |
| E5 | cased word + punctuation tokens, cased char 1–5 (no style stats) | 0.3526 | 0.0147 |
| E6 | E5 + style statistics | 0.3460 | 0.0134 |
| E7 | E6 with C=30 (weaker regularisation) | 0.3500 | 0.0145 |
| D1 | DeBERTa-v3-base alone (NB2 v5) | 0.2041 | – |
| B1 | Blend of E7 + D1, w = 0.6 (NB2 v5) | 0.3660 | – |
| P1 | E7 + one-model-per-prompt, topic groups (NB2 v5) | 0.4356 | – |
| **P2** | **B1 + one-model-per-prompt, topic groups (NB2 v5, submitted)** | **0.4412** | – |
| P* | B1 + one-model-per-prompt using the *true* `prompt_id` (upper bound) | 0.4534 | – |

In NB2 v5, E7 refit on the same folds scores 0.3515. DeBERTa fold scores were 0.2296, 0.2444, **0.0556**, 0.2593 and 0.2315. The blend weight scan (out-of-fold) gave w = 0.0: 0.3515 · 0.2: 0.3571 · 0.4: 0.3630 · **0.6: 0.3660** · 0.8: 0.3404 · 1.0: 0.2041. The topic grouping found 163 groups for the 150 true prompts, with an adjusted Rand index of 0.921 against `prompt_id` and a largest group of 36.

**Kaggle submissions**

| # | What | Notebook | CV | Public LB |
|---|------|----------|---:|----------:|
| 1 | E7 alone | NB1 v1 | 0.3500 | 0.333 |
| 2 | E7 + DeBERTa blend, w = 0.6 | NB2 v4 | 0.3678 | 0.353 |
| 3 | Blend + one-model-per-prompt (P2) | NB2 v5 | 0.4412 | **0.360** |
| 4 | E7 + one-model-per-prompt, no DeBERTa (P1) | NB3 v1 | 0.4367 | 0.330 |
| 5 | Stabilised-DeBERTa blend + one-model-per-prompt | NB2 v6 | 0.4697* | 0.340 |

\* NB2 v6's CV for blend + assignment at its chosen w = 0.5. In v6 no DeBERTa fold failed, DeBERTa alone rose to 0.2586 and the blend to 0.3697.

## 4. Findings

1. **Style beats topic.** Because test prompts are unseen, topic words don't help. Character n-grams (E2, 0.307) beat word n-grams (E1, 0.273), and the largest single gain came from style signals: +0.029 from the style statistics (E3→E4) and +0.036 from keeping case and punctuation (E3→E5).
2. **The style statistics overlap with the cased n-grams.** Once case and punctuation are kept (E5), adding the statistics (E6) gives nothing at C=10, because cased character n-grams already capture dash and quote habits. The gaps between E5, E6 and E7 (≤0.007) are smaller than the fold standard deviation (~0.014), so I treat them as a tie.
3. **Punctuation fingerprints are visible in the raw statistics** (NB1, per 1,000 characters). Gemini models almost never use em dashes (0.00–0.01), while Claude and GLM models use 1.3–2.4. Only GPT and Kimi models use curly double quotes (0.12–0.27); the others are at 0.00–0.04. Kimi-k3 has the highest semicolon rate (1.29).
4. **One-model-per-prompt helped a lot in CV but not on the leaderboard.** In CV it raised the blend from 0.3660 to 0.4412 (+0.075), and topic grouping recovered almost all of the true-prompt upper bound (0.4534). On the public leaderboard it changed almost nothing: blend 0.353 → 0.360 (submissions 2 → 3), and TF-IDF 0.333 → 0.330 (submissions 1 → 4). The likely reason is that the hidden test doesn't have train's "each model answers each prompt once" structure. The competition says per-model counts in the test are unequal and the mix differs between public and private sets, so test prompt groups are probably incomplete or uneven. Lesson: a post-processing trick that relies on dataset structure has to be checked against the test-set description, not only CV.
5. **DeBERTa helps, but the leaderboard is noisy.** Adding it gave +0.020 on the leaderboard (0.333 → 0.353, submissions 1 → 2). But the stabilised v6 DeBERTa, better in CV (P2 0.4697 vs 0.4412), scored lower on the leaderboard (0.340 vs 0.360, submissions 5 vs 3). With a public test mix that differs from train and from the private set, CV differences of about 0.03 don't reliably order leaderboard scores. My best public score stays submission 3.
6. **But DeBERTa is weak and unstable here.** In NB2 v5 one fold never learned: its training loss stayed at 2.89 ≈ ln 18 for all 5 epochs, and that fold scored 0.0556, which is chance level. In the other folds the loss was still falling at the end (2.82 → 1.91 in fold 0), so the model was undertrained. NB2 v4, with the same settings, had no failed fold and scored 0.2712 alone. The blend still adds +0.015 over TF-IDF (0.3515 → 0.3660) because DeBERTa's errors differ from TF-IDF's. But the failure shows fp16 fine-tuning on about 2,160 passages is fragile.
7. **Longer passages are easier.** For the blend, balanced accuracy is 0.3039 on passages of 80 words or fewer and 0.4205 on passages over 180 words, because short paragraphs contain fewer style cues.

## 5. Error analysis (blend B1, out-of-fold, NB2 v5, before the assignment step)

- **Most mistakes are between sibling models from the same lab.** Lab-level balanced accuracy (6 labs) is 0.594, against 0.366 at model level, and 51% of all errors keep the correct lab. Identifying the lab is much easier than the exact version.
- **Most frequent confusions** (true → predicted, out of about 150): gemini-3.8-flash → gemini-3.7-flash 44 · gemini-3.7-flash → gemini-3.8-flash 42 · gpt-5.6-sol → qwen3.8-max 39 · claude-opus-4-8 → claude-opus-4-6 38 · claude-sonnet-5 → claude-opus-4-6 34 · glm-5.3 → claude-opus-5 33.
- **Gemini Flash versions** (3.6, 3.7, 3.8) mostly confuse each other. They share the same punctuation profile (no em dashes, few colons), so the features have little to separate them. One-model-per-prompt was meant to fix exactly this (only one passage per prompt group can be gemini-3.7-flash), but see Finding 4.
- **GLM ↔ Claude.** GLM-5.3 is often predicted as Claude Opus 5. In NB1's statistics both have high em-dash rates (2.36 and 1.97) and similar colon rates (1.17 and 1.29), so GLM's style looks Claude-like to these features.
- **"Magnet" classes.** claude-opus-4-6 (recall 0.627, precision 0.331) and qwen3.8-max (recall 0.580, precision 0.344) attract many wrong predictions. Without the assignment step the model over-predicts them.
- **Weakest classes** (per-class recall): claude-fable-5 0.087, gpt-5.6-sol 0.113, glm-5.3 0.140, glm-5.3-flash 0.187. **Strongest:** gemini-3.1-pro-preview 0.773, claude-opus-4-6 0.627, gpt-6-astra 0.620, claude-opus-5 0.613.

## 6. Limitations and next steps

- **DeBERTa:** v6's lower learning rate and retry guard removed the failed runs. Next: train longer, average several seeds, and pick between versions using CV folds that copy the test's uneven structure, since CV and the public leaderboard disagreed (submissions 3 vs 5).
- **Validate structure tricks properly:** build CV folds that copy the test description (unequal, incomplete prompt groups) before trusting a post-processing gain.
- **Per-lab two-stage model:** predict the lab first (balanced accuracy 0.594), then a dedicated classifier per lab for sibling differences.
- The top of the public leaderboard (about 0.84) uses fine-tuned billion-parameter LLMs. That's out of scope for this CPU/T4 budget. No code from public notebooks was used.
