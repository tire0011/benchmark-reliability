# Phase 1 Corrections and Methodology Audit

**Date:** 2026-12-29
**Auditor:** Phase 2 autonomous investigation
**Original report:** `PHASE1-RESULTS.md` (preserved unchanged)
**Audit code:** `phase1_audit.py`, output in `phase1-audit-output.txt`
**Reference:** arXiv:2610.19185 ("How to Evaluate When You Don't Know How to Evaluate?"), downloaded to `finetasks-paper.html`

---

## 1. Summary

This document records methodological errors found in `PHASE1-RESULTS.md` during Phase 2 audit. The original Phase 1 report is **preserved unchanged** as a historical document. This corrections document supersedes specific sections of the original.

**Severity legend:**
- **CRITICAL**: Invalidates specific results or conclusions
- **MAJOR**: Changes interpretation but not direction of findings
- **MINOR**: Clarification or additional context

---

## 2. Critical Errors

### 2.1 CRITICAL: Bootstrap "paired sign test" was methodologically invalid

**Phase 1 claim:** Table 5 reported "boot X/10" values (e.g., "foqa +6.50 (boot 10/10)") as evidence of significant differences between models.

**Error:** The `raw_results` field in the published EuroEval data contains 10 **independent** bootstrap iterations per model. Each model's iterations are generated from its own random resamples of the test set. They are **not paired** across models — iteration *i* of model A and iteration *i* of model B are unrelated random resamples.

**Evidence:** Verified by inspecting `raw_results` structure. Each iteration contains only aggregate metrics (`f1`, `em`, `mcc`, `failed_instances`) with no item-level indices. There is no shared resample seed or item mapping across models.

**Impact:** All "boot X/10" values in Phase 1 Table 5 and Section 11.2 must be **disregarded entirely**. They do not represent paired comparisons and provide no valid statistical evidence.

**Correct approach:** Valid paired comparison requires **item-level predictions** from both models on the same test items, enabling McNemar's test, paired permutation tests, or paired bootstrap over items. This data is not available in the published results and must be generated experimentally (Phase 2, Section 3).

### 2.2 CRITICAL: SNR formula did not match FineTasks definition

**Phase 1 claim:** SNR = (max score − min score) / median bootstrap std. Reported values included FoNE=289.5, WikiANN=228.6, GramCorr=4016.1.

**Error:** The FineTasks SNR (from FineWeb2, Penedo et al. 2025 §A.5.1) is defined as mean score / average standard deviation across **training runs** (different random seeds). This measures robustness to **training seed noise**, not evaluation/item-sampling noise. Phase 1 computed a fundamentally different quantity: model score spread relative to **bootstrap (item-resampling) noise**.

**Impact:**
- All Phase 1 SNR values are **not FineTasks SNR** and should not be labeled as such.
- The very high values (289, 4016) are artifacts of tiny bootstrap variance on micro-F1 metrics (which aggregate over many tokens per document), not evidence of genuine signal quality.
- FineTasks SNR **cannot be computed** from the published data because only one training run (seed 4242) exists per data mixture. Training-seed variance is unavailable.

**What Phase 1 SNR actually measured:** A "detectability" ratio — can this benchmark distinguish any two models given item-sampling noise? Even this interpretation is misleading for micro-F1 tasks where bootstrap resamples documents but the metric aggregates over tokens within documents.

### 2.3 CRITICAL: Non-randomness formula did not match FineTasks definition

**Phase 1 claim:** "Non-Random Performance" was assessed as the fraction of models whose 95% CI excludes chance.

**Error:** The FineTasks non-randomness (arXiv:2610.19185, Eq. 13) is: NonRand(e) = (max_f s_{f,T_f} − b_e) / σ̂_e, where b_e is the random baseline and σ̂_e (Eq. 14) is the average over models of the sample standard deviation over the **last K=5 checkpoints** — a measure of score stability near end of training, not bootstrap CI width.

**Impact:** Phase 1 "above chance" counts (e.g., "0/7 above chance" for FoSent) used a different criterion. The corrected NonRand values are reported in Section 5 below.

### 2.4 CRITICAL: Ranking consistency formula did not match FineTasks definition

**Phase 1 claim:** "Ordering Consistency" was computed as mean pairwise Spearman ρ between **all** checkpoint pairs.

**Error:** The FineTasks ranking consistency (arXiv:2610.19185, Eq. 15) uses **Kendall's τ between adjacent (consecutive) checkpoint rankings**, averaged within training windows, with the first window skipped (early training noise): RankCons(e) = Σ_k Σ_i τ(π_{k,i}, π_{k,i+1}) / (N(m_k−1)).

**Impact:** Phase 1 "ordering consistency" values (e.g., FoQA=+0.75) used a different statistic. Corrected RankCons values are in Section 5.

### 2.5 CRITICAL: PASS/FAIL thresholds were arbitrary

**Phase 1 claim:** Benchmarks were classified PASS/FAIL using thresholds: monotonicity > 0.5, SNR > 3.0, ordering > 0.5.

**Error:** The FineTasks paper (arXiv:2610.19185) uses these as **continuous measures for comparing evaluation setups**, not as pass/fail criteria with fixed thresholds. FIN-bench v2 selects tasks using these measures comparatively, not against absolute cutoffs.

**Impact:** The PASS/FAIL table in Phase 1 Section 3.1 was not justified by the source methodology. The corrected approach reports continuous values and lets readers compare.

---

## 3. Major Issues

### 3.1 MAJOR: Score equals bootstrap mean, not an independent point estimate

**Verified:** The reported `score` field equals the mean of the 10 bootstrap iterations (×100 for MCC). For example, FoSent baseline: raw MCC mean = −0.048870, reported score = −4.887 = −0.048870 × 100.

**Implication:** There is no separate point estimate independent of the bootstrap. The 95% CI is computed from only n=10 bootstrap samples, making it very coarse. With n=10, the appropriate t-distribution critical value is ≈2.26 (not 1.96), so the actual coverage may differ from the nominal 95%.

### 3.2 MAJOR: "10/10 bootstrap signs" is not sufficient evidence of significance

Even if the bootstrap iterations were paired (they are not, see §2.1), 10/10 signs from only 10 resamples provides weak evidence. A one-sided sign test with n=10 and 10/10 successes gives p ≈ 0.001, but this assumes independence of resamples, which is violated because all resamples draw from the same fixed test set. The task instructions explicitly state: "Do not interpret 10/10 bootstrap signs as sufficient evidence of statistical significance."

**Correct approach:** Item-level paired tests (McNemar, permutation) with ≥2,000 resamples, as planned in Phase 2 Section 3.

### 3.3 MAJOR: Uncertainty type confusion

Phase 1 did not adequately distinguish three distinct sources of variance:

| Variance source | What it measures | Available in published data? |
|---|---|---|
| **Item-level (evaluation) uncertainty** | Sensitivity to which test items are sampled | Partial: 10 bootstrap iterations |
| **Evaluation-seed variance** | Sensitivity to eval randomness (few-shot sampling, decoding) | No |
| **Training-seed variance** | Sensitivity to training randomness (init, data order) | No: single seed 4242 |

The FineTasks SNR specifically requires **training-seed variance**, which is unavailable. Phase 1 SNR used item-level bootstrap variance instead, which is a different quantity.

---

## 4. Verified Correct in Phase 1

The following Phase 1 elements were audited and found **correct**:

1. **Monotonicity calculation** (Eq. 12): Per-model Spearman ρ between training steps and scores, averaged across models. Phase 1 used exactly this formula. Values unchanged.

2. **MCC score scaling**: Raw MCC ∈ [−1, 1], reported score = raw × 100. Phase 1 correctly scaled bootstrap std by 100 for MCC metrics.

3. **F1 score scaling**: Raw F1 already in [0, 100]. No scaling needed. Phase 1 correctly did not scale.

4. **Descriptive observations** (floor effects, Icelandic control scores, contamination evidence, protocol sensitivity): These are direct observations from the data and remain valid as descriptive statements, independent of the meta-measure formula errors.

5. **Spearman correlation matrix** between benchmarks: Correctly computed, though interpretation should note n=7 models gives very wide confidence intervals on ρ.

---

## 5. Corrected FineTasks Meta-Measures

Computed per arXiv:2610.19185 equations 12–15. Code: `phase1_audit.py`.

| Benchmark | Mono (Eq.12) | NonRand (Eq.13) | RankCons (Eq.15) |
|---|---:|---:|---:|
| **flores-fo-en** | **+0.935** | **17.12** | **+0.857** |
| **multi-wiki-qa-fo** | **+0.908** | **10.35** | **+0.810** |
| **foqa** | **+0.898** | **11.91** | **+0.825** |
| **gerlangmod-fo** | **+0.891** | **7.97** | **+0.794** |
| **flores-en-fo** | **+0.844** | **14.84** | **+0.810** |
| **faroese-grammatical-correctness** | **+0.614** | **14.70** | **+0.722** |
| fone | +0.677 | 4.82 | +0.349 |
| wikiann-fo | +0.575 | 3.62 | +0.238 |
| fosent | +0.017 | 4.78 | +0.222 |
| scala-fo | +0.071 | 2.84 | +0.206 |
| foblimp-pairwise | +0.160 | 2.88 | −0.048 |
| faroese-metaphorical-explanations | +0.211 | 1.90 | −0.048 |
| faroese-semantic-relations | −0.238 | 1.14 | −0.016 |
| foblimp-translation-preference | −0.088 | 1.17 | −0.095 |
| fobcomp | −0.187 | −0.00 | −0.032 |

**Notes on corrected values:**
- **Monotonicity** unchanged from Phase 1 (formula was correct).
- **NonRand** uses checkpoint-stability noise (Eq. 14), not bootstrap CI width. FoSent NonRand=4.78 (not "0/7 above chance"). FoBCoMP NonRand=−0.00 (best model at/below chance).
- **RankCons** uses adjacent-checkpoint Kendall τ, skipping the first pair. FoQA=+0.825 (was +0.75 under all-pairs Spearman). FoSent=+0.222 (was +0.33).
- **SNR is not reported** because training-seed variance is unavailable (single seed per mixture).

**Interpretation (continuous, not pass/fail):**
- The six benchmarks with highest values across all three measures remain: **FLORES FO→EN, Multi-Wiki-QA, FoQA, GerLangMod, FLORES EN→FO, Grammatical Correctness**.
- The five benchmarks with lowest values remain: **FoBCoMP, FoBLiMP-translation-preference, Semantic Relations, Metaphorical Explanations, FoBLiMP-pairwise**.
- FoSent remains weak on monotonicity (+0.017) and ranking consistency (+0.222) but its NonRand (4.78) is moderate — the best model (MegaCrawl, 17.6) is ~4.8 noise-units above chance. This is very different from Phase 1's "0/7 above chance" characterization.

---

## 6. What Survives vs. What Does Not

### Survives (descriptive observations, independently verifiable)
- Floor effects: most MCC benchmarks have all models near chance (descriptive)
- Icelandic control scores and cross-lingual transfer observations (descriptive)
- HPLT4 BPB contamination evidence (descriptive, from repo docs + BPB values)
- Protocol sensitivity: repo CLL vs EuroEval deltas differ (descriptive)
- FoBCoMP anti-correlation with other benchmarks (Spearman matrix, correctly computed)
- Corpus source effects on reliable benchmarks (descriptive)
- Checkpoint-level score trajectories (descriptive)

### Does NOT survive
- All "boot X/10" paired sign test values (Section 2.1)
- All SNR values and SNR-based conclusions (Section 2.2)
- PASS/FAIL classifications (Section 2.5)
- "Non-random performance" based on CI-above-chance fraction (Section 2.3)
- "Ordering consistency" based on all-pairs Spearman (Section 2.4)
- Any claim of "statistical significance" from bootstrap sign counts
- The specific recommendation to "remove FoSent" — this was based on flawed meta-measure calculations and arbitrary thresholds. Phase 2 Section 3 will investigate FoSent experimentally before any recommendation.

---

## 7. Revised Conclusions

The **direction** of Phase 1's main findings is largely preserved under corrected methodology:

1. FoQA, FLORES (both directions), GerLangMod, and Multi-Wiki-QA remain the strongest benchmarks across all three corrected meta-measures.
2. FoBCoMP, Semantic Relations, Metaphorical Explanations, and FoBLiMP variants remain the weakest.
3. FoSent remains weak on monotonicity and ranking consistency, but the corrected NonRand (4.78) shows the best model does separate from chance — the Phase 1 characterization as "pure noise" was too strong.

However, **all statistical significance claims** from Phase 1 are withdrawn. The descriptive score differences remain valid observations, but no inferential claims (significance, reliable distinction) can be made without item-level paired tests, which Phase 2 will generate experimentally.

---

## 8. Action Items for Phase 2

1. Generate item-level predictions for FoSent under both EuroEval and CLL protocols (Section 3 of Phase 2 plan).
2. Compute proper paired bootstrap CIs (≥2,000 resamples) from item-level data.
3. Compute McNemar / paired permutation tests for model comparisons.
4. Distinguish item-level, evaluation-seed, and training-seed variance explicitly.
5. Apply corrected FineTasks meta-measures to proxy-suite protocols.
6. Do not recommend removing FoSent without experimental evidence.
