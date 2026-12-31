# Phase 2 Conclusion Corrections (Phase 3 Audit)

## Correction 1: "Icelandic provides zero benefit on SIB-200" → Absence of evidence, not evidence of equivalence

**Phase 2 claim:** "EN vs ISL is completely non-significant (p=1.0, delta=+0.49pp) — Icelandic training provides zero benefit over English baseline on SIB-200."

**Correction:** The McNemar test p=1.0 and bootstrap CI [−0.98, +2.45] mean we **fail to reject the null hypothesis** of no difference. This is **absence of evidence**, not **evidence of absence**. The 95% CI includes differences from −0.98pp to +2.45pp, so a small positive or negative effect cannot be ruled out. With n=204 items and ~12% baseline accuracy, the study is underpowered to detect small differences (<3pp).

**Correct statement:** "No statistically significant difference was detected between EN and ISL on SIB-200 (McNemar p=1.0, 95% CI [−0.98, +2.45]pp). The study is underpowered to detect differences smaller than ~3pp. This does not establish equivalence."

**What would establish equivalence:** A TOST (two one-sided tests) equivalence test with a pre-specified equivalence margin (e.g., ±2pp), or a larger sample size.

---

## Correction 2: PIQA Parallel — invalid local evaluation

**Historical claims (withdrawn):** The Phase 2 floor-effect claim and the Phase 3 anti-correlation interpretation both treated Parallel as a two-choice task.

**Correction (2026-12-31):** The [official Parallel dataset](https://huggingface.co/datasets/mrlbenchmarks/global-piqa-parallel) has four choices, not two. Both local evaluators at revision `d3870a1` scored only `solution0` and `solution1`.

All six saved Parallel runs (three models, two protocols) contain 103 items with gold counts 28/28/25/22 for options 0/1/2/3. Neither option 2 nor 3 was predicted, so 47/103 correct answers were unreachable. The raw historical correct counts are retained below solely to document the defect.

| Model | Original | lm-eval approximation (acc_bytes) |
|---|---:|---:|
| EN | 28/103 | 23/103 |
| ISL | 27/103 | 23/103 |
| FAF | 28/103 | 25/103 |

Uniform guessing over four choices gives 25% in expectation; guessing only from 0/1 gives 28/103 with this label distribution. Merely changing the chance baseline cannot repair missing scores. All local Parallel scores, comparisons, and derived conclusions are invalid. This does not invalidate the separate two-choice Non-Parallel result (71/100 FAF under the local approximation); that matches the published aggregate, not necessarily every item.

**Action:** Before any corrected inference, require four nonempty choices, valid gold labels, scores for every option, and an offline regression in which option 3 wins. Both evaluator paths now validate and score the full split-specific choice set; legacy artifacts are marked invalid and excluded from analysis. No model inference was rerun for this correction. A future valid run should separately check protocol parity (including tokenization and score normalization) against a pinned upstream runner.

**Follow-up (2026-12-31):** The corrected four-choice re-evaluation has since been run on the same three checkpoints (dataset `mrlbenchmarks/global-piqa-parallel@30377478`, n=103). It detected **no statistically significant difference** between models (exact McNemar p>=0.40 on both protocols) or vs the 25% chance baseline (all 95% Wilson CIs include 25%) — absence of evidence, not proof of equivalence or exact chance performance. Historical runs remain invalid and unchanged. Details: [REEVAL-PIQA-PARALLEL-4CHOICE.md](../experiments/faroese/REEVAL-PIQA-PARALLEL-4CHOICE.md), `experiments/faroese/results/piqa_parallel_4choice_statistical_analysis.json`.

---

## Correction 3: Item-level uncertainty vs training-seed variance

**Phase 2 statement:** "Single training seed per model — training-seed variance unknown."

**Correction:** This needs stronger emphasis. All conclusions about model differences are conditional on **single training runs**. The observed differences (e.g., FAF vs EN on MultiBLiMP: +39.66pp) include both:
1. **True model difference** (due to training data)
2. **Training-seed noise** (due to random initialization, data order, etc.)

Without multiple training seeds, we cannot separate these. The FineTasks SNR metric specifically requires training-seed variance, which is unavailable.

**Correct statement:** "All model comparisons are based on single training runs (seed 4242). Observed differences conflate true model differences with training-seed noise. The FineTasks SNR metric, which requires training-seed variance, cannot be computed. Conclusions about data mixture effects are preliminary and require multi-seed replication."

---

## Correction 4: "SIB-200 is the most Faroese-specific benchmark" → Preliminary finding

**Phase 2 claim:** "SIB-200 is the most Faroese-specific benchmark."

**Correction:** This conclusion is based on:
1. EN vs ISL non-significance (but see Correction 1 — this is absence of evidence)
2. FAF >> both (highly significant)
3. Single training seed per model
4. 0-shot protocol (repo uses 7-shot)

The finding is **suggestive but preliminary**. The EN≈ISL result could be due to insufficient power rather than true equivalence. The FAF>>both result is robust (large effect size, p<0.0001).

**Correct statement:** "SIB-200 shows the largest Faroese-specific effect among tested benchmarks (FAF +30pp over both controls, p<0.0001). The EN vs ISL comparison is inconclusive due to limited power. Multi-seed replication and the repo's 7-shot protocol are needed to confirm."

---

## Correction 5: FoSent substitute dataset limitation

**Phase 2 used:** `hafsteinn/faroese_sentiment_analysis` (166 items) as substitute for EuroEval FoSent (40 items).

**Correction:** This needs stronger caveats. The substitute dataset:
1. Has different items (166 vs 40)
2. Has different label distribution (36/75/55 vs unknown EuroEval distribution)
3. Uses annotator agreement filter (may introduce selection bias)
4. Is the raw source, not the curated EuroEval version

**Correct statement:** "FoSent results use a substitute dataset (hafsteinn/faroese_sentiment_analysis, 166 items with annotator agreement) because EuroEval/fosent returns 404. Results may not transfer to the EuroEval FoSent benchmark (40 items). The CLL class collapse finding (166/166 neutral predictions for EN/ISL) is robust across this dataset but requires validation on the actual EuroEval FoSent when accessible."

---

## Summary of Correction Types

| # | Phase 2 Claim | Issue Type | Correction |
|---|---|---|---|
| 1 | "Icelandic provides zero benefit" | Absence of evidence ≠ equivalence | Fail to reject ≠ accept null; underpowered |
| 2 | "PIQA parallel at floor" / anti-correlation | Invalid local evaluator | Two of four choices scored; no inference supported |
| 3 | Single seed caveat | Underemphasized | Training-seed variance confounds all comparisons |
| 4 | "Most Faroese-specific" | Overstated | Preliminary; needs multi-seed + 7-shot validation |
| 5 | FoSent substitute | Under-caveated | Different dataset; results may not transfer |
