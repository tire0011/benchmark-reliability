# Phase 2 Conclusion Corrections (Phase 3 Audit)

## Correction 1: "Icelandic provides zero benefit on SIB-200" → Absence of evidence, not evidence of equivalence

**Phase 2 claim:** "EN vs ISL is completely non-significant (p=1.0, delta=+0.49pp) — Icelandic training provides zero benefit over English baseline on SIB-200."

**Correction:** The McNemar test p=1.0 and bootstrap CI [−0.98, +2.45] mean we **fail to reject the null hypothesis** of no difference. This is **absence of evidence**, not **evidence of absence**. The 95% CI includes differences from −0.98pp to +2.45pp, so a small positive or negative effect cannot be ruled out. With n=204 items and ~12% baseline accuracy, the study is underpowered to detect small differences (<3pp).

**Correct statement:** "No statistically significant difference was detected between EN and ISL on SIB-200 (McNemar p=1.0, 95% CI [−0.98, +2.45]pp). The study is underpowered to detect differences smaller than ~3pp. This does not establish equivalence."

**What would establish equivalence:** A TOST (two one-sided tests) equivalence test with a pre-specified equivalence margin (e.g., ±2pp), or a larger sample size.

---

## Correction 2: "PIQA parallel at floor" → Low scores with possible systematic bias

**Phase 2 claim:** "Floor effect confirmed. All models score ~27% (well below 50% chance for a two-choice task, suggesting systematic bias rather than random guessing)."

**Correction:** Scores below 50% on a two-choice task do not necessarily indicate a "floor effect." A floor effect means scores are at the minimum possible value (0% or chance level). Scores of ~27% are **below chance** (50%), which suggests **systematic anti-correlation** — the models consistently prefer the wrong answer. This could indicate:
1. A systematic bias in the byte-normalization approach
2. Label ordering effects (the model always prefers solution0 or solution1)
3. Genuine inability to distinguish the options (but then scores should be ~50%, not 27%)

**Correct statement:** "All models score ~27% on PIQA parallel, significantly below the 50% chance level. This suggests systematic anti-correlation rather than a floor effect. No pairwise difference between models is significant (all p=1.0). The benchmark cannot differentiate models at 0.4B scale, but the below-chance scores warrant investigation of the scoring protocol."

**Action item:** Investigate whether the byte-normalization or label ordering causes the below-chance performance.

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
| 2 | "PIQA parallel at floor" | Mislabeled effect | Below-chance ≠ floor; possible systematic bias |
| 3 | Single seed caveat | Underemphasized | Training-seed variance confounds all comparisons |
| 4 | "Most Faroese-specific" | Overstated | Preliminary; needs multi-seed + 7-shot validation |
| 5 | FoSent substitute | Under-caveated | Different dataset; results may not transfer |
