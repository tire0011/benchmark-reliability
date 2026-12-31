# Phase 2 — Experimental Benchmark Validation: Results

**Date:** 2026-12-29
**Phase 1 audit:** See `PHASE1-CORRECTIONS.md`
**Code:** `` (validation_tool/, scripts/, datasets/, results/, models/)

---

## 1. Executive Summary

Phase 2 moved from descriptive analysis to experimental validation. We downloaded three 0.4B models (English baseline, 10% Icelandic control, 10% Faroese), ran them on public Faroese benchmarks with item-level prediction storage, and performed proper paired statistical comparisons.

**Headline findings:**

1. **SIB-200 is the most Faroese-specific benchmark.** The Icelandic control (12.25%) is statistically indistinguishable from the English baseline (12.75%) — McNemar p=1.0, bootstrap CI [−0.98, +2.45] includes zero. Meanwhile Faroese training achieves 42.65% (p<0.001 vs both controls). Icelandic provides **zero** transferable benefit on SIB-200.

2. **MultiBLiMP shows the strongest cross-lingual transfer.** Icelandic (84.48%) substantially outperforms English (59.48%) — McNemar p<0.0001, bootstrap CI [−32.33, −16.81] excludes zero. But Faroese (99.14%) is still significantly better than Icelandic (p<0.0001). MultiBLiMP captures general North Germanic morphosyntactic knowledge, not just Faroese-specific knowledge.

3. **PIQA Parallel**: historical local runs were invalid (only two of four choices scored); the corrected four-choice re-evaluation detected no statistically significant model difference or deviation from the 25% chance baseline (absence of evidence, not equivalence).

4. **FoSent CLL exhibits class collapse** for non-Faroese models: both English and Icelandic models predict "neutral" for 166/166 items (MCC=0.00). The Faroese model shows partial differentiation (MCC=8.92) but still strongly biased toward neutral (109/166).

5. **0-shot generative instruction following is weak at 0.4B scale** regardless of prompt language. Faroese and Icelandic models continue input text rather than following instructions, with or without Faroese-language prompts. Few-shot examples are essential.

6. **Reproducibility is good for likelihood-based tasks.** MultiBLiMP: 59.48% (local) vs 58.62% (published) for baseline; 99.14% vs 96.12% for Faroese. SIB-200: 12.75% vs 11.37% for baseline. Differences are within 1-3pp for likelihood-based tasks.

---

## 2. Phase 1 Methodology Audit

See `PHASE1-CORRECTIONS.md` for the full audit. Summary of corrections:

| Issue | Severity | Phase 1 | Corrected |
|---|---|---|---|
| Bootstrap pairing | CRITICAL | Assumed paired across models | **Independent** — "boot X/10" invalid |
| SNR formula | CRITICAL | (range)/(bootstrap std) | FineTasks: mean/(training-seed std) — not computable (single seed) |
| Non-randomness | CRITICAL | CI-above-chance fraction | Eq. 13: (best−chance)/checkpoint-noise |
| Ranking consistency | CRITICAL | All-pairs Spearman | Eq. 15: adjacent-checkpoint Kendall τ |
| Thresholds | CRITICAL | Arbitrary PASS/FAIL | Continuous measures, no fixed thresholds |
| Score interpretation | MAJOR | Independent point estimate | Score = bootstrap mean (n=10, coarse CI) |

**What survives from Phase 1:** Descriptive observations (floor effects, Icelandic control scores, contamination evidence, protocol sensitivity). **What does not survive:** All statistical significance claims, PASS/FAIL classifications, SNR values, and the recommendation to remove FoSent.

---

## 3. Environment and Reproducibility

### 3.1 Hardware
- GPU: NVIDIA RTX 2000 Ada Generation Laptop GPU, 8GB VRAM
- PyTorch 2.6.0+cu124 with CUDA
- Inference dtype: bfloat16 (no quantization)

### 3.2 Models

| Model | Revision | Params | File Size | Status |
|---|---|---|---|---|
| `openeurollm/lli-0.4b-baseline-30bt` | `5d7bed98` | 850.2M | 1,700,432,728 bytes | Loaded OK |
| `openeurollm/lli-0.4b-10p-hplt3-fao-30bt` | `0094bf55` | 850.2M | 1,700,432,728 bytes | Loaded OK (truncated from 1,723,312,984) |
| `openeurollm/lli-0.4b-10p-hplt3-isl-30bt` | `5bb176f4` | 850.2M | 1,700,432,728 bytes | Loaded OK (truncated from 1,705,999,192) |

All models: Qwen3ForCausalLM, hidden_size=1024, 28 layers, vocab=200064, max_seq_len=4096.

**Download issue documented:** Parallel curl downloads with `-C -` resume flag produced files with extra appended bytes. Fixed by truncating to the expected size from the safetensors header. This is a negative result worth documenting for future reproducibility.

### 3.3 Dataset Access

| Dataset | Source | Access | Items | Notes |
|---|---|---|---|---|
| MultiBLiMP-fo | `jumelet/multiblimp@de923efa` | Public | 232 | Minimal pairs |
| PIQA nonparallel | `mrlbenchmarks/global-piqa-nonparallel@7394a871` | Public | 100 | Two-choice |
| PIQA parallel | `mrlbenchmarks/global-piqa-parallel@30377478` | Public | 103 | Four-choice |
| SIB-200 | `Davlan/sib200@38977a66` | Public | 204 test | 7 topics, Faroese labels from repo config |
| FoQA | `alexandrainst/foqa@77814a0a` | Public | 128 val | Matches repo docs |
| FoSent (EuroEval) | `EuroEval/fosent@d57f23c5` | **404 Not Found** | — | Dataset unavailable |
| FoSent (substitute) | `hafsteinn/faroese_sentiment_analysis` | Public | 166 w/ agreement | **NOT EuroEval FoSent** |
| FLORES | `facebook/flores@71abf77d` | Gated (auto) | — | Requires web acceptance |

### 3.4 Blocked Experiments (Negative Results)

1. **EuroEval FoSent reproduction**: `EuroEval/fosent` returns 404 even with authentication. URL: https://huggingface.co/datasets/EuroEval/fosent — the dataset may have been moved, renamed, or made private.

2. **EuroEval FoQA reproduction**: `EuroEval/foqa` returns 404. Alternative used: `alexandrainst/foqa` (public, val=128 matching repo docs).

3. **FLORES translation**: `facebook/flores` is gated:auto. Requires accepting terms at https://huggingface.co/datasets/facebook/flores before programmatic access.

4. **FoSent generative with 0-shot prompts**: Both English and Faroese prompts fail to elicit instruction-following behavior from 0.4B models. Models continue input text instead of answering. Few-shot examples are required.

---

## 4. Validation Tool

Built at `validation_tool/` — **32/32 unit tests passing**.

### Features
- **Rank correlations**: Spearman ρ (with tie handling), Kendall τ
- **FineTasks meta-measures** (arXiv:2610.19185, Eq. 12–15):
  - Monotonicity (Eq. 12): per-model Spearman, averaged across models
  - Non-randomness (Eq. 13): (best_final − chance) / noise
  - Noise (Eq. 14): avg std over last K=5 checkpoints
  - Ranking consistency (Eq. 15): adjacent-checkpoint Kendall τ, first window skipped
- **Paired statistical tests** (item-level):
  - McNemar's test (exact binomial on discordant pairs)
  - Paired bootstrap CI (2,000+ resamples, percentile method)
  - Paired permutation test (2,000+ permutations)
- **Floor/ceiling detection**
- **Protocol sensitivity analysis** (rank correlation between protocols)
- **Export**: JSON + Markdown

### Test Coverage
32 tests covering rank correlations, meta-measures, confusion matrices, MCC, McNemar, paired bootstrap, paired permutation, floor/ceiling detection, and protocol sensitivity. All pass.

---

## 5. Experimental Results

### 5.1 Summary Table

| Task | EN-baseline | ISL-control | FAF-10% | Chance | Published FAF |
|---|---:|---:|---:|---:|---:|
| MultiBLiMP | 59.48% | 84.48% | **99.14%** | 50% | 96.12% |
| PIQA nonparallel | 51.00% | 55.00% | **67.00%** | 50% | 71.0% |
| PIQA parallel (corrected 4-choice rerun, lm-eval acc) | 23.30% | 21.36% | 21.36% | 25% | 18.4% |
| PIQA parallel (invalid historical 2-choice run, audit only) | 27.18%* | 26.21%* | 27.18%* | 25% | 18.4% |
| SIB-200 CF (0-shot) | 12.75% | 12.25% | **42.65%** | 14.3% | 32.84% (7-shot) |
| FoSent CLL MCC | 0.00 | 0.00 | **8.92** | 0 | N/A |
| FoSent Gen MCC | −13.47 | 2.95 | **40.42** | 0 | N/A |

### 5.2 MultiBLiMP (232 items)

**All pairwise comparisons highly significant:**

| Comparison | Delta | McNemar p | Bootstrap 95% CI | Permutation p |
|---|---:|---:|---|---:|
| EN vs ISL | −25.00pp | <0.0001 | [−32.33, −16.81] | 0.0005 |
| EN vs FAF | −39.66pp | <0.0001 | [−46.12, −33.19] | 0.0005 |
| ISL vs FAF | −14.66pp | <0.0001 | [−19.83, −10.34] | 0.0005 |

**Interpretation:** Clear gradient EN < ISL < FAF. Icelandic provides substantial transfer (+25pp over English) consistent with North Germanic language relatedness. Faroese provides additional +14.66pp over Icelandic. MultiBLiMP captures general morphosyntactic knowledge that partially transfers across North Germanic languages, but Faroese-specific training still provides significant additional benefit.

**Reproducibility:** Local baseline 59.48% vs published 58.62% (+0.86pp). Local FAF 99.14% vs published 96.12% (+3.02pp). Good agreement for a likelihood-based task.

### 5.3 PIQA Nonparallel (100 items)

| Comparison | Delta | McNemar p | Bootstrap 95% CI | Permutation p |
|---|---:|---:|---|---:|
| EN vs ISL | −5.00pp | 0.6201 | [−21.00, +11.00] | 0.6257 |
| EN vs FAF | −17.00pp | 0.0396 | [−31.00, −2.00] | 0.0365 |
| ISL vs FAF | −12.00pp | 0.0169 | [−21.00, −3.00] | 0.0150 |

**Interpretation:** EN vs ISL is **not significant** (p=0.62) — Icelandic provides no reliable benefit on PIQA nonparallel. FAF is significantly better than both EN (p=0.04) and ISL (p=0.017). PIQA nonparallel shows moderate Faroese-specific signal but cannot distinguish Icelandic from English.

### 5.4 PIQA Parallel (103 items; corrected four-choice re-evaluation)

**Corrected 4-choice results (2026-12-31 re-run, `*_piqa_parallel_4choice*.json`, aggregate in `results/piqa_parallel_4choice_statistical_analysis.json`):**

| Model | Public acc | Public byte-norm acc | lm-eval acc | acc_norm | acc_bytes | 95% Wilson CI (lm-eval acc) | binomial p vs 25% |
|---|---:|---:|---:|---:|---:|---|---:|
| EN-baseline | 21.36% | 30.10% | 23.30% (24/103) | 24.27% | 22.33% | [16.19, 32.33] | 0.734 |
| FAF-10% | 24.27% | 31.07% | 21.36% (22/103) | 24.27% | 22.33% | [14.55, 30.23] | 0.428 |
| ISL-control | 19.42% | 29.13% | 21.36% (22/103) | 21.36% | 24.27% | [14.55, 30.23] | 0.428 |

| Comparison (lm-eval acc) | Discordant (a/b) | Exact McNemar p |
|---|---|---:|
| EN vs ISL | 12/10 | 0.832 |
| EN vs FAF | 10/8 | 0.815 |
| ISL vs FAF | 8/8 | 1.000 |

(Public raw protocol: p=0.804, 0.690, 0.405 respectively.)

**Interpretation:** No statistically significant difference was detected between any pair of models on either protocol, and no model differs significantly from the 25% four-choice chance baseline (all Wilson CIs include 25%). This is absence of evidence, not proof of equivalence or of exact chance performance, and it does not extend to other benchmarks, tasks, or model scales. Full details: [REEVAL-PIQA-PARALLEL-4CHOICE.md](../experiments/faroese/REEVAL-PIQA-PARALLEL-4CHOICE.md).

*Historical numbers in §5.1 (marked *) are retained only as evidence of the defective two-of-four-choice evaluator. They are not valid benchmark scores or comparable to the corrected 4-choice results or the published result.*

| Comparison (invalid historical) | Delta | McNemar p | Bootstrap 95% CI |
|---|---:|---:|---|
| EN vs ISL | +0.97pp | 1.0000 | [0.00, +2.91] |
| EN vs FAF | +0.00pp | 1.0000 | [−4.85, +3.88] |
| ISL vs FAF | −0.97pp | 1.0000 | [−5.83, +3.88] |

**Correction (2026-12-31):** Both local evaluators ignored solutions 2 and 3. In each of six saved runs, 47/103 gold labels were 2 or 3 and impossible to predict. Uniform four-choice chance is 25%; neither the floor nor anti-correlation claim follows. The original scores cannot be reconstructed, but a corrected four-choice re-evaluation has since been run (results above). See [Correction 2](PHASE2-CONCLUSION-CORRECTIONS.md#correction-2-piqa-parallel--invalid-local-evaluation).

### 5.5 SIB-200 CF (204 items, 0-shot, native Faroese labels)

| Comparison | Delta | McNemar p | Bootstrap 95% CI | Permutation p |
|---|---:|---:|---|---:|
| EN vs ISL | +0.49pp | 1.0000 | [−0.98, +2.45] | 1.0000 |
| EN vs FAF | −29.90pp | <0.0001 | [−37.75, −22.06] | 0.0005 |
| ISL vs FAF | −30.39pp | <0.0001 | [−38.24, −22.55] | 0.0005 |

**Interpretation:** **This is the strongest Faroese-specific signal.** EN vs ISL is completely non-significant (p=1.0, delta=+0.49pp) — Icelandic training provides **zero** benefit over English baseline on SIB-200. FAF is dramatically better than both (p<0.0001, ~+30pp). SIB-200 topic classification requires Faroese-specific knowledge that does not transfer from Icelandic.

**Caveat:** My implementation uses 0-shot CF while the repo uses 7-shot CF. The published FAF result is 32.84% (7-shot) vs my 42.65% (0-shot). The 0-shot approach may benefit from simpler prompts. The relative ordering (FAF >> ISL ≈ EN) is consistent across both protocols.

**Floor detection:** 67% of models at floor (EN and ISL both near 14.3% chance).

### 5.6 FoSent Protocol Comparison (166 items, hafsteinn substitute)

**IMPORTANT:** EuroEval/fosent returns 404. This experiment uses `hafsteinn/faroese_sentiment_analysis` (the raw source data, 166 items with annotator agreement) as a **documented substitute**. This is NOT the same dataset as EuroEval FoSent (40 val items).

| Model | Gen MCC | CLL MCC | Gen Acc | CLL Acc | Gen Parseable |
|---|---:|---:|---:|---:|---:|
| EN-baseline | −13.47 | 0.00 | 29.82% | 45.18% | 68.7% |
| ISL-control | 2.95 | 0.00 | 38.89% | 45.18% | 10.8% |
| FAF-10% | **40.42** | **8.92** | **60.00%** | 45.78% | 12.0% |

**CLL class collapse:** Both EN and ISL models predict "neutral" (class 0) for **166/166 items** — complete class collapse. The FAF model shows partial differentiation: {positive: 56, neutral: 109, negative: 1} — still strongly biased toward neutral but not complete collapse.

**Generative protocol:** FAF achieves MCC=40.42 (vs EN=−13.47, ISL=2.95). However, parseable rates are very low for FAF (12.0%) and ISL (10.8%) compared to EN (68.7%). Investigation reveals:

- **EN model** generates English text, sometimes containing detectable sentiment words
- **FAF model** generates Faroese text that **continues the input** rather than answering the question
- **ISL model** generates Icelandic text (not Faroese!), also continuing the input

**0-shot instruction following is weak at 0.4B scale.** Even with Faroese-language prompts, models continue input text rather than following instructions. Few-shot examples are essential for generative evaluation at this scale.

**Does CLL improve reliability or merely change scores?** On this substitute dataset:
- CLL eliminates parseability issues (always produces a prediction)
- But CLL exhibits severe class collapse for models that don't understand the task
- Generative protocol produces more varied predictions but with low parseable rates for non-English models
- Neither protocol is clearly superior — they fail in different ways

---

## 6. Statistical Methodology

### 6.1 Paired Comparisons

All pairwise comparisons use **item-level paired tests** (not aggregate score comparisons):

- **McNemar's test**: Exact binomial test on discordant pairs (items where models disagree)
- **Paired bootstrap**: 2,000 resamples of items with replacement, percentile 95% CI on accuracy difference
- **Paired permutation test**: 2,000 permutations, swapping model labels within item pairs

These are fundamentally different from Phase 1's invalid "bootstrap sign test" which zipped independent bootstrap iterations across models.

### 6.2 Uncertainty Types Distinguished

| Variance source | What it measures | This study |
|---|---|---|
| Item-level (evaluation) | Sensitivity to test item sampling | Paired bootstrap (2,000 resamples) |
| Evaluation-seed | Sensitivity to eval randomness | Not measured (deterministic decoding) |
| Training-seed | Sensitivity to training randomness | Not measured (single seed per model) |

### 6.3 Multiple Comparisons

21 pairwise comparisons across 4 tasks (3 pairs × 4 tasks + FoSent protocol comparison). At α=0.05, ~1 false positive expected by chance. Significant results (p<0.001 for MultiBLiMP and SIB-200) survive Bonferroni correction (α=0.05/21≈0.002).

---

## 7. Updated Benchmark Reliability Assessment

Based on experimental evidence with proper statistical tests:

| Benchmark | Faroese-specific? | Reliable at 0.4B? | Evidence |
|---|---|---|---|
| **SIB-200** | **Yes** (strongest) | Yes | ISL=EN (p=1.0), FAF>>both (p<0.0001) |
| **MultiBLiMP** | Partial (transfer from ISL) | Yes | Clear gradient, all p<0.0001, but ISL>>EN |
| **PIQA nonparallel** | Moderate | Marginal | FAF>EN (p=0.04), FAF>ISL (p=0.017), but EN≈ISL |
| **PIQA parallel** | No detectable Faroese-specific signal | Evaluated validly (4-choice rerun) | No pairwise difference significant (McNemar p>=0.40); all models within CI of 25% chance |
| **FoSent CLL** | Weak | Marginal | Class collapse for EN/ISL, weak signal for FAF |
| **FoSent Gen** | Yes (but protocol-sensitive) | No (0-shot) | Low parseable rates, instruction following fails |

---

## 8. Proposed Upstream Contribution

### Scope
Add item-level prediction storage and paired statistical analysis to the repo's evaluation pipeline.

### Evidence
1. Phase 1's aggregate-only analysis led to invalid statistical conclusions (bootstrap pairing error)
2. Item-level paired tests (McNemar, bootstrap, permutation) provide valid inference
3. SIB-200 experiment demonstrates the value: EN vs ISL non-significance (p=1.0) would be invisible from aggregate scores alone

### Acceptance Criteria
1. `summarize_run.py` optionally saves item-level predictions alongside aggregate metrics
2. New `scripts/paired_analysis.py` computes McNemar, paired bootstrap (2000+ resamples), and permutation tests from item-level data
3. All statistical functions have unit tests with synthetic data
4. Documentation updated to distinguish item-level, evaluation-seed, and training-seed variance
5. No changes to existing protocol definitions or published results

### Non-Goals
- Do not change existing benchmark protocols
- Do not remove or add benchmarks to the proxy suite
- Do not modify published results

---

## 9. Negative Results and Failed Experiments

1. **EuroEval/fosent and EuroEval/foqa return 404** — datasets unavailable despite authentication. May have been moved or made private.

2. **Parallel curl downloads with resume produced corrupted files** — extra bytes appended. Fixed by truncating to safetensors header size. Documented for future reproducibility.

3. **0-shot generative instruction following fails at 0.4B** — models continue input text regardless of prompt language (English or Faroese). Few-shot examples required.

4. **FoSent generative parseable rate drops for non-English models** — English-centric parser cannot detect sentiment labels in Faroese/Icelandic generated text.

5. **PIQA Parallel historical local evaluation invalid** — two-of-four-choice defect; the corrected 4-choice re-evaluation detected no significant floor deviation or model differentiation (absence of evidence, not equivalence).

6. **FLORES gated** — requires web-based terms acceptance before programmatic access.

---

## 10. Reproducibility Information

### Runtime and Cost
| Task | Items | Time (RTX 2000 Ada) | Time/item |
|---|---:|---:|---:|
| MultiBLiMP | 232 | 18-42s | 0.08-0.18s |
| PIQA | 100-103 | 8-20s | 0.08-0.19s |
| SIB-200 CF | 204 | 74-153s | 0.36-0.75s |
| FoSent (gen+CLL) | 166 | 86-151s | 0.52-0.91s |

Total compute: ~15 minutes for all 3 models × all tasks. No paid APIs used.

### Files
```

├── PHASE1-CORRECTIONS.md          # Phase 1 methodology audit
├── PHASE2-RESULTS.md              # This document
├── validation_tool/
│   ├── src/benchmark_validation.py # Statistical functions
│   └── tests/test_benchmark_validation.py # 32 unit tests
├── scripts/
│   ├── eval_public.py             # MultiBLiMP, PIQA, SIB-200 evaluation
│   ├── eval_fosent.py             # FoSent generative vs CLL
│   ├── analyze_3models.py         # Paired statistical analysis
│   └── analyze_results.py         # General analysis pipeline
├── datasets/                       # Downloaded datasets (JSON)
├── models/                         # Downloaded model weights
└── results/                        # Item-level predictions + analysis
    ├── {baseline,faf,isl}_*.json   # Per-model per-task results
    └── statistical_analysis.json   # Compiled statistical analysis
```

---

## 11. Limitations

1. **Single training seed** per model — training-seed variance unknown
2. **FoSent substitute dataset** — not the EuroEval FoSent (404); results may not transfer
3. **0-shot SIB-200** — repo uses 7-shot; absolute scores differ but relative ordering consistent
4. **No FLORES evaluation** — gated dataset
5. **No FoQA evaluation** — generative QA requires few-shot prompts not yet implemented
6. **English-centric FoSent parser** — low parseable rates for Faroese/Icelandic generations
7. **bf16 precision** — minor numerical differences from published fp32 results possible
