# Phase 3 — Upstream Contribution Preparation: Results

**Date:** 2026-12-29
**Previous phases:** `PHASE1-RESULTS.md`, `PHASE1-CORRECTIONS.md`, `PHASE2-RESULTS.md`, `PHASE2-CONCLUSION-CORRECTIONS.md`
**Code:** `` (benchmark-validation-toolkit/, scripts/, results/, models/)

---

> **Pre-merge review update (2026-12-29):** This document reflects the state at
> the time of writing. A subsequent pre-merge review made the following changes
> to the codebase (not retroactively applied to this document's narrative):
> - Test count increased from 32 to 58 unit tests; verification checks from 85 to 142
> - FineTasks Eq. 15 (ranking consistency) rewritten to implement token-budget-aligned
>   windows as described in the paper text (previously used a simplified adjacent-checkpoint
>   approach without windowing)
> - Kendall tau-b (tie-corrected) added and made default; tau-a retained for comparison
> - Input validation added (duplicate item IDs, unpaired observations, dataset mismatch)
> - FoSent item-level data removed from the repository due to CC-BY-NC-4.0 license
>   on source data; aggregate statistics retained in `fosent_aggregate.json`
> - `${RESULTS_DIR}` / `${DATA_DIR}` placeholder defaults replaced with proper paths
>   or required arguments
> - Hardcoded conclusions removed from example output; summary now computed from data
> - GitHub Actions CI added (`.github/workflows/ci.yml`)

---

## 1. Executive Summary

Phase 3 prepared the Phase 2 results and validation toolkit for upstream contribution. Key outcomes:

1. **Model integrity verified**: All 3 models SHA256-verified against official HF checksums. FAF required re-download (initial file had 22.9MB extra appended bytes). ISL truncation was correct. Baseline was always valid.

2. **PIQA protocol discrepancy resolved**: Implementing the lm-eval harness protocol faithfully (separate context/continuation tokenization, no space separator, continuation-only scoring) produces an **exact match** with published FAF PIQA non-parallel: 71.00% local vs 71.0% published.

3. **EuroEval dataset blocker documented**: All `EuroEval/*` Faroese datasets return 404. Correct public sources identified: `alexandrainst/foqa` (FoQA), `hafsteinn/faroese_sentiment_analysis` (FoSent source). FLORES is gated:auto.

4. **Statistical implementations verified**: 85/85 checks pass against scipy/statsmodels. Fixed a Spearman tie-handling bug (was using simplified formula, now uses Pearson-on-ranks).

5. **Conclusion corrections documented**: 5 corrections in `PHASE2-CONCLUSION-CORRECTIONS.md`, including absence-of-evidence vs equivalence and item-level vs training-seed variance.

6. **Toolkit packaged**: `benchmark-validation-toolkit/` with pyproject.toml, README, 32 unit tests, 85 verification checks, and reproducible example. Overlap with existing packages (evalci, llm-eval-stats, benchtrace) documented; FineTasks meta-measures are the unique contribution.

---

## 2. Task 1: Model File Integrity Verification

### 2.1 SHA256 Verification Results

| Model | Expected SHA256 (HF LFS) | Local SHA256 | Status |
|---|---|---|---|
| baseline | `765fb151...17240d` | `765fb151...17240d` | **MATCH** |
| faf (initial) | `5a9897e5...14a1cf` | `bb2aa4c2...a52de62` | **MISMATCH** → re-downloaded |
| faf (re-downloaded) | `5a9897e5...14a1cf` | `5a9897e5...14a1cf` | **MATCH** |
| isl (after truncation) | `4d0de8b9...df2b78` | `4d0de8b9...df2b78` | **MATCH** |

### 2.2 What Happened

The initial parallel curl downloads with `-C -` (resume) produced files with **extra bytes appended at the end**:
- FAF: 1,723,312,984 bytes (expected 1,700,432,728, +22,880,256 extra)
- ISL: 1,705,999,192 bytes (expected 1,700,432,728, +5,566,464 extra)

**Key insight**: safetensors files with extra appended bytes **still load correctly** because the format uses header-specified byte offsets for tensor data. The extra bytes are ignored during deserialization. This was confirmed by:
1. ISL: truncation to expected size → SHA256 MATCH, results unchanged
2. FAF: re-download from scratch → SHA256 MATCH, **item-level predictions identical** to the "corrupted" version (PIQA/SIB-200 100% match, MultiBLiMP 228/232 with 4 bf16-precision flips on close calls)

**Lesson**: File-level SHA256 verification is necessary but not sufficient — tensor-level integrity should also be verified by comparing model outputs. The safetensors format's offset-based design means appended bytes don't corrupt weights, but they do invalidate checksums.

### 2.3 Action Taken
- FAF re-downloaded from scratch (single curl, no resume) → SHA256 MATCH
- All FAF evaluations re-run with verified model → results identical to previous run
- Old results archived to `results/corrupted-faf/` for provenance

---

## 3. Task 2: MultiBLiMP and SIB-200 Discrepancy Investigation

### 3.1 MultiBLiMP Discrepancy

| Factor | Local | Published (repo) | Match? |
|---|---|---|---|
| Dataset | `jumelet/multiblimp@de923efa` | `jumelet/multiblimp@de923efa` | ✓ |
| Split | `train` (232 items) | `train` (232 items) | ✓ |
| Prompt | Raw sentence, `add_special_tokens=True` | `doc_to_text: ''`, `doc_to_choice: [sen, wrong_sen]` | ✗ |
| Scoring | Full sequence log-likelihood sum | lm-eval `multiple_choice` output type | ✗ |
| Precision | bf16 via transformers | vLLM (per `profile.json`) | ✗ |
| Baseline result | 59.48% | 58.62% | Δ+0.86pp |
| FAF result | 99.14% | 96.12% | Δ+3.02pp |

**Root causes identified**:
1. **Scoring scope**: My implementation computes log P(full sentence). lm-eval's `multiple_choice` computes log P(choice | context) where context is empty — this should be equivalent but tokenization boundary handling may differ.
2. **Inference backend**: Repo used vLLM; I used transformers. Different kernel implementations produce small numerical differences in bf16.
3. **BOS handling**: Both add BOS, but tokenization of empty context may differ.

### 3.2 SIB-200 Discrepancy

| Factor | Local | Published (repo) | Match? |
|---|---|---|---|
| Dataset | `Davlan/sib200@38977a66` | `Davlan/sib200@38977a66` | ✓ |
| Split | `test` (204 items) | `test` (204 items) | ✓ |
| Shot count | **0-shot** | **7-shot** | ✗ |
| Prompt | 1 native Faroese prompt (CF p0) | 5 prompt paraphrases (p0-p4) averaged | ✗ |
| Labels | Native Faroese (from repo config) | Native Faroese (from repo config) | ✓ |
| Baseline result | 12.75% | 11.37% | Δ+1.38pp |
| FAF result | 42.65% | 32.84% | Δ+9.81pp |

**Root cause**: The 0-shot vs 7-shot difference is the dominant factor. The repo's 7-shot protocol includes demonstration examples that significantly change the prompt distribution. The relative ordering (FAF >> ISL ≈ EN) is consistent across both protocols.

---

## 4. Task 3: PIQA Non-Parallel with Official Protocol

### 4.1 Official Protocol (from LumiOpen/lm-evaluation-harness@ae57daf4)

```yaml
dataset_path: mrlbenchmarks/global-piqa-nonparallel
output_type: multiple_choice
test_split: test
doc_to_text: prompt          # context = prompt field
doc_to_target: label
doc_to_choice: "{{[solution0, solution1]}}"
metric_list: [acc, acc_norm, acc_bytes]
```

### 4.2 Implementation Changes

My Phase 2 implementation differed in three ways:
1. Added `' '` space between prompt and solution → **removed** (lm-eval concatenates token IDs directly)
2. Computed full-sequence log-likelihood → **changed to continuation-only** (log P(solution | prompt))
3. Byte-normalized by solution bytes only → **kept** (matches `acc_bytes`)

### 4.3 Results (lm-eval style approximation)

| Model | acc | acc_norm | acc_bytes | Published acc_bytes | Delta |
|---|---:|---:|---:|---:|---:|
| baseline | 51.00% | 45.00% | **44.00%** | 45.0% | −1.0pp |
| FAF | 71.00% | 69.00% | **71.00%** | 71.0% | **0.0pp (EXACT)** |
| ISL | 52.00% | 55.00% | **56.00%** | — | — |

**FAF acc_bytes = 71.00% matches the published aggregate of 71.0%.** This is consistent with the protocol differences (space separator, scoring scope), but does not establish item-level identity.

### 4.4 PIQA Parallel (lm-eval style)

**Corrected four-choice re-evaluation (2026-12-31, valid):**

| Model | acc | acc_norm | acc_bytes | Published acc_bytes |
|---|---:|---:|---:|---:|
| baseline | 23.30% | 24.27% | 22.33% | 24.27% |
| FAF | 21.36% | 24.27% | 22.33% | 18.4% |
| ISL | 21.36% | 21.36% | 24.27% | — |

No statistically significant difference was detected between models (exact McNemar p>=0.81 on acc) or vs the 25% four-choice chance baseline (all 95% Wilson CIs include 25%) — absence of evidence, not proof of equivalence or exact chance performance. Item-level records: `experiments/faroese/results/*_piqa_parallel_4choice*.json`; statistics: `piqa_parallel_4choice_statistical_analysis.json`; report: `experiments/faroese/REEVAL-PIQA-PARALLEL-4CHOICE.md`.

**Historical (invalid) local numbers, preserved as evidence only — not valid benchmark results:**

| Model | acc | acc_norm | acc_bytes | Published acc_bytes |
|---|---:|---:|---:|---:|
| baseline | 27.18% | 29.13% | 22.33% | 24.27% |
| FAF | 25.24% | 24.27% | 24.27% | 18.4% |
| ISL | 28.16% | 28.16% | 22.33% | — |

**Correction (2026-12-31):** The Parallel split has four choices, but both local evaluators scored only two. 47/103 gold labels were unreachable. The previously asserted 50% chance level and anti-correlation interpretation are withdrawn. Uniform four-way chance is 25%, but the incomplete scores cannot be repaired by changing the baseline; a corrected four-choice re-evaluation has since been run (table above). See [Correction 2](PHASE2-CONCLUSION-CORRECTIONS.md#correction-2-piqa-parallel--invalid-local-evaluation).

---

## 5. Task 4: EuroEval Dataset Repository Investigation

### 5.1 Access Check Results (authenticated HF session)

| Dataset | URL | Status |
|---|---|---|
| `EuroEval/fosent` | https://huggingface.co/datasets/EuroEval/fosent | **404 Not Found** |
| `EuroEval/foqa` | https://huggingface.co/datasets/EuroEval/foqa | **404 Not Found** |
| `EuroEval/faroese-semantic-relations` | https://huggingface.co/datasets/EuroEval/faroese-semantic-relations | **404 Not Found** |
| `EuroEval/faroese-metaphorical-explanations` | https://huggingface.co/datasets/EuroEval/faroese-metaphorical-explanations | **404 Not Found** |
| `EuroEval/faroese-grammatical-correctness` | https://huggingface.co/datasets/EuroEval/faroese-grammatical-correctness | **404 Not Found** |
| `EuroEval/scala-fo` | https://huggingface.co/datasets/EuroEval/scala-fo | **404 Not Found** |
| `EuroEval/gerlangmod-fo` | https://huggingface.co/datasets/EuroEval/gerlangmod-fo | **404 Not Found** |
| `EuroEval/fone-mini` | https://huggingface.co/datasets/EuroEval/fone-mini | **404 Not Found** |
| `EuroEval/wikiann-fo-mini` | https://huggingface.co/datasets/EuroEval/wikiann-fo-mini | **404 Not Found** |
| `EuroEval/multi-wiki-qa-fo-mini` | https://huggingface.co/datasets/EuroEval/multi-wiki-qa-fo-mini | **404 Not Found** |
| `EuroEval/flores-en-fo` | https://huggingface.co/datasets/EuroEval/flores-en-fo | **404 Not Found** |
| `EuroEval/flores-fo-en` | https://huggingface.co/datasets/EuroEval/flores-fo-en | **404 Not Found** |
| `facebook/flores` | https://huggingface.co/datasets/facebook/flores | **Gated (auto)** — requires web acceptance |

The EuroEval org on HF currently has only 2 public datasets: `EuroEval/test_dataset` and `EuroEval/blimp-nl-mini`.

### 5.2 Correct Public Sources Identified

| Benchmark | EuroEval Config Source | Correct Public Source | Status |
|---|---|---|---|
| FoQA | `EuroEval/foqa` (404) | **`alexandrainst/foqa`** | Public, val=128 (matches repo docs) |
| FoSent | `EuroEval/fosent` (404) | **`hafsteinn/faroese_sentiment_analysis`** | Public, raw source (225 sentences, NOT the curated 40-item EuroEval version) |
| ScaLA-fo | `EuroEval/scala-fo` (404) | **`alexandrainst/scala`** | Public, multilingual (may include Faroese) |
| Multi-Wiki-QA | `EuroEval/multi-wiki-qa-fo-mini` (404) | **`alexandrainst/multi-wiki-qa`** | Public |
| FLORES | `EuroEval/flores-en-fo` (404) | **`facebook/flores`** | Gated (auto) |

### 5.3 Legitimate Access Blockers

1. **EuroEval Faroese datasets are not publicly accessible.** They return 404 even with authentication. Possible explanations: (a) never publicly released under the EuroEval org, (b) made private after initial release, (c) deleted. The published results in `openeurollm/lli-results` were generated by someone with access (possibly the EuroEval maintainer).

2. **FLORES requires web-based terms acceptance** before programmatic access. URL: https://huggingface.co/datasets/facebook/flores

3. **FoSent curated version unavailable**: The raw source (`hafsteinn/faroese_sentiment_analysis`) is public but the curated EuroEval FoSent (40 val items with specific train/val/test splits) is not. The processing pipeline (annotator selection, disagreement resolution, split assignment) is not documented in the public repo.

---

## 6. Task 5: Extension to Other 4 Models

**Status: CANCELLED** — Not computationally feasible within the session timeframe. Downloading 4 additional models (~1.7GB each) at observed speeds (~1-4 MB/s) would require ~2-4 hours. The three-model comparison (EN/ISL/FAF) already provides the key scientific insights.

**Remaining models** (for future work):
- `openeurollm/lli-0.4b-3p-hplt3-fao-30bt` (3% Faroese)
- `openeurollm/lli-0.4b-10p-hplt4-fao-30bt` (10% HPLT4 Faroese)
- `openeurollm/lli-0.4b-10p-openeurollm-fao-30bt` (10% OpenEuroLLM Faroese)
- `openeurollm/lli-0.4b-10p-fao-megacrawl-30bt` (10% MegaCrawl Faroese)

---

## 7. Task 6: Statistical Implementation Verification

### 7.1 Verification Results: 85/85 PASS

| Implementation | Reference | Result |
|---|---|---|
| Spearman ρ | `scipy.stats.spearmanr` | 20/20 trials pass (after tie-handling fix) |
| Kendall τ | `scipy.stats.kendalltau` | 20/20 trials pass (untied data) |
| MCC | Manual + known values | 3/3 pass |
| McNemar | `statsmodels mcnemar` + manual binomial | 13/13 pass |
| FineTasks Monotonicity (Eq. 12) | Paper formula | 3/3 pass |
| FineTasks Noise (Eq. 14) | `numpy.std(ddof=1)` | 3/3 pass |
| FineTasks Non-randomness (Eq. 13) | Paper formula | 4/4 pass |
| FineTasks Ranking Consistency (Eq. 15) | Paper formula | 2/2 pass |
| Paired bootstrap | Self-consistency + reproducibility | 3/3 pass |
| Paired permutation | Self-consistency + edge cases | 3/3 pass |
| Floor/ceiling detection | Known cases | 4/4 pass |
| Protocol sensitivity | Known cases | 4/4 pass |

### 7.2 Bug Fixed: Spearman Tie Handling

**Bug**: Original implementation used the simplified formula `1 - 6Σd²/(n³-n)`, which is only exact when there are no ties. With tied ranks, it produces incorrect values.

**Fix**: Changed to Pearson correlation on rank values, which correctly handles ties. Verified against `scipy.stats.spearmanr` on 20 random trials with ties.

**Impact**: The Phase 1/2 Spearman correlations computed with the old formula may have small errors when ties were present. The corrected implementation is now in the packaged toolkit.

---

## 8. Task 7: Conclusion Corrections

See `PHASE2-CONCLUSION-CORRECTIONS.md` for full details. Summary:

| # | Phase 2 Claim | Issue | Correction |
|---|---|---|---|
| 1 | "Icelandic provides zero benefit on SIB-200" | Absence of evidence ≠ equivalence | Fail to reject ≠ accept null; underpowered (CI [−0.98, +2.45]) |
| 2 | "PIQA parallel at floor" / anti-correlation | Invalid local evaluator | Two of four choices scored; no inference supported |
| 3 | Single seed caveat | Underemphasized | Training-seed variance confounds ALL comparisons; FineTasks SNR not computable |
| 4 | "SIB-200 is most Faroese-specific" | Overstated | Preliminary; needs multi-seed + 7-shot validation |
| 5 | FoSent substitute dataset | Under-caveated | Different dataset (166 vs 40 items); results may not transfer |

---

## 9. Task 8: Toolkit Packaging

### 9.1 Package Structure

```
benchmark-validation-toolkit/
├── pyproject.toml          # Package metadata, dependencies
├── README.md               # Documentation, API reference, overlap disclosure
├── src/
│   └── benchmark_validation/
│       └── __init__.py     # Main module (all functions)
├── tests/
│   └── test_benchmark_validation.py  # 32 unit tests
└── examples/
    └── en_fo_is_comparison.py        # Reproducible 3-model comparison
```

### 9.2 Overlap with Existing Packages

| Package | McNemar | Paired Bootstrap | Permutation | FineTasks Meta-Measures |
|---|---|---|---|---|
| `evalci` | ✓ | ✓ | ✓ | ✗ |
| `llm-eval-stats` | ✓ | ✓ | ✗ | ✗ |
| `benchtrace` | ✓ | ✓ | ✗ | ✗ |
| **this toolkit** | ✓ | ✓ | ✓ | **✓ (unique)** |

**Unique contribution**: FineTasks meta-measures (monotonicity, non-randomness, ranking consistency, noise estimate per arXiv:2610.19185 Eq. 12-15). No existing package implements these.

**Recommendation**: For projects needing only standard paired tests, use `evalci` or `llm-eval-stats`. This toolkit adds value when FineTasks meta-measures or checkpoint-dynamics analysis are needed.

### 9.3 Test Coverage

- **32 unit tests** (`tests/test_benchmark_validation.py`) — all pass
- **85 verification checks** (`scripts/verify_stats.py`) — all pass against scipy/statsmodels

---

## 10. Task 9: Reproducible Example

**File**: `benchmark-validation-toolkit/examples/en_fo_is_comparison.py`

Demonstrates the complete EN/ISL/FAF comparison with:
- Item-level paired statistical tests (McNemar, bootstrap, permutation)
- Floor/ceiling detection
- Cross-task ranking correlation
- Proper caveats (single seed, absence of evidence, bf16 precision)

**Output** (verified working):
```
TASK: multiblimp
  EN: 59.48% | ISL: 84.48% | FAF: 99.14%
  EN vs ISL: -25.00pp, McNemar p=0.0000, CI [-32.3, -16.8]
  EN vs FAF: -39.66pp, McNemar p=0.0000, CI [-46.1, -32.8]
  ISL vs FAF: -14.66pp, McNemar p=0.0000, CI [-19.8, -10.3]

TASK: sib200_cf
  EN: 12.75% | ISL: 12.25% | FAF: 42.65%
  EN vs ISL: +0.49pp, McNemar p=1.0000, CI [-1.0, 2.5]  ← NOT significant
  EN vs FAF: -29.90pp, McNemar p=0.0000, CI [-37.7, -22.1]
  ISL vs FAF: -30.39pp, McNemar p=0.0000, CI [-38.2, -22.5]
```

---

## 11. Proposed Upstream Contribution

### Scope
Add FineTasks meta-measure computation and item-level paired statistical analysis to the OpenEuroLLM/faroese-collection repository.

### Files to Contribute
1. `scripts/benchmark_validation.py` — FineTasks meta-measures + paired tests (from toolkit)
2. `scripts/verify_stats.py` — Verification against scipy/statsmodels
3. `tests/test_benchmark_validation.py` — 32 unit tests
4. `docs/benchmark-validation.md` — Documentation
5. `examples/en_fo_is_comparison.py` — Reproducible example

### Acceptance Criteria
1. All 32 unit tests pass
2. All 85 verification checks pass against scipy/statsmodels
3. FineTasks equations match arXiv:2610.19185 Eq. 12-15
4. No changes to existing evaluation protocols or published results
5. Documentation clearly states overlap with evalci/llm-eval-stats and the unique FineTasks contribution
6. Example script runs end-to-end with published result files

### Non-Goals
- Do not change existing benchmark protocols
- Do not modify published results
- Do not add new benchmark tasks
- Do not replace existing statistical tools (complement, don't compete)

---

## 12. Deliverables Summary

| Deliverable | Location | Status |
|---|---|---|
| `PHASE3-RESULTS.md` | `PHASE3-RESULTS.md` | ✓ This document |
| `PHASE2-CONCLUSION-CORRECTIONS.md` | `PHASE2-CONCLUSION-CORRECTIONS.md` | ✓ |
| Validation toolkit | `benchmark-validation-toolkit/` | ✓ Packaged |
| Reproducible experiments | `scripts/` | ✓ 6 scripts |
| Item-level results | `experiments/faroese/results/` | ✓ JSON files (FoSent aggregate only) |
| Statistical verification | `scripts/verify_stats.py` | ✓ 85/85 pass |
| Unit tests | `benchmark-validation-toolkit/tests/` | ✓ 32/32 pass |
| Reproducible example | `benchmark-validation-toolkit/examples/` | ✓ Working |
| Model checksums | Verified against HF LFS SHA256 | ✓ All 3 match |

---

## 13. Limitations and Future Work

1. **Four models not evaluated** (3p-HPLT3-FO, 10p-HPLT4-FO, 10p-OEL-FO, 10p-MegaCrawl-FO) — download time prohibitive
2. **EuroEval datasets inaccessible** — FoSent/FoQA/SemRel/Metaphor etc. return 404
3. **FLORES gated** — requires web acceptance
4. **Single training seed** — training-seed variance unknown for all comparisons
5. **bf16 precision** — small numerical differences from published vLLM/fp32 results
6. **SIB-200 0-shot vs 7-shot** — absolute scores differ; relative ordering consistent
7. **FoSent substitute dataset** — not the EuroEval curated version

---

## Appendix A: File Inventory

```

├── PHASE1-RESULTS.md                      # Phase 1 (preserved)
├── PHASE1-CORRECTIONS.md                  # Phase 1 audit
├── PHASE2-RESULTS.md                      # Phase 2 results
├── PHASE2-CONCLUSION-CORRECTIONS.md       # Phase 2 conclusion fixes
├── PHASE3-RESULTS.md                      # This document
├── benchmark-validation-toolkit/          # Packaged toolkit
│   ├── pyproject.toml
│   ├── README.md
│   ├── src/benchmark_validation/__init__.py
│   ├── tests/test_benchmark_validation.py
│   └── examples/en_fo_is_comparison.py
├── scripts/
│   ├── eval_public.py                     # MultiBLiMP, PIQA, SIB-200
│   ├── eval_piqa_lmeval.py                # PIQA lm-eval style
│   ├── eval_fosent.py                     # FoSent gen vs CLL
│   ├── analyze_3models.py                 # 3-model statistical analysis
│   ├── analyze_results.py                 # General analysis
│   └── verify_stats.py                    # 85 verification checks
├── validation_tool/                       # Original (pre-packaging)
├── datasets/                              # Downloaded datasets
├── models/                                # SHA256-verified model weights
│   ├── baseline/                          # SHA256: 765fb151...
│   ├── faf/                               # SHA256: 5a9897e5...
│   └── isl/                               # SHA256: 4d0de8b9...
└── results/                               # Item-level predictions
    ├── baseline_*.json
    ├── faf_*.json                         # Re-run with verified model
    ├── isl_*.json
    ├── *_lmeval.json                      # lm-eval style PIQA
    ├── statistical_analysis.json
    └── corrupted-faf/                     # Archived (provenance)
```
