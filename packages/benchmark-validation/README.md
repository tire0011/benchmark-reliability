# benchmark-validation

FineTasks meta-measures and paired statistical comparisons for LLM benchmark validation.

## Overview

This toolkit implements the **FineTasks meta-measures** (arXiv:2610.19185, "How to Evaluate When You Don't Know How to Evaluate?") for assessing benchmark reliability, plus paired statistical comparisons for item-level model comparison.

### Unique Features (not available in existing packages)

| Feature | Description | Reference |
|---|---|---|
| **Monotonicity** (Eq. 12) | Per-model Spearman ρ between training steps and scores, averaged | FineTasks / arXiv:2610.19185 |
| **Non-randomness** (Eq. 13) | (best_final − chance) / checkpoint-noise | FineTasks / arXiv:2610.19185 |
| **Noise estimate** (Eq. 14) | Avg std over last K=5 checkpoints | FineTasks / arXiv:2610.19185 |
| **Ranking consistency** (Eq. 15) | Adjacent-checkpoint Kendall τ, first window skipped | FineTasks / arXiv:2610.19185 |
| **Floor/ceiling detection** | Automatic detection of floor and ceiling effects | This toolkit |
| **Protocol sensitivity** | Rank correlation between evaluation protocols | This toolkit |

### Overlap with Existing Packages

For standard paired statistical tests (McNemar, paired bootstrap, permutation tests), consider also:
- [`evalci`](https://arxiv.org/abs/2607.04429) — comprehensive statistical comparison library
- [`llm-eval-stats`](https://github.com/leo-statai/llm-eval-stats) — CIs, paired comparisons, sample size planning
- [`benchtrace`](https://pypi.org/project/benchtrace/) — trace-first evaluation with statistical tests

This toolkit's McNemar, paired bootstrap, and permutation implementations are verified against `scipy` and `statsmodels` (see `scripts/verify_stats.py` in the Phase 3 results).

## Installation

```bash
pip install -e .
# Or with verification dependencies:
pip install -e ".[verify]"
```

## Quick Start

```python
from benchmark_validation import (
    CheckpointScore,
    compute_all_meta_measures,
    ItemResult,
    mcnemar_test,
    paired_bootstrap_ci,
)

# FineTasks meta-measures from checkpoint scores
scores = [
    CheckpointScore(model='model_a', checkpoint='ckpt_1000', step=1000, score=45.0),
    CheckpointScore(model='model_a', checkpoint='ckpt_2000', step=2000, score=52.0),
    CheckpointScore(model='model_a', checkpoint='ckpt_3000', step=3000, score=58.0),
    CheckpointScore(model='model_b', checkpoint='ckpt_1000', step=1000, score=40.0),
    CheckpointScore(model='model_b', checkpoint='ckpt_2000', step=2000, score=48.0),
    CheckpointScore(model='model_b', checkpoint='ckpt_3000', step=3000, score=55.0),
]
result = compute_all_meta_measures(scores, 'my_benchmark', chance_baseline=25.0)
print(f"Monotonicity: {result.monotonicity:.3f}")
print(f"Non-randomness: {result.non_randomness:.2f}")
print(f"Ranking consistency: {result.ranking_consistency:.3f}")

# Paired comparison from item-level predictions
results_a = [ItemResult(item_id='1', model='A', correct=True), ...]
results_b = [ItemResult(item_id='1', model='B', correct=False), ...]
mcnemar = mcnemar_test(results_a, results_b)
print(f"McNemar p-value: {mcnemar['p_value']:.4f}")
```

## API Reference

### Rank Correlations
- `spearman_rho(x, y)` — Spearman ρ with proper tie handling (verified against scipy)
- `kendall_tau(x, y)` — Kendall's τ-a (verified against scipy for untied data)
- `rank_values(vals)` — Average ranks with tie handling

### FineTasks Meta-Measures
- `compute_monotonicity(scores)` — Eq. 12
- `compute_noise(scores, k=5)` — Eq. 14
- `compute_non_randomness(scores, chance_baseline, k=5)` — Eq. 13
- `compute_ranking_consistency(scores, skip_first_window=True)` — Eq. 15
- `compute_all_meta_measures(scores, benchmark, ...)` — All of the above

### Paired Statistical Tests
- `mcnemar_test(results_a, results_b)` — Exact binomial McNemar test
- `paired_bootstrap_ci(results_a, results_b, metric_fn, n_resamples=2000)` — Paired bootstrap CI
- `paired_permutation_test(results_a, results_b, metric_fn, n_permutations=2000)` — Paired permutation test

### Other
- `detect_floor_ceiling(scores, chance_level, ceiling_level)` — Floor/ceiling detection
- `protocol_sensitivity(scores_a, scores_b)` — Protocol comparison
- `mcc_from_confusion(tp, tn, fp, fn)` — Matthews Correlation Coefficient

## Verification

All statistical implementations are verified against reference implementations:
- Spearman ρ vs `scipy.stats.spearmanr` (20 randomized trials)
- Kendall τ-a vs manual calculation (20 trials); τ-b vs `scipy.stats.kendalltau` (30 trials with ties)
- McNemar vs `statsmodels.stats.contingency_tables.mcnemar` and manual binomial
- MCC vs `sklearn.metrics.matthews_corrcoef` and known values
- FineTasks equations verified against the paper (arXiv:2610.19185, Eq. 12-15)
- Input validation (duplicate IDs, unpaired observations, dataset mismatch)

Total: 142 verification checks pass. Run: `python scripts/verify_stats.py`

## Running Tests

```bash
python -m pytest tests/ -v
# 58 unit tests
```

## License

Apache-2.0
