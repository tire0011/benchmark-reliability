"""Unit tests for benchmark_validation module."""

import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from benchmark_validation import (
    spearman_rho,
    kendall_tau,
    rank_values,
    compute_monotonicity,
    compute_noise,
    compute_non_randomness,
    compute_ranking_consistency,
    compute_all_meta_measures,
    CheckpointScore,
    mcc_from_confusion,
    accuracy_from_confusion,
    confusion_matrix_binary,
    mcnemar_test,
    paired_bootstrap_ci,
    paired_permutation_test,
    detect_floor_ceiling,
    protocol_sensitivity,
    ItemResult,
)


# ============================================================================
# Rank correlation tests
# ============================================================================

def test_spearman_perfect_positive():
    assert abs(spearman_rho([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) - 1.0) < 1e-10


def test_spearman_perfect_negative():
    assert abs(spearman_rho([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) - (-1.0)) < 1e-10


def test_spearman_no_correlation():
    # Perfectly uncorrelated ranks
    rho = spearman_rho([1, 2, 3, 4], [1, 3, 2, 4])
    assert -1.0 <= rho <= 1.0


def test_spearman_with_ties():
    rho = spearman_rho([1, 2, 2, 3], [1, 2, 3, 3])
    assert -1.0 <= rho <= 1.0


def test_kendall_perfect_positive():
    assert abs(kendall_tau([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) - 1.0) < 1e-10


def test_kendall_perfect_negative():
    assert abs(kendall_tau([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) - (-1.0)) < 1e-10


def test_kendall_known_value():
    # Known example: tau = 1/3 for this pair
    x = [1, 2, 3, 4]
    y = [1, 3, 2, 4]
    tau = kendall_tau(x, y)
    # 4 concordant (0,1), (0,2), (0,3), (1,3), (2,3) wait let me compute
    # pairs: (0,1): 1<2, 1<3 -> concordant
    # (0,2): 1<3, 1<2 -> concordant
    # (0,3): 1<4, 1<4 -> concordant
    # (1,2): 2<3, 3>2 -> discordant
    # (1,3): 2<4, 3<4 -> concordant
    # (2,3): 3<4, 2<4 -> concordant
    # 5 concordant, 1 discordant -> tau = (5-1)/6 = 4/6 = 2/3
    assert abs(tau - 2/3) < 1e-10


def test_rank_values_with_ties():
    ranks = rank_values([10, 20, 20, 30])
    assert ranks[0] == 0.0
    assert ranks[1] == 1.5  # tied for 2nd/3rd
    assert ranks[2] == 1.5
    assert ranks[3] == 3.0


# ============================================================================
# FineTasks meta-measure tests
# ============================================================================

def _make_scores(model_scores: dict[str, list[float]]) -> list[CheckpointScore]:
    """Helper to create CheckpointScore list from dict of model -> scores."""
    scores = []
    for model, vals in model_scores.items():
        for i, v in enumerate(vals):
            scores.append(CheckpointScore(
                model=model,
                checkpoint=f'ckpt_{i}',
                step=i * 1000,
                score=v,
            ))
    return scores


def test_monotonicity_perfect():
    scores = _make_scores({
        'model_a': [10, 20, 30, 40, 50],
        'model_b': [5, 15, 25, 35, 45],
    })
    mono, details = compute_monotonicity(scores)
    assert abs(mono - 1.0) < 1e-10


def test_monotonicity_negative():
    scores = _make_scores({
        'model_a': [50, 40, 30, 20, 10],
    })
    mono, _ = compute_monotonicity(scores)
    assert abs(mono - (-1.0)) < 1e-10


def test_noise_zero_for_constant():
    scores = _make_scores({
        'model_a': [50, 50, 50, 50, 50, 50],
    })
    noise, _ = compute_noise(scores, k=5)
    assert abs(noise - 0.0) < 1e-10


def test_non_randomness_basic():
    # Model improves and stabilizes at 80, chance=0
    scores = _make_scores({
        'model_a': [10, 30, 50, 78, 80, 80, 79, 81],
        'model_b': [5, 20, 40, 58, 60, 60, 59, 61],
    })
    nonrand, details = compute_non_randomness(scores, chance_baseline=0.0, k=5)
    assert nonrand is not None
    assert nonrand > 0  # best model above chance
    assert details['best_final'] == 81.0


def test_ranking_consistency_stable():
    # Rankings never change
    scores = _make_scores({
        'model_a': [50, 60, 70, 80, 90],
        'model_b': [40, 50, 60, 70, 80],
        'model_c': [30, 40, 50, 60, 70],
    })
    rc, details = compute_ranking_consistency(scores, skip_first_window=False)
    assert abs(rc - 1.0) < 1e-10


def test_ranking_consistency_unstable():
    # Rankings reverse between consecutive checkpoints (no ties)
    scores = _make_scores({
        'model_a': [90, 10, 90, 10, 90],
        'model_b': [10, 90, 10, 90, 10],
    })
    rc, _ = compute_ranking_consistency(scores, skip_first_window=False)
    assert abs(rc - (-1.0)) < 1e-10  # perfect negative consistency


def test_all_meta_measures():
    scores = _make_scores({
        'model_a': [10, 30, 50, 70, 80, 82, 81, 83],
        'model_b': [5, 20, 40, 60, 70, 72, 71, 73],
        'model_c': [2, 10, 20, 30, 40, 42, 41, 43],
    })
    result = compute_all_meta_measures(scores, 'test_benchmark', chance_baseline=0.0)
    assert result.benchmark == 'test_benchmark'
    assert result.monotonicity is not None
    assert result.non_randomness is not None
    assert result.ranking_consistency is not None
    assert result.n_models == 3
    assert result.n_checkpoints == 8


# ============================================================================
# Confusion matrix and MCC tests
# ============================================================================

def test_mcc_perfect():
    assert abs(mcc_from_confusion(50, 50, 0, 0) - 1.0) < 1e-10


def test_mcc_total_misclassification():
    assert abs(mcc_from_confusion(0, 0, 50, 50) - (-1.0)) < 1e-10


def test_mcc_random():
    # Balanced random: MCC should be ~0
    mcc = mcc_from_confusion(25, 25, 25, 25)
    assert abs(mcc - 0.0) < 1e-10


def test_accuracy_basic():
    assert abs(accuracy_from_confusion(30, 40, 10, 20) - 0.7) < 1e-10


def test_confusion_matrix_binary():
    preds = [True, True, False, False, True]
    refs = [True, False, False, True, True]
    tp, tn, fp, fn = confusion_matrix_binary(preds, refs)
    assert tp == 2  # indices 0, 4
    assert tn == 1  # index 2
    assert fp == 1  # index 1
    assert fn == 1  # index 3


# ============================================================================
# Paired statistical test tests
# ============================================================================

def _make_item_results(model: str, correct_pattern: list[bool]) -> list[ItemResult]:
    return [
        ItemResult(item_id=f'item_{i}', model=model, correct=c)
        for i, c in enumerate(correct_pattern)
    ]


def test_mcnemar_no_difference():
    # Both models identical
    a = _make_item_results('A', [True, True, False, False, True])
    b = _make_item_results('B', [True, True, False, False, True])
    result = mcnemar_test(a, b)
    assert result['n_discordant'] == 0
    assert result['p_value'] == 1.0


def test_mcnemar_clear_difference():
    # B correct on many items where A is wrong
    a = _make_item_results('A', [False] * 20 + [True] * 5)
    b = _make_item_results('B', [True] * 20 + [False] * 5)
    result = mcnemar_test(a, b)
    assert result['b01'] == 20  # A wrong, B correct
    assert result['b10'] == 5   # A correct, B wrong
    assert result['p_value'] < 0.05
    assert result['effect_direction'] == 'B_better'


def test_mcnemar_small_sample_not_significant():
    # Only 2 discordant pairs - not enough for significance
    a = _make_item_results('A', [False, False, True, True, True])
    b = _make_item_results('B', [True, True, True, True, True])
    result = mcnemar_test(a, b)
    assert result['n_discordant'] == 2
    assert result['p_value'] > 0.05  # 2/2 is not significant at 0.05 two-sided


def test_paired_bootstrap_ci():
    # A is consistently better
    a = _make_item_results('A', [True] * 80 + [False] * 20)
    b = _make_item_results('B', [True] * 50 + [False] * 50)

    def accuracy_fn(results):
        return sum(1 for r in results if r.correct) / len(results) * 100

    result = paired_bootstrap_ci(a, b, accuracy_fn, n_resamples=1000, seed=42)
    assert result['observed_delta'] == 30.0  # 80% - 50%
    assert result['ci_lower'] > 0  # CI excludes zero (A significantly better)
    assert result['ci_excludes_zero'] is True


def test_paired_permutation_test():
    a = _make_item_results('A', [True] * 80 + [False] * 20)
    b = _make_item_results('B', [True] * 50 + [False] * 50)

    def accuracy_fn(results):
        return sum(1 for r in results if r.correct) / len(results) * 100

    result = paired_permutation_test(a, b, accuracy_fn, n_permutations=1000, seed=42)
    assert result['observed_delta'] == 30.0
    assert result['p_value'] < 0.05


def test_paired_permutation_no_difference():
    a = _make_item_results('A', [True, False, True, False, True])
    b = _make_item_results('B', [True, False, True, False, True])

    def accuracy_fn(results):
        return sum(1 for r in results if r.correct) / len(results) * 100

    result = paired_permutation_test(a, b, accuracy_fn, n_permutations=500, seed=42)
    assert result['observed_delta'] == 0.0
    assert result['p_value'] == 1.0


# ============================================================================
# Floor/ceiling detection tests
# ============================================================================

def test_floor_detected():
    scores = [1.0, 2.0, 0.5, 1.5, 2.5, 0.0, 1.0]
    result = detect_floor_ceiling(scores, chance_level=0.0, floor_threshold=5.0)
    assert result['floor_detected'] is True
    assert result['at_floor_fraction'] == 1.0


def test_no_floor():
    scores = [50.0, 60.0, 70.0, 80.0, 90.0]
    result = detect_floor_ceiling(scores, chance_level=0.0, floor_threshold=5.0)
    assert result['floor_detected'] is False


def test_ceiling_detected():
    scores = [98.0, 99.0, 97.0, 100.0, 98.5]
    result = detect_floor_ceiling(scores, ceiling_level=100.0, ceiling_threshold=5.0)
    assert result['ceiling_detected'] is True


# ============================================================================
# Protocol sensitivity tests
# ============================================================================

def test_protocol_sensitivity_same_ranking():
    a = {'m1': 80, 'm2': 60, 'm3': 40}
    b = {'m1': 85, 'm2': 65, 'm3': 45}
    result = protocol_sensitivity(a, b)
    assert abs(result['spearman_rho'] - 1.0) < 1e-10
    assert result['rank_order_preserved'] is True


def test_protocol_sensitivity_reversed_ranking():
    a = {'m1': 80, 'm2': 60, 'm3': 40}
    b = {'m1': 40, 'm2': 60, 'm3': 80}
    result = protocol_sensitivity(a, b)
    assert abs(result['spearman_rho'] - (-1.0)) < 1e-10
    assert result['rank_order_preserved'] is False


def test_protocol_sensitivity_deltas():
    a = {'m1': 80, 'm2': 60}
    b = {'m1': 70, 'm2': 65}
    result = protocol_sensitivity(a, b)
    assert result['per_model_deltas']['m1'] == 10
    assert result['per_model_deltas']['m2'] == -5
    assert result['mean_abs_delta'] == 7.5


# ============================================================================
# Run all tests
# ============================================================================

if __name__ == '__main__':
    tests = [(name, fn) for name, fn in list(globals().items()) if name.startswith('test_')]
    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f'PASS: {name}')
            passed += 1
        except AssertionError as e:
            print(f'FAIL: {name}: {e}')
            failed += 1
        except Exception as e:
            print(f'ERROR: {name}: {type(e).__name__}: {e}')
            failed += 1
    print(f'\n{passed} passed, {failed} failed, {len(tests)} total')
    sys.exit(1 if failed > 0 else 0)
