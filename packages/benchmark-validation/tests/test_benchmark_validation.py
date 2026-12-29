"""Unit tests for benchmark_validation module."""

import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from benchmark_validation import (
    spearman_rho,
    kendall_tau,
    kendall_tau_a,
    kendall_tau_b,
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
    ValidationError,
    validate_item_results,
    validate_paired_results,
    validate_same_dataset,
)


# ============================================================================
# Rank correlation tests
# ============================================================================

def test_spearman_perfect_positive():
    assert abs(spearman_rho([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) - 1.0) < 1e-10


def test_spearman_perfect_negative():
    assert abs(spearman_rho([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) - (-1.0)) < 1e-10


def test_spearman_no_correlation():
    rho = spearman_rho([1, 2, 3, 4], [1, 3, 2, 4])
    assert -1.0 <= rho <= 1.0


def test_spearman_with_ties():
    rho = spearman_rho([1, 2, 2, 3], [1, 2, 3, 3])
    assert -1.0 <= rho <= 1.0


def test_spearman_length_mismatch():
    try:
        spearman_rho([1, 2, 3], [1, 2])
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_kendall_tau_a_perfect_positive():
    assert abs(kendall_tau_a([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) - 1.0) < 1e-10


def test_kendall_tau_a_perfect_negative():
    assert abs(kendall_tau_a([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) - (-1.0)) < 1e-10


def test_kendall_tau_a_known_value():
    x = [1, 2, 3, 4]
    y = [1, 3, 2, 4]
    tau = kendall_tau_a(x, y)
    # 5 concordant, 1 discordant -> tau-a = (5-1)/6 = 4/6 = 2/3
    assert abs(tau - 2/3) < 1e-10


def test_kendall_tau_b_no_ties_matches_tau_a():
    # When there are no ties, tau-a and tau-b are identical
    x = [1, 2, 3, 4, 5]
    y = [1, 3, 2, 5, 4]
    assert abs(kendall_tau_a(x, y) - kendall_tau_b(x, y)) < 1e-10


def test_kendall_tau_b_with_ties():
    # With ties, tau-b corrects for them
    # x has a tie: [1, 2, 2, 3]
    x = [1, 2, 2, 3]
    y = [1, 2, 3, 4]
    tau_b = kendall_tau_b(x, y)
    tau_a = kendall_tau_a(x, y)
    # tau-b should differ from tau-a when ties are present
    # tau-b divides by a smaller denominator, so |tau-b| >= |tau-a|
    assert abs(tau_b) >= abs(tau_a) - 1e-10
    assert -1.0 <= tau_b <= 1.0


def test_kendall_tau_b_all_tied():
    # All values tied in x -> denominator is 0 -> return 0
    x = [1, 1, 1, 1]
    y = [1, 2, 3, 4]
    tau_b = kendall_tau_b(x, y)
    assert tau_b == 0.0


def test_kendall_tau_default_is_b():
    x = [1, 2, 2, 3]
    y = [1, 2, 3, 4]
    assert abs(kendall_tau(x, y) - kendall_tau_b(x, y)) < 1e-10


def test_kendall_tau_variant_a():
    x = [1, 2, 3, 4]
    y = [1, 3, 2, 4]
    assert abs(kendall_tau(x, y, variant='a') - kendall_tau_a(x, y)) < 1e-10


def test_kendall_tau_invalid_variant():
    try:
        kendall_tau([1, 2], [1, 2], variant='x')
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_rank_values_with_ties():
    ranks = rank_values([10, 20, 20, 30])
    assert ranks[0] == 1.0
    assert ranks[1] == 2.5  # tied for 2nd/3rd (1-based: avg of 2 and 3)
    assert ranks[2] == 2.5
    assert ranks[3] == 4.0


def test_rank_values_no_ties():
    ranks = rank_values([30, 10, 20])
    assert ranks[0] == 3.0
    assert ranks[1] == 1.0
    assert ranks[2] == 2.0


# ============================================================================
# Input validation tests
# ============================================================================

def test_validate_item_results_empty():
    try:
        validate_item_results([], "test")
        assert False, "Should have raised ValidationError"
    except ValidationError as e:
        assert "empty" in str(e).lower()


def test_validate_item_results_duplicate_ids():
    results = [
        ItemResult(item_id='a', model='m', correct=True),
        ItemResult(item_id='b', model='m', correct=False),
        ItemResult(item_id='a', model='m', correct=True),  # duplicate
    ]
    try:
        validate_item_results(results, "test")
        assert False, "Should have raised ValidationError"
    except ValidationError as e:
        assert "duplicate" in str(e).lower()


def test_validate_item_results_empty_id():
    results = [ItemResult(item_id='', model='m', correct=True)]
    try:
        validate_item_results(results, "test")
        assert False, "Should have raised ValidationError"
    except ValidationError as e:
        assert "empty" in str(e).lower()


def test_validate_item_results_ok():
    results = [
        ItemResult(item_id='a', model='m', correct=True),
        ItemResult(item_id='b', model='m', correct=False),
    ]
    validate_item_results(results, "test")  # Should not raise


def test_validate_paired_results_no_common():
    a = [ItemResult(item_id='a', model='A', correct=True)]
    b = [ItemResult(item_id='b', model='B', correct=True)]
    try:
        validate_paired_results(a, b, "A", "B")
        assert False, "Should have raised ValidationError"
    except ValidationError as e:
        assert "no common" in str(e).lower()


def test_validate_paired_results_unpaired():
    a = [
        ItemResult(item_id='a', model='A', correct=True),
        ItemResult(item_id='b', model='A', correct=False),
    ]
    b = [
        ItemResult(item_id='a', model='B', correct=True),
        ItemResult(item_id='c', model='B', correct=False),
    ]
    try:
        validate_paired_results(a, b, "A", "B", require_all_paired=True)
        assert False, "Should have raised ValidationError"
    except ValidationError as e:
        assert "unpaired" in str(e).lower()


def test_validate_paired_results_allow_partial():
    a = [
        ItemResult(item_id='a', model='A', correct=True),
        ItemResult(item_id='b', model='A', correct=False),
    ]
    b = [
        ItemResult(item_id='a', model='B', correct=True),
        ItemResult(item_id='c', model='B', correct=False),
    ]
    common = validate_paired_results(a, b, "A", "B", require_all_paired=False)
    assert common == {'a'}


def test_validate_same_dataset_mismatch():
    meta_a = {'dataset': 'sib200', 'dataset_revision': 'abc123'}
    meta_b = {'dataset': 'multiblimp', 'dataset_revision': 'def456'}
    try:
        validate_same_dataset(meta_a, meta_b, "A", "B")
        assert False, "Should have raised ValidationError"
    except ValidationError as e:
        assert "dataset mismatch" in str(e).lower()


def test_validate_same_dataset_revision_mismatch():
    meta_a = {'dataset': 'sib200', 'dataset_revision': 'abc123'}
    meta_b = {'dataset': 'sib200', 'dataset_revision': 'def456'}
    try:
        validate_same_dataset(meta_a, meta_b, "A", "B")
        assert False, "Should have raised ValidationError"
    except ValidationError as e:
        assert "revision mismatch" in str(e).lower()


def test_validate_same_dataset_ok():
    meta_a = {'dataset': 'sib200', 'dataset_revision': 'abc123'}
    meta_b = {'dataset': 'sib200', 'dataset_revision': 'abc123'}
    validate_same_dataset(meta_a, meta_b, "A", "B")  # Should not raise


# ============================================================================
# FineTasks meta-measure tests
# ============================================================================

def _make_scores(model_scores: dict[str, list[float]], step_multiplier: int = 1000) -> list[CheckpointScore]:
    """Helper to create CheckpointScore list from dict of model -> scores."""
    scores = []
    for model, vals in model_scores.items():
        for i, v in enumerate(vals):
            scores.append(CheckpointScore(
                model=model,
                checkpoint=f'ckpt_{i}',
                step=i * step_multiplier,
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
    noise, details = compute_noise(scores, k=5)
    assert abs(noise - 0.0) < 1e-10
    assert 'note' in details
    assert 'checkpoint' in details['note'].lower()


def test_noise_is_checkpoint_not_seed_variance():
    # Verify the noise details explicitly state this is checkpoint noise
    scores = _make_scores({
        'model_a': [10, 30, 50, 78, 80, 80, 79, 81],
    })
    noise, details = compute_noise(scores, k=5)
    assert noise is not None
    assert 'note' in details
    assert 'not training-seed' in details['note'].lower()


def test_non_randomness_basic():
    scores = _make_scores({
        'model_a': [10, 30, 50, 78, 80, 80, 79, 81],
        'model_b': [5, 20, 40, 58, 60, 60, 59, 61],
    })
    nonrand, details = compute_non_randomness(scores, chance_baseline=0.0, k=5)
    assert nonrand is not None
    assert nonrand > 0
    assert details['best_final'] == 81.0
    assert details['noise_type'] == 'checkpoint_noise (Eq. 14), not training-seed variance'


def test_ranking_consistency_stable():
    # All models have the same token budget, rankings never change
    scores = _make_scores({
        'model_a': [50, 60, 70, 80, 90],
        'model_b': [40, 50, 60, 70, 80],
        'model_c': [30, 40, 50, 60, 70],
    })
    rc, details = compute_ranking_consistency(scores, skip_first_window=False)
    assert rc is not None
    assert abs(rc - 1.0) < 1e-10


def test_ranking_consistency_unstable():
    # Rankings reverse between consecutive checkpoints
    scores = _make_scores({
        'model_a': [90, 10, 90, 10, 90],
        'model_b': [10, 90, 10, 90, 10],
    })
    rc, _ = compute_ranking_consistency(scores, skip_first_window=False)
    assert rc is not None
    assert abs(rc - (-1.0)) < 1e-10


def test_ranking_consistency_skip_first_window():
    # First window has unstable rankings, later windows are stable
    # Model budgets: all end at step 4000
    # Half of min budget = 2000, so first window is (0, 2000]
    scores = _make_scores({
        'model_a': [10, 90, 70, 80, 90],   # step 0,1000,2000,3000,4000
        'model_b': [90, 10, 60, 70, 80],
        'model_c': [50, 50, 50, 60, 70],
    })
    # With skip_first_window=True, the first window (0,2000] is skipped
    rc_skip, details_skip = compute_ranking_consistency(scores, skip_first_window=True)
    rc_no_skip, details_no_skip = compute_ranking_consistency(scores, skip_first_window=False)
    assert rc_skip is not None
    assert rc_no_skip is not None
    # They should differ because different windows are used
    assert details_skip.get('skipped_first_window') is True


def test_ranking_consistency_different_token_budgets():
    # Models with different token budgets — tests window alignment
    scores = []
    # Model A: 5 checkpoints, budget 5000
    for i, v in enumerate([50, 60, 70, 80, 90]):
        scores.append(CheckpointScore(model='A', checkpoint=f'a_{i}', step=(i+1)*1000, score=v))
    # Model B: 3 checkpoints, budget 3000
    for i, v in enumerate([40, 55, 70]):
        scores.append(CheckpointScore(model='B', checkpoint=f'b_{i}', step=(i+1)*1000, score=v))
    # Model C: 5 checkpoints, budget 5000
    for i, v in enumerate([30, 45, 60, 70, 80]):
        scores.append(CheckpointScore(model='C', checkpoint=f'c_{i}', step=(i+1)*1000, score=v))

    rc, details = compute_ranking_consistency(scores, skip_first_window=False)
    assert rc is not None
    assert 'budgets' in details
    assert details['budgets']['A'] == 5000
    assert details['budgets']['B'] == 3000
    assert details['budgets']['C'] == 5000
    assert details['min_budget'] == 3000


def test_ranking_consistency_tau_variant():
    scores = _make_scores({
        'model_a': [50, 60, 70, 80, 90],
        'model_b': [40, 50, 60, 70, 80],
    })
    rc_a, details_a = compute_ranking_consistency(scores, skip_first_window=False, tau_variant='a')
    rc_b, details_b = compute_ranking_consistency(scores, skip_first_window=False, tau_variant='b')
    assert details_a['tau_variant'] == 'a'
    assert details_b['tau_variant'] == 'b'
    # With no ties, tau-a and tau-b give the same result
    assert abs(rc_a - rc_b) < 1e-10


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
    assert result.noise is not None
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
    mcc = mcc_from_confusion(25, 25, 25, 25)
    assert abs(mcc - 0.0) < 1e-10


def test_accuracy_basic():
    assert abs(accuracy_from_confusion(30, 40, 10, 20) - 0.7) < 1e-10


def test_confusion_matrix_binary():
    preds = [True, True, False, False, True]
    refs = [True, False, False, True, True]
    tp, tn, fp, fn = confusion_matrix_binary(preds, refs)
    assert tp == 2
    assert tn == 1
    assert fp == 1
    assert fn == 1


def test_confusion_matrix_length_mismatch():
    try:
        confusion_matrix_binary([True, False], [True])
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


# ============================================================================
# Paired statistical test tests
# ============================================================================

def _make_item_results(model: str, correct_pattern: list[bool]) -> list[ItemResult]:
    return [
        ItemResult(item_id=f'item_{i}', model=model, correct=c)
        for i, c in enumerate(correct_pattern)
    ]


def test_mcnemar_no_difference():
    a = _make_item_results('A', [True, True, False, False, True])
    b = _make_item_results('B', [True, True, False, False, True])
    result = mcnemar_test(a, b)
    assert result['n_discordant'] == 0
    assert result['p_value'] == 1.0


def test_mcnemar_clear_difference():
    a = _make_item_results('A', [False] * 20 + [True] * 5)
    b = _make_item_results('B', [True] * 20 + [False] * 5)
    result = mcnemar_test(a, b)
    assert result['b01'] == 20
    assert result['b10'] == 5
    assert result['p_value'] < 0.05
    assert result['effect_direction'] == 'B_better'


def test_mcnemar_small_sample_not_significant():
    a = _make_item_results('A', [False, False, True, True, True])
    b = _make_item_results('B', [True, True, True, True, True])
    result = mcnemar_test(a, b)
    assert result['n_discordant'] == 2
    assert result['p_value'] > 0.05


def test_mcnemar_validates_duplicates():
    a = [
        ItemResult(item_id='x', model='A', correct=True),
        ItemResult(item_id='x', model='A', correct=False),  # duplicate
    ]
    b = [ItemResult(item_id='x', model='B', correct=True)]
    try:
        mcnemar_test(a, b, validate=True)
        assert False, "Should have raised ValidationError"
    except ValidationError:
        pass


def test_mcnemar_validates_unpaired():
    a = _make_item_results('A', [True, False, True])
    b = [ItemResult(item_id='item_0', model='B', correct=True)]
    try:
        mcnemar_test(a, b, validate=True)
        assert False, "Should have raised ValidationError"
    except ValidationError:
        pass


def test_paired_bootstrap_ci():
    a = _make_item_results('A', [True] * 80 + [False] * 20)
    b = _make_item_results('B', [True] * 50 + [False] * 50)

    def accuracy_fn(results):
        return sum(1 for r in results if r.correct) / len(results) * 100

    result = paired_bootstrap_ci(a, b, accuracy_fn, n_resamples=1000, seed=42)
    assert result['observed_delta'] == 30.0
    assert result['ci_lower'] > 0
    assert result['ci_excludes_zero'] is True
    assert result['paired'] is True


def test_paired_bootstrap_validates_input():
    a = [ItemResult(item_id='x', model='A', correct=True)]
    b = [ItemResult(item_id='y', model='B', correct=True)]

    def accuracy_fn(results):
        return sum(1 for r in results if r.correct) / len(results) * 100

    try:
        paired_bootstrap_ci(a, b, accuracy_fn, validate=True)
        assert False, "Should have raised ValidationError"
    except ValidationError:
        pass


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
    assert result['kendall_tau_variant'] == 'b'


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
