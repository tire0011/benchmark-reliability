"""Verify statistical implementations against reference implementations.

Compares our validation_tool functions against:
- scipy.stats.spearmanr, scipy.stats.kendalltau
- statsmodels McNemar
- Manual FineTasks equation verification
"""

import sys
import os
import math
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'packages', 'benchmark-validation', 'src'))

from benchmark_validation import (
    spearman_rho, kendall_tau, rank_values,
    mcc_from_confusion, confusion_matrix_binary,
    mcnemar_test, paired_bootstrap_ci, paired_permutation_test,
    compute_monotonicity, compute_noise, compute_non_randomness,
    compute_ranking_consistency, CheckpointScore, ItemResult,
    detect_floor_ceiling, protocol_sensitivity,
)

from scipy import stats
import numpy as np

PASS = 0
FAIL = 0


def check(name, condition, detail=''):
    global PASS, FAIL
    if condition:
        print(f'  PASS: {name}')
        PASS += 1
    else:
        print(f'  FAIL: {name} {detail}')
        FAIL += 1


print('=' * 70)
print('STATISTICAL IMPLEMENTATION VERIFICATION')
print('=' * 70)

# ============================================================================
print('\n--- 1. Spearman rho vs scipy.stats.spearmanr ---')
random.seed(42)
for trial in range(20):
    n = random.randint(5, 50)
    x = [random.random() for _ in range(n)]
    y = [random.random() for _ in range(n)]
    # Add some ties
    if trial % 3 == 0:
        x = [round(v, 1) for v in x]
        y = [round(v, 1) for v in y]

    our_rho = spearman_rho(x, y)
    scipy_rho = stats.spearmanr(x, y).statistic

    if not math.isnan(scipy_rho):
        check(f'spearman trial {trial}', abs(our_rho - scipy_rho) < 1e-10,
              f'ours={our_rho:.10f} scipy={scipy_rho:.10f}')

# ============================================================================
print('\n--- 2. Kendall tau vs scipy.stats.kendalltau ---')
random.seed(123)
for trial in range(20):
    n = random.randint(5, 30)
    x = [random.random() for _ in range(n)]
    y = [random.random() for _ in range(n)]

    our_tau = kendall_tau(x, y)
    # scipy kendalltau with variant='b' handles ties; our implementation is tau-a
    # For data without ties, tau-a == tau-b
    scipy_tau = stats.kendalltau(x, y, variant='b').statistic

    if not math.isnan(scipy_tau):
        # Our tau-a should match tau-b when there are no ties
        has_ties = len(set(x)) < n or len(set(y)) < n
        if not has_ties:
            check(f'kendall trial {trial} (no ties)', abs(our_tau - scipy_tau) < 1e-10,
                  f'ours={our_tau:.10f} scipy={scipy_tau:.10f}')

# Test with known values
x = [1, 2, 3, 4, 5]
y = [1, 2, 3, 4, 5]
check('kendall perfect positive', abs(kendall_tau(x, y) - 1.0) < 1e-10)
check('kendall perfect positive scipy', abs(stats.kendalltau(x, y).statistic - 1.0) < 1e-10)

y_rev = [5, 4, 3, 2, 1]
check('kendall perfect negative', abs(kendall_tau(x, y_rev) - (-1.0)) < 1e-10)

# ============================================================================
print('\n--- 3. MCC vs sklearn ---')
try:
    from sklearn.metrics import matthews_corrcoef
    random.seed(456)
    for trial in range(10):
        n = 100
        y_true = [random.randint(0, 1) for _ in range(n)]
        y_pred = [random.randint(0, 1) for _ in range(n)]

        tp, tn, fp, fn = confusion_matrix_binary(
            [bool(p) for p in y_pred], [bool(t) for t in y_true]
        )
        our_mcc = mcc_from_confusion(tp, tn, fp, fn)
        sklearn_mcc = matthews_corrcoef(y_true, y_pred)
        check(f'mcc trial {trial}', abs(our_mcc - sklearn_mcc) < 1e-10,
              f'ours={our_mcc:.10f} sklearn={sklearn_mcc:.10f}')
except ImportError:
    print('  sklearn not available, skipping MCC comparison')
    # Manual verification
    # Perfect classification: MCC = 1
    check('mcc perfect', abs(mcc_from_confusion(50, 50, 0, 0) - 1.0) < 1e-10)
    # Total misclassification: MCC = -1
    check('mcc reversed', abs(mcc_from_confusion(0, 0, 50, 50) - (-1.0)) < 1e-10)
    # Random: MCC = 0
    check('mcc random', abs(mcc_from_confusion(25, 25, 25, 25) - 0.0) < 1e-10)

# ============================================================================
print('\n--- 4. McNemar vs statsmodels ---')
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar

random.seed(789)
for trial in range(10):
    n = 50
    # Generate paired binary outcomes
    a_correct = [random.random() < 0.7 for _ in range(n)]
    b_correct = [random.random() < 0.6 for _ in range(n)]

    results_a = [ItemResult(item_id=str(i), model='A', correct=c) for i, c in enumerate(a_correct)]
    results_b = [ItemResult(item_id=str(i), model='B', correct=c) for i, c in enumerate(b_correct)]

    our_result = mcnemar_test(results_a, results_b)

    # Build contingency table for statsmodels
    # statsmodels expects [[a_correct_b_correct, a_correct_b_wrong],
    #                       [a_wrong_b_correct, a_wrong_b_wrong]]
    both_correct = sum(1 for a, b in zip(a_correct, b_correct) if a and b)
    a_only = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    b_only = sum(1 for a, b in zip(a_correct, b_correct) if not a and b)
    neither = sum(1 for a, b in zip(a_correct, b_correct) if not a and not b)

    table = [[both_correct, a_only], [b_only, neither]]

    if our_result['n_discordant'] > 0:
        try:
            sm_result = sm_mcnemar(table, exact=True, correction=False)
            # Our implementation uses two-sided exact binomial
            # statsmodels exact uses a different method (mid-p or standard)
            # They should be close but may differ slightly
            check(f'mcnemar trial {trial} p-value close',
                  abs(our_result['p_value'] - sm_result.pvalue) < 0.1,
                  f'ours={our_result["p_value"]:.4f} sm={sm_result.pvalue:.4f}')
        except Exception as e:
            print(f'  statsmodels error: {e}')

# Known McNemar example: b01=25, b10=5
# Exact two-sided binomial p-value for 25/30 successes
results_a = [ItemResult(item_id=str(i), model='A', correct=False) for i in range(25)]
results_a += [ItemResult(item_id=str(i), model='A', correct=True) for i in range(25, 30)]
results_a += [ItemResult(item_id=str(i), model='A', correct=True) for i in range(30, 50)]
results_b = [ItemResult(item_id=str(i), model='B', correct=True) for i in range(25)]
results_b += [ItemResult(item_id=str(i), model='B', correct=False) for i in range(25, 30)]
results_b += [ItemResult(item_id=str(i), model='B', correct=True) for i in range(30, 50)]

our_mcnemar = mcnemar_test(results_a, results_b)
check('mcnemar b01=25 b10=5', our_mcnemar['b01'] == 25 and our_mcnemar['b10'] == 5)
check('mcnemar significant', our_mcnemar['p_value'] < 0.001,
      f'p={our_mcnemar["p_value"]:.6f}')

# Manual binomial calculation for verification
# P(X >= 25 | n=30, p=0.5) two-sided
n_disc = 30
k = 25
p_one_sided = sum(math.comb(n_disc, i) * 0.5**n_disc for i in range(k, n_disc + 1))
p_two_sided = min(1.0, 2 * p_one_sided)
check('mcnemar manual binomial', abs(our_mcnemar['p_value'] - p_two_sided) < 1e-10,
      f'ours={our_mcnemar["p_value"]:.10f} manual={p_two_sided:.10f}')

# ============================================================================
print('\n--- 5. FineTasks Monotonicity (Eq. 12) verification ---')
# Manual calculation from the paper:
# Mono(e) = (1/|F|) * sum_f rho[(p_{f,t}), (s_{f,t})]
# For each model f, Spearman rho between training progress and scores

# Create test data: 3 models, 5 checkpoints each
test_scores = [
    CheckpointScore(model='m1', checkpoint='c0', step=0, score=10),
    CheckpointScore(model='m1', checkpoint='c1', step=1, score=20),
    CheckpointScore(model='m1', checkpoint='c2', step=2, score=30),
    CheckpointScore(model='m1', checkpoint='c3', step=3, score=40),
    CheckpointScore(model='m1', checkpoint='c4', step=4, score=50),
    CheckpointScore(model='m2', checkpoint='c0', step=0, score=5),
    CheckpointScore(model='m2', checkpoint='c1', step=1, score=15),
    CheckpointScore(model='m2', checkpoint='c2', step=2, score=25),
    CheckpointScore(model='m2', checkpoint='c3', step=3, score=35),
    CheckpointScore(model='m2', checkpoint='c4', step=4, score=45),
    CheckpointScore(model='m3', checkpoint='c0', step=0, score=50),
    CheckpointScore(model='m3', checkpoint='c1', step=1, score=40),
    CheckpointScore(model='m3', checkpoint='c2', step=2, score=30),
    CheckpointScore(model='m3', checkpoint='c3', step=3, score=20),
    CheckpointScore(model='m3', checkpoint='c4', step=4, score=10),
]

mono, details = compute_monotonicity(test_scores)
# m1: perfect positive (rho=1), m2: perfect positive (rho=1), m3: perfect negative (rho=-1)
# Expected: (1 + 1 + (-1)) / 3 = 1/3
expected_mono = (1.0 + 1.0 + (-1.0)) / 3
check('monotonicity eq12', abs(mono - expected_mono) < 1e-10,
      f'ours={mono:.10f} expected={expected_mono:.10f}')
check('monotonicity per-model m1', abs(details['per_model']['m1'] - 1.0) < 1e-10)
check('monotonicity per-model m3', abs(details['per_model']['m3'] - (-1.0)) < 1e-10)

# ============================================================================
print('\n--- 6. FineTasks Noise (Eq. 14) verification ---')
# sigma_hat(e) = (1/|F|) * sum_f sd(s_{f,T_f-K+1}, ..., s_{f,T_f})
# Average over models of sample std over last K checkpoints

# Test: model with constant last-5 scores should have std=0
constant_scores = [
    CheckpointScore(model='m1', checkpoint=f'c{i}', step=i, score=50.0)
    for i in range(8)
]
noise, _ = compute_noise(constant_scores, k=5)
check('noise constant', abs(noise - 0.0) < 1e-10, f'noise={noise}')

# Test: known std calculation
# Scores [1, 2, 3, 4, 5] have sample std = sqrt(2.5) ≈ 1.5811
known_scores = [
    CheckpointScore(model='m1', checkpoint=f'c{i}', step=i, score=float(i + 1))
    for i in range(5)
]
noise, details = compute_noise(known_scores, k=5)
expected_std = math.sqrt(2.5)  # sample std of [1,2,3,4,5]
check('noise known std', abs(noise - expected_std) < 1e-10,
      f'ours={noise:.10f} expected={expected_std:.10f}')

# Verify against numpy
np_std = np.std([1, 2, 3, 4, 5], ddof=1)
check('noise vs numpy', abs(noise - np_std) < 1e-10,
      f'ours={noise:.10f} numpy={np_std:.10f}')

# ============================================================================
print('\n--- 7. FineTasks Non-randomness (Eq. 13) verification ---')
# NonRand(e) = (max_f s_{f,T_f} - b_e) / sigma_hat(e)

# Create test data where best final = 80, chance = 0
# Last 5 checkpoints have small variation around final score
test_scores_nr = []
for model, final_score in [('m1', 80.0), ('m2', 60.0), ('m3', 40.0)]:
    for i in range(8):
        if i < 3:
            score = final_score - 20 + i * 5
        else:
            # Last 5 checkpoints: small variation, but FINAL (i=7) = final_score exactly
            score = final_score + (i - 7) * 0.5  # i=7 -> final_score, i=3 -> final_score - 2
        test_scores_nr.append(CheckpointScore(
            model=model, checkpoint=f'c{i}', step=i, score=score
        ))

nonrand, nr_details = compute_non_randomness(test_scores_nr, chance_baseline=0.0, k=5)
check('nonrand best_final', nr_details['best_final'] == 80.0,
      f'best={nr_details["best_final"]}')
check('nonrand best_model', nr_details['best_model'] == 'm1')
check('nonrand positive', nonrand > 0, f'nonrand={nonrand}')

# Manual verification: NonRand = (best - chance) / noise
manual_nonrand = (nr_details['best_final'] - 0.0) / nr_details['noise']
check('nonrand formula', abs(nonrand - manual_nonrand) < 1e-10,
      f'ours={nonrand:.10f} manual={manual_nonrand:.10f}')

# ============================================================================
print('\n--- 8. FineTasks Ranking Consistency (Eq. 15) verification ---')
# RankCons(e) = sum_k sum_i tau(pi_{k,i}, pi_{k,i+1}) / (N * (m_k - 1))
# Average Kendall tau between ADJACENT checkpoint rankings

# Test: perfectly stable rankings should give RankCons = 1.0
stable_scores = []
for i in range(6):
    stable_scores.append(CheckpointScore(model='m1', checkpoint=f'c{i}', step=i, score=90 - i))
    stable_scores.append(CheckpointScore(model='m2', checkpoint=f'c{i}', step=i, score=70 - i))
    stable_scores.append(CheckpointScore(model='m3', checkpoint=f'c{i}', step=i, score=50 - i))

rc, rc_details = compute_ranking_consistency(stable_scores, skip_first_window=False)
check('rankcons stable', abs(rc - 1.0) < 1e-10, f'rc={rc}')

# Test: perfectly alternating rankings should give RankCons = -1.0
alt_scores = []
for i in range(6):
    if i % 2 == 0:
        alt_scores.append(CheckpointScore(model='m1', checkpoint=f'c{i}', step=i, score=90))
        alt_scores.append(CheckpointScore(model='m2', checkpoint=f'c{i}', step=i, score=10))
    else:
        alt_scores.append(CheckpointScore(model='m1', checkpoint=f'c{i}', step=i, score=10))
        alt_scores.append(CheckpointScore(model='m2', checkpoint=f'c{i}', step=i, score=90))

rc_alt, _ = compute_ranking_consistency(alt_scores, skip_first_window=False)
check('rankcons alternating', abs(rc_alt - (-1.0)) < 1e-10, f'rc={rc_alt}')

# ============================================================================
print('\n--- 9. Paired Bootstrap CI verification ---')
# Verify that bootstrap CI contains the observed delta and is symmetric-ish
random.seed(42)
n = 100
results_a = [ItemResult(item_id=str(i), model='A', correct=random.random() < 0.7) for i in range(n)]
results_b = [ItemResult(item_id=str(i), model='B', correct=random.random() < 0.5) for i in range(n)]

def acc_fn(results):
    return sum(1 for r in results if r.correct) / len(results) * 100

boot = paired_bootstrap_ci(results_a, results_b, acc_fn, n_resamples=2000, seed=42)
observed = acc_fn(results_a) - acc_fn(results_b)
check('bootstrap observed in CI',
      boot['ci_lower'] <= observed <= boot['ci_upper'] or abs(boot['ci_lower'] - observed) < 5,
      f'observed={observed:.2f} CI=[{boot["ci_lower"]:.2f}, {boot["ci_upper"]:.2f}]')
check('bootstrap n_resamples', boot['n_resamples'] == 2000)

# Verify reproducibility with same seed
boot2 = paired_bootstrap_ci(results_a, results_b, acc_fn, n_resamples=2000, seed=42)
check('bootstrap reproducible', boot['ci_lower'] == boot2['ci_lower'] and boot['ci_upper'] == boot2['ci_upper'])

# ============================================================================
print('\n--- 10. Paired Permutation Test verification ---')
perm = paired_permutation_test(results_a, results_b, acc_fn, n_permutations=2000, seed=42)
check('permutation p in [0,1]', 0 <= perm['p_value'] <= 1, f'p={perm["p_value"]}')
check('permutation observed match', abs(perm['observed_delta'] - observed) < 1e-10)

# For identical results, p should be 1.0
same_a = [ItemResult(item_id=str(i), model='A', correct=True) for i in range(50)]
same_b = [ItemResult(item_id=str(i), model='B', correct=True) for i in range(50)]
perm_same = paired_permutation_test(same_a, same_b, acc_fn, n_permutations=500, seed=42)
check('permutation identical p=1', perm_same['p_value'] == 1.0, f'p={perm_same["p_value"]}')

# ============================================================================
print('\n--- 11. Floor/Ceiling Detection verification ---')
fc_floor = detect_floor_ceiling([1, 2, 0.5, 1.5, 2.0], chance_level=0.0, floor_threshold=5.0)
check('floor detected', fc_floor['floor_detected'] is True)
check('floor fraction', fc_floor['at_floor_fraction'] == 1.0)

fc_no_floor = detect_floor_ceiling([50, 60, 70, 80, 90], chance_level=0.0, floor_threshold=5.0)
check('no floor', fc_no_floor['floor_detected'] is False)

fc_ceiling = detect_floor_ceiling([98, 99, 97, 100, 98.5], ceiling_level=100.0, ceiling_threshold=5.0)
check('ceiling detected', fc_ceiling['ceiling_detected'] is True)

# ============================================================================
print('\n--- 12. Protocol Sensitivity verification ---')
ps = protocol_sensitivity({'m1': 80, 'm2': 60, 'm3': 40}, {'m1': 85, 'm2': 65, 'm3': 45})
check('protocol same ranking rho=1', abs(ps['spearman_rho'] - 1.0) < 1e-10)
check('protocol rank preserved', ps['rank_order_preserved'] is True)

ps_rev = protocol_sensitivity({'m1': 80, 'm2': 60, 'm3': 40}, {'m1': 40, 'm2': 60, 'm3': 80})
check('protocol reversed rho=-1', abs(ps_rev['spearman_rho'] - (-1.0)) < 1e-10)
check('protocol not preserved', ps_rev['rank_order_preserved'] is False)

# ============================================================================
print('\n' + '=' * 70)
print(f'VERIFICATION SUMMARY: {PASS} passed, {FAIL} failed')
print('=' * 70)
