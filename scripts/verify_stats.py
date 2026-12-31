"""Verify statistical implementations against reference implementations.

Compares our benchmark_validation functions against:
- scipy.stats.spearmanr, scipy.stats.kendalltau (variants 'a' and 'b')
- statsmodels McNemar
- Manual FineTasks equation verification (arXiv:2610.19185, Eq. 12-15)

Run from repository root:
    python scripts/verify_stats.py
"""

import sys
import os
import math
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'packages', 'benchmark-validation', 'src'))

from benchmark_validation import (
    spearman_rho, kendall_tau, kendall_tau_a, kendall_tau_b, rank_values,
    mcc_from_confusion, confusion_matrix_binary,
    mcnemar_test, paired_bootstrap_ci, paired_permutation_test,
    compute_monotonicity, compute_noise, compute_non_randomness,
    compute_ranking_consistency, CheckpointScore, ItemResult,
    detect_floor_ceiling, protocol_sensitivity,
    ValidationError, validate_item_results, validate_paired_results,
    validate_same_dataset,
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
    if trial % 3 == 0:
        x = [round(v, 1) for v in x]
        y = [round(v, 1) for v in y]

    our_rho = spearman_rho(x, y)
    scipy_rho = stats.spearmanr(x, y).statistic

    if not math.isnan(scipy_rho):
        check(f'spearman trial {trial}', abs(our_rho - scipy_rho) < 1e-10,
              f'ours={our_rho:.10f} scipy={scipy_rho:.10f}')

# ============================================================================
print('\n--- 2. Kendall tau-a (manual verification, scipy does not support variant="a") ---')
# scipy only supports variants 'b' and 'c'. We verify tau-a manually.
# tau-a = (concordant - discordant) / (n * (n-1) / 2)

def manual_tau_a(x, y):
    n = len(x)
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx * dy > 0:
                concordant += 1
            elif dx * dy < 0:
                discordant += 1
    return (concordant - discordant) / (n * (n - 1) / 2)

random.seed(123)
for trial in range(20):
    n = random.randint(5, 30)
    x = [random.random() for _ in range(n)]
    y = [random.random() for _ in range(n)]

    our_tau = kendall_tau_a(x, y)
    manual_tau = manual_tau_a(x, y)
    check(f'kendall_tau_a trial {trial}', abs(our_tau - manual_tau) < 1e-10,
          f'ours={our_tau:.10f} manual={manual_tau:.10f}')

# Verify tau-a == tau-b when no ties (mathematical property)
for trial in range(10):
    n = random.randint(5, 30)
    x = [random.random() for _ in range(n)]
    y = [random.random() for _ in range(n)]
    # Ensure no ties
    if len(set(x)) == n and len(set(y)) == n:
        ta = kendall_tau_a(x, y)
        tb = kendall_tau_b(x, y)
        check(f'tau_a == tau_b (no ties) trial {trial}', abs(ta - tb) < 1e-10,
              f'tau_a={ta:.10f} tau_b={tb:.10f}')

# ============================================================================
print('\n--- 3. Kendall tau-b vs scipy.stats.kendalltau(variant="b") ---')
random.seed(456)
for trial in range(30):
    n = random.randint(5, 30)
    x = [random.random() for _ in range(n)]
    y = [random.random() for _ in range(n)]
    # Add ties in half the trials
    if trial % 2 == 0:
        x = [round(v, 1) for v in x]
        y = [round(v, 1) for v in y]

    our_tau = kendall_tau_b(x, y)
    scipy_tau = stats.kendalltau(x, y, variant='b').statistic

    if not math.isnan(scipy_tau):
        check(f'kendall_tau_b trial {trial}', abs(our_tau - scipy_tau) < 1e-10,
              f'ours={our_tau:.10f} scipy={scipy_tau:.10f}')

# Known values
x = [1, 2, 3, 4, 5]
y = [1, 2, 3, 4, 5]
check('kendall_tau_b perfect positive', abs(kendall_tau_b(x, y) - 1.0) < 1e-10)
check('kendall_tau default is b', abs(kendall_tau(x, y) - kendall_tau_b(x, y)) < 1e-10)

# With ties: tau-b should match scipy
x_tied = [1, 2, 2, 3, 3, 3]
y_tied = [1, 2, 3, 3, 4, 5]
our_tb = kendall_tau_b(x_tied, y_tied)
scipy_tb = stats.kendalltau(x_tied, y_tied, variant='b').statistic
check('kendall_tau_b with ties vs scipy', abs(our_tb - scipy_tb) < 1e-10,
      f'ours={our_tb:.10f} scipy={scipy_tb:.10f}')

# ============================================================================
print('\n--- 4. MCC vs sklearn ---')
try:
    from sklearn.metrics import matthews_corrcoef
    random.seed(789)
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
    print('  sklearn not available, using manual verification')
    check('mcc perfect', abs(mcc_from_confusion(50, 50, 0, 0) - 1.0) < 1e-10)
    check('mcc reversed', abs(mcc_from_confusion(0, 0, 50, 50) - (-1.0)) < 1e-10)
    check('mcc random', abs(mcc_from_confusion(25, 25, 25, 25) - 0.0) < 1e-10)

# ============================================================================
print('\n--- 5. McNemar vs statsmodels ---')
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar

random.seed(101)
for trial in range(10):
    n = 50
    a_correct = [random.random() < 0.7 for _ in range(n)]
    b_correct = [random.random() < 0.6 for _ in range(n)]

    results_a = [ItemResult(item_id=str(i), model='A', correct=c) for i, c in enumerate(a_correct)]
    results_b = [ItemResult(item_id=str(i), model='B', correct=c) for i, c in enumerate(b_correct)]

    our_result = mcnemar_test(results_a, results_b, validate=False)

    both_correct = sum(1 for a, b in zip(a_correct, b_correct) if a and b)
    a_only = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    b_only = sum(1 for a, b in zip(a_correct, b_correct) if not a and b)
    neither = sum(1 for a, b in zip(a_correct, b_correct) if not a and not b)

    table = [[both_correct, a_only], [b_only, neither]]

    if our_result['n_discordant'] > 0:
        try:
            sm_result = sm_mcnemar(table, exact=True, correction=False)
            check(f'mcnemar trial {trial} p-value close',
                  abs(our_result['p_value'] - sm_result.pvalue) < 0.1,
                  f'ours={our_result["p_value"]:.4f} sm={sm_result.pvalue:.4f}')
        except Exception as e:
            print(f'  statsmodels error: {e}')

# Manual binomial verification
results_a = [ItemResult(item_id=str(i), model='A', correct=False) for i in range(25)]
results_a += [ItemResult(item_id=str(i), model='A', correct=True) for i in range(25, 50)]
results_b = [ItemResult(item_id=str(i), model='B', correct=True) for i in range(25)]
results_b += [ItemResult(item_id=str(i), model='B', correct=False) for i in range(25, 30)]
results_b += [ItemResult(item_id=str(i), model='B', correct=True) for i in range(30, 50)]

our_mcnemar = mcnemar_test(results_a, results_b, validate=False)
check('mcnemar b01=25 b10=5', our_mcnemar['b01'] == 25 and our_mcnemar['b10'] == 5)

n_disc = 30
k = 25
p_one_sided = sum(math.comb(n_disc, i) * 0.5**n_disc for i in range(k, n_disc + 1))
p_two_sided = min(1.0, 2 * p_one_sided)
check('mcnemar manual binomial', abs(our_mcnemar['p_value'] - p_two_sided) < 1e-10,
      f'ours={our_mcnemar["p_value"]:.10f} manual={p_two_sided:.10f}')

# ============================================================================
print('\n--- 6. Input validation ---')
# Duplicate detection
try:
    dup_results = [
        ItemResult(item_id='a', model='m', correct=True),
        ItemResult(item_id='a', model='m', correct=False),
    ]
    validate_item_results(dup_results, 'test')
    check('validation detects duplicates', False, 'should have raised')
except ValidationError:
    check('validation detects duplicates', True)

# No common items
try:
    a = [ItemResult(item_id='a', model='A', correct=True)]
    b = [ItemResult(item_id='b', model='B', correct=True)]
    validate_paired_results(a, b, 'A', 'B')
    check('validation detects no common items', False, 'should have raised')
except ValidationError:
    check('validation detects no common items', True)

# Unpaired observations
try:
    a = [ItemResult(item_id='a', model='A', correct=True),
         ItemResult(item_id='b', model='A', correct=False)]
    b = [ItemResult(item_id='a', model='B', correct=True)]
    validate_paired_results(a, b, 'A', 'B', require_all_paired=True)
    check('validation detects unpaired', False, 'should have raised')
except ValidationError:
    check('validation detects unpaired', True)

# Dataset mismatch
try:
    validate_same_dataset(
        {'dataset': 'sib200', 'dataset_revision': 'abc'},
        {'dataset': 'multiblimp', 'dataset_revision': 'def'},
        'A', 'B'
    )
    check('validation detects dataset mismatch', False, 'should have raised')
except ValidationError:
    check('validation detects dataset mismatch', True)

# ============================================================================
print('\n--- 7. FineTasks Monotonicity (Eq. 12) verification ---')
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
expected_mono = (1.0 + 1.0 + (-1.0)) / 3
check('monotonicity eq12', abs(mono - expected_mono) < 1e-10,
      f'ours={mono:.10f} expected={expected_mono:.10f}')
check('monotonicity per-model m1', abs(details['per_model']['m1'] - 1.0) < 1e-10)
check('monotonicity per-model m3', abs(details['per_model']['m3'] - (-1.0)) < 1e-10)

# ============================================================================
print('\n--- 8. FineTasks Noise (Eq. 14) — CHECKPOINT noise, not seed variance ---')
constant_scores = [
    CheckpointScore(model='m1', checkpoint=f'c{i}', step=i, score=50.0)
    for i in range(8)
]
noise, noise_details = compute_noise(constant_scores, k=5)
check('noise constant', abs(noise - 0.0) < 1e-10, f'noise={noise}')
check('noise documents checkpoint type',
      'checkpoint' in noise_details.get('note', '').lower())
check('noise distinguishes from seed variance',
      'not training-seed' in noise_details.get('note', '').lower())

known_scores = [
    CheckpointScore(model='m1', checkpoint=f'c{i}', step=i, score=float(i + 1))
    for i in range(5)
]
noise, _ = compute_noise(known_scores, k=5)
expected_std = math.sqrt(2.5)
check('noise known std', abs(noise - expected_std) < 1e-10,
      f'ours={noise:.10f} expected={expected_std:.10f}')

np_std = np.std([1, 2, 3, 4, 5], ddof=1)
check('noise vs numpy (ddof=1)', abs(noise - np_std) < 1e-10,
      f'ours={noise:.10f} numpy={np_std:.10f}')

# ============================================================================
print('\n--- 9. FineTasks Non-randomness (Eq. 13) verification ---')
test_scores_nr = []
for model, final_score in [('m1', 80.0), ('m2', 60.0), ('m3', 40.0)]:
    for i in range(8):
        if i < 3:
            score = final_score - 20 + i * 5
        else:
            score = final_score + (i - 7) * 0.5
        test_scores_nr.append(CheckpointScore(
            model=model, checkpoint=f'c{i}', step=i, score=score
        ))

nonrand, nr_details = compute_non_randomness(test_scores_nr, chance_baseline=0.0, k=5)
check('nonrand best_final', nr_details['best_final'] == 80.0)
check('nonrand best_model', nr_details['best_model'] == 'm1')
check('nonrand positive', nonrand > 0, f'nonrand={nonrand}')
check('nonrand documents noise type',
      'checkpoint' in nr_details.get('noise_type', '').lower())

manual_nonrand = (nr_details['best_final'] - 0.0) / nr_details['noise']
check('nonrand formula', abs(nonrand - manual_nonrand) < 1e-10,
      f'ours={nonrand:.10f} manual={manual_nonrand:.10f}')

# ============================================================================
print('\n--- 10. FineTasks Ranking Consistency (Eq. 15) with token-budget windows ---')

# Test 1: Stable rankings, same token budget
stable_scores = []
for i in range(6):
    stable_scores.append(CheckpointScore(model='m1', checkpoint=f'c{i}', step=(i+1)*1000, score=90 - i))
    stable_scores.append(CheckpointScore(model='m2', checkpoint=f'c{i}', step=(i+1)*1000, score=70 - i))
    stable_scores.append(CheckpointScore(model='m3', checkpoint=f'c{i}', step=(i+1)*1000, score=50 - i))

rc, rc_details = compute_ranking_consistency(stable_scores, skip_first_window=False)
check('rankcons stable', rc is not None and abs(rc - 1.0) < 1e-10, f'rc={rc}')
check('rankcons has window info', 'window_details' in rc_details)
check('rankcons uses tau-b by default', rc_details.get('tau_variant') == 'b')

# Test 2: Alternating rankings
alt_scores = []
for i in range(6):
    if i % 2 == 0:
        alt_scores.append(CheckpointScore(model='m1', checkpoint=f'c{i}', step=(i+1)*1000, score=90))
        alt_scores.append(CheckpointScore(model='m2', checkpoint=f'c{i}', step=(i+1)*1000, score=10))
    else:
        alt_scores.append(CheckpointScore(model='m1', checkpoint=f'c{i}', step=(i+1)*1000, score=10))
        alt_scores.append(CheckpointScore(model='m2', checkpoint=f'c{i}', step=(i+1)*1000, score=90))

rc_alt, _ = compute_ranking_consistency(alt_scores, skip_first_window=False)
check('rankcons alternating', rc_alt is not None and abs(rc_alt - (-1.0)) < 1e-10, f'rc={rc_alt}')

# Test 3: Different token budgets — verify window alignment
diff_budget_scores = []
# Model A: budget 5000 (5 checkpoints at 1000,2000,3000,4000,5000)
for i, v in enumerate([50, 60, 70, 80, 90]):
    diff_budget_scores.append(CheckpointScore(model='A', checkpoint=f'a_{i}', step=(i+1)*1000, score=v))
# Model B: budget 3000 (3 checkpoints at 1000,2000,3000)
for i, v in enumerate([40, 55, 70]):
    diff_budget_scores.append(CheckpointScore(model='B', checkpoint=f'b_{i}', step=(i+1)*1000, score=v))
# Model C: budget 5000 (5 checkpoints)
for i, v in enumerate([30, 45, 60, 70, 80]):
    diff_budget_scores.append(CheckpointScore(model='C', checkpoint=f'c_{i}', step=(i+1)*1000, score=v))

rc_diff, diff_details = compute_ranking_consistency(diff_budget_scores, skip_first_window=False)
check('rankcons different budgets computes', rc_diff is not None)
check('rankcons detects budgets', 'budgets' in diff_details)
if 'budgets' in diff_details:
    check('rankcons budget A=5000', diff_details['budgets'].get('A') == 5000)
    check('rankcons budget B=3000', diff_details['budgets'].get('B') == 3000)
    check('rankcons min_budget=3000', diff_details.get('min_budget') == 3000)
    check('rankcons half_min=1500', diff_details.get('half_min_budget') == 1500)

# Test 4: Skip first window
rc_skip, skip_details = compute_ranking_consistency(stable_scores, skip_first_window=True)
rc_noskip, _ = compute_ranking_consistency(stable_scores, skip_first_window=False)
check('rankcons skip_first_window flag', skip_details.get('skipped_first_window') is True)

# ============================================================================
print('\n--- 11. Paired Bootstrap CI verification ---')
random.seed(42)
n = 100
results_a = [ItemResult(item_id=str(i), model='A', correct=random.random() < 0.7) for i in range(n)]
results_b = [ItemResult(item_id=str(i), model='B', correct=random.random() < 0.5) for i in range(n)]

def acc_fn(results):
    return sum(1 for r in results if r.correct) / len(results) * 100

boot = paired_bootstrap_ci(results_a, results_b, acc_fn, n_resamples=2000, seed=42, validate=False)
observed = acc_fn(results_a) - acc_fn(results_b)
check('bootstrap observed in CI',
      boot['ci_lower'] <= observed <= boot['ci_upper'] or abs(boot['ci_lower'] - observed) < 5,
      f'observed={observed:.2f} CI=[{boot["ci_lower"]:.2f}, {boot["ci_upper"]:.2f}]')
check('bootstrap n_resamples', boot['n_resamples'] == 2000)
check('bootstrap is paired', boot.get('paired') is True)

boot2 = paired_bootstrap_ci(results_a, results_b, acc_fn, n_resamples=2000, seed=42, validate=False)
check('bootstrap reproducible', boot['ci_lower'] == boot2['ci_lower'] and boot['ci_upper'] == boot2['ci_upper'])

# ============================================================================
print('\n--- 12. Paired Permutation Test verification ---')
perm = paired_permutation_test(results_a, results_b, acc_fn, n_permutations=2000, seed=42, validate=False)
check('permutation p in [0,1]', 0 <= perm['p_value'] <= 1, f'p={perm["p_value"]}')
check('permutation observed match', abs(perm['observed_delta'] - observed) < 1e-10)

same_a = [ItemResult(item_id=str(i), model='A', correct=True) for i in range(50)]
same_b = [ItemResult(item_id=str(i), model='B', correct=True) for i in range(50)]
perm_same = paired_permutation_test(same_a, same_b, acc_fn, n_permutations=500, seed=42, validate=False)
check('permutation identical p=1', perm_same['p_value'] == 1.0, f'p={perm_same["p_value"]}')

# ============================================================================
print('\n--- 13. Floor/Ceiling Detection verification ---')
fc_floor = detect_floor_ceiling([1, 2, 0.5, 1.5, 2.0], chance_level=0.0, floor_threshold=5.0)
check('floor detected', fc_floor['floor_detected'] is True)
check('floor fraction', fc_floor['at_floor_fraction'] == 1.0)

fc_no_floor = detect_floor_ceiling([50, 60, 70, 80, 90], chance_level=0.0, floor_threshold=5.0)
check('no floor', fc_no_floor['floor_detected'] is False)

fc_ceiling = detect_floor_ceiling([98, 99, 97, 100, 98.5], ceiling_level=100.0, ceiling_threshold=5.0)
check('ceiling detected', fc_ceiling['ceiling_detected'] is True)

# ============================================================================
print('\n--- 14. Protocol Sensitivity verification ---')
ps = protocol_sensitivity({'m1': 80, 'm2': 60, 'm3': 40}, {'m1': 85, 'm2': 65, 'm3': 45})
check('protocol same ranking rho=1', abs(ps['spearman_rho'] - 1.0) < 1e-10)
check('protocol rank preserved', ps['rank_order_preserved'] is True)
check('protocol documents tau variant', ps.get('kendall_tau_variant') == 'b')

ps_rev = protocol_sensitivity({'m1': 80, 'm2': 60, 'm3': 40}, {'m1': 40, 'm2': 60, 'm3': 80})
check('protocol reversed rho=-1', abs(ps_rev['spearman_rho'] - (-1.0)) < 1e-10)
check('protocol not preserved', ps_rev['rank_order_preserved'] is False)

# ============================================================================
print('\n' + '=' * 70)
print(f'VERIFICATION SUMMARY: {PASS} passed, {FAIL} failed')
print('=' * 70)

sys.exit(1 if FAIL > 0 else 0)
