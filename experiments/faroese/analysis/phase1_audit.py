import json
import math

with open('parsed_records.json') as f:
    records = json.load(f)

def get_score(model, ckpt, dataset, metric):
    for r in records:
        if (r['model'] == model and r['checkpoint'] == ckpt
                and r['dataset'] == dataset and r['metric'] == metric):
            return r['score']
    return None

SHORT = {
    'lli-0.4b-baseline-30bt': 'EN',
    'lli-0.4b-3p-hplt3-fao-30bt': '3pFO',
    'lli-0.4b-10p-hplt3-fao-30bt': '10pH3FO',
    'lli-0.4b-10p-hplt4-fao-30bt': '10pH4FO',
    'lli-0.4b-10p-openeurollm-fao-30bt': '10pOEL',
    'lli-0.4b-10p-fao-megacrawl-30bt': '10pMC',
    'lli-0.4b-10p-hplt3-isl-30bt': '10pIS',
}
MODEL_ORDER = list(SHORT.keys())

PRIMARY_METRIC = {
    'fosent': 'test_mcc',
    'fone': 'test_micro_f1_no_misc',
    'wikiann-fo': 'test_micro_f1_no_misc',
    'scala-fo': 'test_mcc',
    'foblimp-pairwise-linguistic-acceptability': 'test_mcc',
    'foqa': 'test_f1',
    'multi-wiki-qa-fo': 'test_f1',
    'faroese-semantic-relations': 'test_mcc',
    'faroese-metaphorical-explanations': 'test_mcc',
    'gerlangmod-fo': 'test_micro_f1',
    'faroese-grammatical-correctness': 'test_exact_match',
    'fobcomp': 'test_mcc',
    'foblimp-translation-preference': 'test_mcc',
    'flores-en-fo': 'test_chr_f3pp',
    'flores-fo-en': 'test_chr_f3pp',
}

CKPTS = ['iter_0002000', 'iter_0004000', 'iter_0006000', 'iter_0008000',
         'iter_0010000', 'iter_0012000', 'iter_0014000', 'main']

CHANCE = {ds: 0.0 for ds in PRIMARY_METRIC}

def rank_vals(vals):
    sorted_idx = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j < len(vals) and vals[sorted_idx[j]] == vals[sorted_idx[i]]:
            j += 1
        avg = (i + j - 1) / 2.0
        for k in range(i, j):
            r[sorted_idx[k]] = avg
        i = j
    return r

def spearman(x, y):
    n = len(x)
    rx = rank_vals(x)
    ry = rank_vals(y)
    d_sq = sum((a - b) ** 2 for a, b in zip(rx, ry))
    return 1 - 6 * d_sq / (n * (n * n - 1))

def kendall_tau(x, y):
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
    total = n * (n - 1) / 2
    if total == 0:
        return 0.0
    return (concordant - discordant) / total

SEP = '=' * 100
print(SEP)
print('CORRECTED FineTasks Meta-Measures (arXiv:2610.19185, Eq. 12-15)')
print(SEP)

print()
print('--- Monotonicity (Eq. 12): avg Spearman rho, steps vs scores ---')
print('    Phase 1 approach was CORRECT for this measure.')
print()
for ds in PRIMARY_METRIC:
    metric = PRIMARY_METRIC[ds]
    rhos = []
    for m in MODEL_ORDER:
        steps = list(range(len(CKPTS)))
        scores = [get_score(m, ck, ds, metric) for ck in CKPTS]
        if all(s is not None for s in scores):
            rhos.append(spearman(steps, scores))
    if rhos:
        avg = sum(rhos) / len(rhos)
        print(f'  {ds:45s} Mono={avg:+.3f}  (n={len(rhos)})')

print()
print('--- Non-randomness (Eq. 13): (best_final - chance) / noise ---')
print('    Noise (Eq. 14): avg over models of std over last K=5 checkpoints')
print('    Phase 1 was WRONG: used CI-above-chance fraction instead.')
print()
K = 5
for ds in PRIMARY_METRIC:
    metric = PRIMARY_METRIC[ds]
    chance = CHANCE.get(ds, 0.0)
    final_scores = []
    for m in MODEL_ORDER:
        s = get_score(m, 'main', ds, metric)
        if s is not None:
            final_scores.append(s)
    if not final_scores:
        continue
    best_final = max(final_scores)
    model_stds = []
    for m in MODEL_ORDER:
        last_k = [get_score(m, ck, ds, metric) for ck in CKPTS[-K:]]
        if all(s is not None for s in last_k):
            mean = sum(last_k) / len(last_k)
            var = sum((x - mean) ** 2 for x in last_k) / (len(last_k) - 1)
            model_stds.append(math.sqrt(var))
    if model_stds:
        noise = sum(model_stds) / len(model_stds)
        nonrand = (best_final - chance) / noise if noise > 0 else float('inf')
        print(f'  {ds:45s} NonRand={nonrand:8.2f}  best={best_final:.2f} noise={noise:.3f}')

print()
print('--- Ranking Consistency (Eq. 15): avg Kendall tau, ADJACENT checkpoints ---')
print('    Phase 1 was WRONG: used all-pairs Spearman, not adjacent-pairs Kendall.')
print('    Skipping first checkpoint pair (early training noise, per FineWeb2).')
print()
for ds in PRIMARY_METRIC:
    metric = PRIMARY_METRIC[ds]
    ckpt_scores = []
    for ck in CKPTS:
        scores = [get_score(m, ck, ds, metric) for m in MODEL_ORDER]
        if all(s is not None for s in scores):
            ckpt_scores.append(scores)
    if len(ckpt_scores) < 3:
        continue
    taus = []
    for i in range(1, len(ckpt_scores) - 1):
        taus.append(kendall_tau(ckpt_scores[i], ckpt_scores[i + 1]))
    if taus:
        avg_tau = sum(taus) / len(taus)
        print(f'  {ds:45s} RankCons={avg_tau:+.3f}  (n={len(taus)} adjacent pairs)')

print()
print(SEP)
print('CRITICAL CORRECTIONS TO PHASE 1')
print(SEP)
print()
print('1. BOOTSTRAP PAIRING: raw_results iterations are INDEPENDENT across models.')
print('   Phase 1 "paired sign test" (boot X/10) was METHODOLOGICALLY INVALID.')
print('   Each model has its own 10 independent bootstrap resamples.')
print('   Zipping iteration i of model A with iteration i of model B compares')
print('   unrelated random resamples. All "boot X/10" values should be disregarded.')
print()
print('2. SNR FORMULA: Phase 1 used (score range) / (median bootstrap std).')
print('   FineTasks SNR (FineWeb2) = mean score / std across TRAINING RUNS (seeds).')
print('   These measure different things: evaluation noise vs training noise.')
print('   Phase 1 SNR values (e.g., FoNE=289, GramCorr=4016) are NOT FineTasks SNR.')
print('   They are artifacts of tiny bootstrap variance on micro-F1 metrics.')
print('   FineTasks SNR cannot be computed: only one training seed per mixture.')
print()
print('3. NON-RANDOMNESS: Phase 1 used "fraction of models with CI above chance".')
print('   FineTasks NonRand (Eq. 13) = (best_final_score - chance) / noise,')
print('   where noise = avg std over last K=5 checkpoints (Eq. 14).')
print()
print('4. RANKING CONSISTENCY: Phase 1 used mean pairwise Spearman over ALL pairs.')
print('   FineTasks RankCons (Eq. 15) uses Kendall tau between ADJACENT checkpoints,')
print('   averaged within windows, skipping the first window.')
print()
print('5. THRESHOLDS: Phase 1 used arbitrary pass/fail thresholds (mono>0.5, SNR>3, etc.).')
print('   The FineTasks paper uses continuous measures for comparison, not pass/fail.')
print('   PASS/FAIL classifications in Phase 1 Table were not justified by the paper.')
print()
print('6. SCORE = BOOTSTRAP MEAN: The reported score equals the mean of 10 bootstrap')
print('   iterations (x100 for MCC). There is no independent point estimate.')
print('   With n=10 bootstrap samples, the 95% CI is very coarse (t-critical ~2.26).')
print()
print('7. 10/10 BOOTSTRAP SIGNS: Even if pairing were valid, 10/10 signs from only')
print('   10 independent resamples is weak evidence (p ~ 0.002 one-sided sign test,')
print('   but this assumes independence which is violated by shared test items).')
print('   Item-level paired tests (McNemar, permutation) are required for valid inference.')
