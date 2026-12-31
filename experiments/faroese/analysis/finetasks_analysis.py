import json
import math

with open('parsed_records.json') as f:
    records = json.load(f)

def get_score(model, ckpt, dataset, metric):
    for r in records:
        if (r['model'] == model and r['checkpoint'] == ckpt
                and r['dataset'] == dataset and r['metric'] == metric):
            return r
    return None

def get_bootstrap(model, ckpt, dataset, metric):
    r = get_score(model, ckpt, dataset, metric)
    if not r or not r.get('raw_results'):
        return None
    raw = r['raw_results']
    if not isinstance(raw, list):
        return None
    key = metric.replace('test_', '')
    scores = [item[key] for item in raw if isinstance(item, dict) and key in item]
    return scores if scores else None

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

print('=' * 110)
print('FineTasks Meta-Measure Analysis for Faroese Benchmarks at 0.4B/30BT')
print('=' * 110)

print()
print('--- Meta-Measure 1: MONOTONICITY (Spearman rho: checkpoint step vs score, per model) ---')
print('    High rho = score reliably increases with more training')
print()
for ds in PRIMARY_METRIC:
    metric = PRIMARY_METRIC[ds]
    rhos = []
    for m in MODEL_ORDER:
        steps = list(range(len(CKPTS)))
        scores = []
        for ck in CKPTS:
            r = get_score(m, ck, ds, metric)
            scores.append(r['score'] if r and r['score'] is not None else None)
        if all(s is not None for s in scores):
            rho = spearman(steps, scores)
            rhos.append(f'{SHORT[m]}={rho:.2f}')
    avg_rho = None
    valid_rhos = []
    for m in MODEL_ORDER:
        steps = list(range(len(CKPTS)))
        scores = []
        for ck in CKPTS:
            r = get_score(m, ck, ds, metric)
            scores.append(r['score'] if r and r['score'] is not None else None)
        if all(s is not None for s in scores):
            valid_rhos.append(spearman(steps, scores))
    if valid_rhos:
        avg_rho = sum(valid_rhos) / len(valid_rhos)
    print(f'  {ds:45s} avg_rho={avg_rho:+.2f}  [{", ".join(rhos)}]')

print()
print('--- Meta-Measure 2: SIGNAL-TO-NOISE (max pairwise delta / median bootstrap std) ---')
print('    High SNR = differences between models exceed measurement noise')
print()
for ds in PRIMARY_METRIC:
    metric = PRIMARY_METRIC[ds]
    scores = []
    stds = []
    for m in MODEL_ORDER:
        r = get_score(m, 'main', ds, metric)
        if r and r['score'] is not None:
            scores.append(r['score'])
            bs = get_bootstrap(m, 'main', ds, metric)
            if bs and len(bs) > 1:
                mean = sum(bs) / len(bs)
                var = sum((x - mean) ** 2 for x in bs) / (len(bs) - 1)
                std = math.sqrt(var)
                if 'mcc' in metric:
                    std *= 100
                stds.append(std)
    if len(scores) >= 2 and stds:
        score_range = max(scores) - min(scores)
        median_std = sorted(stds)[len(stds) // 2]
        snr = score_range / median_std if median_std > 0 else float('inf')
        print(f'  {ds:45s} range={score_range:8.2f}  med_std={median_std:6.2f}  SNR={snr:6.1f}')

print()
print('--- Meta-Measure 3: NON-RANDOM PERFORMANCE (all models above chance?) ---')
print('    For MCC metrics: chance = 0. For accuracy: chance = 1/n_classes')
print()
CHANCE_LEVELS = {
    'fosent': ('MCC', 0.0),
    'scala-fo': ('MCC', 0.0),
    'foblimp-pairwise-linguistic-acceptability': ('MCC', 0.0),
    'faroese-semantic-relations': ('MCC', 0.0),
    'faroese-metaphorical-explanations': ('MCC', 0.0),
    'fobcomp': ('MCC', 0.0),
    'foblimp-translation-preference': ('MCC', 0.0),
    'faroese-grammatical-correctness': ('EM', 0.0),
    'foqa': ('F1', 0.0),
    'multi-wiki-qa-fo': ('F1', 0.0),
    'fone': ('F1', 0.0),
    'wikiann-fo': ('F1', 0.0),
    'gerlangmod-fo': ('F1', 0.0),
    'flores-en-fo': ('chrF', 0.0),
    'flores-fo-en': ('chrF', 0.0),
}
for ds, (mtype, chance) in CHANCE_LEVELS.items():
    metric = PRIMARY_METRIC[ds]
    above = 0
    total = 0
    details = []
    for m in MODEL_ORDER:
        r = get_score(m, 'main', ds, metric)
        if r and r['score'] is not None:
            total += 1
            s = r['score']
            # For MCC, check if CI excludes 0
            ci_lo = r.get('ci_lower')
            ci_hi = r.get('ci_upper')
            if mtype == 'MCC':
                if ci_lo is not None and ci_lo > 0:
                    above += 1
                    details.append(f'{SHORT[m]}={s:.1f}*')
                else:
                    details.append(f'{SHORT[m]}={s:.1f}')
            else:
                if s > chance + 5:  # arbitrary threshold for non-MCC
                    above += 1
                    details.append(f'{SHORT[m]}={s:.1f}*')
                else:
                    details.append(f'{SHORT[m]}={s:.1f}')
    star_note = ' (* = CI above chance)' if mtype == 'MCC' else ''
    print(f'  {ds:45s} {above}/{total} above chance{star_note}')
    print(f'    {", ".join(details)}')

print()
print('--- Meta-Measure 4: ORDERING CONSISTENCY (mean pairwise Spearman between checkpoints) ---')
print('    High = model ranking is stable across training')
print()
for ds in PRIMARY_METRIC:
    metric = PRIMARY_METRIC[ds]
    # Get scores at each checkpoint
    ckpt_scores = {}
    for ck in CKPTS:
        scores = []
        for m in MODEL_ORDER:
            r = get_score(m, ck, ds, metric)
            scores.append(r['score'] if r and r['score'] is not None else None)
        if all(s is not None for s in scores):
            ckpt_scores[ck] = scores
    if len(ckpt_scores) >= 2:
        # Pairwise Spearman between all checkpoint pairs
        rhos = []
        cks = list(ckpt_scores.keys())
        for i in range(len(cks)):
            for j in range(i + 1, len(cks)):
                rho = spearman(ckpt_scores[cks[i]], ckpt_scores[cks[j]])
                rhos.append(rho)
        mean_rho = sum(rhos) / len(rhos)
        min_rho = min(rhos)
        print(f'  {ds:45s} mean_rho={mean_rho:+.2f}  min_rho={min_rho:+.2f}  (n={len(rhos)} pairs)')

print()
print('=' * 110)
print('PREDICTIVE VALIDITY: 0.4B ablation rankings vs 9B CPT rankings')
print('=' * 110)

# Load 9B results
with open('faroese-collection/results/base-cpt-scores-v3-20261208.json') as f:
    d9b = json.load(f)

# Extract 9B scores for shared benchmarks
# Shared: fosent (MCC), foqa (F1), faroese-semantic-relations (MCC), faroese-metaphorical-explanations (MCC)
shared_9b = {}
for row in d9b['rows']:
    label = row['label']
    scores = row.get('scores', {})
    entry = {}
    for task_key, task_data in scores.items():
        if task_data.get('status') == 'complete':
            entry[task_key] = task_data.get('value')
    shared_9b[label] = entry

# Map 0.4B models to comparable 9B runs
# The 0.4B ablations vary Faroese data source at 10%. 
# The 9B CPT runs vary LR/epochs/corpus. We compare RELATIVE orderings.

print()
print('Shared benchmarks between 0.4B (EuroEval) and 9B (repo suite):')
print('  - fosent (MCC x100)')
print('  - foqa (F1)')
print('  - faroese-semantic-relations (MCC x100)')
print('  - faroese-metaphorical-explanations (MCC x100)')
print()
print('NOTE: Protocols differ! 0.4B uses EuroEval default few-shot;')
print('      9B uses repo custom suite (candidate log-likelihood, etc.)')
print('      Direct score comparison is INVALID; only rank-order comparison is meaningful.')
print()

# 0.4B rankings on shared benchmarks
print('0.4B model rankings (main checkpoint):')
for ds in ['fosent', 'foqa', 'faroese-semantic-relations', 'faroese-metaphorical-explanations']:
    metric = PRIMARY_METRIC[ds]
    scores = []
    for m in MODEL_ORDER:
        r = get_score(m, 'main', ds, metric)
        if r and r['score'] is not None:
            scores.append((SHORT[m], r['score']))
    scores.sort(key=lambda x: x[1], reverse=True)
    rank_str = ' > '.join(f'{n}({s:.1f})' for n, s in scores)
    print(f'  {ds:40s}: {rank_str}')

print()
print('9B model rankings (selected CPT runs):')
# Select comparable 9B runs: base, HPLT4 1ep/3ep, OEL 1ep/3ep
selected_9b = ['Prelude base · 9B', 'Prelude CPT · LR 1e-5 · 1 epoch',
               'Prelude CPT · LR 1e-5 · 3 epochs',
               'Prelude CPT · OpenEuroLLM-faroese · 1 epoch',
               'Prelude CPT · OpenEuroLLM-faroese · 3 epochs']
for ds_key, ds_label in [('fosent', 'fosent'), ('foqa', 'foqa'),
                          ('faroese-semantic-relations', 'faroese-semantic-relations'),
                          ('faroese-metaphorical-explanations', 'faroese-metaphorical-explanations')]:
    scores = []
    for label in selected_9b:
        if label in shared_9b and ds_key in shared_9b[label]:
            scores.append((label.replace('Prelude ', '').replace(' · ', '/'), shared_9b[label][ds_key]))
    if scores:
        scores.sort(key=lambda x: x[1], reverse=True)
        rank_str = ' > '.join(f'{n}({s:.1f})' for n, s in scores)
        print(f'  {ds_label:40s}: {rank_str}')

print()
print('=' * 110)
print('SUMMARY: FineTasks meta-measure verdicts')
print('=' * 110)
print()
print('Benchmarks PASSING all 4 meta-measures at 0.4B/30BT:')
print('  (monotonic, high SNR, above chance, stable ordering)')
print()
# Compute summary for each dataset
for ds in PRIMARY_METRIC:
    metric = PRIMARY_METRIC[ds]
    
    # Monotonicity
    valid_rhos = []
    for m in MODEL_ORDER:
        steps = list(range(len(CKPTS)))
        scores = []
        for ck in CKPTS:
            r = get_score(m, ck, ds, metric)
            scores.append(r['score'] if r and r['score'] is not None else None)
        if all(s is not None for s in scores):
            valid_rhos.append(spearman(steps, scores))
    avg_mono = sum(valid_rhos) / len(valid_rhos) if valid_rhos else 0
    
    # SNR
    scores_main = []
    stds = []
    for m in MODEL_ORDER:
        r = get_score(m, 'main', ds, metric)
        if r and r['score'] is not None:
            scores_main.append(r['score'])
            bs = get_bootstrap(m, 'main', ds, metric)
            if bs and len(bs) > 1:
                mean = sum(bs) / len(bs)
                var = sum((x - mean) ** 2 for x in bs) / (len(bs) - 1)
                std = math.sqrt(var)
                if 'mcc' in metric:
                    std *= 100
                stds.append(std)
    snr = 0
    if len(scores_main) >= 2 and stds:
        score_range = max(scores_main) - min(scores_main)
        median_std = sorted(stds)[len(stds) // 2]
        snr = score_range / median_std if median_std > 0 else 999
    
    # Ordering consistency
    ckpt_scores = {}
    for ck in CKPTS:
        sc = []
        for m in MODEL_ORDER:
            r = get_score(m, ck, ds, metric)
            sc.append(r['score'] if r and r['score'] is not None else None)
        if all(s is not None for s in sc):
            ckpt_scores[ck] = sc
    order_rhos = []
    cks = list(ckpt_scores.keys())
    for i in range(len(cks)):
        for j in range(i + 1, len(cks)):
            order_rhos.append(spearman(ckpt_scores[cks[i]], ckpt_scores[cks[j]]))
    avg_order = sum(order_rhos) / len(order_rhos) if order_rhos else 0
    
    # Verdict
    mono_ok = avg_mono > 0.5
    snr_ok = snr > 3.0
    order_ok = avg_order > 0.5
    
    verdict = 'PASS' if (mono_ok and snr_ok and order_ok) else 'FAIL'
    reasons = []
    if not mono_ok:
        reasons.append(f'mono={avg_mono:.2f}')
    if not snr_ok:
        reasons.append(f'snr={snr:.1f}')
    if not order_ok:
        reasons.append(f'order={avg_order:.2f}')
    
    print(f'  {verdict}  {ds:45s} mono={avg_mono:+.2f} snr={snr:5.1f} order={avg_order:+.2f}  [{"; ".join(reasons)}]')
