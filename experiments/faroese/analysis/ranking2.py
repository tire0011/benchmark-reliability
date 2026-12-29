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

datasets = list(PRIMARY_METRIC.keys())
score_matrix = {}
for ds in datasets:
    metric = PRIMARY_METRIC[ds]
    scores = [get_score(m, 'main', ds, metric) for m in MODEL_ORDER]
    if all(s is not None for s in scores):
        score_matrix[ds] = scores

print('=' * 100)
print('SPEARMAN RHO BETWEEN BENCHMARKS (main checkpoint, 7 models)')
print('=' * 100)
valid_ds = [ds for ds in datasets if ds in score_matrix]
header = 'dataset'.ljust(42) + ''.join(ds[:12].rjust(14) for ds in valid_ds)
print(header)
for ds_a in valid_ds:
    row = ds_a.ljust(42)
    for ds_b in valid_ds:
        rho = spearman(score_matrix[ds_a], score_matrix[ds_b])
        row += f'{rho:>14.2f}'
    print(row)

print()
print('=' * 100)
print('MODEL RANKS PER BENCHMARK (1=best)')
print('=' * 100)
header = 'model'.ljust(10) + ''.join(ds[:12].rjust(14) for ds in valid_ds)
print(header)
for i, m in enumerate(MODEL_ORDER):
    row = SHORT[m].ljust(10)
    for ds in valid_ds:
        scores = score_matrix[ds]
        sorted_scores = sorted(scores, reverse=True)
        rank = sorted_scores.index(scores[i]) + 1
        row += f'{rank:>14d}'
    print(row)

print()
print('=' * 100)
print('CHECKPOINT RANKING STABILITY (Spearman rho vs main)')
print('=' * 100)
CKPTS = ['iter_0002000', 'iter_0004000', 'iter_0006000', 'iter_0008000',
         'iter_0010000', 'iter_0012000', 'iter_0014000']
for ds in ['foqa', 'flores-en-fo', 'flores-fo-en', 'fosent', 'fone', 'wikiann-fo', 'gerlangmod-fo']:
    metric = PRIMARY_METRIC[ds]
    main_scores = [get_score(m, 'main', ds, metric) for m in MODEL_ORDER]
    if not all(s is not None for s in main_scores):
        continue
    rhos = []
    for ck in CKPTS:
        scores = [get_score(m, ck, ds, metric) for m in MODEL_ORDER]
        if all(s is not None for s in scores):
            rhos.append(f'{ck.replace("iter_000", "").replace("iter_001", "")}: {spearman(scores, main_scores):.2f}')
    print(f'  {ds:25s} ' + '  '.join(rhos))

print()
print('=' * 100)
print('FLOOR EFFECT: models within 10 MCC points of chance (MCC=0)')
print('=' * 100)
MCC_DATASETS = ['fosent', 'scala-fo', 'foblimp-pairwise-linguistic-acceptability',
                'faroese-semantic-relations', 'faroese-metaphorical-explanations',
                'fobcomp', 'foblimp-translation-preference']
for ds in MCC_DATASETS:
    metric = PRIMARY_METRIC[ds]
    at_floor = 0
    scores_str = []
    for m in MODEL_ORDER:
        s = get_score(m, 'main', ds, metric)
        if s is not None:
            scores_str.append(f'{SHORT[m]}={s:.1f}')
            if abs(s) < 10:
                at_floor += 1
    joined = ', '.join(scores_str)
    print(f'  {ds:45s} {at_floor}/7 near chance')
    print(f'    {joined}')
