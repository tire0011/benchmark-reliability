import json
import math
from collections import defaultdict

with open('parsed_records.json') as f:
    records = json.load(f)

def get_score(model, ckpt, dataset, metric):
    for r in records:
        if (r['model'] == model and r['checkpoint'] == ckpt
                and r['dataset'] == dataset and r['metric'] == metric):
            return r
    return None

def get_bootstrap_scores(model, ckpt, dataset, metric):
    r = get_score(model, ckpt, dataset, metric)
    if not r or not r.get('raw_results'):
        return None
    raw = r['raw_results']
    if not isinstance(raw, list):
        return None
    key = metric.replace('test_', '')
    scores = []
    for item in raw:
        if isinstance(item, dict) and key in item:
            scores.append(item[key])
    return scores if scores else None

SHORT = {
    'lli-0.4b-baseline-30bt': 'EN-baseline',
    'lli-0.4b-3p-hplt3-fao-30bt': '3p-HPLT3-FO',
    'lli-0.4b-10p-hplt3-fao-30bt': '10p-HPLT3-FO',
    'lli-0.4b-10p-hplt4-fao-30bt': '10p-HPLT4-FO',
    'lli-0.4b-10p-openeurollm-fao-30bt': '10p-OEL-FO',
    'lli-0.4b-10p-fao-megacrawl-30bt': '10p-MegaCrawl-FO',
    'lli-0.4b-10p-hplt3-isl-30bt': '10p-HPLT3-IS',
}
MODEL_ORDER = ['lli-0.4b-baseline-30bt', 'lli-0.4b-10p-hplt3-isl-30bt',
               'lli-0.4b-3p-hplt3-fao-30bt', 'lli-0.4b-10p-hplt3-fao-30bt',
               'lli-0.4b-10p-hplt4-fao-30bt', 'lli-0.4b-10p-openeurollm-fao-30bt',
               'lli-0.4b-10p-fao-megacrawl-30bt']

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

datasets = list(PRIMARY_METRIC.keys())

print('=' * 110)
print('TABLE 1: Main checkpoint - all models x all datasets (primary metric)')
print('=' * 110)
header = f'{"Dataset":45s} ' + ' '.join(f'{SHORT[m]:>16s}' for m in MODEL_ORDER)
print(header)
print('-' * len(header))
for ds in datasets:
    metric = PRIMARY_METRIC[ds]
    row = f'{ds:45s} '
    for m in MODEL_ORDER:
        r = get_score(m, 'main', ds, metric)
        if r and r['score'] is not None:
            row += f'{r["score"]:>16.2f}'
        else:
            row += f'{"-":>16s}'
    print(row)

print()
print('=' * 110)
print('TABLE 2: Main checkpoint - score [95% CI] from EuroEval bootstrap')
print('=' * 110)
for ds in datasets:
    metric = PRIMARY_METRIC[ds]
    print(f'\n{ds} ({metric}):')
    for m in MODEL_ORDER:
        r = get_score(m, 'main', ds, metric)
        if r and r['score'] is not None:
            ci_lo, ci_hi = r.get('ci_lower'), r.get('ci_upper')
            if ci_lo is not None and ci_hi is not None:
                print(f'  {SHORT[m]:20s} {r["score"]:8.2f}  [{ci_lo:8.2f}, {ci_hi:8.2f}]')
            else:
                print(f'  {SHORT[m]:20s} {r["score"]:8.2f}  [no CI]')

print()
print('=' * 110)
print('TABLE 3: Bootstrap std (n=10 iters) - measurement noise per model')
print('=' * 110)
print(f'{"Dataset":45s} ' + ' '.join(f'{SHORT[m]:>16s}' for m in MODEL_ORDER))
print('-' * 110)
for ds in datasets:
    metric = PRIMARY_METRIC[ds]
    row = f'{ds:45s} '
    for m in MODEL_ORDER:
        bs = get_bootstrap_scores(m, 'main', ds, metric)
        if bs and len(bs) > 1:
            mean = sum(bs) / len(bs)
            var = sum((x - mean) ** 2 for x in bs) / (len(bs) - 1)
            std = math.sqrt(var)
            if 'mcc' in metric:
                std *= 100
            row += f'{std:>16.2f}'
        else:
            row += f'{"-":>16s}'
    print(row)

print()
print('=' * 110)
print('TABLE 4: Training dynamics across checkpoints')
print('=' * 110)
CKPT_ORDER = ['iter_0002000', 'iter_0004000', 'iter_0006000', 'iter_0008000',
              'iter_0010000', 'iter_0012000', 'iter_0014000', 'main']
CKPT_LABELS = ['2k', '4k', '6k', '8k', '10k', '12k', '14k', 'main']
for ds, metric in [('fosent', 'test_mcc'), ('foqa', 'test_f1'), ('flores-en-fo', 'test_chr_f3pp'), ('scala-fo', 'test_mcc')]:
    print(f'\n{ds} ({metric}):')
    header = f'{"Model":20s} ' + ' '.join(f'{c:>8s}' for c in CKPT_LABELS)
    print(header)
    for m in MODEL_ORDER:
        row = f'{SHORT[m]:20s} '
        for c in CKPT_ORDER:
            r = get_score(m, c, ds, metric)
            if r and r['score'] is not None:
                row += f'{r["score"]:>8.2f}'
            else:
                row += f'{"-":>8s}'
        print(row)

print()
print('=' * 110)
print('TABLE 5: Key paired comparisons (main checkpoint, with bootstrap sign test)')
print('=' * 110)

def delta(ds, metric, m_a, m_b):
    ra = get_score(m_a, 'main', ds, metric)
    rb = get_score(m_b, 'main', ds, metric)
    if not ra or not rb or ra['score'] is None or rb['score'] is None:
        return None
    diff = ra['score'] - rb['score']
    ba = get_bootstrap_scores(m_a, 'main', ds, metric)
    bb = get_bootstrap_scores(m_b, 'main', ds, metric)
    sig = ''
    if ba and bb and len(ba) == len(bb) and len(ba) > 0:
        wins = sum(1 for x, y in zip(ba, bb) if x > y)
        n = len(ba)
        sig = f' (boot {wins}/{n})'
    return diff, sig

comparisons = [
    ('FO vs EN baseline', 'lli-0.4b-10p-hplt3-fao-30bt', 'lli-0.4b-baseline-30bt'),
    ('FO vs IS control', 'lli-0.4b-10p-hplt3-fao-30bt', 'lli-0.4b-10p-hplt3-isl-30bt'),
    ('IS vs EN baseline', 'lli-0.4b-10p-hplt3-isl-30bt', 'lli-0.4b-baseline-30bt'),
    ('10p vs 3p FO (HPLT3)', 'lli-0.4b-10p-hplt3-fao-30bt', 'lli-0.4b-3p-hplt3-fao-30bt'),
    ('HPLT4 vs HPLT3 FO', 'lli-0.4b-10p-hplt4-fao-30bt', 'lli-0.4b-10p-hplt3-fao-30bt'),
    ('OEL vs HPLT3 FO', 'lli-0.4b-10p-openeurollm-fao-30bt', 'lli-0.4b-10p-hplt3-fao-30bt'),
    ('MegaCrawl vs HPLT3 FO', 'lli-0.4b-10p-fao-megacrawl-30bt', 'lli-0.4b-10p-hplt3-fao-30bt'),
]

for label, ma, mb in comparisons:
    print(f'\n{label}:  {SHORT[ma]} minus {SHORT[mb]}')
    for ds in datasets:
        metric = PRIMARY_METRIC[ds]
        result = delta(ds, metric, ma, mb)
        if result:
            diff, sig = result
            print(f'    {ds:45s} {diff:+8.2f}{sig}')
