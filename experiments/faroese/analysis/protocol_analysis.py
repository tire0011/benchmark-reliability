import json

# Repo's own proxy suite results (custom protocol)
with open('faroese-collection/results/small-model-ablations.json') as f:
    repo_results = json.load(f)

# HF EuroEval results
with open('parsed_records.json') as f:
    hf_records = json.load(f)

def get_hf(model, dataset, metric):
    for r in hf_records:
        if (r['model'] == model and r['checkpoint'] == 'main'
                and r['dataset'] == dataset and r['metric'] == metric):
            return r['score']
    return None

print('=' * 100)
print('PROTOCOL SENSITIVITY: Repo custom suite vs HF EuroEval (same models, main checkpoint)')
print('=' * 100)
print()
print('Models compared: lli-0.4b-baseline-30bt and lli-0.4b-10p-hplt3-fao-30bt')
print()

# Repo results
repo_baseline = None
repo_10p = None
for row in repo_results['rows']:
    if 'baseline' in row['model_id']:
        repo_baseline = row
    elif '10p-hplt3' in row['model_id']:
        repo_10p = row

print('--- Repo small-model-proxy-suite (custom protocol) ---')
print(f'{"Metric":40s} {"baseline":>12s} {"10p-hplt3-fao":>15s} {"delta":>10s}')
print('-' * 80)
repo_metrics = [
    ('small_proxy_average', 'small_proxy_average'),
    ('fosent (MCC x100)', 'fosent'),
    ('foqa (F1)', 'foqa'),
    ('multiblimp_fao (acc)', 'multiblimp_fao'),
    ('piqa_nonparallel (acc_bytes)', 'global_piqa_nonparallel_cloze_fao_latn'),
    ('sib200_cf (acc)', 'sib200_fao_Latn_7shot_cf'),
    ('flores_en_fo (chrf)', 'reference_flores200_eng_Latn_fao_Latn'),
    ('flores_fo_en (chrf)', 'reference_flores200_fao_Latn_eng_Latn'),
    ('flores_bpb', 'lm-bpb'),
    ('hplt4_bpb', 'holdout-hplt4-bpb'),
]
for label, key in repo_metrics:
    if key == 'small_proxy_average':
        b = repo_baseline.get('small_proxy_average')
        t = repo_10p.get('small_proxy_average')
    else:
        b = repo_baseline.get('scores', {}).get(key, {}).get('value')
        t = repo_10p.get('scores', {}).get(key, {}).get('value')
    if b is not None and t is not None:
        print(f'{label:40s} {b:>12.2f} {t:>15.2f} {t-b:>+10.2f}')

print()
print('--- HF EuroEval (default few-shot protocol) ---')
print(f'{"Metric":40s} {"baseline":>12s} {"10p-hplt3-fao":>15s} {"delta":>10s}')
print('-' * 80)
hf_metrics = [
    ('fosent (test_mcc)', 'fosent', 'test_mcc'),
    ('foqa (test_f1)', 'foqa', 'test_f1'),
    ('flores-en-fo (chrf3pp)', 'flores-en-fo', 'test_chr_f3pp'),
    ('flores-fo-en (chrf3pp)', 'flores-fo-en', 'test_chr_f3pp'),
    ('scala-fo (test_mcc)', 'scala-fo', 'test_mcc'),
    ('faroese-semantic-relations (mcc)', 'faroese-semantic-relations', 'test_mcc'),
    ('faroese-metaphorical-exp (mcc)', 'faroese-metaphorical-explanations', 'test_mcc'),
    ('fone (micro_f1_no_misc)', 'fone', 'test_micro_f1_no_misc'),
    ('wikiann-fo (micro_f1_no_misc)', 'wikiann-fo', 'test_micro_f1_no_misc'),
    ('gerlangmod-fo (micro_f1)', 'gerlangmod-fo', 'test_micro_f1'),
    ('fobcomp (test_mcc)', 'fobcomp', 'test_mcc'),
    ('foblimp-pairwise (test_mcc)', 'foblimp-pairwise-linguistic-acceptability', 'test_mcc'),
    ('foblimp-trans-pref (test_mcc)', 'foblimp-translation-preference', 'test_mcc'),
    ('multi-wiki-qa-fo (test_f1)', 'multi-wiki-qa-fo', 'test_f1'),
    ('faroese-gram-corr (exact_match)', 'faroese-grammatical-correctness', 'test_exact_match'),
]
for label, ds, metric in hf_metrics:
    b = get_hf('lli-0.4b-baseline-30bt', ds, metric)
    t = get_hf('lli-0.4b-10p-hplt3-fao-30bt', ds, metric)
    if b is not None and t is not None:
        print(f'{label:40s} {b:>12.2f} {t:>15.2f} {t-b:>+10.2f}')

print()
print('=' * 100)
print('KEY OBSERVATIONS:')
print('=' * 100)
print()
print('1. FoSent: Repo shows -3.6 -> +26.6 (delta +30.2); HF EuroEval shows -4.9 -> +6.0 (delta +10.9)')
print('   -> Same benchmark, SAME models, but 3x different delta due to protocol!')
print('   -> Repo uses candidate log-likelihood; HF uses default EuroEval few-shot generation')
print()
print('2. FoQA: Repo shows 1.6 -> 11.4 (delta +9.9); HF EuroEval shows 1.6 -> 8.1 (delta +6.5)')
print('   -> Similar direction but different magnitude')
print()
print('3. FLORES: Repo uses flores200-reference-v1 (5-shot, corpus chrF, 1012 pairs)')
print('   -> HF uses EuroEval flores-en-fo (few-shot, chrf3pp, subsampled)')
print('   -> Repo: 6.8 -> 16.6; HF: 8.1 -> 15.7 (EN->FO)')
print()
print('4. Benchmarks in HF but NOT in repo proxy suite:')
print('   -> fone, wikiann-fo, scala-fo, foblimp-pairwise, fobcomp,')
print('      foblimp-translation-preference, multi-wiki-qa-fo, gerlangmod-fo,')
print('      faroese-grammatical-correctness, faroese-semantic-relations,')
print('      faroese-metaphorical-explanations')
print('   -> Most of these are at FLOOR for 0.4B models (see FineTasks analysis)')
print()
print('5. Benchmarks in repo proxy suite but NOT in HF EuroEval:')
print('   -> MultiBLiMP-fo (lm-eval harness)')
print('   -> Global PIQA non-parallel (lm-eval harness)')
print('   -> SIB-200 7-shot CF (lm-eval harness, custom protocol)')
print('   -> FLORES BPB (custom FP32 UTF-8)')
print('   -> HPLT4 BPB (custom FP32 UTF-8)')
print()
print('=' * 100)
print('CONTAMINATION ANALYSIS: HPLT3 -> HPLT4 holdout overlap')
print('=' * 100)
print()
print('From repo docs (small-model-ablations.md section 4):')
print('  "10% of 30BT = 3B Faroese tokens on HPLT 3 (~15-20+ epochs of heavy repetition),')
print('   and HPLT 3 overlaps our HPLT 4 web holdout split."')
print()
print('Evidence from repo pilot results:')
print(f'  10p-hplt3-fao HPLT4 BPB: {repo_10p["scores"]["holdout-hplt4-bpb"]["value"]:.4f}')
print(f'  10p-hplt3-fao FLORES BPB: {repo_10p["scores"]["lm-bpb"]["value"]:.4f}')
print(f'  baseline HPLT4 BPB: {repo_baseline["scores"]["holdout-hplt4-bpb"]["value"]:.4f}')
print(f'  baseline FLORES BPB: {repo_baseline["scores"]["lm-bpb"]["value"]:.4f}')
print()
print('  HPLT4 BPB drops from 3.061 to 0.688 (delta -2.373) — suspiciously large')
print('  FLORES BPB drops from 3.732 to 1.498 (delta -2.235) — also large but cleaner (OOD)')
print()
print('  For comparison, 9B CPT runs achieve HPLT4 BPB ~0.62-0.73 after 1-3 epochs')
print('  on 194M-493M unique Faroese tokens. The 0.4B model seeing 3B HPLT3 tokens')
print('  (with HPLT4 overlap) achieves 0.688 — consistent with memorization of overlap.')
print()
print('  => HPLT4 BPB is CONTAMINATED for HPLT3-trained models. Use FLORES BPB instead.')
