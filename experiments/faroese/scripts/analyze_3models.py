"""Comprehensive 3-model statistical analysis.

Compares baseline (EN), ISL (Icelandic), FAF (Faroese) across all tasks.
Computes paired statistical tests with item-level data.

Usage:
    python analyze_3models.py [--results-dir PATH]

Default results directory: ../results/ (relative to this script).
"""

import argparse
import json
import os
import sys

from piqa_choices import valid_parallel_result

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'packages', 'benchmark-validation', 'src'))
from benchmark_validation import (
    ItemResult,
    mcnemar_test,
    paired_bootstrap_ci,
    paired_permutation_test,
    detect_floor_ceiling,
    spearman_rho,
    kendall_tau,
)

# Default: results directory relative to this script
_DEFAULT_RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')

MODELS = ['baseline', 'isl', 'faf']
MODEL_LABELS = {'baseline': 'EN-baseline', 'isl': 'ISL-control', 'faf': 'FAF-10%'}


def load_task_results(task_suffix, results_dir):
    """Load results for a task across all models."""
    results = {}
    for model in MODELS:
        # Try different filename patterns
        patterns = [
            f'{model}_{task_suffix}_4choice.json',  # corrected PIQA Parallel rerun (valid) takes precedence
            f'{model}_{task_suffix}.json',
            f'{model}_{task_suffix}_full.json',
        ]
        for pattern in patterns:
            path = os.path.join(results_dir, pattern)
            if os.path.exists(path):
                with open(path, encoding='utf-8') as f:
                    data = json.load(f)
                results[model] = data
                break
    return results


def to_item_results(data, model):
    """Convert to ItemResult list."""
    results = []
    for p in data.get('predictions', []):
        results.append(ItemResult(
            item_id=p['item_id'],
            model=model,
            correct=p['correct'],
            score=p.get('score', 0.0),
            prediction=p.get('prediction'),
            reference=p.get('reference'),
        ))
    return results


def accuracy_fn(results):
    if not results:
        return 0.0
    return sum(1 for r in results if r.correct) / len(results) * 100.0


def analyze_task(task_name, task_suffix, results_dir, chance_level=50.0):
    """Full analysis for one task."""
    print(f'\n{"="*80}')
    print(f'TASK: {task_name}')
    print('='*80)

    data = load_task_results(task_suffix, results_dir)
    if len(data) < 2:
        print(f'  Skipping (insufficient data: {list(data.keys())})')
        return None

    if task_suffix == "piqa_parallel" and not all(valid_parallel_result(d) for d in data.values()):
        print("  Skipping invalid/incomplete four-choice PIQA Parallel results.")
        return None

    # Convert to ItemResults
    item_results = {m: to_item_results(d, m) for m, d in data.items()}

    # Accuracies
    print('\nAccuracies:')
    accs = {}
    for model in MODELS:
        if model in item_results:
            acc = accuracy_fn(item_results[model])
            accs[model] = acc
            n = len(item_results[model])
            print(f'  {MODEL_LABELS[model]:15s}: {acc:6.2f}% (n={n})')

    # Floor/ceiling
    fc = detect_floor_ceiling(list(accs.values()), chance_level=chance_level)
    print(f'\nFloor detected: {fc["floor_detected"]} ({fc["at_floor_fraction"]*100:.0f}% at floor)')
    print(f'Ceiling detected: {fc["ceiling_detected"]} ({fc["at_ceiling_fraction"]*100:.0f}% at ceiling)')

    # Pairwise comparisons
    print('\nPairwise Comparisons:')
    pairwise_results = {}
    models_present = [m for m in MODELS if m in item_results]
    for i, ma in enumerate(models_present):
        for mb in models_present[i + 1:]:
            ra = item_results[ma]
            rb = item_results[mb]
            delta = accs[ma] - accs[mb]

            mcnemar = mcnemar_test(ra, rb)
            bootstrap = paired_bootstrap_ci(ra, rb, accuracy_fn, n_resamples=2000, seed=42)
            permutation = paired_permutation_test(ra, rb, accuracy_fn, n_permutations=2000, seed=42)

            pair_key = f'{ma}_vs_{mb}'
            pairwise_results[pair_key] = {
                'delta': delta,
                'mcnemar_p': mcnemar.get('p_value'),
                'mcnemar_b01': mcnemar.get('b01'),
                'mcnemar_b10': mcnemar.get('b10'),
                'bootstrap_ci': [bootstrap.get('ci_lower'), bootstrap.get('ci_upper')],
                'bootstrap_excludes_zero': bootstrap.get('ci_excludes_zero'),
                'permutation_p': permutation.get('p_value'),
            }

            print(f'\n  {MODEL_LABELS[ma]} vs {MODEL_LABELS[mb]}:')
            print(f'    Delta: {delta:+.2f}pp')
            print(f'    McNemar: p={mcnemar.get("p_value", 1.0):.4f} (b01={mcnemar.get("b01")}, b10={mcnemar.get("b10")})')
            ci_lo = bootstrap.get('ci_lower', 0)
            ci_hi = bootstrap.get('ci_upper', 0)
            print(f'    Bootstrap 95% CI: [{ci_lo:.2f}, {ci_hi:.2f}] (excludes zero: {bootstrap.get("ci_excludes_zero")})')
            print(f'    Permutation: p={permutation.get("p_value", 1.0):.4f}')

    return {
        'task': task_name,
        'accuracies': accs,
        'floor_ceiling': fc,
        'pairwise': pairwise_results,
    }


def analyze_fosent(results_dir):
    """Special analysis for FoSent (has both generative and CLL).

    Note: Item-level FoSent data is not included in this repository due to
    CC-BY-NC-4.0 license restrictions on the source data. This function
    loads aggregate statistics from fosent_aggregate.json instead.
    For item-level analysis, obtain the original dataset and run
    eval_fosent.py locally.
    """
    print(f'\n{"="*80}')
    print('TASK: FoSent (generative vs CLL protocol comparison)')
    print('='*80)

    # Try aggregate file first (included in repo)
    aggregate_path = os.path.join(results_dir, 'fosent_aggregate.json')
    if os.path.exists(aggregate_path):
        with open(aggregate_path, encoding='utf-8') as f:
            agg = json.load(f)
        print('\nNote: Using aggregate statistics (item-level data not included')
        print('      due to CC-BY-NC-4.0 license on source data).')
        print(f'      Source: {agg.get("_source_url", "unknown")}')
        print(f'      License: {agg.get("_source_license", "unknown")}')

        models_data = agg.get('models', {})
        print('\nProtocol Comparison (MCC x100):')
        print(f'{"Model":15s} {"Gen MCC":>10s} {"CLL MCC":>10s} {"Gen Acc":>10s} {"CLL Acc":>10s}')
        print('-' * 60)
        for model in MODELS:
            if model in models_data:
                d = models_data[model]
                gen = d.get('generative', {})
                cll = d.get('cll', {})
                print(f'{MODEL_LABELS[model]:15s} {gen.get("mcc", 0):>10.2f} {cll.get("mcc", 0):>10.2f} '
                      f'{gen.get("accuracy", 0):>10.2f} {cll.get("accuracy", 0):>10.2f}')

        print('\nCLL Prediction Distribution:')
        for model in MODELS:
            if model in models_data:
                dist = models_data[model].get('cll_prediction_distribution', {})
                print(f'  {MODEL_LABELS[model]:15s} CLL preds: {dist}')

        return {'task': 'fosent', 'aggregate': models_data}

    # Fall back to item-level files (if user has them locally)
    data = load_task_results('fosent_full', results_dir)
    if len(data) < 2:
        print('  Skipping (no FoSent data available)')
        print('  Aggregate statistics: see fosent_aggregate.json')
        print('  Item-level analysis: run eval_fosent.py with the original dataset')
        return None

    print('\nProtocol Comparison (MCC x100):')
    print(f'{"Model":15s} {"Gen MCC":>10s} {"CLL MCC":>10s} {"Gen Acc":>10s} {"CLL Acc":>10s} {"Parseable":>10s}')
    print('-' * 70)
    for model in MODELS:
        if model in data:
            d = data[model]
            gen = d.get('generative', {})
            cll = d.get('cll', {})
            print(f'{MODEL_LABELS[model]:15s} {gen.get("mcc", 0):>10.2f} {cll.get("mcc", 0):>10.2f} '
                  f'{gen.get("accuracy", 0):>10.2f} {cll.get("accuracy", 0):>10.2f} '
                  f'{gen.get("parseable_rate", 0):>10.1f}%')

    # CLL class distribution analysis
    print('\nCLL Prediction Distribution:')
    from collections import Counter
    for model in MODELS:
        if model in data:
            preds = data[model].get('predictions', [])
            cll_preds = Counter(p['cll_prediction'] for p in preds)
            refs = Counter(p['reference_label'] for p in preds)
            print(f'  {MODEL_LABELS[model]:15s} CLL preds: {dict(cll_preds)}')
            if model == MODELS[0]:
                print(f'  {"(reference)":15s} refs:    {dict(refs)}')

    return {'task': 'fosent', 'data': {m: data[m] for m in MODELS if m in data}}


def main():
    parser = argparse.ArgumentParser(description='3-model statistical analysis')
    parser.add_argument('--results-dir', default=_DEFAULT_RESULTS_DIR,
                        help=f'Directory containing result JSON files (default: {_DEFAULT_RESULTS_DIR})')
    args = parser.parse_args()
    results_dir = os.path.normpath(args.results_dir)

    if not os.path.isdir(results_dir):
        print(f'ERROR: Results directory not found: {results_dir}')
        sys.exit(1)

    print(f'Results directory: {results_dir}')

    all_results = {}

    # MultiBLiMP (chance = 50%)
    r = analyze_task('MultiBLiMP', 'multiblimp', results_dir, chance_level=50.0)
    if r:
        all_results['multiblimp'] = r

    # PIQA nonparallel (chance = 50%)
    r = analyze_task('PIQA nonparallel', 'piqa_nonparallel', results_dir, chance_level=50.0)
    if r:
        all_results['piqa_nonparallel'] = r

    # PIQA parallel (chance = 25%; skip incomplete historical runs)
    r = analyze_task('PIQA parallel', 'piqa_parallel', results_dir, chance_level=25.0)
    if r:
        all_results['piqa_parallel'] = r

    # SIB-200 (chance = 1/7 = 14.3%)
    r = analyze_task('SIB-200 CF', 'sib200_cf', results_dir, chance_level=14.3)
    if r:
        all_results['sib200_cf'] = r

    # FoSent special analysis
    r = analyze_fosent(results_dir)
    if r:
        all_results['fosent'] = r

    # Save results (use distinct filename to avoid overwriting curated analysis)
    output_path = os.path.join(results_dir, 'statistical_analysis_regenerated.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f'\n\nResults saved to {output_path}')
    print('Note: The curated statistical_analysis.json is not overwritten.')

    # Print summary ranking
    print(f'\n{"="*80}')
    print('SUMMARY: Model Rankings by Task')
    print('='*80)
    for task_name, result in all_results.items():
        if task_name == 'fosent':
            continue
        accs = result.get('accuracies', {})
        ranking = sorted(accs.items(), key=lambda x: x[1], reverse=True)
        rank_str = ' > '.join(f'{MODEL_LABELS[m]}({a:.1f}%)' for m, a in ranking)
        print(f'  {task_name:20s}: {rank_str}')


if __name__ == '__main__':
    main()
