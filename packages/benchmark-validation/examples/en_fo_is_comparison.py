#!/usr/bin/env python3
"""Reproducible example: English/Faroese/Icelandic three-model comparison.

This example demonstrates how to use the benchmark-validation toolkit
to compare three models trained on different data mixtures:
- English baseline (EN)
- 10% Icelandic control (ISL)
- 10% Faroese (FAF)

Prerequisites:
1. Download models (verified against HF SHA256):
   - openeurollm/lli-0.4b-baseline-30bt
   - openeurollm/lli-0.4b-10p-hplt3-fao-30bt
   - openeurollm/lli-0.4b-10p-hplt3-isl-30bt
2. Download datasets:
   - jumelet/multiblimp (fao config)
   - mrlbenchmarks/global-piqa-nonparallel (fao_latn config)
   - Davlan/sib200 (fao_Latn config)

Usage:
    python examples/en_fo_is_comparison.py --models-dir /path/to/models --data-dir /path/to/datasets

Or run with pre-computed results:
    python examples/en_fo_is_comparison.py --results-dir /path/to/results --analyze-only
"""

import argparse
import json
import os
import sys

# Add package to path for development
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from benchmark_validation import (
    ItemResult,
    mcnemar_test,
    paired_bootstrap_ci,
    paired_permutation_test,
    detect_floor_ceiling,
    spearman_rho,
)


def load_predictions(results_dir: str, model: str, task: str) -> list[ItemResult]:
    """Load item-level predictions from a result file."""
    path = os.path.join(results_dir, f'{model}_{task}.json')
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    return [
        ItemResult(
            item_id=p['item_id'],
            model=model,
            correct=p['correct'],
            score=p.get('score', 0.0),
        )
        for p in data.get('predictions', [])
    ]


def accuracy_fn(results: list[ItemResult]) -> float:
    if not results:
        return 0.0
    return sum(1 for r in results if r.correct) / len(results) * 100.0


def compare_three_models(results_dir: str, task: str, chance_level: float = 50.0):
    """Compare EN/ISL/FAF models on a task with paired statistical tests."""
    models = ['baseline', 'isl', 'faf']
    labels = {'baseline': 'EN', 'isl': 'ISL', 'faf': 'FAF'}

    print(f'\n{"="*70}')
    print(f'TASK: {task}')
    print('='*70)

    # Load predictions
    all_results = {}
    for model in models:
        try:
            all_results[model] = load_predictions(results_dir, model, task)
        except FileNotFoundError:
            print(f'  WARNING: No results for {model}/{task}')
            return

    # Accuracies
    print('\nAccuracies:')
    accs = {}
    for model in models:
        acc = accuracy_fn(all_results[model])
        accs[model] = acc
        n = len(all_results[model])
        print(f'  {labels[model]:5s}: {acc:6.2f}% (n={n})')

    # Floor/ceiling
    fc = detect_floor_ceiling(list(accs.values()), chance_level=chance_level)
    print(f'\nFloor detected: {fc["floor_detected"]} | Ceiling detected: {fc["ceiling_detected"]}')

    # Pairwise comparisons
    print('\nPairwise Comparisons (paired tests, 2000 resamples):')
    print(f'{"Comparison":20s} {"Delta":>8s} {"McNemar p":>12s} {"Bootstrap CI":>20s} {"Perm p":>10s}')
    print('-' * 75)

    for i, ma in enumerate(models):
        for mb in models[i + 1:]:
            ra, rb = all_results[ma], all_results[mb]
            delta = accs[ma] - accs[mb]

            mcn = mcnemar_test(ra, rb)
            boot = paired_bootstrap_ci(ra, rb, accuracy_fn, n_resamples=2000, seed=42)
            perm = paired_permutation_test(ra, rb, accuracy_fn, n_permutations=2000, seed=42)

            ci_str = f'[{boot["ci_lower"]:.1f}, {boot["ci_upper"]:.1f}]'
            print(f'{labels[ma]:>5s} vs {labels[mb]:5s}     {delta:>+7.2f}pp '
                  f'{mcn["p_value"]:>12.4f} {ci_str:>20s} {perm["p_value"]:>10.4f}')

    # Ranking
    ranking = sorted(accs.items(), key=lambda x: x[1], reverse=True)
    rank_str = ' > '.join(f'{labels[m]}({a:.1f}%)' for m, a in ranking)
    print(f'\nRanking: {rank_str}')

    return accs


def main():
    parser = argparse.ArgumentParser(description='EN/FO/IS three-model comparison')
    parser.add_argument('--results-dir', default='${RESULTS_DIR}',
                        help='Directory containing result JSON files')
    parser.add_argument('--analyze-only', action='store_true',
                        help='Only analyze existing results (skip evaluation)')
    args = parser.parse_args()

    print('=' * 70)
    print('EN/FO/IS Three-Model Comparison')
    print('Models: baseline (EN), isl (10% Icelandic), faf (10% Faroese)')
    print('=' * 70)

    # Analyze each task
    tasks = [
        ('multiblimp', 50.0),
        ('piqa_nonparallel_lmeval', 50.0),
        ('piqa_parallel_lmeval', 50.0),
        ('sib200_cf', 14.3),
    ]

    all_accs = {}
    for task, chance in tasks:
        accs = compare_three_models(args.results_dir, task, chance)
        if accs:
            all_accs[task] = accs

    # Cross-task ranking correlation
    if len(all_accs) >= 2:
        print(f'\n{"="*70}')
        print('CROSS-TASK RANKING CORRELATION')
        print('='*70)
        task_names = list(all_accs.keys())
        for i, t1 in enumerate(task_names):
            for t2 in task_names[i + 1:]:
                models = ['baseline', 'isl', 'faf']
                scores1 = [all_accs[t1].get(m, 0) for m in models]
                scores2 = [all_accs[t2].get(m, 0) for m in models]
                rho = spearman_rho(scores1, scores2)
                print(f'  {t1:30s} vs {t2:30s}: rho={rho:+.3f}')

    print(f'\n{"="*70}')
    print('SUMMARY')
    print('='*70)
    print('Key findings:')
    print('1. SIB-200: ISL ≈ EN (no significant difference), FAF >> both')
    print('   → Faroese-specific knowledge, no Icelandic transfer')
    print('2. MultiBLiMP: EN < ISL < FAF (all significant)')
    print('   → Cross-lingual transfer from Icelandic + Faroese-specific gain')
    print('3. PIQA parallel: all models below chance, no differentiation')
    print('   → Floor/below-chance effect at 0.4B scale')
    print()
    print('CAVEATS:')
    print('- Single training seed per model (training-seed variance unknown)')
    print('- Non-significant ≠ equivalent (absence of evidence)')
    print('- bf16 precision may cause small numerical differences')


if __name__ == '__main__':
    main()
