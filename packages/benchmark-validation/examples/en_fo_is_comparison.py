#!/usr/bin/env python3
"""Reproducible example: English/Faroese/Icelandic three-model comparison.

This example demonstrates how to use the benchmark-validation toolkit
to compare three models trained on different data mixtures:
- English baseline (EN)
- 10% Icelandic control (ISL)
- 10% Faroese (FAF)

Usage with pre-computed results (included in this repository):
    python examples/en_fo_is_comparison.py

Usage with custom results directory:
    python examples/en_fo_is_comparison.py --results-dir /path/to/results

The default results directory points to the sanitized item-level predictions
in this repository at experiments/faroese/results/.

Expected result file format:
    {results_dir}/{model}_{task}.json
    where model in {baseline, isl, faf} and task in {multiblimp, piqa_nonparallel_lmeval, ...}

Each file should contain a 'predictions' list with entries having:
    item_id (str), correct (bool), and optionally score (float).
"""

import argparse
import json
import os
import sys

# Add package to path for development
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from benchmark_validation import (
    ItemResult,
    ValidationError,
    mcnemar_test,
    paired_bootstrap_ci,
    paired_permutation_test,
    detect_floor_ceiling,
    spearman_rho,
    validate_paired_results,
    validate_same_dataset,
)

# Default: resolve relative to this file's location in the repo
_DEFAULT_RESULTS_DIR = os.path.join(
    os.path.dirname(__file__),
    '..', '..', '..',
    'experiments', 'faroese', 'results'
)

sys.path.insert(0, os.path.join(_DEFAULT_RESULTS_DIR, '..', 'scripts'))
from piqa_choices import valid_parallel_result

# Tasks to analyze: (task_suffix, chance_level, description)
# Chance levels: 50% for binary, 25% for four-way, 14.3% for seven-way
TASKS = [
    ('multiblimp', 50.0, 'MultiBLiMP (binary minimal pairs)'),
    ('piqa_nonparallel_lmeval', 50.0, 'PIQA non-parallel (binary, lm-eval protocol)'),
    ('piqa_parallel_lmeval', 25.0, 'PIQA parallel (four-way, lm-eval approximation)'),
    ('sib200_cf', 14.3, 'SIB-200 (7-way topic classification)'),
]

MODELS = ['baseline', 'isl', 'faf']
MODEL_LABELS = {'baseline': 'EN', 'isl': 'ISL', 'faf': 'FAF'}


class InvalidParallelResult(ValueError):
    """Archived Parallel evaluator did not score the full choice set."""


class ResultsNotFoundError(FileNotFoundError):
    """Raised when expected result files are missing."""
    pass


def load_predictions(results_dir: str, model: str, task: str) -> tuple[list[ItemResult], dict]:
    """Load item-level predictions from a result file.

    Returns:
        Tuple of (predictions, metadata dict).

    Raises:
        ResultsNotFoundError: If the result file does not exist.
        ValueError: If the file exists but has invalid format.
    """
    path = os.path.join(results_dir, f'{model}_{task}.json')
    if not os.path.exists(path):
        raise ResultsNotFoundError(
            f"Result file not found: {path}\n"
            f"Expected file: {model}_{task}.json in {results_dir}\n"
            f"Run the evaluation scripts first or check the path."
        )

    with open(path, encoding='utf-8') as f:
        data = json.load(f)

    if task.startswith('piqa_parallel') and not valid_parallel_result(data):
        raise InvalidParallelResult('Historical PIQA Parallel result did not score four choices; excluded')

    predictions = data.get('predictions', [])
    if not predictions:
        raise ValueError(f"No predictions found in {path}")

    # Check for required fields
    first = predictions[0]
    if 'item_id' not in first:
        raise ValueError(f"Missing 'item_id' field in {path}")
    if 'correct' not in first:
        raise ValueError(f"Missing 'correct' field in {path}")

    results = [
        ItemResult(
            item_id=str(p['item_id']),
            model=model,
            correct=bool(p['correct']),
            score=float(p.get('score', 0.0)),
        )
        for p in predictions
    ]

    # Extract metadata for compatibility checking
    metadata = {
        'dataset': data.get('dataset', 'unknown'),
        'dataset_revision': data.get('dataset_revision'),
        'model': data.get('model', model),
        'n_items': data.get('n_items', len(predictions)),
    }

    return results, metadata


def accuracy_fn(results: list[ItemResult]) -> float:
    """Compute accuracy as a percentage."""
    if not results:
        return 0.0
    return sum(1 for r in results if r.correct) / len(results) * 100.0


def compare_three_models(
    results_dir: str,
    task: str,
    chance_level: float = 50.0,
    description: str = '',
) -> dict | None:
    """Compare EN/ISL/FAF models on a task with paired statistical tests.

    Returns:
        Dict with accuracies and statistical results, or None if task skipped.
    """
    print(f'\n{"="*70}')
    print(f'TASK: {task}' + (f' — {description}' if description else ''))
    print('='*70)

    # Load predictions and metadata for all models
    all_results = {}
    all_metadata = {}
    missing = []
    for model in MODELS:
        try:
            results, metadata = load_predictions(results_dir, model, task)
            all_results[model] = results
            all_metadata[model] = metadata
        except InvalidParallelResult as e:
            print(f'  SKIP: {e}')
            return None
        except ResultsNotFoundError as e:
            missing.append(str(e))
        except ValueError as e:
            print(f'  ERROR: Invalid format for {model}/{task}: {e}')
            return None

    if missing:
        print(f'  SKIP: Missing result files for task {task}:')
        for msg in missing:
            print(f'    {msg.split(chr(10))[0]}')
        return None

    # Validate dataset compatibility across models
    try:
        for i, m1 in enumerate(MODELS):
            for m2 in MODELS[i+1:]:
                validate_same_dataset(all_metadata[m1], all_metadata[m2], m1, m2)
    except ValidationError as e:
        print(f'  ERROR: Dataset compatibility check failed: {e}')
        return None

    # Validate paired observations
    try:
        for i, m1 in enumerate(MODELS):
            for m2 in MODELS[i+1:]:
                validate_paired_results(
                    all_results[m1], all_results[m2], m1, m2,
                    require_all_paired=True,
                )
    except ValidationError as e:
        print(f'  ERROR: Paired observation check failed: {e}')
        return None

    # Accuracies
    print('\nAccuracies:')
    accs = {}
    for model in MODELS:
        acc = accuracy_fn(all_results[model])
        accs[model] = acc
        n = len(all_results[model])
        print(f'  {MODEL_LABELS[model]:5s}: {acc:6.2f}% (n={n})')

    # Floor/ceiling detection (descriptive, not inferential)
    fc = detect_floor_ceiling(list(accs.values()), chance_level=chance_level)
    print(f'\nFloor detected (>50% of models near chance): {fc["floor_detected"]}')
    print(f'Ceiling detected (>50% of models near max): {fc["ceiling_detected"]}')

    # Pairwise comparisons
    print('\nPairwise Comparisons (paired tests, 2000 resamples):')
    print(f'{"Comparison":20s} {"Delta":>8s} {"McNemar p":>12s} {"Bootstrap 95% CI":>20s} {"Perm p":>10s}')
    print('-' * 75)

    pairwise_results = {}
    for i, ma in enumerate(MODELS):
        for mb in MODELS[i + 1:]:
            ra, rb = all_results[ma], all_results[mb]
            delta = accs[ma] - accs[mb]

            mcn = mcnemar_test(ra, rb, validate=False)  # Already validated above
            boot = paired_bootstrap_ci(ra, rb, accuracy_fn, n_resamples=2000, seed=42, validate=False)
            perm = paired_permutation_test(ra, rb, accuracy_fn, n_permutations=2000, seed=42, validate=False)

            ci_str = f'[{boot["ci_lower"]:.1f}, {boot["ci_upper"]:.1f}]'
            pair_key = f'{MODEL_LABELS[ma]}_vs_{MODEL_LABELS[mb]}'
            pairwise_results[pair_key] = {
                'delta': delta,
                'mcnemar_p': mcn['p_value'],
                'bootstrap_ci': [boot['ci_lower'], boot['ci_upper']],
                'permutation_p': perm['p_value'],
            }
            print(f'{MODEL_LABELS[ma]:>5s} vs {MODEL_LABELS[mb]:5s}     {delta:>+7.2f}pp '
                  f'{mcn["p_value"]:>12.4f} {ci_str:>20s} {perm["p_value"]:>10.4f}')

    # Ranking (descriptive)
    ranking = sorted(accs.items(), key=lambda x: x[1], reverse=True)
    rank_str = ' > '.join(f'{MODEL_LABELS[m]}({a:.1f}%)' for m, a in ranking)
    print(f'\nObserved ranking: {rank_str}')

    return {
        'accuracies': accs,
        'pairwise': pairwise_results,
        'floor_detected': fc['floor_detected'],
        'ceiling_detected': fc['ceiling_detected'],
    }


def main():
    parser = argparse.ArgumentParser(
        description='EN/FO/IS three-model comparison',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--results-dir',
        default=_DEFAULT_RESULTS_DIR,
        help=f'Directory containing result JSON files (default: {_DEFAULT_RESULTS_DIR})',
    )
    args = parser.parse_args()

    results_dir = os.path.normpath(args.results_dir)

    print('=' * 70)
    print('EN/FO/IS Three-Model Comparison')
    print('Models: baseline (EN), isl (10% Icelandic), faf (10% Faroese)')
    print(f'Results directory: {results_dir}')
    print('=' * 70)

    if not os.path.isdir(results_dir):
        print(f'\nERROR: Results directory not found: {results_dir}')
        print('Please provide a valid directory with --results-dir or run evaluations first.')
        sys.exit(1)

    # Analyze each task
    all_task_results = {}
    for task, chance, description in TASKS:
        result = compare_three_models(results_dir, task, chance, description)
        if result:
            all_task_results[task] = result

    if not all_task_results:
        print('\nERROR: No tasks could be analyzed. Check that result files exist.')
        sys.exit(1)

    # Cross-task ranking correlation (descriptive)
    if len(all_task_results) >= 2:
        print(f'\n{"="*70}')
        print('CROSS-TASK RANKING CORRELATION (Spearman rho, descriptive)')
        print('='*70)
        print('Note: With only 3 models, rho can only take values in {-1, -0.5, 0.5, 1}.')
        print('This is a descriptive statistic, not a hypothesis test.')
        task_names = list(all_task_results.keys())
        for i, t1 in enumerate(task_names):
            for t2 in task_names[i + 1:]:
                scores1 = [all_task_results[t1]['accuracies'].get(m, 0) for m in MODELS]
                scores2 = [all_task_results[t2]['accuracies'].get(m, 0) for m in MODELS]
                rho = spearman_rho(scores1, scores2)
                print(f'  {t1:30s} vs {t2:30s}: rho={rho:+.3f}')

    # Summary — computed from actual results, not hardcoded
    print(f'\n{"="*70}')
    print('SUMMARY (computed from loaded data)')
    print('='*70)

    for task, result in all_task_results.items():
        accs = result['accuracies']
        best_model = max(accs, key=accs.get)
        worst_model = min(accs, key=accs.get)
        spread = accs[best_model] - accs[worst_model]
        print(f'\n{task}:')
        print(f'  Best: {MODEL_LABELS[best_model]} ({accs[best_model]:.1f}%)')
        print(f'  Worst: {MODEL_LABELS[worst_model]} ({accs[worst_model]:.1f}%)')
        print(f'  Spread: {spread:.1f}pp')

        # Report which pairwise differences are statistically significant
        for pair_key, pair_result in result['pairwise'].items():
            mcn_sig = pair_result['mcnemar_p'] < 0.05
            boot_excludes_zero = (
                pair_result['bootstrap_ci'][0] > 0 or
                pair_result['bootstrap_ci'][1] < 0
            )
            if mcn_sig and boot_excludes_zero:
                sig_str = 'significant (McNemar + bootstrap)' 
            elif mcn_sig:
                sig_str = 'significant (McNemar only)'
            elif boot_excludes_zero:
                sig_str = 'significant (bootstrap only)'
            else:
                sig_str = 'not significant'
            print(f'  {pair_key}: delta={pair_result["delta"]:+.1f}pp, {sig_str}')

    # Important caveats
    print(f'\n{"="*70}')
    print('CAVEATS')
    print('='*70)
    print('- Single training seed per model: training-seed variance is UNKNOWN.')
    print('  Observed differences may not replicate across training runs.')
    print('- Non-significant difference does NOT imply equivalence')
    print('  (absence of evidence is not evidence of absence).')
    print('- Statistical significance does NOT imply practical importance.')
    print('- bf16 precision may cause small numerical differences vs published results.')
    print('- These results describe these specific model checkpoints, not')
    print('  the general effectiveness of any training data mixture.')

    print(f'\nAnalyzed {len(all_task_results)}/{len(TASKS)} tasks successfully.')


if __name__ == '__main__':
    main()
