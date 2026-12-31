"""Statistical analysis pipeline for evaluation results.

Loads item-level predictions from multiple models, computes:
- Paired comparisons (McNemar, paired bootstrap, permutation tests)
- Corrected FineTasks meta-measures
- Floor/ceiling detection
- Protocol sensitivity
- Machine-readable reliability report
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, asdict
from typing import Optional
from piqa_choices import valid_parallel_result

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'packages', 'benchmark-validation', 'src'))
from benchmark_validation import (
    ItemResult,
    CheckpointScore,
    mcnemar_test,
    paired_bootstrap_ci,
    paired_permutation_test,
    compute_all_meta_measures,
    detect_floor_ceiling,
    protocol_sensitivity,
    spearman_rho,
    kendall_tau,
    mcc_from_confusion,
    confusion_matrix_binary,
)


def load_predictions(filepath: str) -> dict:
    """Load predictions from an evaluation result file."""
    with open(filepath, encoding='utf-8') as f:
        return json.load(f)


def to_item_results(predictions: list[dict], model_name: str) -> list[ItemResult]:
    """Convert raw predictions to ItemResult objects."""
    results = []
    for p in predictions:
        results.append(ItemResult(
            item_id=p['item_id'],
            model=model_name,
            correct=p['correct'],
            score=p.get('score', 0.0),
            prediction=p.get('prediction'),
            reference=p.get('reference'),
        ))
    return results


def accuracy_metric(results: list[ItemResult]) -> float:
    """Accuracy metric function for bootstrap/permutation."""
    if not results:
        return 0.0
    return sum(1 for r in results if r.correct) / len(results) * 100.0


def analyze_task(results_by_model: dict[str, list[ItemResult]],
                 task_name: str,
                 chance_level: float = 50.0) -> dict:
    """Full statistical analysis for one task across models."""
    models = sorted(results_by_model.keys())
    n_models = len(models)

    # Per-model accuracy
    accuracies = {}
    for model, results in results_by_model.items():
        accuracies[model] = accuracy_metric(results)

    # Floor/ceiling detection
    floor_ceiling = detect_floor_ceiling(
        list(accuracies.values()),
        chance_level=chance_level,
        ceiling_level=100.0,
    )

    # Pairwise comparisons
    pairwise = {}
    for i, model_a in enumerate(models):
        for model_b in models[i + 1:]:
            pair_key = f'{model_a}_vs_{model_b}'
            results_a = results_by_model[model_a]
            results_b = results_by_model[model_b]

            mcnemar = mcnemar_test(results_a, results_b)
            bootstrap = paired_bootstrap_ci(results_a, results_b, accuracy_metric, n_resamples=2000)
            permutation = paired_permutation_test(results_a, results_b, accuracy_metric, n_permutations=2000)

            pairwise[pair_key] = {
                'model_a': model_a,
                'model_b': model_b,
                'accuracy_a': accuracies[model_a],
                'accuracy_b': accuracies[model_b],
                'delta': accuracies[model_a] - accuracies[model_b],
                'mcnemar': mcnemar,
                'bootstrap': bootstrap,
                'permutation': permutation,
            }

    # Ranking
    ranking = sorted(models, key=lambda m: accuracies[m], reverse=True)

    return {
        'task': task_name,
        'n_models': n_models,
        'accuracies': accuracies,
        'ranking': ranking,
        'floor_ceiling': floor_ceiling,
        'pairwise': pairwise,
    }


def analyze_checkpoint_dynamics(results_by_model_ckpt: dict[str, dict[str, list[ItemResult]]],
                                 task_name: str) -> dict:
    """Analyze score dynamics across checkpoints for FineTasks meta-measures."""
    scores = []
    for model, ckpt_results in results_by_model_ckpt.items():
        for ckpt, results in ckpt_results.items():
            # Extract step from checkpoint name
            step = 0
            if 'iter_' in ckpt:
                step = int(ckpt.replace('iter_', ''))
            elif ckpt == 'main':
                step = 999999  # final
            acc = accuracy_metric(results)
            scores.append(CheckpointScore(
                model=model,
                checkpoint=ckpt,
                step=step,
                score=acc,
            ))

    meta = compute_all_meta_measures(
        scores, task_name, chance_baseline=25.0 if task_name == "piqa_parallel" else 50.0
    )
    return {
        'task': task_name,
        'monotonicity': meta.monotonicity,
        'non_randomness': meta.non_randomness,
        'ranking_consistency': meta.ranking_consistency,
        'noise': meta.noise,
        'n_models': meta.n_models,
        'n_checkpoints': meta.n_checkpoints,
        'details': meta.details,
    }


def generate_report(all_results: dict, output_path: str):
    """Generate machine-readable JSON report and Markdown summary."""
    # JSON report
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)

    # Markdown summary
    md_path = output_path.replace('.json', '.md')
    lines = ['# Benchmark Reliability Report', '']

    for task_name, task_result in all_results.get('tasks', {}).items():
        lines.append(f'## {task_name}')
        lines.append('')
        lines.append('### Accuracies')
        lines.append('')
        lines.append('| Model | Accuracy |')
        lines.append('|---|---:|')
        for model, acc in sorted(task_result['accuracies'].items(), key=lambda x: x[1], reverse=True):
            lines.append(f'| {model} | {acc:.2f}% |')
        lines.append('')

        fc = task_result['floor_ceiling']
        lines.append(f"Floor detected: {fc['floor_detected']} ({fc['at_floor_fraction']*100:.0f}% at floor)")
        lines.append(f"Ceiling detected: {fc['ceiling_detected']} ({fc['at_ceiling_fraction']*100:.0f}% at ceiling)")
        lines.append('')

        lines.append('### Pairwise Comparisons')
        lines.append('')
        lines.append('| Comparison | Delta | McNemar p | Bootstrap CI | Perm p |')
        lines.append('|---|---:|---:|---|---:|')
        for pair_key, pair in task_result['pairwise'].items():
            mc = pair['mcnemar']
            bs = pair['bootstrap']
            pm = pair['permutation']
            ci_str = f"[{bs.get('ci_lower', 0):.1f}, {bs.get('ci_upper', 0):.1f}]" if 'ci_lower' in bs else 'N/A'
            lines.append(
                f"| {pair['model_a']} vs {pair['model_b']} | "
                f"{pair['delta']:+.2f} | "
                f"{mc.get('p_value', 1.0):.4f} | "
                f"{ci_str} | "
                f"{pm.get('p_value', 1.0):.4f} |"
            )
        lines.append('')

    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print(f'Report saved to {output_path} and {md_path}')


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', default=os.path.join(os.path.dirname(__file__), '..', 'results'),
                        help='Directory containing result JSON files')
    parser.add_argument('--output', default=None,
                        help='Output path for reliability report (default: <results-dir>/reliability_report.json)')
    args = parser.parse_args()

    if args.output is None:
        args.output = os.path.join(args.results_dir, 'reliability_report.json')

    if not os.path.isdir(args.results_dir):
        print(f'ERROR: Results directory not found: {args.results_dir}')
        sys.exit(1)

    # Find all result files
    result_files = []
    for fname in os.listdir(args.results_dir):
        if fname.endswith('.json') and not fname.startswith('reliability'):
            result_files.append(os.path.join(args.results_dir, fname))

    print(f'Found {len(result_files)} result files')

    # Group by task
    tasks = {}
    for filepath in result_files:
        data = load_predictions(filepath)
        task = data.get('task', 'unknown')
        model = data.get('model', 'unknown')
        predictions = data.get('predictions', [])

        if task == 'piqa_parallel' and not valid_parallel_result(data):
            print(f'Skipping invalid/incomplete four-choice PIQA Parallel result: {filepath}')
            continue
        if not predictions:
            continue
        if task not in tasks:
            tasks[task] = {}
        tasks[task][model] = to_item_results(predictions, model)

    # Analyze each task
    all_results = {'tasks': {}}
    for task_name, results_by_model in tasks.items():
        print(f'Analyzing {task_name} ({len(results_by_model)} models)...')
        chance = (25.0 if task_name == 'piqa_parallel' else
                  50.0 if 'piqa' in task_name.lower() or 'multiblimp' in task_name.lower() else 100.0 / 7)
        analysis = analyze_task(results_by_model, task_name, chance_level=chance)
        all_results['tasks'][task_name] = analysis

    generate_report(all_results, args.output)


if __name__ == '__main__':
    main()
