"""Evaluate Faroese language models on public benchmarks.

Supports:
- MultiBLiMP: minimal pair log-likelihood comparison
- PIQA: four-choice parallel / two-choice nonparallel log-likelihood comparison
- SIB-200: 7-way topic classification via label log-likelihood

Stores item-level predictions for paired statistical analysis.

Usage:
    python eval_public.py --model openeurollm/lli-0.4b-baseline-30bt \
        --task multiblimp --output results/baseline_multiblimp.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import Optional

from piqa_choices import choice_count, validate_choices, winner

# Add validation tool to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'packages', 'benchmark-validation', 'src'))


@dataclass
class ItemPrediction:
    item_id: str
    correct: bool
    score: float  # log-likelihood difference (chosen - rejected) or margin
    prediction: int  # predicted label index
    reference: int  # reference label index
    loglik_a: float
    loglik_b: float
    metadata: dict
    choice_logliks: Optional[list[float]] = None  # all PIQA choice scores


def log_likelihood(model, tokenizer, text: str, device: str) -> float:
    """Compute sum of log-likelihoods for a text."""
    import torch

    inputs = tokenizer(text, return_tensors='pt', add_special_tokens=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs['input_ids'])
    # outputs.loss is mean NLL per token; multiply by number of tokens for sum
    n_tokens = inputs['input_ids'].shape[1] - 1  # exclude first token (no context)
    return -outputs.loss.item() * n_tokens


def log_likelihood_bytes(model, tokenizer, text: str, device: str) -> tuple[float, int]:
    """Compute sum log-likelihood and UTF-8 byte count."""
    ll = log_likelihood(model, tokenizer, text, device)
    n_bytes = len(text.encode('utf-8'))
    return ll, n_bytes


def evaluate_multiblimp(model, tokenizer, data: list[dict], device: str,
                        normalize_by_bytes: bool = False) -> list[ItemPrediction]:
    """Evaluate MultiBLiMP: compare log P(grammatical) vs log P(ungrammatical)."""
    results = []
    for i, item in enumerate(data):
        sen = item['sen']
        wrong_sen = item['wrong_sen']

        ll_good = log_likelihood(model, tokenizer, sen, device)
        ll_bad = log_likelihood(model, tokenizer, wrong_sen, device)

        if normalize_by_bytes:
            ll_good = ll_good / len(sen.encode('utf-8'))
            ll_bad = ll_bad / len(wrong_sen.encode('utf-8'))

        # Predict grammatical if ll_good > ll_bad
        predicted_correct = ll_good > ll_bad
        results.append(ItemPrediction(
            item_id=f'multiblimp_{i}',
            correct=predicted_correct,
            score=ll_good - ll_bad,
            prediction=1 if predicted_correct else 0,
            reference=1,  # 'sen' is always the grammatical one
            loglik_a=ll_good,
            loglik_b=ll_bad,
            metadata={'phenomenon': item.get('phenomenon', '')},
        ))
    return results


def evaluate_piqa(model, tokenizer, data: list[dict], device: str,
                  normalize_by_bytes: bool = False, *, expected_choices: int) -> list[ItemPrediction]:
    """Evaluate every choice; preserve the original scoring protocol."""
    validated = [validate_choices(item, expected_choices) for item in data]
    results = []
    for i, (item, choices) in enumerate(zip(data, validated)):
        scores = [log_likelihood(model, tokenizer, item['prompt'] + ' ' + sol, device)
                  for sol in choices]
        if normalize_by_bytes:
            scores = [ll / len(sol.encode('utf-8')) for ll, sol in zip(scores, choices)]
        predicted = winner(scores)
        ranked = sorted(scores, reverse=True)
        results.append(ItemPrediction(
            item_id=item.get('example_id', f'piqa_{i}'),
            correct=predicted == item['label'],
            score=ranked[0] - ranked[1],
            prediction=predicted,
            reference=item['label'],
            loglik_a=scores[0],
            loglik_b=scores[1],
            metadata={},
            choice_logliks=scores,
        ))
    return results


def evaluate_sib200_cf(model, tokenizer, data: list[dict], labels: list[str],
                       device: str, prompt_template: Optional[str] = None) -> list[ItemPrediction]:
    """Evaluate SIB-200 with Cloze Formulation using native Faroese prompts/labels."""
    # Native Faroese labels (from repo config sib200-7shot-v2)
    FAROESE_LABELS = {
        'science/technology': 'vísindi/tøkni',
        'travel': 'ferðavinna',
        'politics': 'politikkur',
        'sports': 'ítróttur',
        'health': 'heilsa',
        'entertainment': 'undirhald',
        'geography': 'landafrøði',
    }
    # Map English category to Faroese label
    faroese_labels = [FAROESE_LABELS.get(l, l) for l in labels]

    if prompt_template is None:
        # Native Faroese prompt from repo config (CF p0)
        prompt_template = 'Finn út av, hvat evni hesi tíðindini viðgera.\nTíðindi: {text}\nEvni:'

    results = []
    for i, item in enumerate(data):
        text = item['text'].strip()
        true_category = item['category']
        prompt = prompt_template.format(text=text)

        # Compute prompt log-likelihood once
        prompt_ll = log_likelihood(model, tokenizer, prompt, device)

        # Score each Faroese label as a continuation
        label_scores = []
        for eng_label, fao_label in zip(labels, faroese_labels):
            full_text = prompt + ' ' + fao_label
            ll = log_likelihood(model, tokenizer, full_text, device)
            continuation_ll = ll - prompt_ll
            label_scores.append((eng_label, continuation_ll))

        # Predict label with highest continuation LL
        predicted_label = max(label_scores, key=lambda x: x[1])[0]
        predicted_idx = labels.index(predicted_label)
        reference_idx = labels.index(true_category)
        correct = predicted_label == true_category

        # Score = margin between best and second-best
        sorted_scores = sorted(label_scores, key=lambda x: x[1], reverse=True)
        margin = sorted_scores[0][1] - sorted_scores[1][1] if len(sorted_scores) > 1 else 0.0

        results.append(ItemPrediction(
            item_id=f'sib200_{item.get("index_id", i)}',
            correct=correct,
            score=margin,
            prediction=predicted_idx,
            reference=reference_idx,
            loglik_a=sorted_scores[0][1],
            loglik_b=sorted_scores[1][1] if len(sorted_scores) > 1 else 0.0,
            metadata={'true_category': true_category, 'predicted_category': predicted_label},
        ))
    return results


def compute_accuracy(results: list[ItemPrediction]) -> float:
    if not results:
        return 0.0
    return sum(1 for r in results if r.correct) / len(results) * 100.0


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--task', required=True, choices=['multiblimp', 'piqa_nonparallel', 'piqa_parallel', 'sib200_cf'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--data-dir', required=True,
                        help='Directory containing dataset JSON files')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--normalize-bytes', action='store_true')
    parser.add_argument('--max-items', type=int, default=None)
    parser.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float32', 'float16'])
    args = parser.parse_args()

    print(f'Loading model: {args.model}')
    print(f'Device: {args.device}, dtype: {args.dtype}')

    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map=args.device,
        use_kernels=False,
    )
    model.eval()

    # Load data
    if args.task == 'multiblimp':
        with open(f'{args.data_dir}/multiblimp_fao.json', encoding='utf-8') as f:
            data = json.load(f)
    elif args.task == 'piqa_nonparallel':
        with open(f'{args.data_dir}/piqa_nonparallel_fao.json', encoding='utf-8') as f:
            data = json.load(f)
    elif args.task == 'piqa_parallel':
        with open(f'{args.data_dir}/piqa_parallel_fao.json', encoding='utf-8') as f:
            data = json.load(f)
    elif args.task == 'sib200_cf':
        with open(f'{args.data_dir}/sib200_fao.json', encoding='utf-8') as f:
            sib_data = json.load(f)
        data = sib_data['test']
        with open(f'{args.data_dir}/sib200_labels.json', encoding='utf-8') as f:
            labels = json.load(f)

    if args.max_items:
        data = data[:args.max_items]

    print(f'Evaluating {len(data)} items on {args.task}...')
    start = time.time()

    if args.task == 'multiblimp':
        results = evaluate_multiblimp(model, tokenizer, data, args.device, args.normalize_bytes)
    elif args.task in ('piqa_nonparallel', 'piqa_parallel'):
        results = evaluate_piqa(model, tokenizer, data, args.device, args.normalize_bytes,
                                expected_choices=choice_count(args.task))
    elif args.task == 'sib200_cf':
        results = evaluate_sib200_cf(model, tokenizer, data, labels, args.device)

    elapsed = time.time() - start
    accuracy = compute_accuracy(results)

    print(f'Accuracy: {accuracy:.2f}%')
    print(f'Time: {elapsed:.1f}s ({elapsed/len(data):.2f}s/item)')

    # Save results
    output = {
        'model': args.model,
        'task': args.task,
        'dtype': args.dtype,
        'device': args.device,
        'normalize_bytes': args.normalize_bytes,
        'n_items': len(data),
        'accuracy': accuracy,
        'elapsed_seconds': elapsed,
        'predictions': [asdict(r) for r in results],
    }
    if args.task.startswith('piqa_'):
        output['num_choices'] = choice_count(args.task)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
