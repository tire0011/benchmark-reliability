"""FoSent protocol comparison: generative vs candidate log-likelihood (CLL).

IMPORTANT: EuroEval/fosent returns 404 (dataset unavailable).
This script uses hafsteinn/faroese_sentiment_analysis (the raw source data,
225 sentences with multi-annotator sentiment labels) as a DOCUMENTED SUBSTITUTE.
This is NOT the same dataset as EuroEval FoSent (40 val items).

Compares two protocols on the same items:
1. Generative: model generates sentiment label as text, parsed and scored
2. CLL: full candidate log-likelihood over all label tokens

Stores item-level predictions for paired statistical analysis.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'packages', 'benchmark-validation', 'src'))


LABELS = ['negative', 'neutral', 'positive']
LABEL_TO_ID = {'negative': -1, 'neutral': 0, 'positive': 1}
ID_TO_LABEL = {-1: 'negative', 0: 'neutral', 1: 'positive'}

# Faroese label words
FAROESE_LABELS = {
    -1: ['negativt', 'neativt', 'ringt'],
    0: ['neutral', 'neutralt', 'hvørki'],
    1: ['positivt', 'positift', 'gott'],
}


@dataclass
class FoSentPrediction:
    item_id: str
    text: str
    reference_label: int
    # Generative protocol
    gen_prediction: int | None
    gen_raw_output: str
    gen_parseable: bool
    # CLL protocol
    cll_prediction: int
    cll_scores: dict[int, float]
    cll_margin: float


def parse_generative_output(output: str) -> int | None:
    """Parse model output to sentiment label."""
    output_lower = output.lower().strip()
    # Check for label words
    for label_id, words in FAROESE_LABELS.items():
        for word in words:
            if word in output_lower:
                return label_id
    # Check for English labels
    for label_id, word in [(-1, 'negative'), (0, 'neutral'), (1, 'positive')]:
        if word in output_lower:
            return label_id
    # Check for numeric
    for label_id in [-1, 0, 1]:
        if str(label_id) in output_lower:
            return label_id
    return None


def compute_mcc_3class(predictions: list[int], references: list[int]) -> float:
    """Compute multiclass MCC."""
    classes = [-1, 0, 1]
    n_classes = len(classes)
    confusion = [[0] * n_classes for _ in range(n_classes)]
    for p, r in zip(predictions, references):
        p_idx = classes.index(p)
        r_idx = classes.index(r)
        confusion[r_idx][p_idx] += 1

    n = sum(sum(row) for row in confusion)
    if n == 0:
        return 0.0

    # Multiclass MCC formula
    trace = sum(confusion[i][i] for i in range(n_classes))
    sum_rows = [sum(confusion[i]) for i in range(n_classes)]
    sum_cols = [sum(confusion[i][j] for i in range(n_classes)) for j in range(n_classes)]

    numerator = trace * n - sum(s * c for s, c in zip(sum_rows, sum_cols))
    denominator = math.sqrt(
        (n * n - sum(c * c for c in sum_cols)) * (n * n - sum(s * s for s in sum_rows))
    )
    if denominator == 0:
        return 0.0
    return numerator / denominator


def log_likelihood(model, tokenizer, text: str, device: str) -> float:
    """Compute sum of log-likelihoods for a text."""
    inputs = tokenizer(text, return_tensors='pt', add_special_tokens=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs['input_ids'])
    n_tokens = inputs['input_ids'].shape[1] - 1
    return -outputs.loss.item() * n_tokens


def evaluate_fosent_generative(model, tokenizer, items: list[dict], device: str,
                                max_new_tokens: int = 10) -> list[FoSentPrediction]:
    """Evaluative FoSent with generative protocol."""
    results = []
    prompt_template = 'Sentiment analysis. Classify the sentiment of this Faroese text as negative, neutral, or positive.\n\nText: {text}\nSentiment:'

    for i, item in enumerate(items):
        text = item['text']
        reference = item['label']
        prompt = prompt_template.format(text=text)

        inputs = tokenizer(prompt, return_tensors='pt').to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        prediction = parse_generative_output(generated)

        results.append(FoSentPrediction(
            item_id=f'fosent_{i}',
            text=text[:100],
            reference_label=reference,
            gen_prediction=prediction,
            gen_raw_output=generated,
            gen_parseable=prediction is not None,
            cll_prediction=0,  # filled by CLL pass
            cll_scores={},
            cll_margin=0.0,
        ))
    return results


def evaluate_fosent_cll(model, tokenizer, items: list[dict], device: str,
                        results: list[FoSentPrediction]) -> list[FoSentPrediction]:
    """Evaluate FoSent with CLL protocol: score each label as continuation."""
    prompt_template = 'Sentiment analysis. Classify the sentiment of this Faroese text as negative, neutral, or positive.\n\nText: {text}\nSentiment:'

    for i, item in enumerate(items):
        text = item['text']
        prompt = prompt_template.format(text=text)
        prompt_ll = log_likelihood(model, tokenizer, prompt, device)

        # Score each label
        label_scores = {}
        for label_id in [-1, 0, 1]:
            # Use first Faroese label word
            label_word = FAROESE_LABELS[label_id][0]
            full_text = prompt + ' ' + label_word
            full_ll = log_likelihood(model, tokenizer, full_text, device)
            label_scores[label_id] = full_ll - prompt_ll

        # Predict label with highest score
        cll_prediction = max(label_scores, key=label_scores.get)
        sorted_scores = sorted(label_scores.values(), reverse=True)
        margin = sorted_scores[0] - sorted_scores[1]

        results[i].cll_prediction = cll_prediction
        results[i].cll_scores = {str(k): v for k, v in label_scores.items()}
        results[i].cll_margin = margin

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--data', required=True,
                        help='Path to FoSent source data JSON file')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--dtype', default='bfloat16')
    parser.add_argument('--max-items', type=int, default=None)
    args = parser.parse_args()

    print(f'Loading model: {args.model}')
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map=args.device, use_kernels=False)
    model.eval()

    with open(args.data, encoding='utf-8') as f:
        all_items = json.load(f)

    # Use only items with annotator agreement
    items = [x for x in all_items if x.get('annotator_agreement', False)]
    if args.max_items:
        items = items[:args.max_items]

    print(f'Evaluating {len(items)} FoSent items (annotator agreement only)')
    print(f'NOTE: Using hafsteinn/faroese_sentiment_analysis, NOT EuroEval/fosent (404)')

    start = time.time()

    # Generative protocol
    print('Running generative protocol...')
    results = evaluate_fosent_generative(model, tokenizer, items, args.device)

    # CLL protocol
    print('Running CLL protocol...')
    results = evaluate_fosent_cll(model, tokenizer, items, args.device, results)

    elapsed = time.time() - start

    # Compute metrics
    gen_preds = [r.gen_prediction for r in results if r.gen_parseable]
    gen_refs = [r.reference_label for r in results if r.gen_parseable]
    cll_preds = [r.cll_prediction for r in results]
    cll_refs = [r.reference_label for r in results]

    gen_parseable_rate = sum(1 for r in results if r.gen_parseable) / len(results) * 100
    gen_mcc = compute_mcc_3class(gen_preds, gen_refs) * 100 if gen_preds else 0.0
    cll_mcc = compute_mcc_3class(cll_preds, cll_refs) * 100

    gen_acc = sum(1 for p, r in zip(gen_preds, gen_refs) if p == r) / len(gen_preds) * 100 if gen_preds else 0.0
    cll_acc = sum(1 for p, r in zip(cll_preds, cll_refs) if p == r) / len(cll_preds) * 100

    print(f'\nResults:')
    print(f'  Generative: MCC={gen_mcc:.2f}, Acc={gen_acc:.2f}%, Parseable={gen_parseable_rate:.1f}%')
    print(f'  CLL:        MCC={cll_mcc:.2f}, Acc={cll_acc:.2f}%')
    print(f'  Time: {elapsed:.1f}s')

    # Save
    output = {
        'model': args.model,
        'dataset': 'hafsteinn/faroese_sentiment_analysis',
        'dataset_note': 'NOT EuroEval/fosent (404). Raw source data with annotator agreement filter.',
        'n_items': len(items),
        'generative': {
            'mcc': gen_mcc,
            'accuracy': gen_acc,
            'parseable_rate': gen_parseable_rate,
        },
        'cll': {
            'mcc': cll_mcc,
            'accuracy': cll_acc,
        },
        'elapsed_seconds': elapsed,
        'predictions': [asdict(r) for r in results],
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
