"""PIQA evaluation following the LumiOpen lm-eval harness protocol closely.

Official protocol (from LumiOpen/lm-evaluation-harness@ae57daf4):
  dataset_path: mrlbenchmarks/global-piqa-nonparallel
  output_type: multiple_choice
  test_split: test
  doc_to_text: prompt          # context = prompt field
  doc_to_target: label          # target = label field
  doc_to_choice: "{{[solution0, solution1]}}"  # choices = solution fields
  metric_list: [acc, acc_norm, acc_bytes]
  Parallel has four choices (solution0 through solution3).

Key differences from Phase 2 simplified implementation:
1. No space added between prompt and solution (lm-eval concatenates token IDs)
2. Log-likelihood computed only for solution tokens (given prompt as context)
3. acc_bytes normalizes by UTF-8 byte length of the continuation
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict

from piqa_choices import choice_count, validate_choices, winner

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'packages', 'benchmark-validation', 'src'))


@dataclass
class PIQAPrediction:
    item_id: str
    correct: bool
    prediction: int
    reference: int
    loglik_sol0: float
    loglik_sol1: float
    loglik_sol0_norm: float  # per-token normalized
    loglik_sol1_norm: float
    loglik_sol0_bytes: float  # per-byte normalized
    loglik_sol1_bytes: float
    n_tokens_sol0: int
    n_tokens_sol1: int
    n_bytes_sol0: int
    n_bytes_sol1: int
    choice_logliks: list[float]
    choice_logliks_norm: list[float]
    choice_logliks_bytes: list[float]
    choice_n_tokens: list[int]
    choice_n_bytes: list[int]


def loglikelihood_continuation(model, tokenizer, context: str, continuation: str, device: str) -> tuple[float, int]:
    """Compute log P(continuation | context) following lm-eval harness approach.

    Returns (sum_log_likelihood_of_continuation_tokens, n_continuation_tokens).
    """
    import torch

    # Tokenize context and continuation separately (lm-eval approach)
    context_enc = tokenizer(context, add_special_tokens=True).input_ids
    continuation_enc = tokenizer(continuation, add_special_tokens=False).input_ids

    # Full input = context + continuation
    full_enc = context_enc + continuation_enc
    n_context = len(context_enc)
    n_continuation = len(continuation_enc)

    if n_continuation == 0:
        return 0.0, 0

    input_ids = torch.tensor([full_enc], device=device)
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits

    # Compute log probs
    log_probs = torch.log_softmax(logits, dim=-1)

    # Sum log probs for continuation tokens only
    # Position i predicts token i+1
    # Continuation tokens are at positions n_context to n_context + n_continuation - 1
    # Their log probs are at positions n_context - 1 to n_context + n_continuation - 2
    total_ll = 0.0
    for i in range(n_continuation):
        pos = n_context + i  # position of this token in the sequence
        if pos > 0:
            token_id = full_enc[pos]
            total_ll += log_probs[0, pos - 1, token_id].item()

    return total_ll, n_continuation


def evaluate_piqa_lmeval_style(model, tokenizer, data: list[dict], device: str,
                               *, expected_choices: int) -> list[PIQAPrediction]:
    """Score all choices using the existing continuation-only approximation."""
    validated = [validate_choices(item, expected_choices) for item in data]
    results = []
    for i, (item, choices) in enumerate(zip(data, validated)):
        scored = [loglikelihood_continuation(model, tokenizer, item['prompt'], sol, device)
                  for sol in choices]
        lls, tokens = map(list, zip(*scored))
        byte_counts = [len(sol.encode('utf-8')) for sol in choices]
        norms = [ll / n if n > 0 else 0.0 for ll, n in zip(lls, tokens)]
        by_bytes = [ll / n for ll, n in zip(lls, byte_counts)]
        predicted = winner(by_bytes)

        results.append(PIQAPrediction(
            item_id=item.get('example_id', f'piqa_{i}'),
            correct=predicted == item['label'],
            prediction=predicted,
            reference=item['label'],
            loglik_sol0=lls[0],
            loglik_sol1=lls[1],
            loglik_sol0_norm=norms[0],
            loglik_sol1_norm=norms[1],
            loglik_sol0_bytes=by_bytes[0],
            loglik_sol1_bytes=by_bytes[1],
            n_tokens_sol0=tokens[0],
            n_tokens_sol1=tokens[1],
            n_bytes_sol0=byte_counts[0],
            n_bytes_sol1=byte_counts[1],
            choice_logliks=lls,
            choice_logliks_norm=norms,
            choice_logliks_bytes=by_bytes,
            choice_n_tokens=tokens,
            choice_n_bytes=byte_counts,
        ))
    return results


def compute_accuracies(results: list[PIQAPrediction]) -> tuple[float, float, float]:
    """All metrics select among every scored choice, not just 0 and 1."""
    return tuple(
        sum(winner(getattr(r, field)) == r.reference for r in results) / len(results) * 100
        for field in ('choice_logliks', 'choice_logliks_norm', 'choice_logliks_bytes')
    )


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--task', default='piqa_nonparallel', choices=['piqa_nonparallel', 'piqa_parallel'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--data-dir', required=True,
                        help='Directory containing dataset JSON files')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--dtype', default='bfloat16')
    parser.add_argument('--max-items', type=int, default=None)
    args = parser.parse_args()

    print(f'Loading model: {args.model}')
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map=args.device, use_kernels=False
    )
    model.eval()

    # Load data
    if args.task == 'piqa_nonparallel':
        with open(f'{args.data_dir}/piqa_nonparallel_fao.json', encoding='utf-8') as f:
            data = json.load(f)
    else:
        with open(f'{args.data_dir}/piqa_parallel_fao.json', encoding='utf-8') as f:
            data = json.load(f)

    if args.max_items:
        data = data[:args.max_items]

    print(f'Evaluating {len(data)} items on {args.task} (lm-eval style)...')
    start = time.time()
    results = evaluate_piqa_lmeval_style(model, tokenizer, data, args.device,
                                       expected_choices=choice_count(args.task))
    elapsed = time.time() - start

    # Compute all three metrics
    acc_raw, acc_norm, acc_bytes = compute_accuracies(results)

    print(f'acc:       {acc_raw:.2f}%')
    print(f'acc_norm:  {acc_norm:.2f}%')
    print(f'acc_bytes: {acc_bytes:.2f}%')
    print(f'Time: {elapsed:.1f}s ({elapsed/len(data):.2f}s/item)')

    output = {
        'model': args.model,
        'task': args.task,
        'protocol': 'lumiopen-lm-eval-ae57daf4-approximation',
        'dtype': args.dtype,
        'n_items': len(data),
        'num_choices': choice_count(args.task),
        'acc': acc_raw,
        'acc_norm': acc_norm,
        'acc_bytes': acc_bytes,
        'elapsed_seconds': elapsed,
        'predictions': [asdict(r) for r in results],
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
