"""PIQA evaluation following the LumiOpen lm-eval harness protocol closely.

Official protocol (from LumiOpen/lm-evaluation-harness@ae57daf4):
  dataset_path: mrlbenchmarks/global-piqa-nonparallel
  output_type: multiple_choice
  test_split: test
  doc_to_text: prompt          # context = prompt field
  doc_to_target: label          # target = label field
  doc_to_choice: "{{[solution0, solution1]}}"  # choices = solution fields
  metric_list: [acc, acc_norm, acc_bytes]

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

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def loglikelihood_continuation(model, tokenizer, context: str, continuation: str, device: str) -> tuple[float, int]:
    """Compute log P(continuation | context) following lm-eval harness approach.

    Returns (sum_log_likelihood_of_continuation_tokens, n_continuation_tokens).
    """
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


def evaluate_piqa_lmeval_style(model, tokenizer, data: list[dict], device: str) -> list[PIQAPrediction]:
    """Evaluate PIQA following lm-eval harness protocol."""
    results = []
    for i, item in enumerate(data):
        prompt = item['prompt']
        sol0 = item['solution0']
        sol1 = item['solution1']
        label = item['label']

        # Compute log-likelihood of each solution given the prompt
        ll0, n_tok0 = loglikelihood_continuation(model, tokenizer, prompt, sol0, device)
        ll1, n_tok1 = loglikelihood_continuation(model, tokenizer, prompt, sol1, device)

        # Byte counts
        n_bytes0 = len(sol0.encode('utf-8'))
        n_bytes1 = len(sol1.encode('utf-8'))

        # Normalized scores
        ll0_norm = ll0 / n_tok0 if n_tok0 > 0 else 0.0
        ll1_norm = ll1 / n_tok1 if n_tok1 > 0 else 0.0
        ll0_bytes = ll0 / n_bytes0 if n_bytes0 > 0 else 0.0
        ll1_bytes = ll1 / n_bytes1 if n_bytes1 > 0 else 0.0

        # Predictions under each metric
        pred_raw = 0 if ll0 > ll1 else 1
        pred_norm = 0 if ll0_norm > ll1_norm else 1
        pred_bytes = 0 if ll0_bytes > ll1_bytes else 1

        results.append(PIQAPrediction(
            item_id=item.get('example_id', f'piqa_{i}'),
            correct=pred_bytes == label,  # Primary metric: acc_bytes
            prediction=pred_bytes,
            reference=label,
            loglik_sol0=ll0,
            loglik_sol1=ll1,
            loglik_sol0_norm=ll0_norm,
            loglik_sol1_norm=ll1_norm,
            loglik_sol0_bytes=ll0_bytes,
            loglik_sol1_bytes=ll1_bytes,
            n_tokens_sol0=n_tok0,
            n_tokens_sol1=n_tok1,
            n_bytes_sol0=n_bytes0,
            n_bytes_sol1=n_bytes1,
        ))

    return results


def main():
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
    results = evaluate_piqa_lmeval_style(model, tokenizer, data, args.device)
    elapsed = time.time() - start

    # Compute all three metrics
    acc_raw = sum(1 for r in results if (0 if r.loglik_sol0 > r.loglik_sol1 else 1) == r.reference) / len(results) * 100
    acc_norm = sum(1 for r in results if (0 if r.loglik_sol0_norm > r.loglik_sol1_norm else 1) == r.reference) / len(results) * 100
    acc_bytes = sum(1 for r in results if r.correct) / len(results) * 100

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
