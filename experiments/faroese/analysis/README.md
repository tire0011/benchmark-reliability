# Phase 1 Analysis Scripts

These scripts analyze the published evaluation results from `openeurollm/lli-results`.

## Prerequisites

First, download and parse the raw published results:

```bash
# 1. Download raw JSONL files from HuggingFace
# Visit: https://huggingface.co/datasets/openeurollm/lli-results
# Or use the CLI:
huggingface-cli download openeurollm/lli-results --repo-type dataset --local-dir ./lli-data

# 2. Parse into records
python parse_lli_results.py --input-dir ./lli-data --output parsed_records.json
```

This generates `parsed_records.json` (1568 records from 56 JSONL files).

## Scripts

| Script | Description |
|---|---|
| `parse_lli_results.py` | Parse raw JSONL files into `parsed_records.json` |
| `phase1_audit.py` | Audit Phase 1 methodology (FineTasks definitions, bootstrap pairing, SNR formula) |
| `finetasks_analysis.py` | Apply FineTasks meta-measures (Monotonicity, NonRand, Noise, RankCons) |
| `protocol_analysis.py` | Compare evaluation protocols (EuroEval vs alternatives) |
| `ranking2.py` | Ranking stability analysis (Kendall tau, Spearman) |
| `analysis.py` | General analysis and visualization |

## Usage

All scripts expect `parsed_records.json` in the current directory:

```bash
# Generate parsed_records.json first
python parse_lli_results.py --input-dir ./lli-data --output parsed_records.json

# Run analysis
python phase1_audit.py
python finetasks_analysis.py
python protocol_analysis.py
python ranking2.py
```

## Key Corrections (from Phase 1 Audit)

The Phase 1 audit identified 5 critical errors in the original analysis:

1. **Bootstrap samples NOT paired across models** — invalidates "boot X/10" sign tests
2. **SNR formula wrong** — used bootstrap std instead of training-seed std
3. **Non-randomness formula wrong** — should be Eq. 13: (best−chance)/checkpoint-noise
4. **Ranking consistency wrong** — should be adjacent-checkpoint Kendall τ (Eq. 15), not all-pairs Spearman
5. **PASS/FAIL thresholds arbitrary** — not grounded in the FineTasks paper

See `../../docs/PHASE1-CORRECTIONS.md` for full details.

## FineTasks Reference

Paper: "How to Evaluate When You Don't Know How to Evaluate?" (arXiv:2610.19185)

- Eq. 12: Monotonicity
- Eq. 13: NonRand = (best−chance)/checkpoint-noise
- Eq. 14: Noise (last K=5 checkpoints std)
- Eq. 15: RankCons (adjacent Kendall τ, skip first window)

Note: SNR is NOT one of the 4 FineTasks measures adopted by the paper. SNR requires training-seed variance which is unavailable (single seed 4242).
