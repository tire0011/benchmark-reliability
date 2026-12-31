# Result Files

This directory contains item-level evaluation results from the Faroese benchmark validation experiments.

## License Notice

**FoSent item-level data is NOT included** in this repository. The source data
(`hafsteinn/faroese_sentiment_analysis`) is licensed CC-BY-NC-4.0 (non-commercial).
Only aggregate statistics are provided in `fosent_aggregate.json`. Researchers
who need item-level FoSent predictions should obtain the original dataset and
run `../scripts/eval_fosent.py` locally.

All other result files derive from CC-BY-4.0 or CC-BY-SA-4.0 datasets and are
included as item-level predictions with anonymized item IDs.

## PIQA Parallel validity notice (2026-12-31)

The six historical `*_piqa_parallel.json` / `*_piqa_parallel_lmeval.json` files and the Parallel section of `statistical_analysis.json` are marked `evaluation_valid: false`. They preserve the original predictions and statistics as evidence of an incomplete choice set, not as benchmark results. Analysis consumers reject historical Parallel artifacts without complete four-choice scores. The corrected four-choice re-evaluation (2026-12-31) is stored separately under `*_piqa_parallel_4choice*.json` (marked `evaluation_valid: true`, with `num_choices: 4` and a four-element `choice_logliks` array per item, plus normalized scores/counts for the continuation evaluator) with aggregate statistics in `piqa_parallel_4choice_statistical_analysis.json`; historical files are unchanged and the two protocols are never mixed. Other tasks, including two-choice Non-Parallel, are unaffected. See [Correction 2](../../../docs/PHASE2-CONCLUSION-CORRECTIONS.md#correction-2-piqa-parallel--invalid-local-evaluation) and [REEVAL-PIQA-PARALLEL-4CHOICE.md](../REEVAL-PIQA-PARALLEL-4CHOICE.md).

## File Naming Convention

```
{model}_{task}[_{protocol}].json
```

- `model`: `baseline` (EN), `faf` (Faroese 10%), `isl` (Icelandic control)
- `task`: `multiblimp`, `piqa_nonparallel`, `piqa_parallel`, `sib200_cf`
- `protocol`: `lmeval` (lm-evaluation-harness style, PIQA only)

## Files Included

| File | Dataset | License | Content |
|---|---|---|---|
| `*_multiblimp.json` | jumelet/multiblimp | CC-BY-4.0 | Item-level predictions |
| `*_piqa_*.json` | mrlbenchmarks/global-piqa-* | CC-BY-SA-4.0 | Item-level predictions |
| `*_piqa_parallel_4choice*.json` | mrlbenchmarks/global-piqa-parallel@30377478 | CC-BY-SA-4.0 | Item-level predictions, corrected 4-choice rerun (valid) |
| `piqa_parallel_4choice_statistical_analysis.json` | mrlbenchmarks/global-piqa-parallel@30377478 | CC-BY-SA-4.0 | Aggregate statistics for the corrected 4-choice rerun |
| `*_sib200_cf.json` | Davlan/sib200 | CC-BY-SA-4.0 | Item-level predictions |
| `fosent_aggregate.json` | hafsteinn/faroese_sentiment_analysis | CC-BY-NC-4.0 | **Aggregate only** (no item-level) |
| `statistical_analysis.json` | All of the above | Mixed | Aggregate statistics |

## File Format

### Standard Evaluation Result

```json
{
  "model": "openeurollm/lli-0.4b-10p-hplt3-fao-30bt",
  "dataset": "jumelet/multiblimp",
  "dataset_revision": "de923efa",
  "n_items": 232,
  "accuracy": 0.9914,
  "elapsed_seconds": 123.4,
  "predictions": [
    {
      "item_id": "item_0",
      "correct": true,
      "predicted": 0,
      "reference": 0,
      "scores": [-2.3, -5.1]
    }
  ]
}
```

### FoSent Aggregate (no item-level data)

```json
{
  "_license_notice": "Aggregate statistics derived from CC-BY-NC-4.0 data...",
  "_source_license": "CC-BY-NC-4.0",
  "_source_url": "https://huggingface.co/datasets/hafsteinn/faroese_sentiment_analysis",
  "models": {
    "baseline": {
      "generative": {"mcc": -13.47, "accuracy": 0.30},
      "cll": {"mcc": 0.0, "accuracy": 0.66},
      "cll_prediction_distribution": {"0": 166},
      "cll_confusion_counts": {"ref_0_pred_0": 100, "ref_1_pred_0": 66}
    }
  }
}
```

## Data Sanitization

All result files have been sanitized to remove:
- Raw text from copyrighted datasets
- Local filesystem paths (replaced with HF model IDs)
- Generation outputs that could contain memorized text

Retained data:
- Anonymized item IDs
- Integer reference labels
- Model prediction scores (numerical)
- Correctness flags (boolean)
- Confusion matrix counts

## Reproducing These Results

1. Download models (see `../PROVENANCE.md` for checksums)
2. Download datasets (see `../README.md` for access)
3. Run evaluation scripts in `../scripts/`
4. Results will be written to your local output directory
