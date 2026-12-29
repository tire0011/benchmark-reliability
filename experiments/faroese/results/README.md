# Result Files

This directory contains item-level evaluation results from the Faroese benchmark validation experiments.

## File Naming Convention

```
{model}_{task}[_{protocol}].json
```

- `model`: `baseline` (EN), `faf` (Faroese 10%), `isl` (Icelandic control)
- `task`: `multiblimp`, `piqa_nonparallel`, `piqa_parallel`, `sib200_cf`, `fosent_full`
- `protocol`: `lmeval` (lm-evaluation-harness style, PIQA only)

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

### FoSent Result (text sanitized)

```json
{
  "model": "openeurollm/lli-0.4b-10p-hplt3-fao-30bt",
  "dataset": "hafsteinn/faroese_sentiment_analysis",
  "dataset_note": "Substitute for inaccessible EuroEval/fosent",
  "n_items": 166,
  "generative": { "mcc": 40.42, "accuracy": 0.55 },
  "cll": { "mcc": 8.92, "accuracy": 0.66 },
  "predictions": [
    {
      "item_id": "fosent_0",
      "reference_label": 1,
      "gen_prediction": null,
      "gen_parseable": false,
      "cll_prediction": 1,
      "cll_scores": {"-1": -8.49, "0": -7.75, "1": -7.43},
      "cll_margin": 0.32
    }
  ]
}
```

### Statistical Analysis

`statistical_analysis.json` contains aggregate statistics across all models and tasks:

- Pairwise McNemar tests (p-values)
- Paired bootstrap confidence intervals (2000+ resamples)
- Confusion matrices
- Score distributions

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

## License Notes

- FoSent predictions are derived from CC-BY-NC-4.0 data (non-commercial)
- Only derived statistics are included, not raw text
- See `../PROVENANCE.md` for full license details

## Reproducing These Results

1. Download models (see `../PROVENANCE.md` for checksums)
2. Download datasets (see `../README.md` for access)
3. Run evaluation scripts in `../scripts/`
4. Results will be written to your local `RESULTS_DIR`
