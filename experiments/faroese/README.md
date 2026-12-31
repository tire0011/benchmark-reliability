# Faroese Benchmark Validation Experiments

This directory contains experiments validating benchmark reliability for OpenEuroLLM 0.4B Faroese language models trained on different data mixtures.

## Research Question

Can small-model benchmarks reliably distinguish models trained on different data mixtures, and can they serve as proxies for larger models?

## Models Evaluated

| Model | HF ID | Revision | Description |
|---|---|---|---|
| EN-baseline | `openeurollm/lli-0.4b-baseline-30bt` | `5d7bed98` | English-only baseline |
| FAF-10% | `openeurollm/lli-0.4b-10p-hplt3-fao-30bt` | `0094bf55` | 10% HPLT3 Faroese |
| ISL-control | `openeurollm/lli-0.4b-10p-hplt3-isl-30bt` | `5bb176f4` | 10% HPLT3 Icelandic (control) |

All models: 0.4B non-embedding / 0.85B total parameters, 30B training tokens, Qwen3 architecture.

See [PROVENANCE.md](PROVENANCE.md) for SHA256 checksums and full details.

## Benchmarks

| Benchmark | Dataset | License | Items | Access |
|---|---|---|---|---|
| MultiBLiMP | `jumelet/multiblimp` | CC-BY-4.0 | 232 | Public |
| PIQA non-parallel | `mrlbenchmarks/global-piqa-nonparallel` | CC-BY-SA-4.0 | 100 | Public |
| PIQA parallel | `mrlbenchmarks/global-piqa-parallel` | CC-BY-SA-4.0 | 103 | Public |
| SIB-200 CF | `Davlan/sib200` | CC-BY-SA-4.0 | 204 (test) | Public |
| FoSent | `hafsteinn/faroese_sentiment_analysis` | CC-BY-NC-4.0 | 166 | Public |
| FoQA | `alexandrainst/foqa` | CC-BY-NC-4.0 | 1024 (test) | Public |

## Directory Structure

```
faroese/
├── README.md              # This file
├── PROVENANCE.md          # Model/dataset revisions, checksums, licenses
├── scripts/               # Evaluation scripts
│   ├── eval_public.py     # MultiBLiMP, PIQA, SIB-200 evaluation
│   ├── eval_piqa_lmeval.py # PIQA lm-eval protocol
│   ├── eval_fosent.py     # FoSent CLL + generative evaluation
│   ├── analyze_3models.py # Three-model comparison
│   └── analyze_results.py # Result analysis
├── analysis/              # Phase 1 analysis scripts
│   ├── README.md          # Analysis script documentation
│   ├── parse_lli_results.py # Parse raw lli-results into parsed_records.json
│   ├── phase1_audit.py    # Phase 1 methodology audit
│   ├── finetasks_analysis.py # FineTasks meta-measures
│   ├── protocol_analysis.py # Protocol comparison
│   ├── ranking2.py        # Ranking stability analysis
│   └── analysis.py        # General analysis
└── results/               # Item-level predictions (sanitized)
    ├── README.md          # Result file format documentation
    ├── *_multiblimp.json  # MultiBLiMP predictions
    ├── *_piqa_*.json      # PIQA predictions (both protocols)
    ├── *_sib200_cf.json   # SIB-200 predictions
    ├── *_fosent_full.json # FoSent predictions (text stripped)
    └── statistical_analysis.json # Aggregate statistics
```

## Quick Start

### 1. Download models

```bash
# Using huggingface-cli (requires HF authentication)
huggingface-cli download openeurollm/lli-0.4b-baseline-30bt --local-dir models/baseline
huggingface-cli download openeurollm/lli-0.4b-10p-hplt3-fao-30bt --local-dir models/faf
huggingface-cli download openeurollm/lli-0.4b-10p-hplt3-isl-30bt --local-dir models/isl
```

### 2. Verify checksums

See [PROVENANCE.md](PROVENANCE.md) for expected SHA256 values.

### 3. Run evaluations

```bash
# Set environment variables
 export DATA_DIR=/path/to/datasets
 export RESULTS_DIR=/path/to/results
 export MODEL_DIR=/path/to/models

# Run MultiBLiMP, PIQA, SIB-200
python scripts/eval_public.py --model baseline --task all

# Run PIQA with lm-eval protocol
python scripts/eval_piqa_lmeval.py --model faf --variant nonparallel

# Run FoSent
python scripts/eval_fosent.py --model faf --mode both
```

### 4. Analyze results

```bash
python scripts/analyze_3models.py
```

## Key Results Summary

| Task | EN-baseline | ISL-control | FAF-10% | Published FAF |
|---|---|---|---|---|
| MultiBLiMP | 59.48% | 84.48% | 99.14% | 96.12% |
| PIQA nonpar (lm-eval) | 44.00% | 56.00% | 71.00% | 71.0% (exact) |
| PIQA parallel (corrected 4-choice rerun, lm-eval acc) | 23.30% | 21.36% | 21.36% | 18.4% |
| PIQA parallel (invalid historical 2-choice run, lm-eval acc_bytes, audit only) | 22.33%* | 22.33%* | 24.27%* | 18.4% |
| SIB-200 CF (0-shot) | 12.75% | 12.25% | 42.65% | 32.84% (7-shot) |
| FoSent CLL MCC | 0.00 | 0.00 | 8.92 | N/A |
| FoSent Gen MCC | -13.47 | 2.95 | 40.42 | N/A |

## Statistical Findings

- **SIB-200**: EN vs ISL not significant (McNemar p=1.0, bootstrap CI [-0.98, +2.45]) — absence of evidence, not equivalence
- **MultiBLiMP**: All pairwise differences significant (p<0.0001, bootstrap CIs exclude zero)
- **PIQA nonparallel**: EN vs ISL p=0.029; EN vs FAF p=0.0001; ISL vs FAF p=0.0275
- **PIQA Parallel**: *Historical local scores are invalid* (only two of four options scored) and retained for audit only. The corrected four-choice re-evaluation (n=103; see [report](REEVAL-PIQA-PARALLEL-4CHOICE.md)) detected **no statistically significant difference** between models (exact McNemar p>=0.40 on both protocols) or vs the 25% chance baseline (all 95% Wilson CIs include 25%) — absence of evidence, not proof of equivalence or exact chance performance. Non-Parallel is unaffected. See [Correction 2](../../docs/PHASE2-CONCLUSION-CORRECTIONS.md#correction-2-piqa-parallel--invalid-local-evaluation).

## Environment

- Python 3.11+
- PyTorch 2.6.0+cu124
- Transformers 5.27.1
- NVIDIA RTX 2000 Ada (8GB VRAM) or CPU fallback
- `use_kernels=False` required on Windows (liger-kernels needs triton)

## License Notes

- FoSent and FoQA source data are CC-BY-NC-4.0 (non-commercial)
- Item-level prediction files contain only derived statistics (anonymized IDs, integer labels, scores)
- No raw copyrighted text is included
- See [PROVENANCE.md](PROVENANCE.md) for full license details
