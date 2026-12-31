# benchmark-reliability

Reproducible research on benchmark reliability, evaluation protocols, and statistical validation for small language models.

## Overview

This repository contains:

1. **`packages/benchmark-validation/`** — A reusable, language-independent Python toolkit for benchmark reliability analysis (FineTasks meta-measures, paired statistical comparisons, ranking stability, protocol sensitivity)
2. **`experiments/faroese/`** — Faroese-specific experiments validating the toolkit against OpenEuroLLM 0.4B models trained on different data mixtures
3. **`docs/`** — Phase 1-3 research reports documenting methodology, findings, corrections, and limitations
4. **`scripts/`** — Standalone verification scripts

## Research Question

Can small-model benchmarks reliably guide training-data selection for larger language models, including other low-resource languages?

## Key Findings (Faroese Experiments)

- **PIQA non-parallel** matches the published aggregate (71.0% FAF accuracy) under the local lm-eval approximation
- **MultiBLiMP** shows large local-vs-published discrepancies (99.14% local vs 96.12% published for FAF) — under investigation
- **SIB-200** EN vs ISL difference is not statistically significant (McNemar p=1.0) — absence of evidence, not equivalence
- **PIQA Parallel** historical local runs are invalid (both evaluators scored only two of four options; see [correction](docs/PHASE2-CONCLUSION-CORRECTIONS.md#correction-2-piqa-parallel--invalid-local-evaluation)). The corrected four-choice re-evaluation (n=103) found no statistically significant difference between the three models or vs the 25% chance baseline — absence of evidence, not proof of equivalence; see [re-evaluation report](experiments/faroese/REEVAL-PIQA-PARALLEL-4CHOICE.md).
- **FoSent CLL** reveals class collapse for EN/ISL controls (166/166 predict "neutral")

## Repository Structure

```
benchmark-reliability/
├── LICENSE                          # Apache-2.0 (code) + third-party attributions
├── README.md                        # This file
├── docs/                            # Research reports (Phase 1-3)
│   ├── PHASE1-RESULTS.md           # Descriptive analysis of published results
│   ├── PHASE1-CORRECTIONS.md       # Methodology corrections
│   ├── PHASE2-RESULTS.md           # Experimental validation results
│   ├── PHASE2-CONCLUSION-CORRECTIONS.md
│   └── PHASE3-RESULTS.md           # Upstream contribution preparation
├── packages/
│   └── benchmark-validation/       # Reusable validation toolkit
│       ├── pyproject.toml
│       ├── README.md
│       ├── src/benchmark_validation/
│       ├── tests/                  # 58 unit tests
│       └── examples/               # Reproducible example
├── experiments/
│   └── faroese/                    # Faroese-specific experiments
│       ├── README.md               # Experiment overview
│       ├── PROVENANCE.md           # Model/dataset revisions, checksums, licenses
│       ├── scripts/                # Evaluation scripts
│       ├── analysis/               # Analysis scripts (Phase 1)
│       └── results/                # Item-level predictions (sanitized)
└── scripts/
    └── verify_stats.py             # Statistical verification (142 checks vs scipy/statsmodels)
```

## Quick Start

### Install the toolkit

```bash
cd packages/benchmark-validation
pip install -e .
```

### Run tests

```bash
cd packages/benchmark-validation
python -m pytest tests/ -v
```

### Run the reproducible example

```bash
cd packages/benchmark-validation
python examples/en_fo_is_comparison.py
```

### Verify statistical implementations

```bash
python scripts/verify_stats.py
```

## Reproducibility

All experiments use pinned model revisions and dataset revisions. See `experiments/faroese/PROVENANCE.md` for:

- Exact model revisions and SHA256 checksums
- Dataset revisions and access requirements
- Evaluation protocol references
- Hardware and software environment

## License

Code: Apache-2.0 (see `LICENSE`)

Third-party datasets and models have their own licenses — see `experiments/faroese/PROVENANCE.md` for details. No raw copyrighted text from any dataset is included in this repository; only derived statistics (anonymized item IDs, integer labels, model scores).

## Citation

If you use this work, please cite:

```bibtex
@misc{benchmark-reliability-2026,
  title={Benchmark Reliability: Reproducible Validation for Small Language Models},
  author={benchmark-reliability contributors},
  year={2026},
  url={https://github.com/tire0011/benchmark-reliability}
}
```

## Related Work

- [OpenEuroLLM/faroese-collection](https://github.com/OpenEuroLLM/faroese-collection) — Upstream project repository
- [openeurollm/lli-results](https://huggingface.co/datasets/openeurollm/lli-results) — Published evaluation results
- [FineTasks paper](https://arxiv.org/abs/2610.19185) — Meta-measure definitions (Eqs. 12-15)
