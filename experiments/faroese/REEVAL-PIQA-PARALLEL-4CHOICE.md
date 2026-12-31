# Re-evaluation: Global PIQA Parallel, corrected 4-choice protocol

- **Date**: 2026-12-31 (local run)
- **Repo**: `tire0011/benchmark-reliability`, branch `research/faroese-validation` @ `df155ac` ("Fix four-choice Global PIQA Parallel evaluation and invalidate historical runs"), verified against the remote head before modification.
- **Scope**: Global PIQA Parallel only (103 items, all four choices), 3 already-downloaded checkpoints, both corrected protocols. No new model downloads; no other benchmarks run.

## 1. Regression tests (run first, CPU, offline)

`experiments/faroese/tests/test_piqa_choices.py` — 5 tests, all OK in 0.192s:
four-choice scoring in both evaluators, legacy 2-choice behavior, invalid-input
rejection before scoring, and rejection of all archived 2-choice parallel runs
(`evaluation_valid: false` + `valid_parallel_result` false) while accepting a
complete 4-choice record.

## 2. Provenance verification

- **Dataset**: `mrlbenchmarks/global-piqa-parallel` @ `30377478a7bff8ae4a93ddcc3e27ab19dd2a5da9` (matches PROVENANCE `30377478`), loaded from the local HF cache arrow file — no download. 103 test items, `fao_latn`, all with `solution0..solution3` nonempty, labels int 0..3 (distribution 0:28, 1:28, 2:25, 3:22). Item order, `example_id`, `prompt`, `label`, `solution0/1` are identical to the historical 2-choice local dataset file; the historical file simply lacks `solution2/3` (root cause of the invalid runs). A 4-choice copy was used locally for the rerun; raw dataset text is not published in this repo.
- **Models** (SHA256 of `model.safetensors`, match PROVENANCE.md exactly):

| Model | HF ID | Revision | SHA256 (verified) |
|---|---|---|---|
| baseline | `openeurollm/lli-0.4b-baseline-30bt` | `5d7bed98` | `765fb151…17240d` |
| faf | `openeurollm/lli-0.4b-10p-hplt3-fao-30bt` | `0094bf55` | `5a9897e5…f14a1cf` |
| isl | `openeurollm/lli-0.4b-10p-hplt3-isl-30bt` | `5bb176f4` | `4d0de8b9…e54df2b78` |

- **Run config**: cuda, bfloat16, `use_kernels=False` — same as the original runs. Corrected scripts from `df155ac` (`eval_public.py`, `eval_piqa_lmeval.py`, `piqa_choices.py`).

## 3. Results — corrected 4-choice, n=103

| Model | Public protocol acc | Public byte-norm acc | lm-eval acc | acc_norm (per-token) | acc_bytes (per-byte) |
|---|---|---|---|---|---|
| baseline | 21.36% | 30.10% | 23.30% | 24.27% | 22.33% |
| faf | 24.27% | 31.07% | 21.36% | 24.27% | 22.33% |
| isl | 19.42% | 29.13% | 21.36% | 21.36% | 24.27% |

All metrics computed by selecting among all four scored choices (`winner()` over
4 scores), recomputed from the saved item-level records and matching the saved
aggregate fields exactly.

### 25% chance baseline (4 choices)

| Model | correct | acc | 95% Wilson CI | binomial p vs 25% |
|---|---|---|---|---|
| baseline | 24/103 | 23.30% | [16.19, 32.33] | 0.734 |
| faf | 22/103 | 21.36% | [14.55, 30.23] | 0.428 |
| isl | 22/103 | 21.36% | [14.55, 30.23] | 0.428 |

No model differs significantly from the 25% chance baseline; all CIs include 25%. Non-significance does not prove exact chance performance or equivalence.

### Paired comparisons (exact McNemar on item-level correctness)

lm-eval acc metric: baseline vs isl p=0.832 (12/10 discordant), baseline vs faf
p=0.815 (10/8), isl vs faf p=1.000 (8/8). Public raw metric: baseline vs isl
p=0.804 (9/7), baseline vs faf p=0.690 (11/14), isl vs faf p=0.405 (9/14).
**No statistically significant difference was detected** between any pair of
models on either protocol, and none vs the 25% chance baseline. This is absence
of evidence — it does not prove equivalence or exact chance performance, and it
does not extrapolate to other benchmarks, tasks, or models. (The earlier Phase 2/3
anti-correlation interpretation on Parallel was withdrawn as invalid; see
Correction 2.)

### vs. historical (invalid, 2-choice) runs

| Model | historical public | historical lmeval acc (norm/bytes) | corrected lmeval acc (norm/bytes) |
|---|---|---|---|
| baseline | 27.18% | 27.18% (29.13 / 22.33) | 23.30% (24.27 / 22.33) |
| faf | 27.18% | 25.24% (24.27 / 24.27) | 21.36% (24.27 / 22.33) |
| isl | 26.21% | 28.16% (28.16 / 22.33) | 21.36% (21.36 / 24.27) |

Historical parallel runs are marked `evaluation_valid: false` in the repo (df155ac)
and remain untouched; they scored only `solution0/1`, so their numbers are not
comparable to the corrected 4-choice accuracies.

## 4. Artifacts (in this repository)

- New item-level results (9 files, separate names, sanitized — HF model IDs instead
  of local paths, no raw dataset text): `experiments/faroese/results/{baseline,faf,isl}_piqa_parallel_4choice{,_bytenorm,_lmeval}.json`,
  each marked `evaluation_valid: true` with `dataset`/`dataset_revision` and
  `model_revision`. Each public-protocol file has `num_choices: 4` and a
  4-element `choice_logliks` per item; each lm-eval file passes
  `valid_parallel_result()`.
- Aggregate/statistical report:
  `experiments/faroese/results/piqa_parallel_4choice_statistical_analysis.json`
  (per-protocol raw/normalized metrics, 25% chance baseline with 95% Wilson CIs
  and exact binomial p-values, exact paired McNemar comparisons, dataset and model
  revisions, historical invalid runs referenced separately).
- Raw dataset text is intentionally **not** published; the 4-choice dataset copy
  (`piqa_parallel_fao.json`, revision `30377478…`) stays local. Model weights are
  not included (see PROVENANCE.md checksums).
- Historical artifacts (`experiments/faroese/results/*_piqa_parallel.json`,
  `*_piqa_parallel_lmeval.json`, `statistical_analysis.json`) are byte-for-byte
  unchanged and remain marked `evaluation_valid: false`.
