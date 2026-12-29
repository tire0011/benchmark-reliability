# Provenance

This document records the exact provenance of all models, datasets, and code used in the Faroese benchmark validation experiments.

## Models

All models are from the [OpenEuroLLM](https://huggingface.co/openeurollm) organization on Hugging Face.

### Model Checksums (SHA256)

Verified against Hugging Face LFS `oid` values via the HF API.

| Model | HF ID | Revision | SHA256 | Size (bytes) | Status |
|---|---|---|---|---|---|
| EN-baseline | `openeurollm/lli-0.4b-baseline-30bt` | `5d7bed98` | `765fb15118a857cc0ab2192abb59940afb556846591ba4f87629209dbc17240d` | 1,700,432,728 | Verified |
| FAF-10% | `openeurollm/lli-0.4b-10p-hplt3-fao-30bt` | `0094bf55` | `5a9897e5c413d2e56e1593d9d92501a910060384e54a8485ffee95461f14a1cf` | 1,700,432,728 | Verified |
| ISL-control | `openeurollm/lli-0.4b-10p-hplt3-isl-30bt` | `5bb176f4` | `4d0de8b94d551c87f212203971a8906f4601ad22732fae29b94cfd0e54df2b78` | 1,700,432,728 | Verified |

### Model Architecture

- Architecture: Qwen3ForCausalLM (dense)
- Non-embedding parameters: 0.4B
- Total parameters: 0.85B (850,198,528)
- Hidden size: 1024
- Layers: 28
- Vocabulary size: 200,064
- Max sequence length: 4096
- Training tokens: 30B
- Precision: bf16

### Verify Checksums

```bash
# Download the model file list with checksums
curl -s "https://huggingface.co/api/models/openeurollm/lli-0.4b-baseline-30bt/tree/main?recursive=true&expand=true" | \
    python -c "import sys,json; [print(f['path'], f.get('lfs',{}).get('oid','')) for f in json.load(sys.stdin)]"

# Compare with local file
sha256sum models/baseline/model.safetensors
```

## Datasets

### Public Datasets (no gating required)

| Dataset | HF ID | Revision | License | Splits | Items | URL |
|---|---|---|---|---|---|---|
| MultiBLiMP | `jumelet/multiblimp` | `de923efa` | CC-BY-4.0 | train | 232 | https://huggingface.co/datasets/jumelet/multiblimp |
| PIQA non-parallel | `mrlbenchmarks/global-piqa-nonparallel` | `7394a871` | CC-BY-SA-4.0 | test | 100 | https://huggingface.co/datasets/mrlbenchmarks/global-piqa-nonparallel |
| PIQA parallel | `mrlbenchmarks/global-piqa-parallel` | `30377478` | CC-BY-SA-4.0 | test | 103 | https://huggingface.co/datasets/mrlbenchmarks/global-piqa-parallel |
| SIB-200 | `Davlan/sib200` | `38977a66` | CC-BY-SA-4.0 | train/val/test | 701/99/204 | https://huggingface.co/datasets/Davlan/sib200 |
| FoQA | `alexandrainst/foqa` | `77814a0a` | CC-BY-NC-4.0 | train/val/test | 848/128/1024 | https://huggingface.co/datasets/alexandrainst/foqa |
| FoSent source | `hafsteinn/faroese_sentiment_analysis` | (latest) | CC-BY-NC-4.0 | — | 225 raw, 166 agreed | https://huggingface.co/datasets/hafsteinn/faroese_sentiment_analysis |

### Gated Datasets (require web acceptance)

| Dataset | HF ID | Status | URL |
|---|---|---|---|
| FLORES | `facebook/flores` | `gated:auto` — requires acceptance at URL | https://huggingface.co/datasets/facebook/flores |

### Inaccessible Datasets (404 even when authenticated)

All 12 `EuroEval/*` Faroese datasets return 404:

- `EuroEval/fosent`
- `EuroEval/foqa`
- `EuroEval/faroese-semantic-relations`
- `EuroEval/faroese-metaphorical-explanations`
- `EuroEval/faroese-grammatical-correctness`
- `EuroEval/scala-fo`
- `EuroEval/gerlangmod-fo`
- `EuroEval/fone-mini`
- `EuroEval/wikiann-fo-mini`
- `EuroEval/multi-wiki-qa-fo-mini`
- `EuroEval/flores-en-fo`
- `EuroEval/flores-fo-en`

The EuroEval organization has only 2 public datasets: `EuroEval/test_dataset`, `EuroEval/blimp-nl-mini`.

**Legitimate access blocker**: These datasets may be private, deleted, or require special access. Contact the EuroEval team for access.

## Published Results

| Source | URL | Description |
|---|---|---|
| lli-results | https://huggingface.co/datasets/openeurollm/lli-results | 56 JSONL files, 7 models × 8 checkpoints, 1568 metric records |
| faroese-collection | https://github.com/OpenEuroLLM/faroese-collection | Upstream repository (commit `e018406`) |

### Parse Published Results

```bash
# 1. Download raw files
# Visit https://huggingface.co/datasets/openeurollm/lli-results and download all JSONL files
# Or use: huggingface-cli download openeurollm/lli-results --repo-type dataset --local-dir ./lli-data

# 2. Parse into records
python analysis/parse_lli_results.py --input-dir ./lli-data --output parsed_records.json
```

## Evaluation Protocols

### PIQA (lm-eval style)

Reference: `LumiOpen/lm-evaluation-harness@ae57daf4afdf10aa4f174c87f7d70b02682aae51`
File: `lm_eval/tasks/global_piqa/nonparallel_cloze/_template`

- `doc_to_text: prompt`
- `doc_to_target: label`
- `doc_to_choice: "{{[solution0, solution1]}}"`
- Metrics: `[acc, acc_norm, acc_bytes]`
- No space separator, continuation-only log-likelihood scoring

### SIB-200

Reference: `OpenEuroLLM/faroese-collection@e018406`
Config: `configs/sib200-7shot-v2/tasks/_sib200_fao_v2_base.yaml`

Faroese label mappings:
- science/technology → `vísindi/tøkni`
- travel → `ferðavinna`
- politics → `politikkur`
- sports → `ítróttur`
- health → `heilsa`
- entertainment → `undirhald`
- geography → `landafrøði`

CF p0 prompt: `Finn út av, hvat evni hesi tíðindini viðgera.\nTíðindi: {{text.strip()}}\nEvni:`

### FoSent

Two protocols evaluated:
1. **CLL (Candidate Log-Likelihood)**: Score each candidate label by log-likelihood, pick argmax
2. **Generative**: Generate text output, parse label from generation

Source data: `hafsteinn/faroese_sentiment_analysis` (substitute for inaccessible `EuroEval/fosent`)

## Upstream References

| Resource | URL | Revision |
|---|---|---|
| faroese-collection | https://github.com/OpenEuroLLM/faroese-collection | `e018406` |
| lm-evaluation-harness (fork) | https://github.com/LumiOpen/lm-evaluation-harness | `ae57daf4afdf10aa4f174c87f7d70b02682aae51` |
| EuroEval (fork) | https://github.com/jonabur/EuroEval | `e0d1ebcc7c7ff53fde513492e53f2fe00aa5f2da` |
| Training script | https://github.com/spyysalo/roihu-megatron-gpt | `8769570fc66bcdd09601198d502b1166297e3b7b` |
| FineTasks paper | https://arxiv.org/abs/2610.19185 | — |

## Software Environment

| Component | Version |
|---|---|
| Python | 3.11 |
| PyTorch | 2.6.0+cu124 |
| Transformers | 5.27.1 |
| Datasets | 5.2.0 |
| Accelerate | 1.16.0 |
| SciPy | (latest) |
| Statsmodels | (latest) |
| CUDA | 13.0 |
| GPU | NVIDIA RTX 2000 Ada Generation Laptop GPU (8188MiB) |
| Driver | 582.70 |

### Important Notes

- `use_kernels=False` required in `from_pretrained()` on Windows (liger-kernels needs triton)
- No quantization used (bf16 native precision)
- Single training seed (4242) — training-seed variance cannot be estimated

## License Summary

| Resource | License | Commercial Use | Share-Alike | Attribution |
|---|---|---|---|---|
| Code (this repo) | Apache-2.0 | Yes | No | Yes |
| MultiBLiMP | CC-BY-4.0 | Yes | No | Yes |
| PIQA | CC-BY-SA-4.0 | Yes | Yes | Yes |
| SIB-200 | CC-BY-SA-4.0 | Yes | Yes | Yes |
| FoQA | CC-BY-NC-4.0 | **No** | No | Yes |
| FoSent source | CC-BY-NC-4.0 | **No** | No | Yes |
| OpenEuroLLM models | See model cards | — | — | — |

### Data Included in This Repository

**Item-level prediction files** (MultiBLiMP, PIQA, SIB-200) contain only:
- Anonymized item IDs (e.g., `item_0`, `item_42`)
- Integer reference labels
- Model prediction scores (log-likelihoods, margins)
- Correctness flags (boolean)

These derive from CC-BY-4.0 and CC-BY-SA-4.0 datasets and are included.

**FoSent item-level data is NOT included.** The source data
(`hafsteinn/faroese_sentiment_analysis`) is CC-BY-NC-4.0 (non-commercial).
While the model predictions themselves are new data, the reference labels are
derived from the original dataset annotations. To avoid any ambiguity about
redistribution rights, only aggregate statistics (MCC, accuracy, confusion
matrix counts, prediction distributions) are provided in
`results/fosent_aggregate.json`.

Researchers needing item-level FoSent predictions should:
1. Obtain the original dataset from
   https://huggingface.co/datasets/hafsteinn/faroese_sentiment_analysis
2. Run `scripts/eval_fosent.py` locally
3. Comply with the CC-BY-NC-4.0 license terms for any redistribution
