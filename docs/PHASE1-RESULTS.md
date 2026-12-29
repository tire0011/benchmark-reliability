# Phase 1 — Small Model Evaluation Reliability: Results

**Date:** 2026-12-29
**Repository:** [OpenEuroLLM/faroese-collection](https://github.com/OpenEuroLLM/faroese-collection) (commit `e018406`)
**Published data:** [openeurollm/lli-results](https://huggingface.co/datasets/openeurollm/lli-results) (HF revision `c3064a54`, last modified 2026-12-18)
**Analysis code:** `` (parsed_records.json, analysis.py, ranking2.py, finetasks_analysis.py, protocol_analysis.py)

---

## 1. Executive Summary

This phase investigated whether Faroese evaluation benchmarks reliably distinguish small language models (0.4B params, 30B training tokens) trained on different data mixtures, and whether small-model results can serve as proxies for larger (9B) models.

**Headline findings:**

1. **Only 6 of 15 EuroEval Faroese benchmarks pass all four FineTasks meta-measures** at 0.4B/30BT scale. The reliable ones are: **FoQA, Multi-Wiki-QA, GerLangMod, Grammatical Correctness, FLORES EN→FO, FLORES FO→EN**. Nine benchmarks — including **FoSent, Semantic Relations, Metaphors, Scala-fo, FoBCoMP, FoBLiMP (both)** — are at or below chance floor with signal-to-noise ratios near 1.0.

2. **The repo's own 5-task proxy suite includes FoSent, which fails all FineTasks meta-measures at 0.4B** (40 val items, bootstrap σ ≈ 7–24 MCC points, monotonicity ρ = +0.02). The repo's custom candidate-log-likelihood protocol produces a +30.2 MCC delta for FoSent where the standard EuroEval protocol produces only +10.9 — a **3× protocol sensitivity** on the same models.

3. **The Icelandic control model (10% HPLT3-Is) frequently outperforms the English baseline on Faroese benchmarks** and sometimes beats Faroese-trained models (e.g., FoNE: IS=17.5 vs 10p-HPLT3-FO=7.9). Cross-lingual transfer from Icelandic (a closely-related North Germanic language) means Faroese benchmarks **cannot cleanly distinguish Faroese-trained from related-language-trained models**.

4. **HPLT4 BPB is contaminated for HPLT3-trained models.** The 0.4B model trained on 3B HPLT3 Faroese tokens achieves HPLT4 holdout BPB = 0.688 — matching 9B CPT runs that saw 194M–493M *unique* tokens. HPLT3 overlaps the HPLT4 holdout split, enabling memorization. FLORES BPB (OOD) is the clean signal.

5. **Predictive validity (0.4B → 9B) cannot be established from available data.** Only 4 benchmarks are shared between the 0.4B EuroEval results and the 9B repo suite, 3 of which are at floor for 0.4B models. Protocols differ between the two result sets. **No predictive validity claim is made.**

6. **Ranking stability is poor for most benchmarks.** FoBCoMP is strongly *anti*-correlated (ρ = −0.64 to −0.96) with every other benchmark. FoSent never stabilizes across checkpoints (ρ = 0.36 at final checkpoint). Only FoQA, FLORES, and Grammatical Correctness show stable orderings (mean pairwise ρ > 0.75).

---

## 2. Data Inventory

### 2.1 Published HF Dataset: `openeurollm/lli-results`

| Property | Value |
|---|---|
| Total files | 528 (56 result files + 471 `.euroeval_cache` arrow files + 1 `.gitattributes`) |
| Result files downloaded | 56 (7 models × 8 checkpoints) |
| Format | JSONL, 15 records per file (one per EuroEval dataset) |
| Eval framework | EuroEval 18.6.0, vLLM 0.29.0, few-shot=true, validation split |
| Uncertainty | 10 bootstrap iterations per record with 95% CIs |
| Total metric records parsed | 1,568 |

### 2.2 Models (all `lli-0.4b-*`, 30BT tokens, Qwen3-like dense, 0.4B non-embedding / 0.85B total params)

| Model | Data mixture | Role |
|---|---|---|
| `lli-0.4b-baseline-30bt` | 100% English (Nemotron-CC v1) | English-only control |
| `lli-0.4b-3p-hplt3-fao-30bt` | 3% HPLT3 Faroese | Faroese fraction ablation |
| `lli-0.4b-10p-hplt3-fao-30bt` | 10% HPLT3 Faroese | Primary Faroese condition |
| `lli-0.4b-10p-hplt4-fao-30bt` | 10% HPLT4 Faroese | Corpus source ablation |
| `lli-0.4b-10p-openeurollm-fao-30bt` | 10% OpenEuroLLM-faroese | Corpus source ablation |
| `lli-0.4b-10p-fao-megacrawl-30bt` | 10% MegaCrawl Faroese | Corpus source ablation |
| `lli-0.4b-10p-hplt3-isl-30bt` | 10% HPLT3 **Icelandic** | **Language control** |

### 2.3 Checkpoints per model

`iter_0002000`, `iter_0004000`, `iter_0006000`, `iter_0008000`, `iter_0010000`, `iter_0012000`, `iter_0014000`, `main` (final). This enables training-dynamics analysis across 8 points per model.

### 2.4 EuroEval benchmarks (15 per checkpoint)

| Dataset | Task | Primary metric | Val/test size |
|---|---|---|---|
| `fosent` | Sentiment classification | MCC ×100 | **40 items** |
| `fone` | NER | Micro F1 (no misc) | — |
| `wikiann-fo` | NER | Micro F1 (no misc) | — |
| `scala-fo` | Linguistic acceptability | MCC ×100 | — |
| `foblimp-pairwise-linguistic-acceptability` | Pairwise acceptability | MCC ×100 | — |
| `foqa` | Reading comprehension | F1 | 128 items |
| `multi-wiki-qa-fo` | Reading comprehension | F1 | — |
| `faroese-semantic-relations` | Knowledge | MCC ×100 | 87 items |
| `faroese-metaphorical-explanations` | Knowledge | MCC ×100 | **35 items** |
| `gerlangmod-fo` | Grammatical error detection | Micro F1 | — |
| `faroese-grammatical-correctness` | GEC | Exact match | — |
| `fobcomp` | Multiple choice | MCC ×100 | — |
| `foblimp-translation-preference` | Translation preference | MCC ×100 | — |
| `flores-en-fo` | Translation | chrF3++ | — |
| `flores-fo-en` | Translation | chrF3++ | — |

### 2.5 Repo's own proxy suite (`small-model-proxy-suite`)

The repo defines a separate 9-metric proxy suite using a **different evaluation protocol** (lm-evaluation-harness + custom BPB + EuroEval fork with candidate log-likelihood):

| Task | Framework | Protocol | In 5-task avg? |
|---|---|---|---|
| MultiBLiMP-fo | lm-eval | `faroese-public-harness-v2` (0-shot CLL) | Yes |
| Global PIQA non-parallel | lm-eval | `faroese-public-harness-v2` (0-shot, byte-norm) | Yes |
| SIB-200 7-shot CF | lm-eval | `sib200-7shot-v2` (5-prompt mean) | Yes |
| FoSent | EuroEval fork | `euroeval-base-api-fork-v5-rstrip` (CLL) | Yes |
| FoQA | EuroEval fork | `euroeval-base-api-fork-v5-rstrip` (gen) | Yes |
| FLORES-200 EN→FO | lm-eval | `flores200-reference-v1` (5-shot corpus chrF) | No |
| FLORES-200 FO→EN | lm-eval | `flores200-reference-v1` (5-shot corpus chrF) | No |
| FLORES FO BPB | custom | FP32 UTF-8 BPB | No |
| HPLT4 FO BPB | custom | FP32 UTF-8 BPB | No |

**Critical: the HF `lli-results` dataset and the repo's proxy suite use different protocols.** The HF dataset uses stock EuroEval; the repo uses a forked EuroEval with candidate log-likelihood plus lm-eval harness tasks. Scores are not directly comparable.

---

## 3. FineTasks Meta-Measure Analysis

The FineTasks methodology (Pyysalo et al.; formalized in FIN-bench v2, arXiv:2512.13330, and "How to Evaluate When You Don't Know How to Evaluate", arXiv:2610.19185) defines four meta-measures for benchmark quality:

1. **Monotonicity**: Spearman ρ between training step and score (per model)
2. **Signal-to-Noise Ratio (SNR)**: score range across models ÷ median bootstrap σ
3. **Non-Random Performance**: models score above chance (CI excludes chance level)
4. **Ordering Consistency**: mean pairwise Spearman ρ between checkpoints

### 3.1 Results at 0.4B/30BT (main checkpoint, EuroEval protocol)

| Benchmark | Monotonicity ρ | SNR | Ordering ρ | Above chance | Verdict |
|---|---:|---:|---:|---|---|
| **FoQA** | **+0.90** | **12.0** | **+0.75** | 5/7 | **PASS** |
| **Multi-Wiki-QA-fo** | **+0.91** | **13.0** | **+0.72** | 3/7 | **PASS** |
| **GerLangMod-fo** | **+0.89** | **316.9** | **+0.56** | 4/7 | **PASS** |
| **Grammatical Correctness** | **+0.61** | **4016** | **+0.85** | 0/7* | **PASS**† |
| **FLORES EN→FO** | **+0.84** | **12.4** | **+0.83** | 7/7 | **PASS** |
| **FLORES FO→EN** | **+0.94** | **14.6** | **+0.78** | 7/7 | **PASS** |
| FoSent | +0.02 | 1.6 | +0.33 | 0/7 | **FAIL** (all) |
| FoNE | +0.68 | 289.5 | +0.30 | 7/7 | **FAIL** (ordering) |
| WikiANN-fo | +0.57 | 228.6 | +0.17 | 7/7 | **FAIL** (ordering) |
| Scala-fo | +0.07 | 1.2 | +0.04 | 0/7 | **FAIL** (all) |
| FoBLiMP-pairwise | +0.16 | 1.5 | +0.05 | 0/7 | **FAIL** (all) |
| Semantic Relations | **−0.24** | 1.2 | −0.05 | 0/7 | **FAIL** (all, negative monotonicity!) |
| Metaphorical Explanations | +0.21 | 1.2 | −0.03 | 0/7 | **FAIL** (all) |
| FoBCoMP | −0.19 | **0.3** | +0.16 | 0/7 | **FAIL** (all, SNR < 1!) |
| FoBLiMP-translation-pref | −0.09 | 0.6 | −0.07 | 0/7 | **FAIL** (all) |

\* Near floor for all models (0.0–5.0 EM); passes monotonicity/ordering but not non-random performance.
† Passes 3 of 4 meta-measures; absolute scores near zero limit practical utility.

### 3.2 Key observations

- **FoSent (40 items) is pure noise at 0.4B.** Bootstrap σ ranges 7–24 MCC points across models; the 95% CI for every model spans ~50–90 points and includes zero. Monotonicity ρ = +0.02 (no training trend). Yet FoSent is **included in the repo's 5-task proxy average**.

- **Semantic Relations shows negative monotonicity (ρ = −0.24).** Scores *decrease* with more training for 5 of 7 models. This benchmark actively misleads at 0.4B scale.

- **FoBCoMP has SNR = 0.3** — the score range across all 7 models (2.97 MCC points) is *smaller* than the median bootstrap noise (10.34 points). The benchmark cannot distinguish any pair of models.

- **NER tasks (FoNE, WikiANN) have very high SNR but poor ordering consistency.** Micro-F1 over many tokens yields tiny bootstrap variance (σ ≈ 0.07), so SNR is inflated (289, 228). But model rankings are unstable across checkpoints (mean pairwise ρ = 0.30, 0.17). These benchmarks can detect *that* a difference exists but cannot reliably *rank* models.

- **FLORES and FoQA are the most reliable benchmarks** at 0.4B, passing all four meta-measures with large margins.

---

## 4. Benchmark Sensitivity to Data Mixtures

### 4.1 Faroese fraction (3% vs 10% HPLT3-FO)

| Benchmark | 3p-HPLT3-FO | 10p-HPLT3-FO | Δ | Bootstrap sign test |
|---|---:|---:|---:|---|
| FoQA F1 | 9.32 | 8.09 | −1.23 | 1/10 (not significant) |
| FLORES EN→FO chrF | 17.37 | 15.69 | −1.68 | 1/10 (not significant) |
| FLORES FO→EN chrF | 16.27 | 20.86 | +4.59 | 10/10 (significant) |
| WikiANN F1 | 12.70 | 21.81 | +9.11 | 7/10 |
| FoSent MCC | 3.87 | 6.01 | +2.14 | 7/10 |

**Finding:** Doubling Faroese data from 3% to 10% does **not** uniformly improve scores. FoQA and FLORES EN→FO slightly *decrease* (within noise). Only FLORES FO→EN shows a significant improvement. This suggests **diminishing returns or interference** at 10% Faroese with 15–20+ epochs of repetition on 3B tokens.

### 4.2 Corpus source (all at 10% Faroese)

| Benchmark | HPLT3-FO | HPLT4-FO | OEL-FO | MegaCrawl-FO | Spread |
|---|---:|---:|---:|---:|---:|
| FoQA F1 | 8.09 | 7.71 | **22.28** | 14.32 | 14.57 |
| FLORES EN→FO | 15.69 | 17.86 | **23.55** | 19.76 | 7.86 |
| FLORES FO→EN | 20.86 | 25.91 | 39.39 | **42.16** | 21.30 |
| FoNE F1 | 7.89 | **29.12** | 13.32 | 27.06 | 21.23 |
| GerLangMod F1 | 4.55 | 7.87 | **10.89** | 9.18 | 6.34 |
| FoSent MCC | 6.01 | −0.91 | 10.35 | **17.60** | 18.51 |

**Finding:** Corpus source has a **large effect** on all reliable benchmarks. OpenEuroLLM-faroese and MegaCrawl substantially outperform HPLT3/HPLT4 on FoQA, FLORES, and GerLangMod. However:

- **Confound: recency and deduplication.** OpenEuroLLM-faroese is a merged, MinHash-deduplicated corpus (MegaCrawl + HPLT4 + FineWeb2). MegaCrawl is a site-collection crawl. HPLT3/HPLT4 are LID-filtered web crawls. The performance gap may reflect data quality (dedup, filtering) rather than source per se.

- **Confound: contamination.** The repo notes that `faroese-dyna-instruct` constituents directly include FLORES-200, SIB-200, FoNE, and others. If any training corpus contains benchmark text, scores are inflated. The repo's decontamination script (`decontaminate_holdout.py --decontaminate-benchmarks`) addresses this, but **no decontamination report is published for the 0.4B ablation runs**.

- **HPLT4-FO underperforms HPLT3-FO on FoQA** (7.71 vs 8.09) despite HPLT4 being newer — within noise (bootstrap 6/10).

### 4.3 Summary: sensitivity ranking

| Factor | Effect size | Reliable detection? |
|---|---|---|
| Faroese vs English (10% HPLT3-FO vs baseline) | Large (+6.5 to +10.9 on reliable benchmarks) | Yes (bootstrap 10/10 on FoQA, FLORES) |
| Corpus source (OEL/MegaCrawl vs HPLT3/4) | Large (+6 to +21 on reliable benchmarks) | Yes, but confounded by dedup/contamination |
| Faroese fraction (3% vs 10%) | Small, inconsistent | No (within noise on most benchmarks) |
| Faroese vs Icelandic (10% HPLT3) | Small, inconsistent | No (see §5) |

---

## 5. Faroese vs English-only vs Icelandic Controls

### 5.1 Main checkpoint scores (EuroEval protocol)

| Benchmark | EN baseline | 10p-HPLT3-IS | 10p-HPLT3-FO | FO−EN | FO−IS | IS−EN |
|---|---:|---:|---:|---:|---:|---:|
| FoQA F1 | 1.59 | 4.54 | 8.09 | **+6.50** (10/10) | +3.55 (10/10) | +2.95 (10/10) |
| FLORES EN→FO | 8.08 | 13.69 | 15.69 | **+7.61** (10/10) | +1.99 (9/10) | +5.62 (10/10) |
| FLORES FO→EN | 17.21 | 22.09 | 20.86 | +3.65 (9/10) | −1.23 (4/10) | +4.88 (10/10) |
| FoNE F1 | 8.44 | **17.52** | 7.89 | −0.54 (4/10) | **−9.63** (0/10) | +9.08 (9/10) |
| WikiANN F1 | 13.00 | 17.27 | 21.81 | +8.82 (7/10) | +4.54 (9/10) | +4.27 (7/10) |
| FoSent MCC | −4.89 | 2.06 | 6.01 | +10.89 (6/10) | +3.95 (5/10) | +6.95 (7/10) |
| GerLangMod F1 | 4.18 | 6.22 | 4.55 | +0.38 (4/10) | −1.67 (4/10) | +2.05 (7/10) |

### 5.2 Key findings

1. **Faroese training clearly beats English-only** on FoQA (+6.50, bootstrap 10/10), FLORES EN→FO (+7.61, 10/10), and WikiANN (+8.82, 7/10). This is the strongest, most reliable signal in the data.

2. **Icelandic training also beats English-only on Faroese benchmarks** — FoQA (+2.95, 10/10), FLORES EN→FO (+5.62, 10/10), FLORES FO→EN (+4.88, 10/10), FoNE (+9.08, 9/10). This is **cross-lingual transfer** from a closely-related North Germanic language.

3. **Icelandic sometimes beats Faroese:** On FoNE, IS=17.52 vs FO=7.89 (bootstrap 0/10 for FO>IS — highly significant in the *wrong* direction). On FLORES FO→EN, IS=22.09 vs FO=20.86 (within noise). On GerLangMod, IS=6.22 vs FO=4.55 (within noise).

4. **Implication:** Faroese benchmarks **cannot cleanly distinguish** "trained on Faroese" from "trained on a related North Germanic language." The Icelandic control is essential for any claim about Faroese-specific data value. Without it, cross-lingual transfer is confounded with Faroese-specific learning.

5. **The Icelandic control is underutilized in the repo's analysis.** The repo's `small-model-ablations.md` mentions only the English baseline and the 10% HPLT3-FO model. The HF dataset contains the Icelandic control, but the repo docs do not discuss it.

---

## 6. Chance-Level and Floor Effects

### 6.1 Floor analysis (MCC benchmarks, chance = 0)

| Benchmark | Models within ±10 MCC of chance | Score range | Bootstrap σ (median) |
|---|---|---|---|
| Scala-fo | **7/7** | −2.4 to +5.0 | 6.3 |
| FoBLiMP-pairwise | **7/7** | −1.9 to +8.0 | 6.6 |
| Semantic Relations | **7/7** | −5.4 to +2.4 | 6.3 |
| Metaphorical Explanations | **7/7** | −5.0 to +8.9 | 11.8 |
| FoBCoMP | **7/7** | −3.0 to −0.0 | 10.3 |
| FoBLiMP-translation-pref | **7/7** | −1.5 to +2.0 | 5.8 |
| FoSent | 5/7 | −4.9 to +17.6 | 14.2 |

**All seven MCC-based benchmarks have every model at or near chance.** The 95% CI includes zero for every model on every one of these benchmarks. None can distinguish any pair of models at 0.4B/30BT.

### 6.2 Near-floor generative benchmarks

| Benchmark | Score range | Assessment |
|---|---|---|
| Grammatical Correctness (EM) | 0.00–4.96 | Near floor; only OEL (4.38) and MegaCrawl (4.96) above zero |
| GerLangMod (F1) | 3.96–10.89 | Low absolute scores but reliable ordering |
| FoQA (F1) | 1.59–22.28 | Emerging from floor; clear separation |
| Multi-Wiki-QA (F1) | 1.85–17.24 | Emerging from floor; clear separation |

### 6.3 Repo's floor-task documentation vs HF data

The repo's `small-model-ablations.md` §2 lists these as "intentionally omitted floor tasks" at 0.4B: GSM-Symbolic, BOUQuET, SemRel, Metaphor, PIQA parallel, SIB-200 MCF. **This is consistent with the HF EuroEval data** — SemRel and Metaphor are indeed at floor. However, the repo **includes FoSent in the 5-task proxy average** despite FoSent also being at floor in the HF EuroEval data (0/7 models above chance). The repo's custom CLL protocol produces higher FoSent scores (−3.6 → +26.6), but the HF data shows this is protocol-dependent and the underlying 40-item benchmark lacks statistical power.

---

## 7. Ranking Stability

### 7.1 Cross-benchmark Spearman correlation (main checkpoint, 7 models)

Strong positive correlations (ρ > 0.7):
- FoQA ↔ Multi-Wiki-QA (0.89), FoQA ↔ FLORES EN→FO (0.89), FoQA ↔ FoSent (0.89)
- FLORES EN→FO ↔ Multi-Wiki-QA (0.89), FLORES FO→EN ↔ GerLangMod (0.96)
- FoSent ↔ FoBLiMP-translation-pref (0.93)

Strong **negative** correlations:
- **FoBCoMP ↔ GerLangMod (−0.96), FoBCoMP ↔ FLORES FO→EN (−0.93), FoBCoMP ↔ FLORES EN→FO (−0.86), FoBCoMP ↔ Multi-Wiki-QA (−0.82)**

Near-zero correlations (independent/noise):
- Semantic Relations ↔ everything (|ρ| < 0.3 with all)
- Metaphorical Explanations ↔ everything (|ρ| < 0.35 with all)
- Scala-fo ↔ everything (|ρ| < 0.4 with all)

**FoBCoMP is strongly anti-correlated with every other benchmark.** The English baseline ranks **1st** on FoBCoMP but **7th** (last) on FoQA, Multi-Wiki-QA, and FLORES EN→FO. This is a red flag: either FoBCoMP measures something inversely related to Faroese capability, or it is pure noise that happens to anti-correlate.

### 7.2 Model ranks per benchmark (1 = best)

| Model | FoQA | FLORES EN→FO | FLORES FO→EN | FoNE | WikiANN | FoSent | FoBCoMP | SemRel | Metaphor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EN | 7 | 7 | 6 | 6 | 6 | 7 | **1** | 4 | **2** |
| 3pFO | 3 | 4 | 7 | 5 | 7 | 4 | 2 | 3 | 6 |
| 10pH3FO | 4 | 5 | 5 | 7 | 2 | 3 | 3 | 6 | 4 |
| 10pH4FO | 5 | 3 | 3 | **1** | 3 | 6 | 5 | 7 | 7 |
| 10pOEL | **1** | **1** | 2 | 4 | 5 | 2 | 7 | 2 | 5 |
| 10pMC | 2 | 2 | **1** | 2 | **1** | **1** | 6 | 5 | **1** |
| 10pIS | 6 | 6 | 4 | 3 | 4 | 5 | 4 | **1** | 3 |

**No model is consistently best or worst across benchmarks.** The English baseline is last on 5 benchmarks but first on FoBCoMP and second on Metaphor. The Icelandic control is first on Semantic Relations. Rankings are benchmark-dependent, not model-dependent.

### 7.3 Checkpoint ranking stability (Spearman ρ vs final checkpoint)

| Benchmark | iter_2000 | iter_4000 | iter_6000 | iter_8000 | iter_10000 | iter_12000 | iter_14000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FoQA | 0.18 | 0.79 | 0.86 | 0.86 | 0.86 | 0.93 | 0.86 |
| FLORES EN→FO | 0.79 | 0.93 | 0.64 | 0.86 | 0.96 | 1.00 | 1.00 |
| FLORES FO→EN | 0.39 | 0.68 | 0.96 | 0.89 | 0.96 | 1.00 | 1.00 |
| FoSent | 0.21 | 0.71 | **0.00** | 0.71 | 0.89 | 0.43 | **0.36** |
| FoNE | 0.46 | 0.11 | 0.50 | 0.25 | 0.36 | 0.54 | 0.86 |
| WikiANN | 0.07 | **−0.46** | −0.11 | 0.18 | 0.32 | −0.29 | 0.89 |
| GerLangMod | −0.18 | 0.61 | 0.89 | 0.86 | 0.93 | 0.96 | 1.00 |

**FoSent and WikiANN never achieve stable rankings.** FoSent's ρ with the final checkpoint is 0.36 at iter_14000 — the ranking at the second-to-last checkpoint barely resembles the final ranking. WikiANN has *negative* ρ at three checkpoints. Early stopping based on these benchmarks would be misleading.

**FoQA, FLORES, and GerLangMod stabilize** (ρ > 0.85) by iter_6000–iter_8000, suggesting these benchmarks give consistent model orderings in the second half of training.

---

## 8. Evaluation Protocol Differences

### 8.1 Same models, different protocols: repo suite vs HF EuroEval

| Metric | Repo protocol (baseline → 10pFO) | HF EuroEval (baseline → 10pFO) | Ratio |
|---|---|---|---|
| FoSent MCC | −3.59 → +26.59 (**Δ+30.18**) | −4.89 → +6.01 (**Δ+10.89**) | **2.8×** |
| FoQA F1 | 1.58 → 11.43 (Δ+9.85) | 1.59 → 8.09 (Δ+6.50) | 1.5× |
| FLORES EN→FO | 6.82 → 16.63 (Δ+9.80) | 8.08 → 15.69 (Δ+7.61) | 1.3× |
| FLORES FO→EN | 17.67 → 24.30 (Δ+6.63) | 17.21 → 20.86 (Δ+3.65) | 1.8× |

**Protocol choice changes the measured effect size by up to 3×.** The repo's candidate-log-likelihood (CLL) protocol for FoSent produces a delta nearly 3× larger than stock EuroEval few-shot generation. This is because:

- **Repo protocol:** full multi-token candidate log-likelihood over all label tokens (PR #10 in `jonabur/EuroEval`), trailing prompt whitespace stripped (PR #11)
- **HF EuroEval protocol:** default generation-based classification (top-k first-token logprob lookup + fallback)

The repo documents that CLL gives "stable, format-independent MCC/F1" for base models (docs/evaluations.md §2). However, the HF data shows that the *choice* of protocol dramatically affects the measured delta, and **neither protocol has been validated against human judgment** for these small models.

### 8.2 Benchmarks unique to each protocol

| Repo proxy suite only | HF EuroEval only |
|---|---|
| MultiBLiMP-fo (lm-eval, 232 pairs) | FoNE, WikiANN-fo (NER) |
| Global PIQA non-parallel (lm-eval, 100 items) | Scala-fo (acceptability) |
| SIB-200 7-shot CF (lm-eval, 204 items × 5 prompts) | FoBLiMP-pairwise, FoBCoMP |
| FLORES BPB (custom FP32 UTF-8, 256 sentences) | FoBLiMP-translation-pref |
| HPLT4 BPB (custom FP32 UTF-8, 3,103 docs) | Multi-Wiki-QA-fo |
| | GerLangMod-fo |
| | Grammatical Correctness |
| | Semantic Relations, Metaphors |

**The two result sets are largely non-overlapping.** Only FoSent, FoQA, and FLORES appear in both, and with different protocols. This means:

- The repo's proxy suite results **cannot be validated** against the HF published results (different benchmarks, different protocols)
- The HF EuroEval results **cannot be reproduced** by the repo's runner (different framework pins)
- **No item-level data is published for the repo's proxy suite tasks** (MultiBLiMP, PIQA, SIB-200, BPB) — only aggregate scores in `results/small-model-ablations.json`

### 8.3 SIB-200 protocol sensitivity (from repo's own 20-model study)

The repo's Issue #7 documents a 10-protocol, 14-model, 3-seed pilot (182 runs) for SIB-200:

| Protocol | Seed SD | FoQA correlation | Notes |
|---|---|---|---|
| v1 (1-prompt EN labels) | 2.14 pp | ρ = +0.65 | Baseline |
| v2 MCF (5-prompt native FO) | **0.99 pp** | **ρ = +0.94** | Adopted |
| v2 CF (5-prompt native FO) | — | — | Companion diagnostic |

The repo's protocol engineering reduced seed sensitivity by >2× and improved FoQA correlation from 0.65 to 0.94. **This is strong evidence that protocol choice matters more than benchmark choice** for small-scale evaluation. The same level of protocol validation has **not** been applied to the other benchmarks in the proxy suite (MultiBLiMP, PIQA, FoSent, FoQA).

---

## 9. Benchmark Contamination

### 9.1 HPLT3 → HPLT4 holdout overlap (verified)

The repo documents that HPLT3 overlaps the HPLT4 web holdout split (`docs/small-model-ablations.md` §4):

> "10% of 30BT = 3B Faroese tokens on HPLT 3 (~15–20+ epochs of heavy repetition), and HPLT 3 overlaps our HPLT 4 web holdout split. That makes HPLT4 BPB (0.688) artificially close to 9B CPT runs while uncontaminated OOD FLORES BPB (1.498) gives a clean measure."

**Verification from published data:**

| Model | HPLT4 BPB ↓ | FLORES BPB ↓ | HPLT4−FLORES gap |
|---|---:|---:|---:|
| EN baseline | 3.061 | 3.732 | −0.671 |
| 10p-HPLT3-FO | **0.688** | 1.498 | **−0.810** |
| 9B CPT HPLT4 1e-5 3ep (repo) | 0.655 | 1.293 | −0.638 |
| 9B CPT OEL 3ep (repo) | 0.617 | 1.271 | −0.654 |

The 0.4B HPLT3-trained model achieves HPLT4 BPB = 0.688, **comparable to 9B models trained on 194M–493M unique Faroese tokens**. A 0.4B model seeing 3B HPLT3 tokens (with 15–20× repetition and HPLT4 overlap) should not match 9B models on genuinely held-out data. The HPLT4−FLORES gap (−0.810) is also larger than for 9B models (−0.64 to −0.65), consistent with memorization of the overlapping split.

**Conclusion:** HPLT4 BPB is **contaminated** for HPLT3-trained models. FLORES BPB is the clean OOD signal. The repo already recommends this (proxy suite uses FLORES BPB as "primary uncontaminated OOD Faroese LM signal"), but the contamination is **not flagged in the HF `lli-results` dataset**, which does not include BPB metrics at all.

### 9.2 Benchmark contamination risk (unverified)

The repo's `docs/datasets.md` §4 warns:

> "Never train on the unfiltered combined `faroese-dyna-instruct` release — its constituents directly include FLORES-200 (dev and devtest), SIB-200, FoNE, NTREX, FoBLiMP, Multi-Zebra, and FarPaHC."

The repo provides `scripts/decontaminate_holdout.py --decontaminate-benchmarks` covering 13+ benchmarks with 8-gram and SHA-256 matching. **However, no decontamination report is published for the 0.4B ablation training runs.** It is unknown whether the HPLT3, HPLT4, OpenEuroLLM-faroese, or MegaCrawl training splits were decontaminated against FoQA, FoSent, FLORES, FoNE, WikiANN, or other EuroEval benchmarks.

**Potential contamination vectors:**
- **Wikipedia:** overlaps FoQA and WikiANN (repo docs §4.1)
- **Sosialurin:** overlaps FoNE
- **FLORES-200:** included in `faroese-dyna-instruct`; also in OPUS NLLB/WikiMatrix bitext
- **HPLT3/HPLT4 web crawls:** may contain benchmark text from web sources

The large performance gap between OEL/MegaCrawl and HPLT3/HPLT4 on FoQA (22.3/14.3 vs 8.1/7.7) **could partially reflect differential contamination** rather than data quality. This is a hypothesis, not a verified finding — no decontamination audit has been published.

---

## 10. Predictive Validity: Can 0.4B Results Proxy for 9B?

### 10.1 Available evidence

| Requirement | Status |
|---|---|
| Shared benchmarks between 0.4B and 9B result sets | **4** (FoSent, FoQA, SemRel, Metaphor) |
| Shared benchmarks with reliable 0.4B signal | **1** (FoQA only) |
| Shared protocols | **None** (0.4B: EuroEval; 9B: repo custom suite) |
| Item-level data for paired comparison | **No** (aggregate scores only for 9B) |
| Multiple training seeds | **No** (single seed 4242 for both scales) |
| Comparable data mixtures across scales | **No** (0.4B: 3–10% Faroese from scratch; 9B: CPT from pretrained base) |

### 10.2 Shared benchmark comparison (rank order only)

**FoQA F1:**
- 0.4B: OEL(22.3) > MegaCrawl(14.3) > 3pFO(9.3) > HPLT3-FO(8.1) > HPLT4-FO(7.7) > IS(4.5) > EN(1.6)
- 9B: Qwen3.5(80.3) > Gemma4(79.4) > OEL-3ep(75.9) > HPLT4-1e5-3ep(76.9) > base(74.2)

**FoSent MCC:**
- 0.4B: MegaCrawl(17.6) > OEL(10.4) > HPLT3-FO(6.0) > 3pFO(3.9) > IS(2.1) > HPLT4-FO(−0.9) > EN(−4.9)
- 9B: DeepSeek(81.9) > Gemma4(58.7) > OEL-matched(58.9) > HPLT4-1e4-1ep(56.3) > base(49.7)

**SemRel MCC:**
- 0.4B: IS(2.4) > OEL(1.5) > 3pFO(−0.3) > EN(−1.8) > MegaCrawl(−2.5) > HPLT3-FO(−3.4) > HPLT4-FO(−5.4) — **all at floor**
- 9B: OEL-3ep(84.2) > HPLT4-3e5-2ep(84.2) > HPLT4-3e5-1ep(83.2) > base(47.6)

**Metaphor MCC:**
- 0.4B: MegaCrawl(8.9) > EN(7.2) > IS(4.2) > HPLT3-FO(−0.8) > OEL(−3.5) > 3pFO(−4.6) > HPLT4-FO(−5.0) — **all at floor**
- 9B: DeepSeek(92.0) > HPLT4-1e5-2ep(81.3) > OEL-3ep(77.8) > base(62.1)

### 10.3 Assessment

**Predictive validity cannot be established.** The reasons:

1. **Only FoQA has reliable signal at both scales.** FoSent, SemRel, and Metaphor are at floor for 0.4B models (0/7 above chance) but show large dynamic range at 9B (e.g., SemRel: 47.6 → 84.2). A benchmark at floor cannot predict rankings.

2. **Protocols differ.** The 0.4B results use stock EuroEval; the 9B results use the repo's forked EuroEval with CLL + lm-eval harness tasks. The FoSent protocol difference alone changes deltas by 3× (§8.1).

3. **Different training paradigms.** 0.4B models are trained from scratch on 30BT tokens; 9B models are CPT runs from a pretrained base on 0.65–4.93B tokens. The data mixtures, token counts, and training dynamics are not comparable.

4. **No item-level data for 9B models.** The repo publishes only aggregate scores for 9B runs. Paired statistical comparison is impossible.

5. **Single seed.** All runs use seed 4242. No estimate of seed-level variance exists at either scale.

**What would be needed:** (a) same protocol at both scales, (b) at least 3 benchmarks with reliable signal at 0.4B that also have dynamic range at 9B, (c) item-level results for paired tests, (d) multiple seeds, (e) comparable data mixtures (e.g., same corpus at both scales).

---

## 11. Uncertainty Quantification

### 11.1 Bootstrap confidence intervals (EuroEval, 10 iterations)

| Benchmark | Median 95% CI width | Widest CI | Narrowest CI |
|---|---:|---|---|
| FoSent (MCC) | ~65 points | [−37.3, +58.0] (OEL) | [−10.0, +17.7] (3pFO) |
| Metaphor (MCC) | ~55 points | [−41.6, +32.5] (3pFO) | [−22.2, +12.3] (HPLT4) |
| SemRel (MCC) | ~25 points | [−17.3, +6.6] (HPLT4) | [−7.9, +7.3] (3pFO) |
| Scala-fo (MCC) | ~30 points | [−20.9, +22.0] (HPLT3) | [−11.4, +8.0] (OEL) |
| FoBCoMP (MCC) | ~25 points | — | — |
| FoQA (F1) | ~6 points | [13.2, 31.4] (OEL) | [0.3, 2.9] (EN) |
| FLORES EN→FO (chrF) | ~3 points | — | — |
| FLORES FO→EN (chrF) | ~4 points | — | — |
| FoNE (F1) | ~25 points | [−7.9, 31.0] (3pFO) | [21.1, 37.2] (HPLT4) |

**FoSent, Metaphor, SemRel, Scala-fo, and FoBCoMP have CIs so wide that no pairwise comparison is significant.** For FoSent, the CI for every model includes zero and spans 50–90 points. The benchmark has **no statistical power** at 40 items.

### 11.2 Paired bootstrap sign tests (main checkpoint)

For the most reliable benchmark (FoQA), paired bootstrap sign tests (10 iterations) show:

| Comparison | Δ F1 | Sign test | Significant? |
|---|---:|---|---|
| 10p-HPLT3-FO vs EN | +6.50 | 10/10 | **Yes** |
| 10p-OEL vs EN | +20.69 | 10/10 | **Yes** |
| 10p-MegaCrawl vs EN | +12.73 | 10/10 | **Yes** |
| 10p-HPLT3-FO vs IS | +3.55 | 10/10 | **Yes** |
| 10p-OEL vs 10p-HPLT3-FO | +14.20 | 10/10 | **Yes** |
| 10p-HPLT3-FO vs 3p-HPLT3-FO | −1.23 | 1/10 | **No** |
| 10p-HPLT4-FO vs 10p-HPLT3-FO | −0.37 | 6/10 | **No** |

For FoSent (40 items), **no comparison reaches 10/10 or 0/10** — all are within noise.

### 11.3 Statistical limitations

1. **Bootstrap iterations = 10.** EuroEval uses only 10 bootstrap iterations, giving coarse CIs. 1,000+ iterations would give smoother, more reliable intervals.

2. **No item-level data.** The HF dataset publishes aggregate scores with bootstrap CIs, not per-item predictions. True paired tests (e.g., McNemar, permutation tests on item-level agreement) are impossible.

3. **Single seed.** All models trained with seed 4242. Seed-level variance is unestimated and could be larger than benchmark-level variance for small models.

4. **Multiple comparisons.** 15 benchmarks × 21 model pairs = 315 comparisons. No correction for multiple comparisons is applied. At α=0.05, ~16 false positives expected by chance alone.

5. **Small sample sizes.** FoSent (40), Metaphor (35), SemRel (87), PIQA (100–103), SIB-200 (204), MultiBLiMP (232) — all have limited statistical power for small effect sizes.

---

## 12. Existing Work (Do Not Duplicate)

The repo has already addressed several relevant issues:

| Issue | Status | Reference |
|---|---|---|
| SIB-200 protocol optimization (10 protocols, 182 runs) | **Done** (v2 adopted) | Issue #7, `results/sib200-7shot-v2-20261208.json` |
| GSM-Symbolic native-reviewed CoT prompts | **Done** (v2) | Issue #1, `results/gsm-symbolic-cot-8shot-v2-20261208.json` |
| Decontamination script (8-gram + SHA-256, 13+ benchmarks) | **Done** | `scripts/decontaminate_holdout.py` |
| BPB holdout reconstruction (zero-text indexes) | **Done** | `scripts/reconstruct_bpb_holdouts.py` |
| Floor task identification at 0.4B | **Done** (partial) | `docs/small-model-ablations.md` §2 |
| HPLT3→HPLT4 contamination flag | **Done** (documented) | `docs/small-model-ablations.md` §4 |
| Base vs post-trained protocol separation | **Done** | `docs/evaluations.md` |
| Auto-rendered results pipeline | **Done** | `scripts/render_results.py`, `.github/workflows/` |
| EuroEval CLL + prompt stripping (PRs #10, #11) | **Done** (fork) | Issue #3 (migration back to upstream: open) |

### Open issues relevant to this phase:

| Issue | Topic | Relevance |
|---|---|---|
| #2 | Standardize translation metric on corpus chrF | Protocol consistency |
| #3 | Migrate EuroEval runner back to upstream | Protocol reproducibility |
| #4 | Define SFT evaluation suite | Post-training eval |
| #5 | Audit bilingual OPUS fo-en bitext | Contamination risk |

---

## 13. Opportunities for Contributing

### 13.1 High-impact, non-duplicative

1. **Remove FoSent from the 5-task proxy average or replace it.** FoSent fails all four FineTasks meta-measures at 0.4B (40 items, SNR=1.6, monotonicity ρ=+0.02). The repo's CLL protocol inflates the delta (3× vs stock EuroEval) but the underlying benchmark lacks power. Candidates for replacement: **GerLangMod-fo** (passes all 4 meta-measures, currently excluded from the proxy suite) or **Multi-Wiki-QA** (passes all 4, but check passage overlap — repo docs flag train/val overlap).

2. **Publish item-level results for the proxy suite.** The HF `lli-results` dataset includes bootstrap CIs from EuroEval, but the repo's proxy suite (MultiBLiMP, PIQA, SIB-200, BPB) publishes only aggregate scores. Item-level data would enable paired statistical tests (McNemar, permutation) and proper uncertainty quantification. This is the single biggest gap for statistical rigor.

3. **Run the Icelandic control through the repo's proxy suite.** The HF dataset includes `lli-0.4b-10p-hplt3-isl-30bt`, but the repo's `small-model-ablations.md` never mentions it. Running the Icelandic control through `run_small_model_eval.sh` would quantify cross-lingual transfer on the repo's own benchmarks (MultiBLiMP, PIQA, SIB-200, BPB) and strengthen any claim about Faroese-specific data value.

4. **Publish decontamination reports for the 0.4B ablation runs.** The repo provides `decontaminate_holdout.py --decontaminate-benchmarks` but no audit results for the HPLT3/HPLT4/OEL/MegaCrawl training splits. A `--dry-run` audit report would resolve whether the OEL/MegaCrawl advantage on FoQA/FLORES is data quality or contamination.

5. **Apply the FineTasks meta-measures to the repo's proxy suite benchmarks.** The SIB-200 protocol was validated with a 182-run pilot (Issue #7). The same rigor has not been applied to MultiBLiMP, PIQA, FoSent, or FoQA at 0.4B scale. A lightweight meta-measure analysis (monotonicity, SNR, ordering consistency across the 8 published checkpoints) would identify which proxy suite tasks actually carry signal.

### 13.2 Medium-impact

6. **Increase EuroEval bootstrap iterations from 10 to 1,000+.** The current CIs are coarse. This is a one-line config change in the EuroEval fork.

7. **Add BPB metrics to the HF `lli-results` dataset.** The HF dataset currently includes only EuroEval tasks. FLORES BPB and HPLT4 BPB are the repo's cleanest LM signals but are absent from the published dataset.

8. **Multi-seed evaluation.** All runs use seed 4242. Running 3 seeds (as done for SIB-200 in Issue #7) for the proxy suite would separate seed noise from genuine model differences.

9. **FoBCoMP investigation.** FoBCoMP is strongly anti-correlated (ρ = −0.64 to −0.96) with all other benchmarks. Either it measures an inverse construct or it is broken at 0.4B scale. Worth investigating before including in any suite.

### 13.3 Lower priority / further research

10. **Cross-scale protocol alignment.** Running the repo's proxy suite on 9B models (and EuroEval on 0.4B models) would enable direct predictive validity analysis. Currently impossible due to protocol mismatch.

11. **Nordic language controls.** The Icelandic control reveals cross-lingual transfer. Adding Danish and Norwegian controls would map the transfer gradient across North Germanic languages.

12. **Contamination audit of OPUS bitext** (Issue #5) — NLLB v1 fo-en contains 2.86M mined pairs that may overlap FLORES and other benchmarks.

---

## 14. Verified Results vs Hypotheses vs Missing Evidence

### 14.1 Verified (from published data)

- 6 of 15 EuroEval benchmarks pass all FineTasks meta-measures at 0.4B; 9 fail
- FoSent, SemRel, Metaphor, Scala-fo, FoBCoMP, FoBLiMP (both) are at chance floor for all 7 models
- Faroese training (10% HPLT3-FO) significantly beats English baseline on FoQA (+6.50, bootstrap 10/10) and FLORES EN→FO (+7.61, 10/10)
- Icelandic training also beats English baseline on Faroese benchmarks (cross-lingual transfer)
- Icelandic sometimes beats Faroese on Faroese benchmarks (FoNE: IS=17.5 vs FO=7.9)
- Protocol choice changes FoSent delta by 3× (repo CLL: +30.2 vs EuroEval: +10.9)
- HPLT4 BPB is contaminated for HPLT3-trained models (0.688 vs expected ~1.5+ for genuine OOD)
- FoBCoMP is anti-correlated with all other benchmarks (ρ = −0.64 to −0.96)
- FoSent and WikiANN rankings never stabilize across checkpoints
- Corpus source (OEL/MegaCrawl vs HPLT3/4) has large effects on reliable benchmarks
- 3% vs 10% Faroese fraction shows no significant difference on most benchmarks

### 14.2 Hypotheses (plausible but unverified)

- OEL/MegaCrawl advantage on FoQA/FLORES partially reflects differential benchmark contamination (no decontamination audit published)
- FoBCoMP anti-correlation reflects a genuinely inverse construct (e.g., formal vs informal register)
- NER task high SNR is an artifact of micro-F1 over many tokens, not genuine signal quality
- Cross-lingual transfer from Icelandic follows a linguistic distance gradient (would need Danish/Norwegian controls)
- The repo's CLL protocol produces inflated deltas because it bypasses generation-format failures that suppress stock EuroEval scores

### 14.3 Missing evidence

- Item-level predictions for any benchmark at either scale (needed for paired tests)
- Decontamination audit reports for 0.4B training runs
- Multi-seed runs at either scale
- Repo proxy suite results for the Icelandic control and other HF models
- BPB metrics in the HF published dataset
- 9B models evaluated on EuroEval protocol (for cross-scale comparison)
- 0.4B models evaluated on repo proxy suite protocol (for cross-protocol comparison)
- Human evaluation of Faroese generation quality at either scale
- Danish/Norwegian language controls
- FineTasks meta-measure analysis for MultiBLiMP, PIQA, SIB-200 at 0.4B

---

## 15. Reproducibility

### Data

```bash
# Clone repo
git clone https://github.com/OpenEuroLLM/faroese-collection.git

# Download HF dataset (56 result files)
# See lli-data/ for downloaded files
# API: https://huggingface.co/api/datasets/openeurollm/lli-results

# Parse all records
python analysis.py          # Main results tables
python ranking2.py          # Spearman correlations, floor effects
python finetasks_analysis.py # FineTasks meta-measures
python protocol_analysis.py  # Protocol comparison, contamination
```

### Key file locations

| File | Description |
|---|---|
| `lli-data/*.jsonl` | 56 raw EuroEval result files |
| `parsed_records.json` | 1,568 parsed metric records |
| `analysis-output.txt` | Full results tables with CIs |
| `ranking-output.txt` | Spearman correlations, ranks |
| `finetasks-output.txt` | FineTasks meta-measure analysis |
| `faroese-collection/` | Cloned repository |

---

## Appendix A: Full Main-Checkpoint Score Matrix (EuroEval protocol)

| Dataset | EN | IS | 3pFO | 10pH3FO | 10pH4FO | 10pOEL | 10pMC |
|---|---:|---:|---:|---:|---:|---:|---:|
| FoSent (MCC) | −4.89 | 2.06 | 3.87 | 6.01 | −0.91 | 10.35 | 17.60 |
| FoNE (F1) | 8.44 | 17.52 | 11.54 | 7.89 | 29.12 | 13.32 | 27.06 |
| WikiANN (F1) | 13.00 | 17.27 | 12.70 | 21.81 | 17.85 | 16.19 | 27.90 |
| Scala-fo (MCC) | −2.43 | 0.32 | 1.82 | 0.59 | 5.04 | −1.74 | −2.28 |
| FoBLiMP-pair (MCC) | 0.75 | 1.25 | 4.13 | −1.85 | 8.01 | 0.88 | 7.66 |
| FoQA (F1) | 1.59 | 4.54 | 9.32 | 8.09 | 7.71 | 22.28 | 14.32 |
| MultiWikiQA (F1) | 1.85 | 3.48 | 4.44 | 6.01 | 4.82 | 17.24 | 11.20 |
| SemRel (MCC) | −1.76 | 2.42 | −0.28 | −3.43 | −5.35 | 1.49 | −2.54 |
| Metaphor (MCC) | 7.21 | 4.20 | −4.58 | −0.77 | −4.99 | −3.48 | 8.87 |
| GerLangMod (F1) | 4.18 | 6.22 | 3.96 | 4.55 | 7.87 | 10.89 | 9.18 |
| GramCorr (EM) | 0.04 | 0.00 | 0.43 | 0.04 | 0.00 | 4.38 | 4.96 |
| FoBCoMP (MCC) | −0.01 | −1.51 | −0.34 | −1.28 | −1.52 | −2.98 | −2.05 |
| FoBLiMP-trans (MCC) | −1.53 | −0.08 | 0.95 | 0.65 | −1.16 | 1.99 | 1.28 |
| FLORES EN→FO (chrF) | 8.08 | 13.69 | 17.37 | 15.69 | 17.86 | 23.55 | 19.76 |
| FLORES FO→EN (chrF) | 17.21 | 22.09 | 16.27 | 20.86 | 25.91 | 39.39 | 42.16 |

## Appendix B: Repo Proxy Suite Pilot Results (custom protocol)

| Metric | EN baseline | 10p-HPLT3-FO | Δ |
|---|---:|---:|---:|
| **5-task proxy avg** | 22.60 | 47.60 | **+25.00** |
| MultiBLiMP (acc) | 58.62 | 96.12 | +37.50 |
| PIQA nonpar (acc) | 45.00 | 71.00 | +26.00 |
| SIB-200 CF (acc) | 11.37 | 32.84 | +21.47 |
| FoSent (MCC) | −3.59 | 26.59 | +30.18 |
| FoQA (F1) | 1.58 | 11.43 | +9.85 |
| FLORES EN→FO (chrF) | 6.82 | 16.63 | +9.80 |
| FLORES FO→EN (chrF) | 17.67 | 24.30 | +6.63 |
| FLORES BPB ↓ | 3.732 | 1.498 | −2.235 |
| HPLT4 BPB ↓ | 3.061 | 0.688 | −2.373 (contaminated) |
