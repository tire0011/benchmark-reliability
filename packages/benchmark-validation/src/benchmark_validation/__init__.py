"""Benchmark validation tool for language model evaluation.

Implements corrected FineTasks meta-measures (arXiv:2610.19185) and
paired statistical comparisons for item-level evaluation results.

Language-independent: works with any classification/generation task.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional
import json


# ============================================================================
# Rank correlation utilities
# ============================================================================

def rank_values(vals: list[float]) -> list[float]:
    """Compute average ranks, handling ties correctly."""
    n = len(vals)
    sorted_idx = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and vals[sorted_idx[j]] == vals[sorted_idx[i]]:
            j += 1
        avg_rank = (i + j - 1) / 2.0
        for k in range(i, j):
            ranks[sorted_idx[k]] = avg_rank
        i = j
    return ranks


def spearman_rho(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation with proper tie handling.

    Uses Pearson correlation on rank values, which correctly handles ties.
    Equivalent to scipy.stats.spearmanr.
    """
    n = len(x)
    if n < 2:
        return 0.0
    rx = rank_values(x)
    ry = rank_values(y)

    # Pearson correlation on ranks (handles ties correctly)
    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n

    cov = sum((a - mean_rx) * (b - mean_ry) for a, b in zip(rx, ry))
    var_x = sum((a - mean_rx) ** 2 for a in rx)
    var_y = sum((b - mean_ry) ** 2 for b in ry)

    denominator = math.sqrt(var_x * var_y)
    if denominator == 0:
        return 0.0
    return cov / denominator


def kendall_tau(x: list[float], y: list[float]) -> float:
    """Kendall's tau-a (no tie correction)."""
    n = len(x)
    if n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            prod = dx * dy
            if prod > 0:
                concordant += 1
            elif prod < 0:
                discordant += 1
    total = n * (n - 1) / 2
    if total == 0:
        return 0.0
    return (concordant - discordant) / total


# ============================================================================
# FineTasks meta-measures (arXiv:2610.19185, Eq. 12-15)
# ============================================================================

@dataclass
class CheckpointScore:
    """Score for one model at one checkpoint."""
    model: str
    checkpoint: str
    step: int  # training step or token count (for monotonicity)
    score: float


@dataclass
class MetaMeasureResult:
    """Result of FineTasks meta-measure computation."""
    benchmark: str
    monotonicity: Optional[float] = None  # Eq. 12
    non_randomness: Optional[float] = None  # Eq. 13
    ranking_consistency: Optional[float] = None  # Eq. 15
    noise: Optional[float] = None  # Eq. 14
    n_models: int = 0
    n_checkpoints: int = 0
    details: dict = field(default_factory=dict)


def compute_monotonicity(scores: list[CheckpointScore]) -> tuple[Optional[float], dict]:
    """Compute FineTasks monotonicity (Eq. 12).

    For each model, Spearman rho between training progress and score,
    averaged across models.
    """
    by_model: dict[str, list[CheckpointScore]] = {}
    for s in scores:
        by_model.setdefault(s.model, []).append(s)

    rhos = []
    per_model = {}
    for model, model_scores in by_model.items():
        model_scores.sort(key=lambda x: x.step)
        if len(model_scores) < 2:
            continue
        steps = [s.step for s in model_scores]
        vals = [s.score for s in model_scores]
        rho = spearman_rho(steps, vals)
        rhos.append(rho)
        per_model[model] = rho

    if not rhos:
        return None, {"per_model": per_model}
    return sum(rhos) / len(rhos), {"per_model": per_model}


def compute_noise(scores: list[CheckpointScore], k: int = 5) -> tuple[Optional[float], dict]:
    """Compute FineTasks noise estimate (Eq. 14).

    Average over models of the sample std over the last K checkpoints.
    """
    by_model: dict[str, list[CheckpointScore]] = {}
    for s in scores:
        by_model.setdefault(s.model, []).append(s)

    model_stds = {}
    for model, model_scores in by_model.items():
        model_scores.sort(key=lambda x: x.step)
        last_k = model_scores[-k:]
        if len(last_k) < 2:
            continue
        vals = [s.score for s in last_k]
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
        model_stds[model] = math.sqrt(var)

    if not model_stds:
        return None, {"per_model_std": model_stds}
    avg_std = sum(model_stds.values()) / len(model_stds)
    return avg_std, {"per_model_std": model_stds}


def compute_non_randomness(
    scores: list[CheckpointScore],
    chance_baseline: float = 0.0,
    k: int = 5,
) -> tuple[Optional[float], dict]:
    """Compute FineTasks non-randomness (Eq. 13).

    NonRand = (best_final_score - chance) / noise
    where noise is from Eq. 14 (last K checkpoints std).
    """
    by_model: dict[str, list[CheckpointScore]] = {}
    for s in scores:
        by_model.setdefault(s.model, []).append(s)

    # Best final score
    final_scores = {}
    for model, model_scores in by_model.items():
        model_scores.sort(key=lambda x: x.step)
        if model_scores:
            final_scores[model] = model_scores[-1].score

    if not final_scores:
        return None, {}

    best_final = max(final_scores.values())
    best_model = max(final_scores, key=final_scores.get)

    noise, noise_details = compute_noise(scores, k=k)
    if noise is None or noise == 0:
        return None, {"best_final": best_final, "best_model": best_model, "noise": noise}

    nonrand = (best_final - chance_baseline) / noise
    return nonrand, {
        "best_final": best_final,
        "best_model": best_model,
        "chance": chance_baseline,
        "noise": noise,
        **noise_details,
    }


def compute_ranking_consistency(
    scores: list[CheckpointScore],
    skip_first_window: bool = True,
) -> tuple[Optional[float], dict]:
    """Compute FineTasks ranking consistency (Eq. 15).

    Average Kendall's tau between ADJACENT checkpoint rankings.
    Optionally skips the first window (early training noise).
    """
    # Group by checkpoint
    by_ckpt: dict[str, dict[str, float]] = {}
    ckpt_steps: dict[str, int] = {}
    for s in scores:
        by_ckpt.setdefault(s.checkpoint, {})[s.model] = s.score
        ckpt_steps[s.checkpoint] = s.step

    # Sort checkpoints by step
    sorted_ckpts = sorted(by_ckpt.keys(), key=lambda c: ckpt_steps[c])

    if len(sorted_ckpts) < 3:
        return None, {"n_checkpoints": len(sorted_ckpts)}

    # Get model list (must be consistent across checkpoints)
    all_models = set()
    for ckpt in sorted_ckpts:
        all_models.update(by_ckpt[ckpt].keys())
    models = sorted(all_models)

    # Build score vectors per checkpoint
    ckpt_vectors = []
    for ckpt in sorted_ckpts:
        vec = [by_ckpt[ckpt].get(m) for m in models]
        if any(v is None for v in vec):
            continue  # skip incomplete checkpoints
        ckpt_vectors.append((ckpt, vec))

    if len(ckpt_vectors) < 3:
        return None, {"n_complete_checkpoints": len(ckpt_vectors)}

    # Kendall tau between adjacent checkpoints
    start_idx = 1 if skip_first_window else 0
    taus = []
    pairs = []
    for i in range(start_idx, len(ckpt_vectors) - 1):
        ckpt_a, vec_a = ckpt_vectors[i]
        ckpt_b, vec_b = ckpt_vectors[i + 1]
        tau = kendall_tau(vec_a, vec_b)
        taus.append(tau)
        pairs.append({"from": ckpt_a, "to": ckpt_b, "tau": tau})

    if not taus:
        return None, {"pairs": pairs}

    return sum(taus) / len(taus), {"pairs": pairs, "n_pairs": len(taus)}


def compute_all_meta_measures(
    scores: list[CheckpointScore],
    benchmark: str,
    chance_baseline: float = 0.0,
    k: int = 5,
    skip_first_window: bool = True,
) -> MetaMeasureResult:
    """Compute all three FineTasks meta-measures."""
    mono, mono_details = compute_monotonicity(scores)
    nonrand, nonrand_details = compute_non_randomness(scores, chance_baseline, k)
    rankcons, rankcons_details = compute_ranking_consistency(scores, skip_first_window)
    noise, _ = compute_noise(scores, k)

    models = set(s.model for s in scores)
    ckpts = set(s.checkpoint for s in scores)

    return MetaMeasureResult(
        benchmark=benchmark,
        monotonicity=mono,
        non_randomness=nonrand,
        ranking_consistency=rankcons,
        noise=noise,
        n_models=len(models),
        n_checkpoints=len(ckpts),
        details={
            "monotonicity": mono_details,
            "non_randomness": nonrand_details,
            "ranking_consistency": rankcons_details,
        },
    )


# ============================================================================
# Paired statistical comparisons (item-level)
# ============================================================================

@dataclass
class ItemResult:
    """Item-level prediction result for one model."""
    item_id: str
    model: str
    correct: bool
    score: float = 0.0  # continuous score (e.g., log-likelihood difference)
    prediction: Any = None
    reference: Any = None


def mcc_from_confusion(tp: int, tn: int, fp: int, fn: int) -> float:
    """Matthews Correlation Coefficient from confusion matrix."""
    numerator = tp * tn - fp * fn
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator == 0:
        return 0.0
    return numerator / denominator


def accuracy_from_confusion(tp: int, tn: int, fp: int, fn: int) -> float:
    """Accuracy from confusion matrix."""
    total = tp + tn + fp + fn
    if total == 0:
        return 0.0
    return (tp + tn) / total


def confusion_matrix_binary(
    predictions: list[bool],
    references: list[bool],
) -> tuple[int, int, int, int]:
    """Compute binary confusion matrix (tp, tn, fp, fn)."""
    tp = sum(1 for p, r in zip(predictions, references) if p and r)
    tn = sum(1 for p, r in zip(predictions, references) if not p and not r)
    fp = sum(1 for p, r in zip(predictions, references) if p and not r)
    fn = sum(1 for p, r in zip(predictions, references) if not p and r)
    return tp, tn, fp, fn


def mcnemar_test(
    results_a: list[ItemResult],
    results_b: list[ItemResult],
) -> dict:
    """McNemar's test for paired binary predictions.

    Tests whether two models disagree significantly on the same items.
    Uses exact binomial test on discordant pairs.
    """
    # Match items by item_id
    items_a = {r.item_id: r for r in results_a}
    items_b = {r.item_id: r for r in results_b}
    common_ids = set(items_a.keys()) & set(items_b.keys())

    if not common_ids:
        return {"error": "No common items"}

    # Count discordant pairs
    b01 = 0  # A wrong, B correct
    b10 = 0  # A correct, B wrong
    concordant_both_correct = 0
    concordant_both_wrong = 0

    for item_id in common_ids:
        a = items_a[item_id]
        b = items_b[item_id]
        if a.correct and b.correct:
            concordant_both_correct += 1
        elif not a.correct and not b.correct:
            concordant_both_wrong += 1
        elif not a.correct and b.correct:
            b01 += 1
        else:
            b10 += 1

    n_discordant = b01 + b10
    if n_discordant == 0:
        return {
            "b01": b01, "b10": b10, "n_discordant": 0,
            "p_value": 1.0, "significant": False,
            "concordant_both_correct": concordant_both_correct,
            "concordant_both_wrong": concordant_both_wrong,
            "n_common": len(common_ids),
        }

    # Exact binomial test: under H0, b01 ~ Binomial(n_discordant, 0.5)
    # Two-sided p-value
    k = min(b01, b10)
    n = n_discordant
    # Compute cumulative binomial probability
    p_value = 0.0
    for i in range(0, k + 1):
        p_value += math.comb(n, i) * (0.5 ** n)
    p_value = min(1.0, 2.0 * p_value)  # two-sided

    return {
        "b01": b01,
        "b10": b10,
        "n_discordant": n_discordant,
        "p_value": p_value,
        "significant": p_value < 0.05,
        "concordant_both_correct": concordant_both_correct,
        "concordant_both_wrong": concordant_both_wrong,
        "n_common": len(common_ids),
        "effect_direction": "B_better" if b01 > b10 else ("A_better" if b10 > b01 else "tie"),
    }


def paired_bootstrap_ci(
    results_a: list[ItemResult],
    results_b: list[ItemResult],
    metric_fn: callable,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Paired bootstrap confidence interval for the difference in metrics.

    Resamples items with replacement, computing metric(A) - metric(B)
    on each resample. Returns percentile CI.
    """
    import random
    rng = random.Random(seed)

    items_a = {r.item_id: r for r in results_a}
    items_b = {r.item_id: r for r in results_b}
    common_ids = sorted(set(items_a.keys()) & set(items_b.keys()))

    if len(common_ids) < 2:
        return {"error": "Too few common items"}

    n = len(common_ids)
    deltas = []

    for _ in range(n_resamples):
        # Resample item indices with replacement
        indices = [rng.randrange(n) for _ in range(n)]
        sampled_a = [items_a[common_ids[i]] for i in indices]
        sampled_b = [items_b[common_ids[i]] for i in indices]
        metric_a = metric_fn(sampled_a)
        metric_b = metric_fn(sampled_b)
        deltas.append(metric_a - metric_b)

    deltas.sort()
    alpha = 1.0 - confidence
    lower_idx = int(alpha / 2 * n_resamples)
    upper_idx = int((1 - alpha / 2) * n_resamples)

    # Observed difference
    observed_a = metric_fn([items_a[i] for i in common_ids])
    observed_b = metric_fn([items_b[i] for i in common_ids])
    observed_delta = observed_a - observed_b

    return {
        "observed_delta": observed_delta,
        "ci_lower": deltas[lower_idx],
        "ci_upper": deltas[min(upper_idx, n_resamples - 1)],
        "confidence": confidence,
        "n_resamples": n_resamples,
        "n_items": n,
        "ci_excludes_zero": deltas[lower_idx] > 0 or deltas[min(upper_idx, n_resamples - 1)] < 0,
        "bootstrap_mean": sum(deltas) / len(deltas),
        "bootstrap_std": math.sqrt(sum((d - sum(deltas)/len(deltas))**2 for d in deltas) / (len(deltas) - 1)),
    }


def paired_permutation_test(
    results_a: list[ItemResult],
    results_b: list[ItemResult],
    metric_fn: callable,
    n_permutations: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired permutation test for metric difference.

    Under H0, the labels (which model produced which result) are exchangeable
    within each item pair. Randomly swaps A/B labels per item and recomputes.
    """
    import random
    rng = random.Random(seed)

    items_a = {r.item_id: r for r in results_a}
    items_b = {r.item_id: r for r in results_b}
    common_ids = sorted(set(items_a.keys()) & set(items_b.keys()))

    if len(common_ids) < 2:
        return {"error": "Too few common items"}

    n = len(common_ids)
    observed_a = metric_fn([items_a[i] for i in common_ids])
    observed_b = metric_fn([items_b[i] for i in common_ids])
    observed_delta = observed_a - observed_b

    count_extreme = 0
    for _ in range(n_permutations):
        # Randomly swap A/B for each item
        perm_a = []
        perm_b = []
        for item_id in common_ids:
            if rng.random() < 0.5:
                perm_a.append(items_a[item_id])
                perm_b.append(items_b[item_id])
            else:
                perm_a.append(items_b[item_id])
                perm_b.append(items_a[item_id])
        perm_delta = metric_fn(perm_a) - metric_fn(perm_b)
        if abs(perm_delta) >= abs(observed_delta):
            count_extreme += 1

    p_value = (count_extreme + 1) / (n_permutations + 1)

    return {
        "observed_delta": observed_delta,
        "p_value": p_value,
        "significant": p_value < 0.05,
        "n_permutations": n_permutations,
        "n_items": n,
    }


# ============================================================================
# Floor and ceiling effect detection
# ============================================================================

def detect_floor_ceiling(
    scores: list[float],
    chance_level: float = 0.0,
    ceiling_level: float = 100.0,
    floor_threshold: float = 5.0,
    ceiling_threshold: float = 5.0,
) -> dict:
    """Detect floor and ceiling effects in a set of scores."""
    if not scores:
        return {"error": "No scores"}

    n = len(scores)
    at_floor = sum(1 for s in scores if abs(s - chance_level) <= floor_threshold)
    at_ceiling = sum(1 for s in scores if abs(s - ceiling_level) <= ceiling_threshold)

    return {
        "n_scores": n,
        "min": min(scores),
        "max": max(scores),
        "mean": sum(scores) / n,
        "at_floor_count": at_floor,
        "at_floor_fraction": at_floor / n,
        "at_ceiling_count": at_ceiling,
        "at_ceiling_fraction": at_ceiling / n,
        "chance_level": chance_level,
        "ceiling_level": ceiling_level,
        "floor_detected": at_floor / n > 0.5,
        "ceiling_detected": at_ceiling / n > 0.5,
    }


# ============================================================================
# Protocol sensitivity analysis
# ============================================================================

def protocol_sensitivity(
    scores_protocol_a: dict[str, float],
    scores_protocol_b: dict[str, float],
) -> dict:
    """Compare model scores under two different evaluation protocols.

    Returns per-model deltas and rank correlation between protocols.
    """
    common_models = set(scores_protocol_a.keys()) & set(scores_protocol_b.keys())
    if len(common_models) < 2:
        return {"error": "Too few common models"}

    models = sorted(common_models)
    deltas = {m: scores_protocol_a[m] - scores_protocol_b[m] for m in models}
    values_a = [scores_protocol_a[m] for m in models]
    values_b = [scores_protocol_b[m] for m in models]

    rho = spearman_rho(values_a, values_b)
    tau = kendall_tau(values_a, values_b)

    return {
        "n_models": len(models),
        "per_model_deltas": deltas,
        "mean_abs_delta": sum(abs(d) for d in deltas.values()) / len(deltas),
        "max_abs_delta": max(abs(d) for d in deltas.values()),
        "spearman_rho": rho,
        "kendall_tau": tau,
        "rank_order_preserved": rho > 0.9,
    }


# ============================================================================
# Export utilities
# ============================================================================

def to_json(obj: Any) -> str:
    """Convert result to JSON string."""
    if hasattr(obj, '__dataclass_fields__'):
        return json.dumps(obj.__dict__, indent=2, default=str)
    return json.dumps(obj, indent=2, default=str)


def to_markdown_table(rows: list[dict], columns: list[str]) -> str:
    """Convert list of dicts to Markdown table."""
    if not rows:
        return "(no data)"
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join(["---"] * len(columns)) + "|"
    body = []
    for row in rows:
        cells = [str(row.get(c, "")) for c in columns]
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator] + body)
