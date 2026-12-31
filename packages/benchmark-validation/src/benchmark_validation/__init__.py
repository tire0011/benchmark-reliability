"""Benchmark validation tool for language model evaluation.

Implements corrected FineTasks meta-measures (arXiv:2610.19185) and
paired statistical comparisons for item-level evaluation results.

Language-independent: works with any classification/generation task.

FineTasks reference equations (from arXiv:2610.19185):
  Eq. 12  Monotonicity:       Mono(e) = (1/|F|) * sum_f rho[(p_{f,t}), (s_{f,t})]
  Eq. 13  Non-randomness:     NonRand(e) = (max_f s_{f,T_f} - b_e) / sigma_hat_e
  Eq. 14  Noise (checkpoint): sigma_hat_e = (1/|F|) * sum_f sd(s_{f,T_f-K+1}, ..., s_{f,T_f}), K=5
  Eq. 15  Ranking consistency: RankCons(e) = sum_k sum_i tau(pi_{k,i}, pi_{k,i+1}) / (N * (m_k - 1))

IMPORTANT DISTINCTION — two different sources of variance:
  * Checkpoint noise (Eq. 14): variance of a SINGLE model's scores across its
    late-training checkpoints. Measures evaluation instability during training.
    This is what FineTasks Eq. 14 computes and what NonRand (Eq. 13) divides by.
  * Training-seed variance: variance across INDEPENDENT training runs with
    different random seeds. Requires multiple training runs per configuration.
    This is NOT computed by any FineTasks equation and CANNOT be estimated
    from single-seed experiments. The original FineTasks SNR (signal-to-noise
    ratio) uses training-seed variance, which is why we do NOT implement SNR.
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
    """Compute average ranks (1-based), handling ties correctly.

    Tied values receive the average of the ranks they span.
    Equivalent to scipy.stats.rankdata with method='average'.
    """
    n = len(vals)
    sorted_idx = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and vals[sorted_idx[j]] == vals[sorted_idx[i]]:
            j += 1
        # Average rank (1-based): ranks i+1 through j get avg (i+1+j)/2
        avg_rank = (i + 1 + j) / 2.0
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
    if len(y) != n:
        raise ValueError(f"x and y must have same length: {n} vs {len(y)}")
    rx = rank_values(x)
    ry = rank_values(y)

    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n

    cov = sum((a - mean_rx) * (b - mean_ry) for a, b in zip(rx, ry))
    var_x = sum((a - mean_rx) ** 2 for a in rx)
    var_y = sum((b - mean_ry) ** 2 for b in ry)

    denominator = math.sqrt(var_x * var_y)
    if denominator == 0:
        return 0.0
    return cov / denominator


def kendall_tau_a(x: list[float], y: list[float]) -> float:
    """Kendall's tau-a (no tie correction).

    tau-a = (concordant - discordant) / (n * (n-1) / 2)

    Does NOT correct for ties. When ties are present, tau-a underestimates
    the correlation magnitude. Use kendall_tau_b when ties are possible.
    Equivalent to scipy.stats.kendalltau(variant='a').
    """
    n = len(x)
    if n < 2:
        return 0.0
    if len(y) != n:
        raise ValueError(f"x and y must have same length: {n} vs {len(y)}")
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


def kendall_tau_b(x: list[float], y: list[float]) -> float:
    """Kendall's tau-b (with tie correction).

    tau-b = (concordant - discordant) / sqrt((n0 - n1) * (n0 - n2))
    where:
      n0 = n * (n-1) / 2  (total pairs)
      n1 = sum over ties in x of t * (t-1) / 2
      n2 = sum over ties in y of t * (t-1) / 2

    Corrects for ties in either variable. This is the recommended variant
    when working with accuracy scores or other discrete metrics where ties
    are common. Equivalent to scipy.stats.kendalltau(variant='b') (default).

    The FineTasks paper (arXiv:2610.19185, Eq. 15) uses "Kendall's tau"
    without specifying the variant. FineWeb2 (Penedo et al., 2025, App. A.5.1),
    which the paper follows, uses scipy's default (tau-b). We therefore use
    tau-b as the default for ranking consistency.
    """
    n = len(x)
    if n < 2:
        return 0.0
    if len(y) != n:
        raise ValueError(f"x and y must have same length: {n} vs {len(y)}")

    concordant = 0
    discordant = 0
    ties_x = 0  # pairs tied only in x
    ties_y = 0  # pairs tied only in y
    ties_both = 0  # pairs tied in both

    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                ties_both += 1
            elif dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1

    n0 = n * (n - 1) / 2
    n1 = ties_x + ties_both  # pairs tied in x
    n2 = ties_y + ties_both  # pairs tied in y

    denominator = math.sqrt((n0 - n1) * (n0 - n2))
    if denominator == 0:
        return 0.0
    return (concordant - discordant) / denominator


def kendall_tau(x: list[float], y: list[float], variant: str = 'b') -> float:
    """Kendall's tau correlation.

    Args:
        x, y: Paired observations.
        variant: 'a' for tau-a (no tie correction), 'b' for tau-b (tie-corrected).
                 Default is 'b' (recommended for discrete/accuracy scores).

    Returns:
        Kendall's tau correlation coefficient in [-1, 1].
    """
    if variant == 'a':
        return kendall_tau_a(x, y)
    elif variant == 'b':
        return kendall_tau_b(x, y)
    else:
        raise ValueError(f"Unknown variant: {variant}. Use 'a' or 'b'.")


# ============================================================================
# Input validation
# ============================================================================

class ValidationError(ValueError):
    """Raised when input data fails validation."""
    pass


def validate_item_results(
    results: list[ItemResult],
    name: str = "results",
    allow_duplicates: bool = False,
) -> None:
    """Validate a list of ItemResult objects.

    Raises:
        ValidationError: If duplicate item IDs are found (when not allowed),
                         if item IDs are empty, or if the list is empty.
    """
    if not results:
        raise ValidationError(f"{name}: empty result list")

    seen = {}
    duplicates = []
    for r in results:
        if not r.item_id:
            raise ValidationError(f"{name}: empty item_id found")
        if r.item_id in seen:
            duplicates.append(r.item_id)
        seen[r.item_id] = seen.get(r.item_id, 0) + 1

    if duplicates and not allow_duplicates:
        # Show first few duplicates
        dup_sample = list(set(duplicates))[:5]
        raise ValidationError(
            f"{name}: duplicate item_ids found: {dup_sample}"
            f" ({len(duplicates)} total duplicate entries)"
        )


def validate_paired_results(
    results_a: list[ItemResult],
    results_b: list[ItemResult],
    name_a: str = "A",
    name_b: str = "B",
    require_all_paired: bool = True,
) -> set[str]:
    """Validate that two result lists can be paired.

    Args:
        results_a, results_b: Item-level results from two models.
        name_a, name_b: Names for error messages.
        require_all_paired: If True, raise if any items are unpaired.
                           If False, return the common item IDs.

    Returns:
        Set of common item IDs.

    Raises:
        ValidationError: If validation fails.
    """
    validate_item_results(results_a, name_a)
    validate_item_results(results_b, name_b)

    ids_a = {r.item_id for r in results_a}
    ids_b = {r.item_id for r in results_b}

    common = ids_a & ids_b
    only_a = ids_a - ids_b
    only_b = ids_b - ids_a

    if not common:
        raise ValidationError(
            f"No common items between {name_a} ({len(ids_a)} items) "
            f"and {name_b} ({len(ids_b)} items). "
            f"Ensure both models were evaluated on the same dataset split."
        )

    if require_all_paired and (only_a or only_b):
        msg_parts = []
        if only_a:
            msg_parts.append(f"{name_a} has {len(only_a)} items not in {name_b}: {sorted(only_a)[:5]}")
        if only_b:
            msg_parts.append(f"{name_b} has {len(only_b)} items not in {name_a}: {sorted(only_b)[:5]}")
        raise ValidationError(
            "Unpaired observations detected. " + "; ".join(msg_parts) +
            ". Use require_all_paired=False to proceed with common items only."
        )

    return common


def validate_same_dataset(
    meta_a: dict,
    meta_b: dict,
    name_a: str = "A",
    name_b: str = "B",
) -> None:
    """Validate that two result files are from compatible evaluations.

    Checks that dataset name and revision match. Raises ValidationError if not.

    Args:
        meta_a, meta_b: Metadata dicts from result files (must contain
                       'dataset' and optionally 'dataset_revision').
    """
    ds_a = meta_a.get('dataset')
    ds_b = meta_b.get('dataset')
    if ds_a != ds_b:
        raise ValidationError(
            f"Dataset mismatch: {name_a} used '{ds_a}' but {name_b} used '{ds_b}'. "
            f"Paired comparison requires the same dataset."
        )

    rev_a = meta_a.get('dataset_revision')
    rev_b = meta_b.get('dataset_revision')
    if rev_a and rev_b and rev_a != rev_b:
        raise ValidationError(
            f"Dataset revision mismatch for '{ds_a}': "
            f"{name_a} used '{rev_a}' but {name_b} used '{rev_b}'. "
            f"Results may not be comparable across revisions."
        )


# ============================================================================
# FineTasks meta-measures (arXiv:2610.19185, Eq. 12-15)
# ============================================================================

@dataclass
class CheckpointScore:
    """Score for one model at one checkpoint.

    Attributes:
        model: Model identifier.
        checkpoint: Checkpoint identifier (e.g., 'iter_0002000').
        step: Training step or token count. Used for:
              - Monotonicity (Eq. 12): x-axis for Spearman correlation
              - Ranking consistency (Eq. 15): aligning models by token budget
              - Noise (Eq. 14): selecting the last K checkpoints
        score: Evaluation score at this checkpoint.
    """
    model: str
    checkpoint: str
    step: int  # training step or token count
    score: float


@dataclass
class MetaMeasureResult:
    """Result of FineTasks meta-measure computation."""
    benchmark: str
    monotonicity: Optional[float] = None  # Eq. 12
    non_randomness: Optional[float] = None  # Eq. 13
    ranking_consistency: Optional[float] = None  # Eq. 15
    noise: Optional[float] = None  # Eq. 14 (checkpoint noise, NOT training-seed variance)
    n_models: int = 0
    n_checkpoints: int = 0
    details: dict = field(default_factory=dict)


def compute_monotonicity(scores: list[CheckpointScore]) -> tuple[Optional[float], dict]:
    """Compute FineTasks monotonicity (Eq. 12).

    Mono(e) = (1/|F|) * sum_{f in F} rho[(p_{f,t})_{t=1}^{T_f}, (s_{f,t})_{t=1}^{T_f}]

    For each model f, Spearman rho between training progress p and score s
    across checkpoints t, averaged across models.

    Verified against arXiv:2610.19185 Eq. 12.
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
    """Compute FineTasks checkpoint noise estimate (Eq. 14).

    sigma_hat_e = (1/|F|) * sum_{f in F} sd(s_{f,T_f-K+1}, ..., s_{f,T_f})

    Average over models of the SAMPLE standard deviation over the last K
    checkpoints (K=5 in the paper).

    *** THIS IS CHECKPOINT NOISE, NOT TRAINING-SEED VARIANCE. ***

    Checkpoint noise measures how much a single model's evaluation scores
    fluctuate across its late-training checkpoints. It captures evaluation
    instability, not run-to-run variability.

    Training-seed variance (which the original FineTasks SNR uses) requires
    multiple independent training runs with different random seeds. It CANNOT
    be estimated from single-seed experiments. Do not interpret this value
    as training-seed variance.

    Verified against arXiv:2610.19185 Eq. 14.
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
        # Sample standard deviation (n-1 denominator), matching Eq. 14's "sd"
        var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
        model_stds[model] = math.sqrt(var)

    if not model_stds:
        return None, {"per_model_std": model_stds}
    avg_std = sum(model_stds.values()) / len(model_stds)
    return avg_std, {
        "per_model_std": model_stds,
        "k": k,
        "note": "Checkpoint noise (Eq. 14), NOT training-seed variance",
    }


def compute_non_randomness(
    scores: list[CheckpointScore],
    chance_baseline: float = 0.0,
    k: int = 5,
) -> tuple[Optional[float], dict]:
    """Compute FineTasks non-randomness (Eq. 13).

    NonRand(e) = (max_{f in F} s_{f,T_f} - b_e) / sigma_hat_e

    (Best final score across models - chance baseline) / checkpoint noise.
    The noise term is from Eq. 14 (checkpoint noise, NOT training-seed variance).

    Verified against arXiv:2610.19185 Eq. 13.
    """
    by_model: dict[str, list[CheckpointScore]] = {}
    for s in scores:
        by_model.setdefault(s.model, []).append(s)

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
        "noise_type": "checkpoint_noise (Eq. 14), not training-seed variance",
        **noise_details,
    }


def _align_steps_by_token_budget(
    scores: list[CheckpointScore],
) -> tuple[list[dict], dict]:
    """Align evaluation steps across models by token budget and create windows.

    Implements the windowing procedure from arXiv:2610.19185 (text before Eq. 15):
    "Since models may differ in their token budgets, we align them by the number
    of training tokens, and split training into consecutive windows at half of
    the smallest budget and at the end of the training of each model. A window
    is used only if at least two models are still training in it. Following
    FineWeb2, we ignore the first window."

    The key insight: models are aligned by TRAINING STEP (token count), not by
    checkpoint name. At each aligned step, we collect scores from all models
    that have a checkpoint at that step. This allows comparing rankings across
    models even when they use different checkpoint naming schemes.

    Returns:
        Tuple of (windows, info) where:
        - windows: List of dicts, each with:
            'start', 'end': step range of the window
            'steps': sorted list of aligned steps in the window
            'step_scores': dict mapping step -> {model: score}
            'models': set of models with checkpoints in this window
        - info: Dict with debugging information.
    """
    # Group scores by model
    by_model: dict[str, list[CheckpointScore]] = {}
    for s in scores:
        by_model.setdefault(s.model, []).append(s)

    if len(by_model) < 2:
        return [], {"error": "Need at least 2 models for ranking consistency"}

    # Build step -> {model: score} mapping across ALL models
    # This aligns models by training step (token count)
    step_scores: dict[int, dict[str, float]] = {}
    for s in scores:
        if s.step not in step_scores:
            step_scores[s.step] = {}
        step_scores[s.step][s.model] = s.score

    # Find each model's token budget (max step)
    budgets = {}
    for model, model_scores in by_model.items():
        budgets[model] = max(s.step for s in model_scores)

    min_budget = min(budgets.values())
    max_budget = max(budgets.values())

    # Define window boundaries per the paper:
    # - First window ends at half of the smallest budget
    # - Subsequent windows end at each model's training end
    half_min = min_budget // 2
    window_ends = sorted(set([half_min] + list(budgets.values())))

    # All unique steps, sorted
    all_steps = sorted(step_scores.keys())

    # Build windows
    windows = []
    prev_end = 0
    for window_end in window_ends:
        if window_end <= prev_end:
            continue

        # Collect steps in this window
        window_steps = [s for s in all_steps if prev_end < s <= window_end]
        if not window_steps:
            prev_end = window_end
            continue

        # Collect models present in this window
        models_in_window = set()
        for step in window_steps:
            models_in_window.update(step_scores[step].keys())

        # Only use window if at least 2 models are still training in it
        if len(models_in_window) >= 2:
            windows.append({
                'start': prev_end,
                'end': window_end,
                'steps': window_steps,
                'step_scores': {s: step_scores[s] for s in window_steps},
                'models': models_in_window,
            })

        prev_end = window_end

    info = {
        'budgets': budgets,
        'min_budget': min_budget,
        'max_budget': max_budget,
        'half_min_budget': half_min,
        'window_ends': window_ends,
        'n_windows': len(windows),
        'all_steps': all_steps,
    }
    return windows, info


def compute_ranking_consistency(
    scores: list[CheckpointScore],
    skip_first_window: bool = True,
    tau_variant: str = 'b',
) -> tuple[Optional[float], dict]:
    """Compute FineTasks ranking consistency (Eq. 15).

    RankCons(e) = sum_{k=1}^{N} sum_{i=1}^{m_k-1} tau(pi_{k,i}, pi_{k,i+1}) / (N * (m_k - 1))

    Procedure (from the paper text preceding Eq. 15):
    1. Align models by number of training tokens (step).
    2. Split training into consecutive windows: first window ends at half of
       the smallest token budget; subsequent windows end at each model's
       training end.
    3. Use a window only if at least two models are still training in it.
    4. Ignore the first window (rankings are very inconsistent early in training).
    5. Within each window, compute Kendall's tau between ADJACENT step
       rankings pi_{k,i} and pi_{k,i+1}. At each step, the ranking includes
       only models that have a checkpoint at that step.
    6. Average tau values within each window, then average over the N windows.

    Args:
        scores: List of CheckpointScore objects.
        skip_first_window: If True (default, following FineWeb2), ignore the
                          first window where rankings are very inconsistent.
        tau_variant: 'a' or 'b' for Kendall's tau variant. Default 'b'
                    (tie-corrected, scipy default, used by FineWeb2).

    Verified against arXiv:2610.19185 Eq. 15 and accompanying text.
    """
    windows, info = _align_steps_by_token_budget(scores)

    if not windows:
        return None, info

    # Optionally skip the first window
    if skip_first_window and len(windows) > 1:
        windows = windows[1:]
        info['skipped_first_window'] = True
    elif skip_first_window:
        info['skipped_first_window'] = False
        info['note'] = 'Only one window; cannot skip first'

    if not windows:
        return None, info

    # Compute tau between adjacent steps within each window
    window_taus = []
    window_details = []
    for w_idx, window in enumerate(windows):
        steps = window['steps']
        step_scores = window['step_scores']

        if len(steps) < 2:
            continue

        taus_in_window = []
        pairs_in_window = []
        for i in range(len(steps) - 1):
            step_a = steps[i]
            step_b = steps[i + 1]

            # Models present at BOTH steps (needed for paired comparison)
            models_a = set(step_scores[step_a].keys())
            models_b = set(step_scores[step_b].keys())
            common_models = sorted(models_a & models_b)

            if len(common_models) < 2:
                continue

            vec_a = [step_scores[step_a][m] for m in common_models]
            vec_b = [step_scores[step_b][m] for m in common_models]
            tau = kendall_tau(vec_a, vec_b, variant=tau_variant)
            taus_in_window.append(tau)
            pairs_in_window.append({
                'from_step': step_a,
                'to_step': step_b,
                'n_models': len(common_models),
                'tau': tau,
            })

        if taus_in_window:
            window_avg = sum(taus_in_window) / len(taus_in_window)
            window_taus.append(window_avg)
            window_details.append({
                'window_index': w_idx,
                'start': window['start'],
                'end': window['end'],
                'n_steps': len(steps),
                'n_pairs': len(taus_in_window),
                'avg_tau': window_avg,
                'pairs': pairs_in_window,
            })

    if not window_taus:
        return None, {**info, 'window_details': window_details}

    # Average over windows (Eq. 15: sum over k, normalized by N)
    rankcons = sum(window_taus) / len(window_taus)
    return rankcons, {
        **info,
        'tau_variant': tau_variant,
        'n_windows_used': len(window_taus),
        'window_details': window_details,
    }


def compute_all_meta_measures(
    scores: list[CheckpointScore],
    benchmark: str,
    chance_baseline: float = 0.0,
    k: int = 5,
    skip_first_window: bool = True,
    tau_variant: str = 'b',
) -> MetaMeasureResult:
    """Compute all FineTasks meta-measures (Eq. 12-15).

    Note: The original FineTasks paper defines 4 meta-measures including
    SNR (signal-to-noise ratio). We implement 3 of the 4 (monotonicity,
    non-randomness, ranking consistency) plus the noise estimate (Eq. 14)
    that non-randomness depends on. We do NOT implement SNR because it
    requires training-seed variance (multiple independent training runs),
    which is unavailable from single-seed experiments.
    """
    mono, mono_details = compute_monotonicity(scores)
    nonrand, nonrand_details = compute_non_randomness(scores, chance_baseline, k)
    rankcons, rankcons_details = compute_ranking_consistency(
        scores, skip_first_window, tau_variant
    )
    noise, noise_details = compute_noise(scores, k)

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
            "noise": noise_details,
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
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions and references must have same length: "
            f"{len(predictions)} vs {len(references)}"
        )
    tp = sum(1 for p, r in zip(predictions, references) if p and r)
    tn = sum(1 for p, r in zip(predictions, references) if not p and not r)
    fp = sum(1 for p, r in zip(predictions, references) if p and not r)
    fn = sum(1 for p, r in zip(predictions, references) if not p and r)
    return tp, tn, fp, fn


def mcnemar_test(
    results_a: list[ItemResult],
    results_b: list[ItemResult],
    validate: bool = True,
) -> dict:
    """McNemar's test for paired binary predictions.

    Tests whether two models disagree significantly on the same items.
    Uses exact binomial test on discordant pairs.

    Args:
        results_a, results_b: Item-level results from two models.
        validate: If True (default), validate inputs for duplicates and
                 unpaired observations before testing.

    Raises:
        ValidationError: If validate=True and inputs fail validation.
    """
    if validate:
        common_ids = validate_paired_results(results_a, results_b, "model_A", "model_B")
    else:
        items_a = {r.item_id: r for r in results_a}
        items_b = {r.item_id: r for r in results_b}
        common_ids = set(items_a.keys()) & set(items_b.keys())
        if not common_ids:
            return {"error": "No common items"}

    items_a = {r.item_id: r for r in results_a}
    items_b = {r.item_id: r for r in results_b}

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
    k = min(b01, b10)
    n = n_discordant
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
    validate: bool = True,
) -> dict:
    """Paired bootstrap confidence interval for the difference in metrics.

    Resamples items with replacement, computing metric(A) - metric(B)
    on each resample. Returns percentile CI.

    The resampling is PAIRED: the same item indices are used for both
    models in each resample, preserving the paired structure of the data.

    Args:
        results_a, results_b: Item-level results from two models.
        metric_fn: Function computing a metric from a list of ItemResult.
        n_resamples: Number of bootstrap resamples (default 2000).
        confidence: Confidence level (default 0.95).
        seed: Random seed for reproducibility.
        validate: If True (default), validate inputs before testing.

    Raises:
        ValidationError: If validate=True and inputs fail validation.
    """
    import random
    rng = random.Random(seed)

    if validate:
        common_ids = sorted(validate_paired_results(results_a, results_b, "model_A", "model_B"))
    else:
        items_a = {r.item_id: r for r in results_a}
        items_b = {r.item_id: r for r in results_b}
        common_ids = sorted(set(items_a.keys()) & set(items_b.keys()))
        if len(common_ids) < 2:
            return {"error": "Too few common items"}

    items_a = {r.item_id: r for r in results_a}
    items_b = {r.item_id: r for r in results_b}

    if len(common_ids) < 2:
        return {"error": "Too few common items"}

    n = len(common_ids)
    deltas = []

    for _ in range(n_resamples):
        # PAIRED resampling: same indices for both models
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

    observed_a = metric_fn([items_a[i] for i in common_ids])
    observed_b = metric_fn([items_b[i] for i in common_ids])
    observed_delta = observed_a - observed_b

    boot_mean = sum(deltas) / len(deltas)
    boot_std = math.sqrt(sum((d - boot_mean) ** 2 for d in deltas) / (len(deltas) - 1))

    return {
        "observed_delta": observed_delta,
        "ci_lower": deltas[lower_idx],
        "ci_upper": deltas[min(upper_idx, n_resamples - 1)],
        "confidence": confidence,
        "n_resamples": n_resamples,
        "n_items": n,
        "ci_excludes_zero": deltas[lower_idx] > 0 or deltas[min(upper_idx, n_resamples - 1)] < 0,
        "bootstrap_mean": boot_mean,
        "bootstrap_std": boot_std,
        "paired": True,
    }


def paired_permutation_test(
    results_a: list[ItemResult],
    results_b: list[ItemResult],
    metric_fn: callable,
    n_permutations: int = 2000,
    seed: int = 42,
    validate: bool = True,
) -> dict:
    """Paired permutation test for metric difference.

    Under H0, the labels (which model produced which result) are exchangeable
    within each item pair. Randomly swaps A/B labels per item and recomputes.

    Args:
        results_a, results_b: Item-level results from two models.
        metric_fn: Function computing a metric from a list of ItemResult.
        n_permutations: Number of permutations (default 2000).
        seed: Random seed for reproducibility.
        validate: If True (default), validate inputs before testing.

    Raises:
        ValidationError: If validate=True and inputs fail validation.
    """
    import random
    rng = random.Random(seed)

    if validate:
        common_ids = sorted(validate_paired_results(results_a, results_b, "model_A", "model_B"))
    else:
        items_a = {r.item_id: r for r in results_a}
        items_b = {r.item_id: r for r in results_b}
        common_ids = sorted(set(items_a.keys()) & set(items_b.keys()))
        if len(common_ids) < 2:
            return {"error": "Too few common items"}

    items_a = {r.item_id: r for r in results_a}
    items_b = {r.item_id: r for r in results_b}

    if len(common_ids) < 2:
        return {"error": "Too few common items"}

    n = len(common_ids)
    observed_a = metric_fn([items_a[i] for i in common_ids])
    observed_b = metric_fn([items_b[i] for i in common_ids])
    observed_delta = observed_a - observed_b

    count_extreme = 0
    for _ in range(n_permutations):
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
    tau = kendall_tau(values_a, values_b, variant='b')

    return {
        "n_models": len(models),
        "per_model_deltas": deltas,
        "mean_abs_delta": sum(abs(d) for d in deltas.values()) / len(deltas),
        "max_abs_delta": max(abs(d) for d in deltas.values()),
        "spearman_rho": rho,
        "kendall_tau": tau,
        "kendall_tau_variant": "b",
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
