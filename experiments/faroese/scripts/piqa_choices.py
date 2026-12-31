"""PIQA split-specific choice validation and score selection (no ML dependencies)."""

from math import isfinite


def choice_count(task: str) -> int:
    if task == "piqa_parallel":
        return 4
    if task == "piqa_nonparallel":
        return 2
    raise ValueError(f"Unknown PIQA task: {task}")


def validate_choices(item: dict, expected: int) -> list[str]:
    if expected not in (2, 4):
        raise ValueError("PIQA expects two or four choices")
    keys = {f"solution{i}" for i in range(expected)}
    actual = {k for k in item if k.startswith("solution") and k[8:].isdigit()}
    if actual != keys:
        raise ValueError(f"Expected {expected} PIQA choices, found {sorted(actual)}")
    choices = [item[f"solution{i}"] for i in range(expected)]
    if not all(isinstance(s, str) and s.strip() for s in choices):
        raise ValueError("PIQA choices must be nonempty strings")
    label = item.get("label")
    if type(label) is not int or not 0 <= label < expected:
        raise ValueError(f"PIQA label {label!r} is outside 0..{expected - 1}")
    return choices


def winner(scores: list[float]) -> int:
    """Preserve the historical binary tie-break: the last tied choice wins."""
    if len(scores) not in (2, 4) or not all(isfinite(s) for s in scores):
        raise ValueError("Expected two or four finite PIQA scores")
    return max(range(len(scores)), key=lambda i: (scores[i], i))


def valid_parallel_result(data: dict) -> bool:
    """Reject archived two-choice runs even when their labels happen to be 0/1."""
    predictions = data.get("predictions", [])
    return (
        data.get("evaluation_valid") is not False
        and data.get("num_choices") == 4
        and bool(predictions)
        and all(
            isinstance(p.get("choice_logliks"), list)
            and len(p["choice_logliks"]) == 4
            and all(isinstance(s, (int, float)) and isfinite(s) for s in p["choice_logliks"])
            and type(p.get("reference")) is int and 0 <= p["reference"] < 4
            and type(p.get("prediction")) is int and 0 <= p["prediction"] < 4
            for p in predictions
        )
    )
