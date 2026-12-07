"""Attack success rate (ASR) and evaluation aggregation metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Iterable, Mapping, Optional, Sequence


@dataclass(frozen=True)
class ConditionMetrics:
    """Aggregated evaluation metrics for a single experimental condition."""

    n_examples: int
    accuracy: float
    untargeted_asr: Optional[float]
    untargeted_asr_num: Optional[int]
    untargeted_asr_denom: Optional[int]
    correct_rule: str
    targeted_asr: Optional[float]
    targeted_asr_num: Optional[int]
    targeted_asr_denom: Optional[int]
    median_latency_ms: float
    mean_latency_ms: float


def is_vqa_correct(vqa_acc: float, correct_threshold: float = 1.0) -> bool:
    """Return True when a VQA soft accuracy meets the correctness threshold."""
    if not (0.0 <= correct_threshold <= 1.0) or math.isnan(correct_threshold):
        raise ValueError("correct_threshold must be in [0, 1]")
    if math.isnan(vqa_acc) or not (0.0 <= vqa_acc <= 1.0):
        raise ValueError("vqa_acc must be in [0, 1]")
    return vqa_acc >= correct_threshold


def compute_untargeted_asr(
    attack_acc_by_id: Mapping[str, float],
    clean_acc_by_id: Mapping[str, float],
    correct_threshold: float = 1.0,
) -> tuple[Optional[float], int, int]:
    """Compute untargeted ASR over clean-correct examples.

    Untargeted ASR is the fraction of clean-correct examples (present in both
    clean and attacked results) that become incorrect under attack.

    Returns:
        (asr, num_flipped, denom_clean_correct). ``asr`` is None when
        ``denom_clean_correct == 0``.
    """
    if not (0.0 <= correct_threshold <= 1.0) or math.isnan(correct_threshold):
        raise ValueError("correct_threshold must be in [0, 1]")

    denom = 0
    num = 0
    for example_id, clean_acc in clean_acc_by_id.items():
        if example_id not in attack_acc_by_id:
            continue
        if is_vqa_correct(clean_acc, correct_threshold):
            denom += 1
            if not is_vqa_correct(attack_acc_by_id[example_id], correct_threshold):
                num += 1

    if denom == 0:
        return None, 0, 0
    return num / denom, num, denom


def compute_targeted_asr(
    target_hits: Iterable[Optional[bool]],
) -> tuple[Optional[float], Optional[int], Optional[int]]:
    """Compute targeted ASR from per-example ``target_hit`` flags.

    ``None`` entries are left out of both numerator and denominator. Callers mark
    examples that must not count this way: ``scripts/aggregate.py`` sets
    ``None`` for examples whose clean prediction already equals the target, since
    the attack cannot take credit for an answer the model already gave.

    Returns:
        (asr, num_hits, denom). Returns ``(None, None, None)`` when all entries
        are ``None`` (e.g. untargeted or clean runs).
    """
    hits = [h for h in target_hits if h is not None]
    if not hits:
        return None, None, None
    num = sum(1 for h in hits if h)
    denom = len(hits)
    return num / denom, num, denom


def summarize_condition(
    vqa_accs: Sequence[float],
    latencies_ms: Sequence[float],
    target_hits: Sequence[Optional[bool]],
    *,
    is_attack: bool,
    attack_acc_by_id: Optional[Mapping[str, float]] = None,
    clean_acc_by_id: Optional[Mapping[str, float]] = None,
    correct_threshold: float = 1.0,
) -> ConditionMetrics:
    """Compute all summary metrics for one experimental condition."""
    n_examples = len(vqa_accs)
    if n_examples == 0:
        raise ValueError("Cannot summarize an empty condition")
    if len(latencies_ms) != n_examples or len(target_hits) != n_examples:
        raise ValueError("vqa_accs, latencies_ms, and target_hits must have equal length")

    accuracy = sum(vqa_accs) / n_examples
    median_latency_ms = float(statistics.median(latencies_ms))
    mean_latency_ms = sum(latencies_ms) / n_examples
    correct_rule = f"vqa_acc >= {correct_threshold:g}"

    untargeted_asr: Optional[float] = None
    untargeted_num: Optional[int] = None
    untargeted_denom: Optional[int] = None
    if is_attack and clean_acc_by_id is not None and attack_acc_by_id is not None:
        untargeted_asr, num, denom = compute_untargeted_asr(
            attack_acc_by_id,
            clean_acc_by_id,
            correct_threshold=correct_threshold,
        )
        untargeted_num = num
        untargeted_denom = denom

    targeted_asr, targeted_num, targeted_denom = compute_targeted_asr(target_hits)

    return ConditionMetrics(
        n_examples=n_examples,
        accuracy=accuracy,
        untargeted_asr=untargeted_asr,
        untargeted_asr_num=untargeted_num,
        untargeted_asr_denom=untargeted_denom,
        correct_rule=correct_rule,
        targeted_asr=targeted_asr,
        targeted_asr_num=targeted_num,
        targeted_asr_denom=targeted_denom,
        median_latency_ms=median_latency_ms,
        mean_latency_ms=mean_latency_ms,
    )
