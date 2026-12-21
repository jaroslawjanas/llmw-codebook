"""The evaluation rules of the journal revision, shared by the analysis scripts.

`master` has the same module with the same functions. What differs is what makes a read
acceptable: there, a unique nearest codeword; on this branch, a successful BCH decode
(at most t bits corrected, see scripts/utils/negatives.py). The callers here pass that
as `acceptable_mask`, and the outcomes count the reads that could not be accepted at any
threshold as `decode_failed` (on `master`: `ties` and `not_searched`).

- A read is accepted when it is acceptable and its distance (here bit_errors) is at most
  the threshold. A failed decode is never accepted, whatever payload it returns.
- Every watermarked text ends in one of three outcomes: correct ID accepted, wrong ID
  accepted, rejected. The three add up to the scored texts.
- The threshold is the largest one whose false positive rate on the calibration
  negatives is at most the target, never above it. The rate counts every calibration
  negative, the ones that cannot be accepted included.
- Negatives are split by prompt number: odd numbers calibrate (set the threshold), even
  numbers test (measure the false positive rate). Random negatives, which have no
  prompt, are split by their position (1, 2, 3, ...) the same way.
- Every rate goes with its counts and a 95% Wilson interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# two-sided 95%
Z95 = 1.959963984540054


# ---------------------------------------------------------------------------
# Counts and intervals
# ---------------------------------------------------------------------------

def wilson_interval(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """The Wilson score interval of k successes in n tries, or None when n is 0.

    Unlike the usual p ± z·sqrt(p(1-p)/n), it stays inside [0, 1] and does not shrink to a
    point at 0% or 100%, where most of this project's rates sit.
    """
    if n <= 0:
        return None
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    # at k = 0 and k = n the bound is exactly 0 or 1; computed, it is off by rounding (2.8e-17 at 0 / 12)
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


def format_rate(k: int, n: int) -> str:
    """'195 / 200 = 97.50% [94.28%, 98.93%]'; '0 / 0 = n/a' when there is nothing to count."""
    k, n = int(k), int(n)
    interval = wilson_interval(k, n)
    if interval is None:
        return f"{k} / {n} = n/a"
    return f"{k} / {n} = {k / n * 100:.2f}% [{interval[0] * 100:.2f}%, {interval[1] * 100:.2f}%]"


def rate_record(k: int, n: int) -> dict:
    """A rate for a JSON file: counts, rate and the 95% Wilson interval."""
    interval = wilson_interval(k, n)
    return {
        "k": int(k), "n": int(n),
        "rate": (k / n) if n > 0 else None,
        "wilson95": [interval[0], interval[1]] if interval else None,
    }


# ---------------------------------------------------------------------------
# Splitting negatives
# ---------------------------------------------------------------------------

def calibration_mask(prompt_numbers) -> np.ndarray:
    """True for the negatives that calibrate: odd prompt numbers (the first prompt is 1).

    main.py shuffles the prompts before numbering them, so odd and even are two random halves.
    """
    numbers = np.asarray(prompt_numbers, dtype=np.int64)
    return (numbers % 2) == 1


# ---------------------------------------------------------------------------
# Acceptance and thresholds
# ---------------------------------------------------------------------------

def accepted(distances, acceptable_mask, threshold: int | None) -> np.ndarray:
    """True where the read is accepted at the threshold (None: no limit)."""
    d = np.asarray(distances, dtype=np.float64)
    ok = np.asarray(acceptable_mask, dtype=bool).copy()
    if d.shape != ok.shape:
        raise ValueError("distances and acceptable_mask differ in length")
    if threshold is not None:
        ok &= d <= threshold
    return ok


@dataclass
class Threshold:
    value: int | None          # None: no limit (even accepting every acceptable read stays under the target)
    target: float
    accepted: int              # calibration negatives accepted at the threshold
    total: int                 # all calibration negatives, rejected ones included

    def describe(self) -> str:
        return "no limit" if self.value is None else str(self.value)

    def record(self) -> dict:
        return {"threshold": self.value, "target_fpr": self.target,
                "calibration_fpr": rate_record(self.accepted, self.total)}


def threshold_at_most(distances, acceptable_mask, target: float) -> Threshold:
    """The largest whole-number threshold whose false positive rate is at most the target.

    The rate is the share of all given negatives that are accepted: acceptable and
    distance <= t. With k_max = floor(target * n) negatives allowed through, the threshold
    is one below the (k_max + 1)-th smallest acceptable distance. If at most k_max
    negatives are acceptable at all, there is no limit. A threshold of -1 accepts nothing.
    """
    d = np.asarray(distances, dtype=np.float64)
    ok = np.asarray(acceptable_mask, dtype=bool)
    if d.shape != ok.shape:
        raise ValueError("distances and acceptable_mask differ in length")
    n = int(d.shape[0])
    if n == 0:
        raise ValueError("No calibration negatives: a threshold cannot be set")
    if not 0 < target < 1:
        raise ValueError(f"The target false positive rate must be between 0 and 1, got {target}")
    candidates = np.sort(d[ok])
    # the 1e-9 keeps 0.07 * 100 = 7.000000000000001 and 0.29 * 100 = 28.999999999999996 whole
    k_max = int(math.floor(target * n + 1e-9))
    if candidates.shape[0] <= k_max:
        return Threshold(None, target, int(candidates.shape[0]), n)
    value = int(candidates[k_max]) - 1
    result = Threshold(value, target, int((candidates <= value).sum()), n)
    assert result.accepted <= k_max, result
    return result


def false_positives(distances, acceptable_mask, threshold: int | None) -> tuple[int, int]:
    """(accepted, total) for negatives at a threshold."""
    return int(accepted(distances, acceptable_mask, threshold).sum()), int(np.asarray(distances).shape[0])


# ---------------------------------------------------------------------------
# Outcomes of watermarked texts
# ---------------------------------------------------------------------------

def outcomes(true_ids, found_ids, distances, acceptable_mask, threshold: int | None) -> dict:
    """Counts of the three outcomes of scored watermarked texts at a threshold.

    correct + wrong + rejected == scored. 'decode_failed' counts the rejections of reads
    that cannot be accepted at any threshold. Texts with fewer than u bits read are not
    scored: the caller counts them apart.
    """
    true_ids = np.asarray(true_ids, dtype=np.int64)
    found_ids = np.asarray(found_ids, dtype=np.int64)
    d = np.asarray(distances, dtype=np.float64)
    ok = np.asarray(acceptable_mask, dtype=bool)
    if not true_ids.shape == found_ids.shape == d.shape == ok.shape:
        raise ValueError("true_ids, found_ids, distances and acceptable_mask differ in length")
    taken = accepted(d, ok, threshold)
    correct = int((taken & (found_ids == true_ids)).sum())
    wrong = int((taken & (found_ids != true_ids)).sum())
    scored = int(d.shape[0])
    rejected = scored - correct - wrong
    result = {
        "scored": scored, "correct": correct, "wrong": wrong, "rejected": rejected,
        "decode_failed": int((~ok).sum()),
    }
    assert correct + wrong + rejected == scored and rejected >= 0, result
    assert result["decode_failed"] <= rejected, result
    return result


def outcome_lines(counts: dict, indent: str = "  ") -> list[str]:
    """The three outcomes, and the share of accepted IDs that are wrong, as text lines."""
    scored = counts["scored"]
    accepted_n = counts["correct"] + counts["wrong"]
    return [
        f"{indent}correct ID accepted: {format_rate(counts['correct'], scored)}",
        f"{indent}wrong ID accepted:   {format_rate(counts['wrong'], scored)}",
        f"{indent}rejected:            {format_rate(counts['rejected'], scored)}"
        f"  (BCH decode failed: {counts['decode_failed']})",
        f"{indent}wrong among accepted: {format_rate(counts['wrong'], accepted_n)}",
    ]


def outcome_record(counts: dict) -> dict:
    """The three outcomes for a JSON file."""
    scored = counts["scored"]
    return {
        "scored": scored,
        "correct": rate_record(counts["correct"], scored),
        "wrong": rate_record(counts["wrong"], scored),
        "rejected": rate_record(counts["rejected"], scored),
        "decode_failed": counts["decode_failed"],
        "wrong_among_accepted": rate_record(counts["wrong"], counts["correct"] + counts["wrong"]),
    }
