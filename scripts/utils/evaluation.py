"""The evaluation rules of the journal revision, shared by the analysis scripts.

- A read is accepted when it was searched, its nearest ID is unique and its distance is at most
  the threshold. Two IDs equally near (a tie) are a rejection: the search would otherwise hand the
  text to whichever of them it met first.
- Every watermarked text ends in one of three outcomes: correct ID accepted, wrong ID accepted,
  rejected. The three add up to the scored texts.
- The threshold is the largest one whose false positive rate on the calibration negatives is at
  most the target, never above it. Distances are whole numbers, so the rate moves in steps and the
  step nearest the target can lie above it.
- Negatives are split by prompt number: odd numbers calibrate (set the threshold), even numbers
  test (measure the false positive rate). Random negatives, which have no prompt, are split by
  their position the same way.
- Every rate goes with its counts and a 95% Wilson interval.
- Two decoders scored on the same texts are compared text by text: the difference of their rates
  gets a 95% interval from a bootstrap that draws whole prompts. Two Wilson intervals side by side
  would ignore that both rates rise and fall with the same easy and hard prompts.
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
    # exact at the ends: rounding would otherwise leave e.g. 2.8e-17 instead of 0 for 0 / 12
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


def format_rate(k: int, n: int) -> str:
    """'195 / 200 = 97.50% [94.27%, 98.93%]'; '0 / 0 = n/a' when there is nothing to count."""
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


def paired_difference(correct_a, correct_b, prompts, seed: int = 42, draws: int = 10_000) -> dict:
    """How much more often decoder a is right than decoder b on the same texts.

    correct_a and correct_b say, text by text, whether each decoder was right; prompts names the
    prompt of each text. The interval is the middle 95% of the difference over `draws` samples of
    whole prompts (with replacement, as many prompts as there are), so several texts of one prompt
    are drawn together and do not count as independent.
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    _, group = np.unique(np.asarray(prompts).astype(str), return_inverse=True)
    if not a.shape == b.shape == group.shape:
        raise ValueError(f"different numbers of texts: {a.shape[0]}, {b.shape[0]}, {group.shape[0]}")
    texts = int(a.shape[0])
    result = {"only_a": int((a & ~b).sum()), "only_b": int((b & ~a).sum()), "texts": texts,
              "prompts": 0, "difference": None, "interval95": None}
    if texts == 0:
        return result
    groups = int(group.max()) + 1
    gain = np.bincount(group, weights=a.astype(np.float64) - b.astype(np.float64), minlength=groups)
    size = np.bincount(group, minlength=groups).astype(np.float64)
    rng = np.random.default_rng(seed)
    differences = []
    for start in range(0, draws, 500):   # in blocks, to keep the drawn index table small
        drawn = rng.integers(0, groups, size=(min(500, draws - start), groups))
        differences.append(gain[drawn].sum(axis=1) / size[drawn].sum(axis=1))
    low, high = np.percentile(np.concatenate(differences), [2.5, 97.5])
    result.update(prompts=groups, difference=float(gain.sum() / texts), interval95=[float(low), float(high)])
    return result


def format_difference(record: dict) -> str:
    """'+22.62 points [+13.10, +32.14] (19 only the first, 0 only the second, of 84)'."""
    if record["difference"] is None:
        return "n/a (no texts)"
    low, high = record["interval95"]
    return (f"{record['difference'] * 100:+.2f} points [{low * 100:+.2f}, {high * 100:+.2f}] "
            f"({record['only_a']} only the first, {record['only_b']} only the second, of {record['texts']})")


# ---------------------------------------------------------------------------
# Splitting negatives
# ---------------------------------------------------------------------------

def calibration_mask(prompt_numbers) -> np.ndarray:
    """True for the negatives that calibrate: odd prompt numbers (the first prompt is 1).

    main.py shuffles the prompts before numbering them, so odd and even are two random halves,
    and the split stays the same for every decoder and every payload size.
    """
    numbers = np.asarray(prompt_numbers, dtype=np.int64)
    return (numbers % 2) == 1


# ---------------------------------------------------------------------------
# Acceptance and thresholds
# ---------------------------------------------------------------------------

def acceptable(distances, runner_up_distances=None) -> np.ndarray:
    """True where a read could be accepted at a high enough threshold.

    That is: it was searched (distance >= 0; -1 marks a read that was not searched) and its
    nearest ID is unique (the runner-up is farther). Without runner-up distances (runs made
    before 2026-12) no tie can be seen, and every searched read counts as unique.
    """
    d = np.asarray(distances, dtype=np.float64)
    ok = np.isfinite(d) & (d >= 0)
    if runner_up_distances is not None:
        r = np.asarray(runner_up_distances, dtype=np.float64)
        ok &= ~(np.isfinite(r) & (r <= d))
    return ok


def accepted(distances, acceptable_mask, threshold: int | None) -> np.ndarray:
    """True where the read is accepted at the threshold (None: no limit)."""
    d = np.asarray(distances, dtype=np.float64)
    ok = np.asarray(acceptable_mask, dtype=bool).copy()
    if threshold is not None:
        ok &= d <= threshold
    return ok


@dataclass
class Threshold:
    value: int | None          # None: no limit (even accepting every unique read stays under the target)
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

    The rate is the share of all given negatives that are accepted: searched, unique nearest ID
    and distance <= t. With k_max = floor(target * n) negatives allowed through, the threshold is
    one below the (k_max + 1)-th smallest acceptable distance. If at most k_max negatives are
    acceptable at all, there is no limit. A threshold of -1 accepts nothing.
    """
    d = np.asarray(distances, dtype=np.float64)
    ok = np.asarray(acceptable_mask, dtype=bool)
    n = int(d.shape[0])
    if n == 0:
        raise ValueError("No calibration negatives: a threshold cannot be set")
    candidates = np.sort(d[ok])
    k_max = int(math.floor(target * n + 1e-9))
    if candidates.shape[0] <= k_max:
        return Threshold(None, target, int(candidates.shape[0]), n)
    value = int(candidates[k_max]) - 1
    return Threshold(value, target, int((candidates <= value).sum()), n)


def false_positives(distances, acceptable_mask, threshold: int | None) -> tuple[int, int]:
    """(accepted, total) for negatives at a threshold."""
    return int(accepted(distances, acceptable_mask, threshold).sum()), int(np.asarray(distances).shape[0])


# ---------------------------------------------------------------------------
# Outcomes of watermarked texts
# ---------------------------------------------------------------------------

def outcomes(true_ids, found_ids, distances, acceptable_mask, threshold: int | None) -> dict:
    """Counts of the three outcomes of scored watermarked texts at a threshold.

    correct + wrong + rejected == scored. 'ties' and 'not_searched' count rejections for those
    reasons whatever the threshold.
    """
    true_ids = np.asarray(true_ids, dtype=np.int64)
    found_ids = np.asarray(found_ids, dtype=np.int64)
    d = np.asarray(distances, dtype=np.float64)
    ok = np.asarray(acceptable_mask, dtype=bool)
    taken = accepted(d, ok, threshold)
    correct = int((taken & (found_ids == true_ids)).sum())
    wrong = int((taken & (found_ids != true_ids)).sum())
    scored = int(d.shape[0])
    rejected = scored - correct - wrong
    searched = np.isfinite(d) & (d >= 0)
    result = {
        "scored": scored, "correct": correct, "wrong": wrong, "rejected": rejected,
        "ties": int((searched & ~ok).sum()), "not_searched": int((~searched).sum()),
    }
    assert correct + wrong + rejected == scored and rejected >= 0, result
    return result


def outcome_lines(counts: dict, indent: str = "  ") -> list[str]:
    """The three outcomes, and the share of accepted IDs that are wrong, as text lines."""
    scored = counts["scored"]
    accepted_n = counts["correct"] + counts["wrong"]
    return [
        f"{indent}correct ID accepted: {format_rate(counts['correct'], scored)}",
        f"{indent}wrong ID accepted:   {format_rate(counts['wrong'], scored)}",
        f"{indent}rejected:            {format_rate(counts['rejected'], scored)}"
        f"  (ties: {counts['ties']}, not searched: {counts['not_searched']})",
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
        "ties": counts["ties"], "not_searched": counts["not_searched"],
        "wrong_among_accepted": rate_record(counts["wrong"], counts["correct"] + counts["wrong"]),
    }
