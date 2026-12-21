"""
Names of the codebook distances, and what each name says about its search.

A distance name selects the metric and the back end; a weighted Levenshtein name also carries
its weight, so the weight travels with the name into config files, cache keys and folder names:

    hamming                    Faiss, CPU
    levenshtein                Myers' bit-parallel search, Numba, CPU
    levenshtein-triton         the same on the GPU
    wlev-<λ>                   weighted Levenshtein, Numba, CPU
    wlev-<λ>-triton            the same on the GPU

λ (the indel cost) is the cost of inserting or deleting one bit; a flipped bit costs 1. It must be
at least 1 and a multiple of 0.5 (1, 1.5, 2, ...). Weighted distances are kept as integers in
half-steps: a flipped bit costs 2 and an inserted or deleted bit 2λ, so 7 means 3.5. Stripping
"-triton" from a name gives the metric itself, which is how runs and caches are matched.

This module needs neither torch nor Numba, so argument parsers can use it.
"""

from __future__ import annotations

import argparse

__all__ = [
    "DISTANCE_HELP",
    "parse_distance",
    "metric_of",
    "is_weighted",
    "is_triton",
    "indel_cost_of",
    "weighted_distance_name",
    "distance_unit",
    "distance_unit_note",
]

PLAIN_DISTANCES = ("hamming", "levenshtein", "levenshtein-triton")
WEIGHTED_PREFIX = "wlev-"
TRITON_SUFFIX = "-triton"

DISTANCE_HELP = (
    "Distance for the codebook search: hamming, levenshtein (CPU), levenshtein-triton (GPU), or the "
    "weighted Levenshtein distance wlev-<lambda> (CPU) / wlev-<lambda>-triton (GPU), where lambda is the cost of "
    "inserting or deleting a bit (a flipped bit costs 1); lambda is at least 1 and a multiple of 0.5, "
    "e.g. wlev-1.5-triton. Weighted distances are written in half-steps (7 means 3.5)."
)


def _format_cost(cost: float) -> str:
    """1.0 -> '1', 1.5 -> '1.5': one spelling per weight, so names and cache keys match."""
    return f"{cost:g}"


def weighted_distance_name(indel_cost: float, triton: bool) -> str:
    """The distance name of a weighted Levenshtein search, e.g. (1.5, True) -> 'wlev-1.5-triton'."""
    return f"{WEIGHTED_PREFIX}{_format_cost(float(indel_cost))}{TRITON_SUFFIX if triton else ''}"


def parse_distance(text: str) -> str:
    """
    Check a distance name and return its one spelling (wlev-2.0 -> wlev-2). Usable as an
    argparse `type`: a wrong name raises argparse.ArgumentTypeError with the reason.
    """
    name = str(text).strip()
    if name in PLAIN_DISTANCES:
        return name
    if not name.startswith(WEIGHTED_PREFIX):
        raise argparse.ArgumentTypeError(
            f"unknown distance {text!r}: use hamming, levenshtein, levenshtein-triton, wlev-<lambda> or wlev-<lambda>-triton")
    triton = name.endswith(TRITON_SUFFIX)
    cost_text = name[len(WEIGHTED_PREFIX):len(name) - len(TRITON_SUFFIX) if triton else len(name)]
    try:
        cost = float(cost_text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: the weight {cost_text!r} is not a number") from None
    if not cost >= 1 or (2 * cost) != int(2 * cost):
        raise argparse.ArgumentTypeError(
            f"{text!r}: the weight must be at least 1 and a multiple of 0.5 (1, 1.5, 2, ...)")
    return weighted_distance_name(cost, triton)


def metric_of(distance: str) -> str:
    """The metric a distance name measures, whatever the back end: 'wlev-2-triton' -> 'wlev-2'."""
    return distance[: -len(TRITON_SUFFIX)] if distance.endswith(TRITON_SUFFIX) else distance


def is_weighted(distance: str) -> bool:
    return distance.startswith(WEIGHTED_PREFIX)


def is_triton(distance: str) -> bool:
    return distance.endswith(TRITON_SUFFIX)


def indel_cost_of(distance: str) -> float | None:
    """λ of a weighted Levenshtein name, None for the other distances."""
    if not is_weighted(distance):
        return None
    return float(metric_of(parse_distance(distance))[len(WEIGHTED_PREFIX):])


def distance_unit(distance: str) -> float:
    """How much of an edit one unit of a stored distance is: 0.5 for weighted Levenshtein, 1 otherwise."""
    return 0.5 if is_weighted(distance) else 1.0


def distance_unit_note(distance: str) -> str:
    """One line for results files that show weighted distances; empty for the other distances."""
    if not is_weighted(distance):
        return ""
    cost = indel_cost_of(distance)
    return (f"Distances are in half-steps (unit 0.5): a flipped bit adds 2, an inserted or deleted bit "
            f"adds {_format_cost(2 * cost)} (lambda = {_format_cost(cost)}); divide by 2 for the edit cost.")
