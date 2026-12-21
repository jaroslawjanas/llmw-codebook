"""Watermarked texts and negatives for the analysis scripts of the BCH variant.

Positives are the texts of runs with a watermark (bias other than 0). A text is scored
when at least u bits were read from it; a shorter one is counted apart.

Negatives are texts without a watermark. Two sources:

- generated: the texts of runs of the same model made with `main.py --bias 0`. The bits
  read from text depend on the model's text and tokenizer, so these negatives belong to
  one model, and the threshold they give is that model's. Bit i of a read depends on
  tokens i and i-1 only, so the first u bits of a longer read are what a text of u
  tokens would give: a bias-0 run with a larger u serves a smaller u, and its texts that
  ended between the two lengths (short_generations.csv) count when at least u bits were
  read from them.
- random: words of u uniform random bits, the same for every model.

A negative is a false positive when the BCH decoder assigns it any payload.

When a decode fails. galois does not raise on a word it cannot correct: it returns the
word's first bits uncorrected, and BCHCodec.decode then reports as bit_errors the
distance to the codeword of those bits, which is above t. (The value n0 that decode
returns from its exception branch does not occur with galois 0.4.) Every word within t
bits of a codeword is decoded to it, so "decoded" here is bit_errors <= t; a failed
decode is never accepted, whatever its payload. generations.csv's
successful_watermark is not used: it is True for a failed decode whose first n bits were
read right.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from scripts.utils.evaluation import Threshold, calibration_mask, false_positives, threshold_at_most
from scripts.utils.loading import load_experiment, load_short
from scripts.utils.parallel import decode_words_parallel, random_negative_words

SOURCES = ("generated", "random")


def add_negatives_arguments(parser: argparse.ArgumentParser, root_default_help: str) -> None:
    """The options that choose the negatives: --negatives and --negatives-root."""
    parser.add_argument(
        "--negatives", choices=("generated", "random", "both"), default="both",
        help="Which negatives set the threshold and the false-positive rate: texts of the same model "
             "generated without a watermark (main.py --bias 0), --z random words, or both side by side "
             "(default: both; the headline numbers then use the generated ones)")
    parser.add_argument(
        "--negatives-root", type=Path, default=None,
        help="Folder whose sub-folders hold the runs without a watermark (bias 0) "
             f"(default: {root_default_help})")


def wanted_sources(choice: str) -> tuple[str, ...]:
    return SOURCES if choice == "both" else (choice,)


def decoded(bit_errors, t: int) -> np.ndarray:
    """Whether each BCH decode succeeded: at most t bits were corrected (see the module's docstring)."""
    bit_errors = np.asarray(bit_errors, dtype=np.int64)
    return (bit_errors >= 0) & (bit_errors <= t)


def describe_threshold(value: Optional[int]) -> str:
    """How a threshold on bit_errors reads in a results file."""
    if value is None:
        return "no limit (every successful decode is accepted)"
    if value < 0:
        return f"bit_errors <= {value}: nothing is accepted"
    return f"bit_errors <= {value}"


def bits_to_array(bits: str) -> np.ndarray:
    return np.frombuffer(bits.encode("ascii"), dtype=np.uint8) - ord("0")


def _prompt_key(dataset, seed, prompt_number) -> tuple:
    # main.py picks its prompts by dataset and seed: prompt k of two runs with the same
    # dataset and seed is the same prompt
    return (str(dataset), None if pd.isna(seed) else int(seed), int(prompt_number))


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

def select_positives(experiments: pd.DataFrame, n: int, u: int) -> pd.DataFrame:
    """The watermarked runs (bias other than 0) with this n and u."""
    if experiments.empty:
        return experiments
    return experiments[(experiments["n"] == n) & (experiments["u"] == u) & experiments["watermarked"]]


def bch_code_of(runs: pd.DataFrame) -> dict:
    """The one BCH code (m, k, t) of these runs; stops if they used different codes."""
    codes = runs[["bch_m", "bch_k", "bch_t"]].drop_duplicates()
    if len(codes) != 1 or codes.isna().any(axis=None):
        listing = "\n".join(f"  {row.path}: m={row.bch_m}, k={row.bch_k}, t={row.bch_t}"
                            for row in runs.itertuples())
        raise SystemExit("Error: the watermarked runs do not share one BCH code (or a config.json has no "
                         f"'bch' block), so they cannot be scored together:\n{listing}")
    m, k, t = codes.iloc[0]
    return {"m": int(m), "k": int(k), "t": int(t)}


READ_SETTINGS = ("secret_key", "device", "green_fraction")


def reading_settings(model: str, runs: pd.DataFrame) -> dict:
    """The settings that decide how bits are read from a text, shared by all of a model's runs."""
    settings = runs[list(READ_SETTINGS)].drop_duplicates()
    if len(settings) != 1:
        listing = "\n".join(f"  {row.path}: secret key {row.secret_key}, device {row.device}, "
                            f"green fraction {row.green_fraction}" for row in runs.itertuples())
        raise SystemExit(f"Error: the watermarked runs of {model} differ in how their bits are read "
                         f"(secret key, device or green fraction); give each setting a folder of its own:\n{listing}")
    return {name: settings.iloc[0][name] for name in READ_SETTINGS}


def find_generated_runs(experiments: pd.DataFrame, model: str, n: int, u: int, settings: dict,
                        root: Optional[Path], source_flag: str) -> pd.DataFrame:
    """The runs without a watermark (bias 0) of this model; stops with a message if there are none,
    or if one of them was read differently from the watermarked runs or has fewer than u bits."""
    where = root if root is not None else "output/"
    runs = experiments[(experiments["model"] == model) & ~experiments["watermarked"]] if not experiments.empty \
        else experiments
    if runs.empty:
        raise SystemExit(
            f"Error: no run without a watermark (bias 0) of {model} in {where}, so it has no generated negatives.\n"
            f"Make one with the same secret key, device and green fraction as the watermarked runs, "
            f"and u of at least {u}, for example:\n"
            f"  python main.py --model {model} --n {n} --u {u} --bias 0 --n-prompts 1000 "
            f"--secret-key {settings['secret_key']}{' --no-cuda' if settings['device'] == 'cpu' else ''} "
            f"--output-dir <negatives folder>/<run>\n"
            f"and give that folder with --negatives-root, or use {source_flag} random.")
    for row in runs.itertuples():
        for name in READ_SETTINGS:
            if getattr(row, name) != settings[name]:
                raise SystemExit(
                    f"Error: the run without a watermark {row.path} has {name} {getattr(row, name)!r}, "
                    f"the watermarked runs of {model} {settings[name]!r}. Its texts are read with other "
                    f"green lists, so they are not negatives for these runs. Move it out of {where}.")
        if row.u < u:
            raise SystemExit(
                f"Error: the run without a watermark {row.path} read {row.u} bits per text, fewer than u = {u}. "
                f"Move it out of {where}, or make a run with u of at least {u}.")
    return runs


# ---------------------------------------------------------------------------
# positives
# ---------------------------------------------------------------------------

@dataclass
class Positives:
    """The scored texts of one model's watermarked runs."""
    model: str
    runs: list[str]
    datasets: list[str]
    true_ids: np.ndarray
    found_ids: np.ndarray
    bit_errors: np.ndarray
    decoded: np.ndarray
    short: Optional[int]        # texts with fewer than u bits; None if a run is too old to say
    distinct_prompts: Optional[int]  # None if a run is too old to number its prompts
    secret_keys: int
    words: np.ndarray           # (scored, u): the bits read from each text

    @property
    def scored(self) -> int:
        return len(self.true_ids)


def load_positives(model: str, runs: pd.DataFrame, t: int) -> Positives:
    """The scored texts of these runs (generations.csv) and the number of short ones.

    The payload found and bit_errors are the ones main.py stored; they are what decoding
    the stored bits gives (docker/check_env.py checks it on a paper run).
    """
    tables, short, prompts = [], 0, set()
    for row in runs.itertuples():
        table = load_experiment(row.path)["generations"]
        tables.append(table)
        if "prompt_number" not in table.columns:
            prompts = None              # a run older than the column: the count is unknown
        elif prompts is not None:
            prompts.update(_prompt_key(row.dataset, row.seed, p) for p in table["prompt_number"])
        short_table = load_short(row.path)
        if short_table is None:
            short = None
        elif short is not None:
            short += len(short_table)
    table = pd.concat(tables, ignore_index=True)
    bit_errors = table["bit_errors"].to_numpy(dtype=np.int64)
    lengths = set(table["decoded_codeword"].str.len())
    if len(lengths) > 1:
        raise SystemExit(f"Error: the watermarked runs of {model} hold reads of different lengths {sorted(lengths)}")
    words = (np.stack([bits_to_array(bits) for bits in table["decoded_codeword"]]) if len(table)
             else np.empty((0, 0), dtype=np.uint8))
    return Positives(
        model=model,
        runs=[str(p) for p in runs["path"]],
        datasets=sorted(runs["dataset"].unique()),
        true_ids=table["watermark"].to_numpy(dtype=np.int64),
        found_ids=table["recovered_watermark"].to_numpy(dtype=np.int64),
        bit_errors=bit_errors,
        decoded=decoded(bit_errors, t),
        short=short,
        distinct_prompts=None if prompts is None else len(prompts),
        secret_keys=int(runs["secret_key"].nunique()),
        words=words,
    )


# ---------------------------------------------------------------------------
# negatives
# ---------------------------------------------------------------------------

@dataclass
class Negatives:
    """One set of negatives: their words, how they decode, and their calibration/test split."""
    source: str                     # "generated" or "random"
    words: np.ndarray               # (N, u) bits
    bit_errors: np.ndarray
    decoded: np.ndarray
    calibration: np.ndarray         # True: sets the threshold; False: tests it
    runs: list[str] = field(default_factory=list)
    distinct_prompts: Optional[int] = None
    secret_keys: Optional[int] = None
    too_short: int = 0              # texts left out because fewer than u bits were read

    @property
    def total(self) -> int:
        return len(self.bit_errors)

    def half(self, calibration: bool) -> tuple[np.ndarray, np.ndarray]:
        """(bit_errors, decoded) of the calibration half (True) or the test half (False)."""
        mask = self.calibration if calibration else ~self.calibration
        return self.bit_errors[mask], self.decoded[mask]

    def threshold(self, target: float) -> Threshold:
        """The threshold from the calibration half (see evaluation.threshold_at_most)."""
        bit_errors, ok = self.half(True)
        if len(bit_errors) == 0:
            raise SystemExit(f"Error: the {self.source} negatives have no text in their calibration half "
                             f"(odd prompt numbers), so no threshold can be set. Make more of them.")
        return threshold_at_most(bit_errors, ok, target)

    def false_positives(self, t: Optional[int]) -> tuple[int, int]:
        """(accepted, total) on the test half at threshold t."""
        bit_errors, ok = self.half(False)
        return false_positives(bit_errors, ok, t)

    def summary(self) -> dict:
        n_cal = int(self.calibration.sum())
        return {
            "source": self.source,
            "texts": self.total,
            "calibration": n_cal,
            "test": self.total - n_cal,
            "bch_decoded": int(self.decoded.sum()),
            "runs": self.runs,
            "distinct_prompts": self.distinct_prompts,
            "secret_keys": self.secret_keys,
            "left_out_fewer_than_u_bits": self.too_short,
        }


def generated_negative_reads(runs: pd.DataFrame, u: int) -> tuple[np.ndarray, np.ndarray, list, int]:
    """The reads of these bias-0 runs cut to their first u bits.

    Returns (words (N, u), prompt numbers, distinct prompt keys, texts left out because
    fewer than u bits were read). Texts of generations.csv come first, then those of
    short_generations.csv with at least u bits, run by run.
    """
    words, numbers, prompts, too_short = [], [], set(), 0
    for row in runs.itertuples():
        reads = load_experiment(row.path)["generations"]
        if "prompt_number" not in reads.columns:
            raise SystemExit(f"Error: the run without a watermark {row.path} is older than the prompt_number "
                             f"column of generations.csv, which splits the negatives into calibration and test. "
                             f"Make it again with the current main.py.")
        reads = reads[["prompt_number", "decoded_codeword"]]
        short = load_short(row.path)
        if short is not None and len(short):
            reads = pd.concat([reads, short[["prompt_number", "decoded_codeword"]]], ignore_index=True)
        for number, bits in zip(reads["prompt_number"], reads["decoded_codeword"]):
            bits = str(bits)
            if len(bits) < u:
                too_short += 1
                continue
            words.append(bits_to_array(bits[:u]))
            numbers.append(int(number))
            prompts.add(_prompt_key(row.dataset, row.seed, number))
    array = np.stack(words) if words else np.empty((0, u), dtype=np.uint8)
    return array, np.asarray(numbers, dtype=np.int64), sorted(prompts, key=str), too_short


def generated_negatives(pool, model: str, runs: pd.DataFrame, u: int, t: int) -> Negatives:
    words, numbers, prompts, too_short = generated_negative_reads(runs, u)
    if len(words) == 0:
        raise SystemExit(f"Error: the runs without a watermark of {model} have no text with at least {u} bits read.")
    _, bit_errors = decode_words_parallel(pool, words, desc=f"Decoding generated negatives ({model})")
    return Negatives(
        source="generated",
        words=words,
        bit_errors=bit_errors,
        decoded=decoded(bit_errors, t),
        calibration=calibration_mask(numbers),
        runs=[str(p) for p in runs["path"]],
        distinct_prompts=len(prompts),
        secret_keys=int(runs["secret_key"].nunique()),
        too_short=too_short,
    )


def random_negatives(pool, u: int, z: int, seed: int, t: int) -> Negatives:
    words = random_negative_words(u, z, seed)
    _, bit_errors = decode_words_parallel(pool, words, desc="Decoding random negatives")
    return Negatives(
        source="random",
        words=words,
        bit_errors=bit_errors,
        decoded=decoded(bit_errors, t),
        calibration=calibration_mask(np.arange(1, z + 1)),
    )
