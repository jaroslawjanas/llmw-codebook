#!/usr/bin/env python3
"""
Word-Level Attack Robustness Analysis Script.

Tests how watermark detection degrades under word-level attacks applied to
generated text, reporting match rate (recovered watermark == original).

Four attacks: word deletion, word insertion, synonym replacement, paraphrasing.

Every attacked text is saved with the tokens and the bits the decoder reads from it
(detail_<attack>.csv), next to the read of the unattacked texts (baseline.csv). The same
attacked texts can then be scored again with another distance or length policy
(--from-attacks), without attacking again and without a tokenizer. That matters most for
paraphrasing, which calls an outside model and does not return the same text twice.

Usage examples:
  python scripts/attack_robustness.py --input-dir output/some_experiment --attack-budget 0.1 --verbose
  python scripts/attack_robustness.py --input-dir output/some_experiment --attack-budget 0.2 --attacks deletion insertion synonym
  python scripts/attack_robustness.py --input-dir output/some_experiment --attack-budget 0.1 --attacks paraphrase \
      --api-base-url https://openrouter.ai/api/v1 --api-key $OPENROUTER_API_KEY --paraphrase-model openai/gpt-4o-mini
  python scripts/attack_robustness.py --from-attacks output/word_attack_n20_u200_budget-0p1_<timestamp> \
      --distance levenshtein --length-policy full
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time as time_mod
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# Project root (one level up from scripts/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rapidfuzz.distance import Levenshtein as edit_distance
from tqdm import tqdm

import src.paths as paths
from scripts.utils import (
    build_search_codebook,
    load_experiment,
    search_with_runner_up,
)
from scripts.utils.chat_service import ChatService
from src.codebooks.distances import DISTANCE_HELP, distance_unit_note, parse_distance
from src.codebooks import (
    BCHCodewordGenerator,
    CodebookBase,
    CodebookHamming,
    LinearCodeGenerator,
    RNGCodewordGenerator,
)
from src.llm_watermark import LLMWatermarkDecoder
from scripts.utils.evaluation import (
    acceptable,
    calibration_mask,
    false_positives,
    format_rate,
    outcome_lines,
    outcome_record,
    outcomes,
    rate_record,
    threshold_at_most,
)


ALL_ATTACKS = ["deletion", "insertion", "synonym", "paraphrase"]

# The random stream of an attack is seeded with --seed plus this offset. It is fixed per
# attack, so an attack gives the same attacked texts whichever other attacks run beside it.
# (With all four attacks in their usual order these are the offsets the script always used.)
ATTACK_SEED_OFFSETS = {"deletion": 0, "insertion": 1, "synonym": 2, "paraphrase": 3}

# What happens to a read that is not u bits long. Each result names the policy it used.
#   cut    only the first u bits of a longer read are searched
#   full   the whole read is searched (Levenshtein only: Hamming needs u bits)
LENGTH_POLICIES = ("cut", "full")
# Hamming only, for a read shorter than u bits (a Levenshtein search takes it as it is):
#   pad     zeros are added at the end, up to u bits
#   reject  the read is not searched and counts as a miss
SHORT_READ_POLICIES = ("pad", "reject")

ATTACK_CONFIG = "attack_config.json"
BASELINE_CSV = "baseline.csv"

DETAIL_COLUMNS = [
    "sample_index", "prompt_number", "attack_type", "original_watermark", "total_tokens", "tokens_affected",
    "original_text", "attacked_text", "skipped", "skip_reason",
    "recovered_watermark", "distance", "runner_up_distance", "success", "decoder_note",
    "length_policy", "read_length", "query_length", "cut_bits", "padded_bits",
    "token_edit_distance", "bit_edit_distance", "attacked_token_ids", "attacked_bits",
]
BASELINE_COLUMNS = [
    "sample_index", "prompt_number", "watermark",
    "recovered_watermark", "distance", "runner_up_distance", "success", "decoder_note",
    "length_policy", "read_length", "query_length", "cut_bits", "padded_bits",
    "original_token_ids", "original_bits",
]
# Whole numbers that are missing in some rows (a skipped text has no read). They are
# written as integers with empty cells: pandas would otherwise turn the whole column
# into decimals ("107.0"), and a folder scored again would not equal its first scoring.
INTEGER_COLUMNS = [
    "sample_index", "prompt_number", "watermark", "original_watermark", "total_tokens", "tokens_affected",
    "recovered_watermark", "distance", "runner_up_distance", "read_length", "query_length", "cut_bits",
    "padded_bits", "token_edit_distance", "bit_edit_distance",
]
# What a search adds to a row; everything else in a row survives a second scoring unchanged.
OUTCOME_COLUMNS = ["recovered_watermark", "distance", "runner_up_distance", "success", "decoder_note",
                   "length_policy", "read_length", "query_length", "cut_bits", "padded_bits"]


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Word-level attack robustness analysis for watermarked text"
    )
    # What to work on: a run to attack, or attacked texts saved earlier
    parser.add_argument(
        "--input-dir", type=str, default=None,
        help="Path to experiment output directory (must contain config.json and generations.csv). "
             "Required unless --from-attacks is given.",
    )
    parser.add_argument(
        "--attack-budget", type=float, default=None,
        help="Fraction of tokens to affect (e.g., 0.1 = 10%%). Required unless --from-attacks is given.",
    )
    parser.add_argument(
        "--from-attacks", type=str, default=None,
        help="Score the attacked texts saved in this folder (an earlier output of this script) again, with "
             "the --distance, --length-policy and --short-reads given here. Nothing is attacked and no "
             "tokenizer is loaded: the saved bits are searched.",
    )

    # Attack selection
    parser.add_argument(
        "--attacks", type=str, nargs="+", default=None, choices=ALL_ATTACKS,
        help="Attack types to run (default: all four), or with --from-attacks the ones to score "
             "(default: all that the folder holds)",
    )

    # Paraphrasing API
    parser.add_argument("--api-base-url", type=str, default=None,
        help="OpenAI-compatible API base URL (e.g., https://openrouter.ai/api/v1)")
    parser.add_argument("--api-key", type=str, default=None,
        help="API key for paraphrasing (falls back to OPENROUTER_API_KEY env var)")
    parser.add_argument("--paraphrase-model", type=str, default=None,
        help="Model name for paraphrasing (e.g., openai/gpt-4o-mini)")
    parser.add_argument("--paraphrase-provider", type=str, default=None,
        help="OpenRouter: the one host that answers every request, e.g. siliconflow/fp8 (default: any host)")
    parser.add_argument("--paraphrase-thinking", type=str, default=None,
        help="How much a thinking model thinks before it rewrites: low, high, max (default: the model's own default)")
    parser.add_argument("--paraphrase-timeout", type=float, default=30.0,
        help="Timeout in seconds for paraphrase API calls (default: 30)")
    parser.add_argument("--paraphrase-workers", type=int, default=0,
        help="Number of parallel API workers for paraphrasing (0 = auto/cpu_count, default: 0)")

    # Search configuration
    parser.add_argument(
        "--distance", type=parse_distance, default=None,
        help=DISTANCE_HELP + " Defaults to the run's distance, or with --from-attacks to the one the "
             "folder was scored with.",
    )
    parser.add_argument("--num-gpus", type=int, default=0,
        help="Number of GPUs for Triton search (0 = all available, default: 0)")
    parser.add_argument(
        "--length-policy", type=str, default=None, choices=LENGTH_POLICIES,
        help="What is searched when an attacked text gives more than u bits: 'cut' = its first u bits "
             "(default), 'full' = all of them (Levenshtein only). The policy is written into every result.",
    )
    parser.add_argument(
        "--short-reads", type=str, default="pad", choices=SHORT_READ_POLICIES,
        help="Hamming only, for a read shorter than u bits: 'pad' = add zeros at the end (default), "
             "'reject' = do not search it and count a miss. A Levenshtein search takes a short read as it is.",
    )
    parser.add_argument("--no-truncate", action="store_true",
        help="The same as --length-policy full (kept for older command lines)")
    parser.add_argument(
        "--negatives", type=str, default=None,
        help="An attack folder made by this script from a bias-0 run (texts without a watermark) of the same "
             "model, key, device and u, with the same budget and attacks. Its saved reads are scored with this "
             "run's decoder and length policy; per attack, odd prompt numbers set the threshold (FPR at most "
             "--fpr-target) and even ones measure the FPR. Without it, the outcomes are given at no threshold.",
    )
    parser.add_argument("--fpr-target", type=float, default=0.01,
        help="Largest false positive rate the threshold may give (default: 0.01)")

    # Reproducibility
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    # Output
    parser.add_argument("--save-dir", type=str, default="output",
        help="Directory to save analysis outputs (default: output)")
    parser.add_argument("--output-dir", type=str, default=None,
        help="Write the results to exactly this folder (default: a new timestamped folder under --save-dir)")
    parser.add_argument(
        "--max-failure-rate", type=float, default=0.05,
        help="Largest share of paraphrase calls that may fail (default: 0.05). A failed call "
             "is counted as a miss; above this share the results are still written, and the "
             "script then ends with an error.",
    )
    parser.add_argument("--verbose", action="store_true", help="Show detailed progress")
    parser.add_argument("--show", action="store_true", help="Display plots interactively")

    args = parser.parse_args()

    if args.no_truncate and args.length_policy == "cut":
        parser.error("--no-truncate means --length-policy full; it cannot be combined with --length-policy cut")
    args.length_policy = args.length_policy or ("full" if args.no_truncate else "cut")

    if args.from_attacks:
        if args.input_dir is not None or args.attack_budget is not None:
            parser.error("--from-attacks scores saved attacks: leave out --input-dir and --attack-budget "
                         "(the folder knows its run and its budget)")
        return args

    if args.input_dir is None or args.attack_budget is None:
        parser.error("--input-dir and --attack-budget are required (or give --from-attacks)")
    args.attacks = args.attacks or list(ALL_ATTACKS)

    # Validate paraphrase requirements
    if "paraphrase" in args.attacks:
        api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")
        if not all([args.api_base_url, api_key, args.paraphrase_model]):
            parser.error(
                "--api-base-url, --api-key (or OPENROUTER_API_KEY env var), and "
                "--paraphrase-model are required for paraphrase attack"
            )
        # Resolve API key from env if not provided via CLI
        if args.api_key is None:
            args.api_key = api_key

    return args


# ---------------------------------------------------------------------------
# NLTK setup
# ---------------------------------------------------------------------------

def _ensure_nltk_data(resources: list[str]) -> None:
    """Make the NLTK data available, downloading to cache/nltk/ what is missing.

    The Docker image carries fixed copies of the data and names them in NLTK_DATA. They
    are used before anything in cache/nltk/, so that an attack made in the image does
    not depend on what a download returned on some day. Without NLTK_DATA (outside
    Docker) cache/nltk/ comes first and the data are downloaded there on first use.
    """
    import nltk

    nltk_dir = os.path.abspath(paths.NLTK_CACHE_DIR)
    os.makedirs(nltk_dir, exist_ok=True)

    if nltk_dir not in nltk.data.path:
        if os.environ.get("NLTK_DATA"):
            nltk.data.path.append(nltk_dir)
        else:
            nltk.data.path.insert(0, nltk_dir)

    def present(resource: str) -> bool:
        # NLTK keeps some packages zipped (WordNet); find() sees those only under the zip's name
        for name in (resource, resource + ".zip"):
            try:
                nltk.data.find(name)
                return True
            except LookupError:
                pass
        return False

    for resource in resources:
        if not present(resource):
            nltk.download(resource.split("/")[-1], download_dir=nltk_dir, quiet=True)


# ---------------------------------------------------------------------------
# Attack functions
# ---------------------------------------------------------------------------

def apply_word_deletion(
    text: str,
    attack_budget: float,
    tokenizer,
    rng: np.random.Generator,
) -> tuple[str, int]:
    """
    Delete random words until token budget is met.

    Returns:
        (attacked_text, tokens_affected)
    """
    words = text.split()
    if len(words) <= 1:
        return text, 0

    total_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    target_tokens = int(attack_budget * total_tokens)
    if target_tokens <= 0:
        return text, 0

    available_indices = list(range(len(words)))
    rng.shuffle(available_indices)

    tokens_affected = 0
    indices_to_delete: set[int] = set()

    for idx in available_indices:
        if tokens_affected >= target_tokens:
            break
        word_tokens = len(tokenizer.encode(words[idx], add_special_tokens=False))
        indices_to_delete.add(idx)
        tokens_affected += word_tokens

    remaining = [w for i, w in enumerate(words) if i not in indices_to_delete]
    # Keep at least one word
    if not remaining:
        kept_idx = available_indices[-1]  # Last one added, remove it from deletion
        remaining = [words[kept_idx]]
        tokens_affected -= len(tokenizer.encode(words[kept_idx], add_special_tokens=False))

    return " ".join(remaining), tokens_affected


def apply_word_insertion(
    text: str,
    attack_budget: float,
    tokenizer,
    rng: np.random.Generator,
    word_pool: list[str],
) -> tuple[str, int]:
    """
    Insert random words from the pool until token budget is met.

    Returns:
        (attacked_text, tokens_affected)
    """
    words = text.split()
    total_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    target_tokens = int(attack_budget * total_tokens)
    if target_tokens <= 0:
        return text, 0

    result = list(words)
    tokens_affected = 0
    pool_size = len(word_pool)

    while tokens_affected < target_tokens:
        insert_word = word_pool[rng.integers(pool_size)]
        insert_pos = rng.integers(len(result) + 1)
        word_tokens = len(tokenizer.encode(insert_word, add_special_tokens=False))
        result.insert(insert_pos, insert_word)
        tokens_affected += word_tokens

    return " ".join(result), tokens_affected


def _pos_to_wordnet(tag: str):
    """Map Penn Treebank POS tag to WordNet POS constant."""
    from nltk.corpus import wordnet

    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV
    return None


def _get_synonyms(word: str, pos) -> list[str]:
    """Get single-word synonyms for a word with optional POS filter."""
    from nltk.corpus import wordnet

    synonyms: set[str] = set()
    synsets = wordnet.synsets(word, pos=pos) if pos else wordnet.synsets(word)
    for syn in synsets:
        for lemma in syn.lemmas():
            name = lemma.name()
            if name.lower() != word.lower() and "_" not in name:
                synonyms.add(name)
    # Sorted: the caller picks a synonym by position with its seeded generator, and a set
    # of strings comes out in a different order in every Python process.
    return sorted(synonyms)


def apply_synonym_replace(
    text: str,
    attack_budget: float,
    tokenizer,
    rng: np.random.Generator,
) -> tuple[str, int]:
    """
    Replace words with WordNet synonyms until token budget is met.

    Uses text.split() instead of nltk.word_tokenize() to avoid contraction
    splitting issues ("don't" -> "do n't" -> corrupted on rejoin).

    Returns:
        (attacked_text, tokens_affected)
    """
    import nltk

    words = text.split()
    total_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    target_tokens = int(attack_budget * total_tokens)
    if target_tokens <= 0:
        return text, 0

    # POS-tag for better synonym quality
    tagged = nltk.pos_tag(words)

    # Build candidate list: (word_index, original_word, synonyms)
    candidates = []
    for i, (word, tag) in enumerate(tagged):
        wn_pos = _pos_to_wordnet(tag)
        syns = _get_synonyms(word, wn_pos)
        if syns:
            candidates.append((i, word, syns))

    if not candidates:
        return text, 0

    # Shuffle candidates
    candidate_order = list(range(len(candidates)))
    rng.shuffle(candidate_order)

    tokens_affected = 0
    result_words = list(words)

    for ci in candidate_order:
        if tokens_affected >= target_tokens:
            break
        idx, orig_word, syns = candidates[ci]
        synonym = syns[rng.integers(len(syns))]
        result_words[idx] = synonym
        orig_tokens = len(tokenizer.encode(orig_word, add_special_tokens=False))
        tokens_affected += orig_tokens

    return " ".join(result_words), tokens_affected


def _call_paraphrase_api(service: ChatService, text: str, timeout: float, max_retries: int = 3) -> str:
    """Ask for a rewritten text, with retries and exponential backoff. An empty answer is a failure, not a rewrite."""
    for attempt in range(max_retries):
        try:
            rewritten = service.ask(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a text rewriter. Rewrite the following text while "
                            "preserving its meaning. Output only the rewritten text, nothing else."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
                timeout=timeout,
                temperature=0.7,
            ).text.strip()
            if not rewritten:
                raise ValueError("empty answer")
            return rewritten
        except Exception as e:
            if attempt < max_retries - 1:
                time_mod.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"Paraphrase API failed after {max_retries} retries: {e}")


def _select_paraphrase_region(
    text: str,
    attack_budget: float,
    tokenizer,
    rng: np.random.Generator,
) -> tuple[list[str], int, int, int] | None:
    """
    Select a contiguous region of words to paraphrase.

    Returns:
        (words, left, right, region_tokens) or None if text is too short.
    """
    words = text.split()
    if len(words) <= 2:
        return None

    total_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    target_tokens = int(attack_budget * total_tokens)
    if target_tokens <= 0:
        return None

    # Start from a random center, expand alternating left/right
    center = int(rng.integers(len(words)))
    left = center
    right = center  # inclusive

    region_text = words[center]
    region_tokens = len(tokenizer.encode(region_text, add_special_tokens=False))

    expand_left = True
    while region_tokens < target_tokens:
        expanded = False
        if expand_left and left > 0:
            left -= 1
            expanded = True
        elif not expand_left and right < len(words) - 1:
            right += 1
            expanded = True
        elif expand_left and right < len(words) - 1:
            # Can't go left, try right instead
            right += 1
            expanded = True
        elif not expand_left and left > 0:
            # Can't go right, try left instead
            left -= 1
            expanded = True

        if not expanded:
            break  # Boundaries reached on both sides

        region_text = " ".join(words[left : right + 1])
        region_tokens = len(tokenizer.encode(region_text, add_special_tokens=False))
        expand_left = not expand_left

    return words, left, right, region_tokens


def _reconstruct_paraphrased(
    words: list[str], left: int, right: int, paraphrased: str,
) -> str:
    """Reconstruct text: prefix + paraphrased region + suffix."""
    prefix_words = words[:left]
    suffix_words = words[right + 1 :]
    parts = []
    if prefix_words:
        parts.append(" ".join(prefix_words))
    parts.append(paraphrased)
    if suffix_words:
        parts.append(" ".join(suffix_words))
    return " ".join(parts).strip()


def apply_paraphrase(
    text: str,
    attack_budget: float,
    tokenizer,
    rng: np.random.Generator,
    service: ChatService,
    timeout: float,
) -> tuple[str, int]:
    """
    Select a contiguous region of words, expand until token budget is met,
    then paraphrase via API.

    Returns:
        (attacked_text, tokens_affected)
    """
    result = _select_paraphrase_region(text, attack_budget, tokenizer, rng)
    if result is None:
        return text, 0

    words, left, right, region_tokens = result
    selected_text = " ".join(words[left : right + 1])
    paraphrased = _call_paraphrase_api(service, selected_text, timeout)
    attacked_text = _reconstruct_paraphrased(words, left, right, paraphrased)

    return attacked_text, region_tokens


# ---------------------------------------------------------------------------
# Reading and scoring
# ---------------------------------------------------------------------------

def _bits_to_text(bits) -> str:
    return "".join("1" if bit else "0" for bit in bits)


def _text_to_bits(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("ascii"), dtype=np.uint8) - ord("0")


def _read(decoder: LLMWatermarkDecoder, text: str) -> tuple[list[int], np.ndarray]:
    """The tokens of a text and the bits the decoder reads from them: all of them, not cut at u."""
    bits, _, token_ids = decoder.decode(text, truncate=False)
    return [int(token) for token in token_ids], np.array(bits, dtype=np.uint8)


def _batch_search(
    queries: list[np.ndarray],
    codebook,
    codebooks: list | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Search every query: the nearest ID, its distance, and the runner-up distance (equal to it
    when two IDs tie for nearest). A Hamming search needs every query to be u bits long
    (see Scorer.score).
    """
    return search_with_runner_up(queries, codebook, codebooks)


class Scorer:
    """Looks reads up in the codebook, under one distance and one stated length policy."""

    def __init__(self, codebook, codebooks: list | None, base_codebook: CodebookBase, u: int,
                 distance: str, length_policy: str, short_reads: str) -> None:
        self.codebook = codebook
        self.codebooks = codebooks
        self.base_codebook = base_codebook
        self.u = u
        self.distance = distance
        self.hamming = isinstance(codebook, CodebookHamming)
        self.length_policy = length_policy
        self.short_reads = short_reads if self.hamming else "as-is"
        if self.hamming and length_policy == "full":
            raise ValueError(
                "Hamming distance is only defined between two sequences of the same length, so it cannot "
                "search a full read that is longer than u. Use --length-policy cut, or a Levenshtein distance.")

    def policy_name(self) -> str:
        """The label every result row carries, e.g. 'cut', 'full', 'cut+pad', 'cut+reject'."""
        return self.length_policy + (f"+{self.short_reads}" if self.hamming else "")

    def describe(self) -> str:
        long_part = ("a read longer than u is cut to its first u bits" if self.length_policy == "cut"
                     else "a read longer than u is searched whole")
        short_part = {"pad": "a shorter one is filled up with zeros", "reject": "a shorter one is not searched (a miss)",
                      "as-is": "a shorter one is searched as it is"}[self.short_reads]
        return f"{self.policy_name()} ({long_part}; {short_part})"

    def score(self, reads: list[np.ndarray]) -> list[dict]:
        """One outcome per read: what was searched, and what the search found."""
        outcomes, queries, searched = [], [], []
        for bits in reads:
            query = bits[: self.u] if self.length_policy == "cut" else bits
            outcome = {
                "recovered_watermark": -1, "distance": -1, "runner_up_distance": -1, "decoder_note": "",
                "length_policy": self.policy_name(), "read_length": int(len(bits)),
                "query_length": int(len(query)), "cut_bits": int(len(bits) - len(query)), "padded_bits": 0,
            }
            if len(query) == 0:
                # a text without tokens says nothing about any codeword
                outcome["decoder_note"] = "empty read: not searched"
            elif self.hamming and len(query) < self.u:
                if self.short_reads == "reject":
                    outcome["decoder_note"] = "shorter than u: not searched"
                else:
                    outcome["padded_bits"] = int(self.u - len(query))
                    outcome["query_length"] = self.u
                    outcome["decoder_note"] = "shorter than u: zeros added"
                    query = np.concatenate([query, np.zeros(self.u - len(query), dtype=np.uint8)])
            if not outcome["decoder_note"].endswith("not searched"):
                searched.append(len(outcomes))
                queries.append(np.ascontiguousarray(query, dtype=np.uint8))
            outcomes.append(outcome)

        if queries:
            retrieved, distances, runner_ups = _batch_search(queries, self.codebook, self.codebooks)
            for j, position in enumerate(searched):
                outcomes[position]["recovered_watermark"] = int(retrieved[j])
                outcomes[position]["distance"] = int(distances[j])
                outcomes[position]["runner_up_distance"] = int(runner_ups[j])
        return outcomes


def _with_integers(table: pd.DataFrame) -> pd.DataFrame:
    """The table with its whole-number columns as integers; a missing value stays an empty cell."""
    table = table.copy()
    for column in INTEGER_COLUMNS:
        if column in table.columns:
            table[column] = pd.to_numeric(table[column], errors="coerce").astype("Int64")
    return table


def _prompt_number(row) -> int | None:
    """The prompt's number in the run (1 for the first); runs made before 2026-12 do not have it."""
    if "prompt_number" in row.index and pd.notna(row["prompt_number"]):
        return int(row["prompt_number"])
    return None


def read_originals(generations_df: pd.DataFrame, decoder: LLMWatermarkDecoder, verbose: bool = False) -> list[dict]:
    """Tokens and bits of every unattacked text, as the decoder reads them."""
    originals = []
    for sample_index, (_, row) in enumerate(tqdm(
        generations_df.iterrows(), total=len(generations_df),
        desc="  baseline decode", disable=not verbose,
    )):
        token_ids, bits = _read(decoder, str(row["generated_text"]))
        originals.append({
            "sample_index": sample_index,
            "prompt_number": _prompt_number(row),
            "watermark": int(row["watermark"]),
            "token_ids": token_ids,
            "bits": bits,
        })
    return originals


def score_baseline(originals: list[dict], scorer: Scorer) -> pd.DataFrame:
    """Search the reads of the unattacked texts. One row per text."""
    outcomes = scorer.score([original["bits"] for original in originals])
    rows = []
    for original, outcome in zip(originals, outcomes):
        rows.append({
            "sample_index": original["sample_index"],
            "prompt_number": original["prompt_number"],
            "watermark": original["watermark"],
            **outcome,
            "success": outcome["recovered_watermark"] == original["watermark"],
            "original_token_ids": original["token_ids"],
            "original_bits": _bits_to_text(original["bits"]),
        })
    return _with_integers(pd.DataFrame(rows, columns=BASELINE_COLUMNS))


def baseline_summary(baseline_df: pd.DataFrame) -> dict:
    searched = baseline_df[baseline_df["distance"] >= 0]
    matches = int(baseline_df["success"].sum())
    return {
        "total": len(baseline_df),
        "match_rate": matches / len(baseline_df) if len(baseline_df) > 0 else 0.0,
        "avg_distance": float(searched["distance"].mean()) if len(searched) > 0 else 0.0,
        "matches": matches,
    }


def _read_and_score(
    records: list[dict],
    decoder: LLMWatermarkDecoder,
    originals: list[dict],
    scorer: Scorer,
) -> pd.DataFrame:
    """
    Read every attacked text, measure how far its tokens and bits are from the original's,
    and look the read up in the codebook.

    The two distances say what an attack did to the text as the decoder sees it. A changed
    token can change two bits, its own and the next one (whose vocabulary split depends on
    it), so the share of tokens an attack touched does not tell how many bits moved.
    """
    live = [record for record in records if not record["skipped"]]
    reads = []
    for record in live:
        token_ids, bits = _read(decoder, record["attacked_text"])
        original = originals[record["sample_index"]]
        record["attacked_token_ids"] = token_ids
        record["attacked_bits"] = _bits_to_text(bits)
        record["token_edit_distance"] = int(edit_distance.distance(original["token_ids"], token_ids))
        record["bit_edit_distance"] = int(edit_distance.distance(
            _bits_to_text(original["bits"]), record["attacked_bits"]))
        reads.append(bits)

    for record, outcome in zip(live, scorer.score(reads)):
        record.update(outcome)
        record["success"] = outcome["recovered_watermark"] == record["original_watermark"]

    for record in records:
        if record["skipped"]:
            record.update({"recovered_watermark": -1, "distance": -1, "runner_up_distance": -1,
                           "success": False, "decoder_note": "",
                           "length_policy": scorer.policy_name()})
    return _with_integers(pd.DataFrame(records, columns=DETAIL_COLUMNS))


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def _skipped_record(record: dict, original_text: str, attacked_text: str, reason: str) -> dict:
    record.update({
        "tokens_affected": 0, "original_text": original_text, "attacked_text": attacked_text,
        "skipped": True, "skip_reason": reason,
    })
    return record


def _run_paraphrase_attack(
    generations_df: pd.DataFrame,
    decoder: LLMWatermarkDecoder,
    attack_budget: float,
    seed: int,
    service: ChatService,
    paraphrase_timeout: float,
    paraphrase_workers: int,
    verbose: bool,
) -> list[dict]:
    """Run paraphrase attack with parallel API calls. Returns one record per text, not yet read or scored."""
    rng = np.random.default_rng(seed + ATTACK_SEED_OFFSETS["paraphrase"])

    # Phase 1: Pre-select regions sequentially (preserves RNG determinism)
    tasks = []  # (row_idx, prompt_number, original_text, original_watermark, total_tokens, region_info)
    for row_idx, (_, row) in enumerate(generations_df.iterrows()):
        original_text = str(row["generated_text"])
        original_watermark = int(row["watermark"])
        total_tokens = len(decoder.tokenizer.encode(original_text, add_special_tokens=False))

        words = original_text.split()
        if len(words) < 3:
            tasks.append((row_idx, _prompt_number(row), original_text, original_watermark, total_tokens, None))
            continue

        region = _select_paraphrase_region(original_text, attack_budget, decoder.tokenizer, rng)
        tasks.append((row_idx, _prompt_number(row), original_text, original_watermark, total_tokens, region))

    # Phase 2: Parallel API calls
    # Build work items for samples that have a valid region
    api_work = []  # (task_index, selected_text, words, left, right, region_tokens)
    for i, (row_idx, prompt_number, original_text, original_watermark, total_tokens, region) in enumerate(tasks):
        if region is not None:
            words, left, right, region_tokens = region
            selected_text = " ".join(words[left : right + 1])
            api_work.append((i, selected_text, words, left, right, region_tokens))

    paraphrased_results = {}  # task_index -> (attacked_text, region_tokens) or error str

    def _api_call(work_item):
        idx, selected_text, words, left, right, region_tokens = work_item
        paraphrased = _call_paraphrase_api(service, selected_text, paraphrase_timeout)
        attacked_text = _reconstruct_paraphrased(words, left, right, paraphrased)
        return idx, attacked_text, region_tokens

    if paraphrase_workers <= 0:
        paraphrase_workers = os.cpu_count() or 4

    with ThreadPoolExecutor(max_workers=paraphrase_workers) as pool:
        futures = {pool.submit(_api_call, w): w[0] for w in api_work}
        with tqdm(total=len(futures), desc="  paraphrase", disable=not verbose) as pbar:
            for future in as_completed(futures):
                task_idx = futures[future]
                try:
                    idx, attacked_text, region_tokens = future.result()
                    paraphrased_results[idx] = (attacked_text, region_tokens)
                except Exception as e:
                    paraphrased_results[task_idx] = str(e)
                pbar.update(1)

    # Phase 3: Assemble records, in the order of the texts
    records = []
    for i, (row_idx, prompt_number, original_text, original_watermark, total_tokens, region) in enumerate(tasks):
        record = {
            "sample_index": row_idx,
            "prompt_number": prompt_number,
            "attack_type": "paraphrase",
            "original_watermark": original_watermark,
            "total_tokens": total_tokens,
        }

        if region is None:
            records.append(_skipped_record(record, original_text, original_text, "text too short"))
            continue

        result = paraphrased_results.get(i)
        if isinstance(result, str):
            # API error
            records.append(_skipped_record(record, original_text, "", result))
            continue

        attacked_text, tokens_affected = result
        record.update({
            "tokens_affected": tokens_affected,
            "original_text": original_text,
            "attacked_text": attacked_text,
            "skipped": False,
            "skip_reason": "",
        })
        records.append(record)

    return records


def evaluate_attacks(
    generations_df: pd.DataFrame,
    decoder: LLMWatermarkDecoder,
    originals: list[dict],
    scorer: Scorer,
    attack_budget: float,
    attacks: list[str],
    seed: int,
    word_pool: list[str] | None = None,
    service: ChatService | None = None,
    paraphrase_timeout: float = 30.0,
    paraphrase_workers: int = 0,
    verbose: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Run requested attacks on all samples.

    Returns:
        dict mapping attack_name -> DataFrame of per-sample results.
    """
    results: dict[str, pd.DataFrame] = {}

    for attack_name in attacks:
        # Paraphrase has its own parallel path
        if attack_name == "paraphrase":
            records = _run_paraphrase_attack(
                generations_df, decoder, attack_budget, seed, service,
                paraphrase_timeout, paraphrase_workers, verbose,
            )
            results[attack_name] = _read_and_score(records, decoder, originals, scorer)
            continue

        rng = np.random.default_rng(seed + ATTACK_SEED_OFFSETS[attack_name])

        records = []

        for row_idx, (_, row) in enumerate(tqdm(
            generations_df.iterrows(), total=len(generations_df),
            desc=f"  {attack_name}", disable=not verbose,
        )):
            original_text = str(row["generated_text"])
            original_watermark = int(row["watermark"])
            total_tokens = len(decoder.tokenizer.encode(original_text, add_special_tokens=False))

            record = {
                "sample_index": row_idx,
                "prompt_number": _prompt_number(row),
                "attack_type": attack_name,
                "original_watermark": original_watermark,
                "total_tokens": total_tokens,
            }

            # Skip very short texts
            words = original_text.split()
            if len(words) < 3:
                records.append(_skipped_record(record, original_text, original_text, "text too short"))
                continue

            # Apply attack
            try:
                if attack_name == "deletion":
                    attacked_text, tokens_affected = apply_word_deletion(
                        original_text, attack_budget, decoder.tokenizer, rng)
                elif attack_name == "insertion":
                    attacked_text, tokens_affected = apply_word_insertion(
                        original_text, attack_budget, decoder.tokenizer, rng, word_pool)
                elif attack_name == "synonym":
                    attacked_text, tokens_affected = apply_synonym_replace(
                        original_text, attack_budget, decoder.tokenizer, rng)
                else:
                    raise ValueError(f"Unknown attack: {attack_name}")
            except Exception as e:
                records.append(_skipped_record(record, original_text, "", str(e)))
                continue

            record.update({
                "tokens_affected": tokens_affected,
                "original_text": original_text,
                "attacked_text": attacked_text,
                "skipped": False,
                "skip_reason": "",
            })
            records.append(record)

        # Read every attacked text and search the codebook for all of them at once
        results[attack_name] = _read_and_score(records, decoder, originals, scorer)

    return results


# ---------------------------------------------------------------------------
# Scoring saved attacks again
# ---------------------------------------------------------------------------

def _load_saved(path: Path) -> pd.DataFrame:
    """A detail or baseline file, every cell as the text that is in the file.

    Read as text on purpose: left to guess, pandas turns a bit string into a number and
    drops its leading zeros, and an empty cell into NaN.
    """
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def rescore_saved(folder: Path, attacks: list[str] | None, scorer: Scorer) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Score the reads saved in an attack folder again. Texts, tokens, bits and the measured
    edit distances are taken over as they are; only what the search produces is replaced.
    """
    baseline_in = _load_saved(folder / BASELINE_CSV)
    outcomes = scorer.score([_text_to_bits(bits) for bits in baseline_in["original_bits"]])
    baseline_df = baseline_in.copy()
    for column in OUTCOME_COLUMNS:
        if column != "success":
            baseline_df[column] = [outcome[column] for outcome in outcomes]
    baseline_df["success"] = [outcome["recovered_watermark"] == int(watermark)
                              for outcome, watermark in zip(outcomes, baseline_in["watermark"])]
    baseline_df = _with_integers(baseline_df[BASELINE_COLUMNS])

    found = [name for name in ALL_ATTACKS if (folder / f"detail_{name}.csv").is_file()]
    missing = [name for name in (attacks or []) if name not in found]
    if missing:
        raise FileNotFoundError(f"{folder} has no saved attack of the kind: {', '.join(missing)}")

    results: dict[str, pd.DataFrame] = {}
    for name in (attacks or found):
        detail = _load_saved(folder / f"detail_{name}.csv")
        if "attacked_bits" not in detail.columns:
            raise ValueError(
                f"{folder / f'detail_{name}.csv'} was written before attacked bits were saved (2026-12); "
                f"run the attack again to be able to score it twice")
        detail["skipped"] = detail["skipped"] == "True"
        live = detail.index[~detail["skipped"]]
        outcomes = scorer.score([_text_to_bits(detail.at[i, "attacked_bits"]) for i in live])
        detail["length_policy"] = scorer.policy_name()
        detail["recovered_watermark"], detail["distance"], detail["success"], detail["decoder_note"] = -1, -1, False, ""
        detail["runner_up_distance"] = -1
        for i, outcome in zip(live, outcomes):
            for column, value in outcome.items():
                detail.at[i, column] = value
            detail.at[i, "success"] = outcome["recovered_watermark"] == int(detail.at[i, "original_watermark"])
        results[name] = _with_integers(detail[DETAIL_COLUMNS])
    return baseline_df, results


# ---------------------------------------------------------------------------
# Outcomes: thresholds from attacked negatives
# ---------------------------------------------------------------------------

def load_attack_negatives(folder: Path, settings: dict, scorer: Scorer,
                          attacks: list[str]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The saved reads of an attack folder made from a bias-0 run, scored with this run's decoder."""
    config_path = folder / ATTACK_CONFIG
    if not config_path.is_file():
        raise FileNotFoundError(f"{folder} has no {ATTACK_CONFIG}: it is not an attack folder of this script")
    with open(config_path, "r", encoding="utf-8") as f:
        neg = json.load(f)
    bias = neg["watermark"].get("bias")
    if bias is None:
        source_config = Path(str(neg.get("source_run", ""))) / "config.json"
        if source_config.is_file():
            with open(source_config, "r", encoding="utf-8") as f:
                bias = json.load(f)["watermark"].get("bias")
    problems = []
    if bias is None or float(bias) != 0:
        problems.append(f"its texts come from a run with bias {bias}, not 0")
    if neg["model"] != settings["model"]:
        problems.append(f"model {neg['model']}, not {settings['model']}")
    if neg["device"] != settings["device"]:
        problems.append(f"read on {neg['device']}, not {settings['device']}")
    if str(neg["watermark"]["secret_key"]) != str(settings["watermark"]["secret_key"]):
        problems.append("another secret key")
    if float(neg["attack"]["budget"]) != float(settings["budget"]):
        problems.append(f"budget {neg['attack']['budget']}, not {settings['budget']}")
    missing = [a for a in attacks if a not in neg["attack"]["attacks"]]
    if missing:
        problems.append(f"no attack of the kind {', '.join(missing)}")
    u, neg_u = int(settings["watermark"]["u"]), int(neg["watermark"]["u"])
    if neg_u != u:
        # Unlike unattacked reads, an attacked read of a longer text cannot be cut to stand for a
        # shorter one: after a deletion a 200-token text still gives u real bits where a u-token
        # text gives fewer, so the two lengths would be calibrated on different reads.
        problems.append(f"its texts have u={neg_u}; this run has u={u}, and attacked texts must have the same length")
    if problems:
        raise ValueError(f"{folder} cannot serve as negatives: " + "; ".join(problems))
    baseline, attacked = rescore_saved(folder, attacks, scorer)
    if baseline["prompt_number"].isna().any():
        raise ValueError(f"{folder} has texts without a prompt number (made before 2026-12): "
                         f"they cannot be split into calibration and test halves")
    return baseline, attacked


def _evaluate_setting(positives: pd.DataFrame, true_column: str, negatives: pd.DataFrame | None,
                      target: float) -> dict:
    """Three outcomes of the non-skipped watermarked texts, at a threshold set on the negatives."""
    live = positives[~positives["skipped"]] if "skipped" in positives.columns else positives
    unique = acceptable(pd.to_numeric(live["distance"]), pd.to_numeric(live["runner_up_distance"]))
    result = {"skipped": int(len(positives) - len(live))}
    threshold = None
    if negatives is not None:
        neg = negatives[~negatives["skipped"]] if "skipped" in negatives.columns else negatives
        neg_unique = acceptable(pd.to_numeric(neg["distance"]), pd.to_numeric(neg["runner_up_distance"]))
        calibration = calibration_mask(pd.to_numeric(neg["prompt_number"]))
        chosen = threshold_at_most(pd.to_numeric(neg["distance"])[calibration], neg_unique[calibration], target)
        threshold = chosen.value
        k, n = false_positives(pd.to_numeric(neg["distance"])[~calibration], neg_unique[~calibration], threshold)
        result.update(chosen.record())
        result["test_fpr"] = rate_record(k, n)
        result["negatives_skipped"] = int(len(negatives) - len(neg))
    counts = outcomes(pd.to_numeric(live[true_column]), pd.to_numeric(live["recovered_watermark"]),
                      pd.to_numeric(live["distance"]), unique, threshold)
    result["outcomes"] = outcome_record(counts)
    result["_counts"] = counts
    result["threshold"] = threshold
    return result


def evaluate_outcomes(baseline_df: pd.DataFrame, attack_results: dict[str, pd.DataFrame],
                      negatives: tuple[pd.DataFrame, dict[str, pd.DataFrame]] | None, target: float) -> dict:
    """Per setting (no attack, then each attack): threshold, FPR on the test half, three outcomes."""
    neg_baseline, neg_attacks = negatives if negatives is not None else (None, {})
    settings = {"No Attack": _evaluate_setting(baseline_df, "watermark", neg_baseline, target)}
    for name, detail in attack_results.items():
        settings[name] = _evaluate_setting(detail, "original_watermark", neg_attacks.get(name), target)
    return settings


def outcome_section(evaluation: dict, negatives_folder: str | None, target: float) -> list[str]:
    """The outcome lines of results.txt."""
    if negatives_folder:
        lines = [f"Outcomes at FPR <= {target * 100:.2f}% (negatives: {negatives_folder}; per setting, odd prompt",
                 "numbers set the threshold and even ones measure the FPR). A read is accepted when its nearest",
                 "ID is unique (a tie is a rejection) and within the threshold. Shares are of the texts that",
                 "were not skipped; intervals: 95% Wilson."]
    else:
        lines = ["Outcomes at no threshold (no --negatives given): a read is accepted when its nearest ID is",
                 "unique (a tie is a rejection). Shares are of the texts that were not skipped; intervals: 95% Wilson."]
    for name, entry in evaluation.items():
        lines.append(f"  {name}: skipped {entry['skipped']}"
                     + ("" if entry["threshold"] is None and not negatives_folder else
                        f" | threshold {'no limit' if entry['threshold'] is None else entry['threshold']}"))
        if "test_fpr" in entry:
            lines.append(f"    calibration FPR: {format_rate(entry['calibration_fpr']['k'], entry['calibration_fpr']['n'])}")
            lines.append(f"    test FPR:        {format_rate(entry['test_fpr']['k'], entry['test_fpr']['n'])}")
        lines += outcome_lines(entry["_counts"], indent="    ")
    return lines


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _shorten_model_name(name: str) -> str:
    """Shorten HuggingFace model name for display."""
    return name.split("/")[-1] if "/" in name else name


def write_detail_csvs(
    baseline_df: pd.DataFrame,
    attack_results: dict[str, pd.DataFrame],
    output_dir: str,
) -> None:
    """Write the read of the unattacked texts and one detail CSV per attack."""
    baseline_df.to_csv(os.path.join(output_dir, BASELINE_CSV), index=False)
    for attack_name, df in attack_results.items():
        csv_path = os.path.join(output_dir, f"detail_{attack_name}.csv")
        df.to_csv(csv_path, index=False)


def write_attack_config(settings: dict, scorer: Scorer, attacks: list[str], output_dir: str) -> None:
    """What a later --from-attacks needs to score this folder again, and what made it."""
    content = {
        "source_run": settings["source_run"],
        "rescored_from": settings.get("rescored_from"),
        "model": settings["model"],
        "device": settings["device"],
        "watermark": settings["watermark"],
        "attack": {
            "budget": settings["budget"],
            "seed": settings["seed"],
            "attacks": attacks,
            "seed_offsets": {name: ATTACK_SEED_OFFSETS[name] for name in attacks},
            "paraphrase_model": settings.get("paraphrase_model"),
            "paraphrase_provider": settings.get("paraphrase_provider"),
            "paraphrase_thinking": settings.get("paraphrase_thinking"),
        },
        "scoring": {
            "distance": scorer.distance,
            "length_policy": scorer.length_policy,
            "short_reads": scorer.short_reads,
            "policy_name": scorer.policy_name(),
        },
    }
    with open(os.path.join(output_dir, ATTACK_CONFIG), "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2)


def _mean(series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.mean()) if len(values) > 0 else 0.0


def write_results_txt(
    settings: dict,
    scorer: Scorer,
    baseline: dict,
    attack_results: dict[str, pd.DataFrame],
    output_dir: str,
    outcome_lines_: list[str] | None = None,
) -> None:
    """Write summary results text file."""
    wm = settings["watermark"]
    model_name = _shorten_model_name(settings["model"])
    budget = settings["budget"]

    lines = [
        "=" * 70,
        "Word-Level Attack Robustness Analysis",
        "=" * 70,
        "",
        f"Experiment:  {settings['source_run']}",
        *([f"Attacks from: {settings['rescored_from']} (scored again, not attacked again)"]
          if settings.get("rescored_from") else []),
        f"Model:       {model_name}",
        f"Parameters:  n={wm['n']}, u={wm['u']}, distance={scorer.distance}",
        *([f"Unit:        {distance_unit_note(scorer.distance)}"] if distance_unit_note(scorer.distance) else []),
        f"Length:      {scorer.describe()}",
        f"Budget:      {budget} ({budget * 100:.0f}% of tokens)",
        f"Seed:        {settings['seed']}",
        *([f"Paraphrase:  {settings['paraphrase_model']}"
           + (f" at {settings['paraphrase_provider']}" if settings.get("paraphrase_provider") else "")
           + (f", thinking {settings['paraphrase_thinking']}" if settings.get("paraphrase_thinking") else "")]
          if settings.get("paraphrase_model") else []),
        "",
        "-" * 70,
        f"{'Attack':<16} {'Samples':>8} {'Skipped':>8} {'Match Rate':>12} {'Avg Dist':>10}",
        "-" * 70,
    ]

    # Baseline row
    lines.append(
        f"{'No Attack':<16} {baseline['total']:>8} {'0':>8} "
        f"{baseline['match_rate'] * 100:>11.1f}% {baseline['avg_distance']:>10.1f}"
    )

    # Attack rows
    for attack_name, df in attack_results.items():
        total = len(df)
        skipped = int(df["skipped"].sum())
        non_skipped = df[~df["skipped"]]
        searched = non_skipped[pd.to_numeric(non_skipped["distance"]) >= 0]
        matches = int(non_skipped["success"].sum()) if len(non_skipped) > 0 else 0
        match_rate = matches / total if total > 0 else 0.0
        avg_dist = _mean(searched["distance"])

        lines.append(
            f"{attack_name:<16} {total:>8} {skipped:>8} "
            f"{match_rate * 100:>11.1f}% {avg_dist:>10.1f}"
        )

    lines.extend([
        "-" * 70,
        "",
        "Token budget details (non-skipped samples):",
    ])

    for attack_name, df in attack_results.items():
        non_skipped = df[~df["skipped"]]
        if len(non_skipped) > 0:
            avg_affected = _mean(non_skipped["tokens_affected"])
            avg_total = _mean(non_skipped["total_tokens"])
            actual_pct = (avg_affected / avg_total * 100) if avg_total > 0 else 0.0
            lines.append(
                f"  {attack_name}: avg {avg_affected:.1f} / {avg_total:.1f} tokens affected "
                f"({actual_pct:.1f}% actual vs {budget * 100:.0f}% target)"
            )

    lines.extend([
        "",
        "What the decoder saw (non-skipped samples). Edit distances are measured between the",
        "read of the attacked text and the read of the original text, in tokens and in bits:",
    ])
    for attack_name, df in attack_results.items():
        non_skipped = df[~df["skipped"]]
        if len(non_skipped) > 0:
            read_lengths = pd.to_numeric(non_skipped["read_length"])
            lines.append(
                f"  {attack_name}: avg token edit distance {_mean(non_skipped['token_edit_distance']):.1f}, "
                f"avg bit edit distance {_mean(non_skipped['bit_edit_distance']):.1f}, "
                f"avg read {read_lengths.mean():.1f} bits; "
                f"longer than u: {int((read_lengths > wm['u']).sum())}, "
                f"shorter: {int((read_lengths < wm['u']).sum())}, "
                f"cut: {int((pd.to_numeric(non_skipped['cut_bits']) > 0).sum())}, "
                f"zeros added: {int((pd.to_numeric(non_skipped['padded_bits']) > 0).sum())}, "
                f"not searched: {int(non_skipped['decoder_note'].astype(str).str.endswith('not searched').sum())}"
            )

    if outcome_lines_:
        lines.extend(["", *outcome_lines_])
    lines.append("")

    txt_path = os.path.join(output_dir, "results.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Also print to console
    print("\n".join(lines))


def create_bar_chart(
    baseline: dict,
    attack_results: dict[str, pd.DataFrame],
    args: argparse.Namespace,
    config: dict,
    output_dir: str,
) -> None:
    """Create bar chart showing match rate per attack type."""
    labels = ["No Attack"]
    match_rates = [baseline["match_rate"] * 100]

    for attack_name, df in attack_results.items():
        total = len(df)
        non_skipped = df[~df["skipped"]] if "skipped" in df.columns else df
        matches = int(non_skipped["success"].sum()) if len(non_skipped) > 0 else 0
        rate = matches / total * 100 if total > 0 else 0.0
        labels.append(attack_name.capitalize())
        match_rates.append(rate)

    wm = config["watermark"]
    model_name = _shorten_model_name(config["model"]["name"])

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = ["#2ecc71"] + ["#e74c3c"] * len(attack_results)
    bars = ax.bar(labels, match_rates, color=colors, edgecolor="black", linewidth=0.5)

    # Add value labels on bars
    for bar, rate in zip(bars, match_rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            f"{rate:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    ax.set_ylabel("Match Rate (%)")
    ax.set_title(
        f"Watermark Robustness — {model_name}\n"
        f"n={wm['n']}, u={wm['u']}, budget={args.attack_budget * 100:.0f}%"
    )
    ax.set_ylim(0, min(max(match_rates) + 15, 105))
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    png_path = os.path.join(output_dir, "robustness.png")
    fig.savefig(png_path, dpi=300)
    print(f"Plot saved: {png_path}")

    if args.show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _build_scorer(settings: dict, distance: str, args: argparse.Namespace) -> Scorer:
    """Build (or load from cache) the codebook of the run and its search for one distance."""
    wm = settings["watermark"]
    if args.verbose:
        print("Building codebook...")

    if wm["codeword_generation"] == "rng":
        generator_cls = RNGCodewordGenerator
        generator_kwargs: dict = {}
    elif wm["codeword_generation"] == "linear":
        generator_cls = LinearCodeGenerator
        generator_kwargs = {}
    else:
        generator_cls = BCHCodewordGenerator
        generator_kwargs = {"m": wm["bch_m"]}

    if distance == "hamming" and args.length_policy == "full":
        print("Error: Hamming distance is only defined between two sequences of the same length, so it cannot "
              "search a full read that is longer than u. Use --length-policy cut, or a Levenshtein distance.",
              file=sys.stderr)
        sys.exit(2)

    base_codebook = CodebookBase(
        n=wm["n"],
        u=wm["u"],
        secret_key=wm["secret_key"],
        generator_cls=generator_cls,
        generator_kwargs=generator_kwargs,
    )

    codebook, codebooks = build_search_codebook(base_codebook, distance, args.num_gpus)
    if args.verbose and codebooks:
        print(f"Triton search across {len(codebooks)} GPU{'s' if len(codebooks) > 1 else ''}")

    return Scorer(codebook, codebooks, base_codebook, wm["u"], distance, args.length_policy, args.short_reads)


def _attack_run(args: argparse.Namespace) -> tuple[dict, Scorer, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Attack the texts of a run, read the attacked texts and score them."""
    # ------------------------------------------------------------------
    # 1. Load experiment
    # ------------------------------------------------------------------
    experiment = load_experiment(args.input_dir)
    config = experiment["config"]
    generations_df = experiment["generations"]

    wm = config["watermark"]
    model_name = config["model"]["name"]
    n, u = wm["n"], wm["u"]
    distance = args.distance or wm.get("distance", "hamming")

    # Device must match the original experiment so torch.randperm produces
    # identical green/red token splits (CPU vs CUDA RNG differ).
    experiment_device = config.get("experiment", {}).get("device", "cpu")
    if experiment_device.startswith("cuda") and not torch.cuda.is_available():
        print("Warning: experiment used CUDA but no GPU available — decoded bits will differ!")
        experiment_device = "cpu"

    settings = {
        "source_run": args.input_dir,
        "rescored_from": None,
        "model": model_name,
        "device": experiment_device,
        "watermark": {
            "n": n,
            "u": u,
            "secret_key": wm["secret_key"],
            "green_fraction": wm.get("green_fraction", 0.5),
            "codeword_generation": wm.get("codeword_generation", "rng"),
            "bch_m": wm.get("bch_m", None),
            "bias": wm.get("bias"),
        },
        "budget": args.attack_budget,
        "seed": args.seed,
        "paraphrase_model": args.paraphrase_model if "paraphrase" in args.attacks else None,
        "paraphrase_provider": args.paraphrase_provider if "paraphrase" in args.attacks else None,
        "paraphrase_thinking": args.paraphrase_thinking if "paraphrase" in args.attacks else None,
    }

    # Filter to rows with valid generated_text
    mask = generations_df["generated_text"].notna() & (generations_df["generated_text"].astype(str) != "")
    working_df = generations_df[mask].reset_index(drop=True)

    if working_df.empty:
        print("Error: No valid generated_text found in generations.csv")
        sys.exit(1)

    if args.verbose:
        print(f"Experiment: {args.input_dir}")
        print(f"  Model: {model_name}")
        print(f"  n={n}, u={u}, distance={distance}, codeword_generation={settings['watermark']['codeword_generation']}")
        print(f"  Samples: {len(working_df)}")
        print(f"  Attack budget: {args.attack_budget} ({args.attack_budget * 100:.0f}%)")
        print(f"  Attacks: {', '.join(args.attacks)}")

    # ------------------------------------------------------------------
    # 2. Create decoder (tokenizer-only)
    # ------------------------------------------------------------------
    if args.verbose:
        print("\nLoading decoder...")
    decoder = LLMWatermarkDecoder(
        model_name=model_name,
        secret_key=wm["secret_key"],
        n=n,
        u=u,
        green_list_fraction=settings["watermark"]["green_fraction"],
        device=experiment_device,
    )

    # ------------------------------------------------------------------
    # 3. Build codebook
    # ------------------------------------------------------------------
    scorer = _build_scorer(settings, distance, args)
    if args.verbose:
        print(f"  Length policy: {scorer.describe()}")

    # ------------------------------------------------------------------
    # 4. Compute baseline
    # ------------------------------------------------------------------
    if args.verbose:
        print("\nComputing baseline (no attack)...")
    originals = read_originals(working_df, decoder, verbose=args.verbose)
    baseline_df = score_baseline(originals, scorer)

    # ------------------------------------------------------------------
    # 5. Prepare attack resources
    # ------------------------------------------------------------------
    nltk_needed = []
    if "synonym" in args.attacks:
        nltk_needed.extend(["taggers/averaged_perceptron_tagger_eng", "corpora/wordnet"])
    if "insertion" in args.attacks:
        nltk_needed.append("corpora/words")

    if nltk_needed:
        if args.verbose:
            print("\nDownloading NLTK data...")
        _ensure_nltk_data(nltk_needed)

    # Build word pool for insertion
    word_pool = None
    if "insertion" in args.attacks:
        from nltk.corpus import words
        word_pool = words.words()
        if args.verbose:
            print(f"  Word pool: {len(word_pool)} words from NLTK corpus")

    # The service that paraphrases
    service = None
    if "paraphrase" in args.attacks:
        service = ChatService(args.paraphrase_model, args.api_key, args.api_base_url,
                              args.paraphrase_provider, args.paraphrase_thinking)

    # ------------------------------------------------------------------
    # 6. Run attacks
    # ------------------------------------------------------------------
    if args.verbose:
        print("\nRunning attacks...")

    attack_results = evaluate_attacks(
        generations_df=working_df,
        decoder=decoder,
        originals=originals,
        scorer=scorer,
        attack_budget=args.attack_budget,
        attacks=args.attacks,
        seed=args.seed,
        word_pool=word_pool,
        service=service,
        paraphrase_timeout=args.paraphrase_timeout,
        paraphrase_workers=args.paraphrase_workers,
        verbose=args.verbose,
    )
    return settings, scorer, baseline_df, attack_results


def _rescore_run(args: argparse.Namespace) -> tuple[dict, Scorer, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Score the attacked texts of an earlier run of this script again."""
    folder = Path(args.from_attacks)
    config_path = folder / ATTACK_CONFIG
    if not config_path.is_file():
        print(f"Error: {config_path} not found. --from-attacks needs a folder written by this script "
              f"since 2026-12, which saves the attacked bits.", file=sys.stderr)
        sys.exit(1)
    with open(config_path, encoding="utf-8") as f:
        stored = json.load(f)

    settings = {
        "source_run": stored["source_run"],
        "rescored_from": args.from_attacks,
        "model": stored["model"],
        "device": stored["device"],
        "watermark": stored["watermark"],
        "budget": stored["attack"]["budget"],
        "seed": stored["attack"]["seed"],
        "paraphrase_model": stored["attack"].get("paraphrase_model"),
        "paraphrase_provider": stored["attack"].get("paraphrase_provider"),
        "paraphrase_thinking": stored["attack"].get("paraphrase_thinking"),
    }
    distance = args.distance or stored["scoring"]["distance"]
    if args.verbose:
        wm = settings["watermark"]
        print(f"Scoring the attacks saved in {args.from_attacks} again")
        print(f"  Run: {settings['source_run']}, model {settings['model']}")
        print(f"  n={wm['n']}, u={wm['u']}, distance={distance} (first scored with {stored['scoring']['distance']})")

    scorer = _build_scorer(settings, distance, args)
    if args.verbose:
        print(f"  Length policy: {scorer.describe()}")
    baseline_df, attack_results = rescore_saved(folder, args.attacks, scorer)
    return settings, scorer, baseline_df, attack_results


def main():
    args = parse_args()
    paths.ensure_directories()

    if args.from_attacks:
        settings, scorer, baseline_df, attack_results = _rescore_run(args)
    else:
        settings, scorer, baseline_df, attack_results = _attack_run(args)
    baseline = baseline_summary(baseline_df)

    if args.verbose:
        print(f"  Baseline match rate: {baseline['match_rate'] * 100:.1f}%")
        print(f"  Baseline avg distance: {baseline['avg_distance']:.1f}")

    # ------------------------------------------------------------------
    # 7. Create output directory and write results
    # ------------------------------------------------------------------
    wm = settings["watermark"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    budget_str = str(settings["budget"]).replace(".", "p")
    again = f"_rescored-{scorer.distance}-{scorer.policy_name()}" if args.from_attacks else ""
    run_dir_name = f"word_attack_n{wm['n']}_u{wm['u']}_budget-{budget_str}{again}_{timestamp}"
    run_save_dir = paths.run_dir(args.output_dir, run_dir_name, args.save_dir)

    if args.verbose:
        print(f"\nSaving results to: {run_save_dir}")

    write_detail_csvs(baseline_df, attack_results, run_save_dir)
    write_attack_config(settings, scorer, list(attack_results), run_save_dir)
    negatives = None
    if args.negatives:
        negatives = load_attack_negatives(Path(args.negatives), settings, scorer, list(attack_results))
    evaluation = evaluate_outcomes(baseline_df, attack_results, negatives, args.fpr_target)
    write_results_txt(settings, scorer, baseline, attack_results, run_save_dir,
                      outcome_section(evaluation, args.negatives, args.fpr_target))
    with open(os.path.join(run_save_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"negatives": args.negatives, "target_fpr": args.fpr_target if args.negatives else None,
                   "length_policy": scorer.policy_name(), "distance": scorer.distance,
                   "settings": {name: {k: v for k, v in entry.items() if k != "_counts"}
                                for name, entry in evaluation.items()}}, f, indent=2)
    # the chart takes the budget from the arguments and the sizes from a run's config
    args.attack_budget = settings["budget"]
    create_bar_chart(baseline, attack_results, args, {"watermark": wm, "model": {"name": settings["model"]}}, run_save_dir)

    print(f"\nDone. Results saved to: {run_save_dir}")

    # A paraphrase call that failed is skipped and counted as a miss. A few are harmless;
    # many would lower the match rate without anyone noticing. (A text too short to
    # attack is skipped too, but that is not a failed call.)
    paraphrased = attack_results.get("paraphrase")
    if paraphrased is not None and len(paraphrased) > 0 and "skipped" in paraphrased.columns:
        failed = int((paraphrased["skipped"] & (paraphrased["skip_reason"] != "text too short")).sum())
        failure_rate = failed / len(paraphrased)
        if failure_rate > args.max_failure_rate:
            print(
                f"\nERROR: {failed} of {len(paraphrased)} paraphrase calls failed ({failure_rate:.1%}); "
                f"--max-failure-rate allows {args.max_failure_rate:.1%}. They are counted as misses, so "
                f"the paraphrase row above is not usable as it is. The files were written all the same.",
                file=sys.stderr,
            )
            sys.exit(3)


if __name__ == "__main__":
    main()
