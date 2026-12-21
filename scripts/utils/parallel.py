"""
Parallel BCH decode utilities using multiprocessing Pool.

Uses the Pool initializer pattern to create one BCHCodec per worker process,
avoiding the ~10s galois.BCH() constructor cost per task and sidestepping
pickling issues with galois objects.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from typing import Optional

import numpy as np
from tqdm import tqdm


# ---- Module-level worker state (set by _init_worker) ----

_worker_codec = None  # BCHCodec instance, one per worker process


def _init_worker(n: int, u: int, bch_m: Optional[int]) -> None:
    """Pool initializer: create BCHCodec in each worker process."""
    global _worker_codec

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    from src.bch_codec import BCHCodec
    _worker_codec = BCHCodec(n=n, u=u, bch_m=bch_m)


# Random words per chunk when the random negatives are drawn. It is fixed, so that
# the words do not depend on how many workers a machine has.
NEGATIVE_CHUNK = 100


# ---- Worker functions (module-level for pickling) ----

def _codec_parameters_worker(_: object = None) -> dict:
    p = _worker_codec.params
    return {"m": p.m, "n0": p.n0, "k": p.k, "t": p.t, "padding": p.padding, "shortening": p.shortening}


def _decode_words_worker(words: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """BCH-decode a block of words: (payload found, bit_errors) per word."""
    found = np.empty(len(words), dtype=np.int64)
    errors = np.empty(len(words), dtype=np.int64)
    for i, word in enumerate(words):
        found[i], errors[i] = _worker_codec.decode_int(word)
    return found, errors


def _attack_words_worker(args: tuple) -> tuple:
    """Attack every word of a block with one attack and budget, then BCH-decode it.

    args: (tag, attack_type, budget, words, seed_entropy). The words are attacked in
    order with one random stream, np.random.default_rng(seed_entropy).
    """
    tag, attack_type, budget, words, seed_entropy = args
    from scripts.attack_robustness import ATTACKS
    attack_fn = ATTACKS[attack_type]
    rng = np.random.default_rng(seed_entropy)
    found = np.empty(len(words), dtype=np.int64)
    errors = np.empty(len(words), dtype=np.int64)
    for i, word in enumerate(words):
        found[i], errors[i] = _worker_codec.decode_int(attack_fn(word, budget, rng))
    return tag, attack_type, budget, found, errors


# ---- Public API ----

def create_bch_pool(
    n: int,
    u: int,
    workers: int,
    bch_m: Optional[int] = None,
) -> mp.Pool:
    """
    Create a multiprocessing Pool with BCHCodec-initialized workers.

    Each worker process creates its own BCHCodec instance at init time,
    paying the ~10s galois.BCH() constructor cost once per worker.

    Args:
        n: Watermark message length in bits
        u: Codeword length in bits
        workers: Number of worker processes
        bch_m: Optional BCH field degree (auto-select if None)

    Returns:
        Initialized Pool (use as context manager)
    """
    ctx = mp.get_context('spawn')
    return ctx.Pool(workers, initializer=_init_worker, initargs=(n, u, bch_m))


def codec_parameters(pool: mp.Pool) -> dict:
    """The BCH code the pool's workers decode with: m, n0, k, t, padding, shortening."""
    return pool.apply(_codec_parameters_worker, (None,))


def random_negative_words(u: int, z: int, seed: int) -> np.ndarray:
    """z random words of u bits: the random negatives, depending on (u, z, seed) only.

    They come in chunks of NEGATIVE_CHUNK words, each chunk with a random stream of its
    own spawned from `seed`. The spawned SeedSequence is used whole: its "entropy" alone
    is the parent's seed, the same for every chunk, and seeding with it once made all
    chunks draw the same words. These are the words the scripts drew before they kept
    the words themselves, so their bit_errors are unchanged.
    """
    sizes = [NEGATIVE_CHUNK] * (z // NEGATIVE_CHUNK)
    if z % NEGATIVE_CHUNK:
        sizes.append(z % NEGATIVE_CHUNK)
    child_seeds = np.random.SeedSequence(seed).spawn(len(sizes))
    words = np.empty((z, u), dtype=np.uint8)
    row = 0
    for size, child in zip(sizes, child_seeds):
        rng = np.random.default_rng(child)
        for _ in range(size):
            words[row] = rng.integers(0, 2, size=u, dtype=np.uint8)
            row += 1
    return words


def decode_words_parallel(
    pool: mp.Pool,
    words: np.ndarray,
    desc: str = "Decoding",
    block: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """BCH-decode every row of `words` (shape (N, u)) in the pool.

    Returns (payload found, bit_errors), one entry per word, in the order of the words.
    """
    words = np.asarray(words, dtype=np.uint8)
    if len(words) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    blocks = [words[i:i + block] for i in range(0, len(words), block)]
    found, errors = [], []
    for block_found, block_errors in tqdm(pool.imap(_decode_words_worker, blocks), total=len(blocks), desc=desc):
        found.append(block_found)
        errors.append(block_errors)
    return np.concatenate(found), np.concatenate(errors)


def attack_and_decode_parallel(pool: mp.Pool, jobs: list[tuple], desc: str = "Attack evaluation") -> dict:
    """Run attack jobs in the pool.

    jobs: (tag, attack_type, budget, words, seed_entropy) tuples, see _attack_words_worker.
    Returns {(tag, attack_type, budget): (payload found, bit_errors)}.
    """
    out = {}
    for tag, attack_type, budget, found, errors in tqdm(
        pool.imap_unordered(_attack_words_worker, jobs), total=len(jobs), desc=desc,
    ):
        out[(tag, attack_type, budget)] = (found, errors)
    return out


def resolve_workers(workers: int) -> int:
    """Resolve worker count: 0 = auto (cpu_count), otherwise use as-is."""
    if workers == 0:
        return os.cpu_count() or 1
    return workers
