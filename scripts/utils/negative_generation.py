"""Negatives: what the decoder finds in reads that carry no watermark.

Two sources, used by auroc.py and matchrate_at_fpr.py:

- random: z random bit strings, searched against the codebook (cached under cache/scripts/).
- generated: the reads of texts generated without a watermark, i.e. runs of main.py with
  --bias 0. Such a text depends only on the model, the prompts and the decoding settings, not on
  n, u, the key or the codebook, so one run serves every payload size, every decoder and every
  u up to its own: bit i depends only on tokens i and i-1, so the first u bits of a longer read
  are what a u-token text gives.

Both return, per negative, the distance of the nearest codeword and the runner-up distance, so
the tie rule applies to negatives as it does to watermarked texts.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from tqdm import tqdm

import src.paths as paths
from scripts.utils.loading import BIT_STRING_COLUMNS, discover_experiments
from scripts.utils.search import (
    create_triton_codebooks,
    resolve_triton_gpu_count,
    search_with_runner_up,
)
from src.codebooks import (
    BCHCodewordGenerator,
    CodebookBase,
    CodebookHamming,
    CodebookLevenshtein,
    LinearCodeGenerator,
    RNGCodewordGenerator,
)


def _build_cache_basename(
    prefix: str,
    n: int,
    u: int,
    z: int,
    seed: int,
    secret_key: str,
    codeword_generation: str,
    distance: str,
    bch_m: int | None,
) -> str:
    """Build a deterministic cache filename base from params (no extension)."""
    distance_norm = distance.replace("-triton", "")
    parts = [
        prefix,
        f"c-{codeword_generation}",
        f"n{n}",
        f"u{u}",
        f"z{z}",
        f"seed{seed}",
        f"sk-{secret_key}",
        distance_norm,
    ]
    if codeword_generation == "bch":
        m_tag = "auto" if bch_m is None else str(bch_m)
        parts.append(f"bchm{m_tag}")
    return "_".join(parts)


def _build_cache_config(
    n: int,
    u: int,
    z: int,
    seed: int,
    secret_key: str,
    codeword_generation: str,
    distance: str,
    bch_m: int | None,
) -> dict:
    """Build the config dict stored alongside the cached NPZ."""
    return {
        "n": n,
        "u": u,
        "z": z,
        "seed": seed,
        "secret_key": secret_key,
        "codeword_generation": codeword_generation,
        "distance": distance,
        "bch_m": bch_m,
        # caches written before 2026-12 hold distances only; they are not reused
        "runner_up": True,
    }


def _validate_cache_config(cached: dict, current: dict) -> bool:
    """Check that all fields in current match cached."""
    for key in current:
        if cached.get(key) != current[key]:
            return False
    return True


def generate_negative_distances(
    n: int,
    u: int,
    secret_key: str,
    codeword_generation: str,
    distance: str,
    bch_m: int | None,
    z: int,
    seed: int,
    num_gpus: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Search z random binary sequences against the codebook.

    Args:
        n, u, secret_key, codeword_generation, distance, bch_m: Codebook params.
        z: Number of random negative samples.
        seed: Random seed.
        num_gpus: GPUs for Triton search (0 = all).

    Returns:
        (distances, runner_up_distances), each of shape (z,) dtype int32.
    """
    # Build generator
    if codeword_generation == "rng":
        generator_cls = RNGCodewordGenerator
        generator_kwargs: dict = {}
    elif codeword_generation == "linear":
        generator_cls = LinearCodeGenerator
        generator_kwargs = {}
    elif codeword_generation == "bch":
        generator_cls = BCHCodewordGenerator
        generator_kwargs = {"m": bch_m}
    else:
        raise ValueError(f"Unknown codeword_generation: {codeword_generation}")

    base_codebook = CodebookBase(
        n=n,
        u=u,
        secret_key=secret_key,
        generator_cls=generator_cls,
        generator_kwargs=generator_kwargs,
    )

    # Normalize distance name for experiment matching
    distance_norm = distance.replace("-triton", "")

    # Generate random bits
    print(f"Generating {z} random bit sequences...")
    rng = np.random.default_rng(seed)
    random_bits = rng.integers(0, 2, size=(z, u), dtype=np.uint8)

    # Search based on distance metric
    codebooks = None
    if distance_norm == "hamming":
        codebook = CodebookHamming(base_codebook)
    elif distance == "levenshtein-triton":
        num_gpus = resolve_triton_gpu_count(num_gpus)
        codebooks = create_triton_codebooks(base_codebook, num_gpus)
        codebook = codebooks[0]
        print(f"Running Triton search over {z} queries across {num_gpus} GPU{'s' if num_gpus > 1 else ''}...")
    else:  # levenshtein
        codebook = CodebookLevenshtein(base_codebook)
        print(f"Running batch Levenshtein search over {z} queries...")

    distances = np.empty(z, dtype=np.int32)
    runner_ups = np.empty(z, dtype=np.int32)
    chunk_size = min(5000, max(1000, z // 100))
    n_chunks = (z + chunk_size - 1) // chunk_size
    for i in tqdm(range(0, z, chunk_size), total=n_chunks, desc="Negative search", unit="chunk"):
        chunk = [random_bits[j] for j in range(i, min(i + chunk_size, z))]
        _, d, r = search_with_runner_up(chunk, codebook, codebooks)
        distances[i:i + len(chunk)] = d
        runner_ups[i:i + len(chunk)] = r
    return distances, runner_ups


def load_or_generate_negatives(
    prefix: str,
    n: int,
    u: int,
    secret_key: str,
    codeword_generation: str,
    distance: str,
    bch_m: int | None,
    z: int,
    seed: int,
    num_gpus: int,
    generate_fn: Callable[[], tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached random negatives or generate and cache them.

    Args:
        prefix: Cache key prefix (e.g. "auroc_negatives" or "fpr_negatives").
        generate_fn: Optional callable overriding the default generation.
                     If None, uses ``generate_negative_distances`` with the
                     same parameters.

    Returns:
        (distances, runner_up_distances), each of shape (z,) dtype int32.
    """
    paths.ensure_directories()
    basename = _build_cache_basename(
        prefix, n, u, z, seed, secret_key, codeword_generation, distance, bch_m,
    )
    npz_path = os.path.join(paths.SCRIPTS_CACHE_DIR, f"{basename}.npz")
    json_path = os.path.join(paths.SCRIPTS_CACHE_DIR, f"{basename}.json")
    current_config = _build_cache_config(
        n, u, z, seed, secret_key, codeword_generation, distance, bch_m,
    )

    # Try loading from cache
    if os.path.isfile(npz_path) and os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                cached_config = json.load(f)
            if _validate_cache_config(cached_config, current_config):
                with np.load(npz_path) as data:
                    distances = data["distances"]
                    runner_ups = data["runner_up_distances"]
                if len(distances) == z and len(runner_ups) == z:
                    print(f"Loaded negative distances from cache: {npz_path}")
                    return distances.astype(np.int32, copy=False), runner_ups.astype(np.int32, copy=False)
        except Exception:
            pass  # Fall through to generation

    # Generate from scratch
    if generate_fn is None:
        distances, runner_ups = generate_negative_distances(
            n=n, u=u, secret_key=secret_key,
            codeword_generation=codeword_generation,
            distance=distance, bch_m=bch_m,
            z=z, seed=seed, num_gpus=num_gpus,
        )
    else:
        distances, runner_ups = generate_fn()

    # Save cache
    try:
        np.savez_compressed(npz_path, distances=distances.astype(np.int32, copy=False),
                            runner_up_distances=runner_ups.astype(np.int32, copy=False))
        config_to_save = {**current_config, "timestamp": datetime.now().isoformat()}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(config_to_save, f, indent=2)
        print(f"Saved negative distances cache: {npz_path}")
    except Exception as e:
        print(f"Warning: failed to save cache: {e}")

    return distances, runner_ups


# ---------------------------------------------------------------------------
# Generated negatives: runs of main.py with --bias 0
# ---------------------------------------------------------------------------

def find_negative_runs(
    root: str | Path,
    model: str,
    secret_key: str,
    u: int,
    device: str,
    datasets: set[str] | None = None,
    decodings: set[tuple[float, float]] | None = None,
) -> tuple[list[Path], list[str]]:
    """The bias-0 runs under `root` whose texts can serve as negatives for a model.

    A run qualifies when it has the same model, the same secret key, the same device type (green
    lists differ between CPU and GPU) and at least u tokens; when given, also one of the datasets
    and one of the (temperature, top_p) decoding settings of the watermarked runs it is compared
    with. Returns (runs, reasons): reasons say why other bias-0 runs of the model were left out.
    """
    runs = discover_experiments(root)
    if runs.empty:
        return [], []
    candidates = runs[(runs["bias"] == 0) & (runs["model"] == model)]
    chosen, reasons = [], []
    for _, run in candidates.iterrows():
        name = Path(run["path"]).name
        if run["secret_key"] != str(secret_key):
            reasons.append(f"{name}: another secret key")
        elif run["device"] != device:
            reasons.append(f"{name}: read on {run['device']}, the watermarked runs on {device}")
        elif int(run["u"]) < u:
            reasons.append(f"{name}: u={run['u']} is shorter than u={u}")
        elif datasets is not None and run["dataset"] not in datasets:
            reasons.append(f"{name}: dataset {run['dataset']} is not one of the watermarked runs'")
        elif decodings is not None and (run["temperature"], run["top_p"]) not in decodings:
            reasons.append(f"{name}: decoding temperature={run['temperature']}, top_p={run['top_p']} "
                           f"differs from the watermarked runs'")
        else:
            chosen.append(Path(run["path"]))
    return chosen, reasons


def generated_negatives(
    run_dirs: list[Path],
    u: int,
    codebook,
    codebooks: list | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Search the reads of unwatermarked texts, cut to their first u bits.

    Reads come from generations.csv and from short_generations.csv: a text that ended before its
    run's own u can still have u bits or more. Reads with fewer than u bits are left out and
    counted.

    Returns:
        (table, info). The table has one row per negative: run, prompt_number, read_length,
        recovered_watermark, distance, runner_up_distance. info counts texts and short reads.
    """
    rows = []
    short = 0
    for run_dir in run_dirs:
        for file_name in ("generations.csv", "short_generations.csv"):
            path = Path(run_dir) / file_name
            if not path.is_file():
                continue
            table = pd.read_csv(path, dtype=BIT_STRING_COLUMNS)
            if "prompt_number" not in table.columns:
                raise ValueError(f"{path} has no prompt_number column (run made before 2026-12): "
                                 f"it cannot be split into calibration and test halves")
            for number, bits in zip(table["prompt_number"], table["decoded_codeword"].fillna("")):
                bits = str(bits)
                if len(bits) < u:
                    short += 1
                    continue
                rows.append({"run": Path(run_dir).name, "prompt_number": int(number), "read_length": len(bits),
                             "bits": np.frombuffer(bits[:u].encode("ascii"), dtype=np.uint8) - ord("0")})
    table = pd.DataFrame(rows, columns=["run", "prompt_number", "read_length", "bits"])
    if len(table):
        found, distances, runner_ups = search_with_runner_up(list(table["bits"]), codebook, codebooks)
    else:
        found = distances = runner_ups = np.empty(0, dtype=np.int64)
    table = table.drop(columns=["bits"])
    table["recovered_watermark"] = np.asarray(found, dtype=np.int64)
    table["distance"] = np.asarray(distances, dtype=np.int32)
    table["runner_up_distance"] = np.asarray(runner_ups, dtype=np.int32)
    table = table.sort_values(["run", "prompt_number"], kind="stable").reset_index(drop=True)
    info = {"runs": [Path(r).name for r in run_dirs], "texts": int(len(table)), "shorter_than_u": int(short)}
    return table, info
