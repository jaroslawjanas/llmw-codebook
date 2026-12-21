"""Multi-GPU Triton search utilities for scripts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np


def resolve_triton_gpu_count(requested: int) -> int:
    """Resolve requested GPU count to actual available GPUs.

    Args:
        requested: Number of GPUs requested (0 = all available).

    Returns:
        Actual number of GPUs to use (>= 1).
    """
    import torch

    available = torch.cuda.device_count()
    if available == 0:
        raise RuntimeError("No CUDA GPUs available for Triton search")
    if requested == 0:
        return available
    return min(requested, available)


def create_triton_codebooks(base_codebook, num_gpus: int) -> list:
    """Create CodebookLevenshteinTriton instances across GPUs.

    Args:
        base_codebook: CodebookBase instance.
        num_gpus: Number of GPUs to use.

    Returns:
        List of CodebookLevenshteinTriton instances, one per GPU.
    """
    from src.codebooks import CodebookLevenshteinTriton

    return [
        CodebookLevenshteinTriton(base_codebook, device=f"cuda:{i}")
        for i in range(num_gpus)
    ]


def build_search_codebook(base_codebook, distance: str, num_gpus: int = 0) -> tuple[object, list | None]:
    """The search for a distance name (src/codebooks/distances.py) over a base codebook.

    Returns (codebook, codebooks): codebooks holds one search per card for the GPU distances and is
    None for the CPU ones; pass both to search_with_runner_up. An unknown name raises ValueError,
    so no script falls back to another distance without saying so.
    """
    from src.codebooks import (
        CodebookHamming,
        CodebookLevenshtein,
        CodebookWeightedLevenshtein,
        CodebookWeightedLevenshteinTriton,
    )
    from src.codebooks.distances import indel_cost_of, is_triton, is_weighted, parse_distance

    try:
        name = parse_distance(distance)
    except Exception as exc:  # argparse.ArgumentTypeError
        raise ValueError(str(exc)) from None
    if name == "hamming":
        return CodebookHamming(base_codebook), None
    if name == "levenshtein":
        return CodebookLevenshtein(base_codebook), None
    if name == "levenshtein-triton":
        codebooks = create_triton_codebooks(base_codebook, resolve_triton_gpu_count(num_gpus))
        return codebooks[0], codebooks
    if is_weighted(name):
        cost = indel_cost_of(name)
        if is_triton(name):
            codebooks = [CodebookWeightedLevenshteinTriton(base_codebook, cost, device=f"cuda:{i}")
                         for i in range(resolve_triton_gpu_count(num_gpus))]
            return codebooks[0], codebooks
        return CodebookWeightedLevenshtein(base_codebook, cost), None
    raise ValueError(f"no search for the distance {name!r}")


def multi_gpu_triton_batch_search(
    codebooks: list,
    queries: list[np.ndarray] | np.ndarray,
    *,
    distances_only: bool = False,
    top_k: int = 1,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run batch Levenshtein search across multiple Triton codebook instances.

    Distributes queries round-robin across GPUs and merges results.
    For a single codebook, delegates directly without threading overhead.

    Args:
        codebooks: List of CodebookLevenshteinTriton instances (one per GPU).
        queries: List of 1D uint8 arrays or 2D (B, length) uint8 array.
        distances_only: If True, return only distances.
        top_k: Number of closest entries per query.

    Returns:
        top_k == 1: same as find_closest_match_batch with (B,) shaped arrays.
        top_k > 1: same but with (B, top_k) shaped arrays.
    """
    num_gpus = len(codebooks)
    n_queries = len(queries)

    # Single GPU: no threading overhead
    if num_gpus <= 1:
        return codebooks[0].find_closest_match_batch(
            queries, distances_only=distances_only, top_k=top_k,
        )

    # Distribute queries round-robin across GPUs
    per_gpu_queries: list[list] = [[] for _ in range(num_gpus)]
    per_gpu_indices: list[list[int]] = [[] for _ in range(num_gpus)]
    for i in range(n_queries):
        gpu_id = i % num_gpus
        per_gpu_queries[gpu_id].append(queries[i])
        per_gpu_indices[gpu_id].append(i)

    def search_on_gpu(gpu_id: int):
        q = per_gpu_queries[gpu_id]
        if not q:
            return gpu_id, None
        # Stack into 2D array if all same length (common case)
        if isinstance(queries, np.ndarray) and queries.ndim == 2:
            q = np.stack(q)
        return gpu_id, codebooks[gpu_id].find_closest_match_batch(
            q, distances_only=distances_only, top_k=top_k,
        )

    # Run in parallel — Triton releases GIL during kernel execution
    gpu_results: dict = {}
    with ThreadPoolExecutor(max_workers=num_gpus) as executor:
        futures = {executor.submit(search_on_gpu, gid): gid for gid in range(num_gpus)}
        for future in as_completed(futures):
            gid, result = future.result()
            if result is not None:
                gpu_results[gid] = result

    # Merge results back in original order
    out_shape = (n_queries,) if top_k <= 1 else (n_queries, top_k)

    if distances_only:
        out_distances = np.empty(out_shape, dtype=np.int32)
        for gid, dists in gpu_results.items():
            idx = np.array(per_gpu_indices[gid])
            out_distances[idx] = dists
        return out_distances
    else:
        out_indices = np.empty(out_shape, dtype=np.int64)
        out_watermarks = np.empty(out_shape, dtype=np.int64)
        out_distances = np.empty(out_shape, dtype=np.int32)
        for gid, (indices, watermarks, dists) in gpu_results.items():
            idx = np.array(per_gpu_indices[gid])
            out_indices[idx] = indices
            out_watermarks[idx] = watermarks
            out_distances[idx] = dists
        return out_indices, out_watermarks, out_distances


def search_with_runner_up(
    queries: list[np.ndarray],
    codebook,
    codebooks: list | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest ID, its distance and the runner-up distance for every query, with any back end.

    The runner-up distance is the distance of the second-closest codeword; it equals the best
    distance when two IDs tie for nearest, which the evaluation counts as a rejection.

    Args:
        queries: 1D uint8 bit arrays. A Hamming codebook needs every query to be u bits long;
            the Levenshtein back ends take any length.
        codebook: CodebookHamming, CodebookLevenshtein, CodebookLevenshteinTriton, or a weighted
            Levenshtein search (distances in half-steps); see build_search_codebook.
        codebooks: Triton codebooks on several cards; used instead of `codebook` when more than one.

    Returns:
        (watermark_ids, distances, runner_up_distances), each of shape (len(queries),).
    """
    from src.codebooks import CodebookHamming, CodebookLevenshtein

    n_queries = len(queries)
    if n_queries == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.astype(np.int32), empty.astype(np.int32)

    if isinstance(codebook, CodebookHamming):
        return codebook.find_closest_match_batch_with_runner_up(np.stack(queries))

    if isinstance(codebook, CodebookLevenshtein):
        import numba
        if n_queries < numba.get_num_threads():
            # The batch search runs one query per thread: a few queries are faster one by one,
            # each spread over all threads.
            rows = [codebook.find_closest_match_with_runner_up(q) for q in queries]
            return (np.array([r[1] for r in rows], dtype=np.int64),
                    np.array([r[2] for r in rows], dtype=np.int32),
                    np.array([r[3] for r in rows], dtype=np.int32))
        _, watermark_ids, distances = codebook.find_closest_match_batch(list(queries), top_k=2)
    elif codebooks and len(codebooks) > 1:
        _, watermark_ids, distances = multi_gpu_triton_batch_search(codebooks, list(queries), top_k=2)
    else:
        _, watermark_ids, distances = codebook.find_closest_match_batch(list(queries), top_k=2)

    watermark_ids = np.asarray(watermark_ids)
    distances = np.asarray(distances)
    if distances.ndim == 1:
        # every query was empty: every entry is equally far away, so every query ties
        return (watermark_ids.astype(np.int64), distances.astype(np.int32), distances.astype(np.int32))
    return (watermark_ids[:, 0].astype(np.int64), distances[:, 0].astype(np.int32),
            distances[:, 1].astype(np.int32))
