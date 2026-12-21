"""
Weighted Levenshtein codebook search: a flipped bit costs 1, an inserted or deleted bit costs λ.

The distance from a read x (m bits) to a codeword y (u bits) is D(m, u) of

    D(i, 0) = i·λ,  D(0, j) = j·λ,
    D(i, j) = min(D(i-1, j) + λ, D(i, j-1) + λ, D(i-1, j-1) + [x_i != y_j]).

λ = 1 is the standard Levenshtein distance; a larger λ makes a shift of the alignment dearer, so
that an unrelated codeword can no longer look close through a deletion plus an insertion. λ must
be at least 1 and a multiple of 0.5: all costs are doubled (a flip 2, an insertion or deletion 2λ)
so the arithmetic stays in integers, and the distances returned are in these half-steps.

The search is exact. Myers' bit-parallel method, which makes the standard search fast, needs every
edit to cost 1, so a weighted search computes the table itself, over a band of diagonals only:

1. Bound. Take the two codewords nearest by standard Levenshtein distance (the fast search) and
   compute their weighted distances exactly. The larger one, U, is at least the runner-up's
   weighted distance (two distinct codewords are that close), and the smaller one is at least the
   best one's.
2. Band. A path that costs at most U has at most U // 2λ insertions plus deletions. With
   Δ = u - m, it has I insertions and D deletions with I - D = Δ, so it stays on the diagonals
   k = j - i from -⌊(U//2λ - Δ)/2⌋ to ⌊(U//2λ + Δ)/2⌋. The table is computed on those
   diagonals only, for every codeword.
3. Exactness. A codeword whose distance is at most U keeps its best path inside the band, so the
   band gives its distance exactly; any other codeword gets more than U from the band. The best
   and the runner-up are both at most U, so both come out exact.

At λ = 1 the standard search answers directly (distances doubled), unless the band is asked for.

Back ends: CodebookWeightedLevenshtein (Numba, CPU) and CodebookWeightedLevenshteinTriton (GPU).
The GPU kernel keeps one register per diagonal of the band. Triton has no arrays of registers, so
the kernel is written out as source for each band width (rounded up to a multiple of 8), stored
in a temporary folder and imported; Triton then compiles it like any other kernel.

Both read the uint64 Levenshtein index (codebook_..._metric-levenshtein.npz) of the standard
search, so no file is added to the cache.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import tempfile
from typing import List, Optional, Sequence, Tuple

import numpy as np
from numba import njit, prange

from .base import CodebookBase
from .levenshtein import (
    CodebookLevenshtein,
    _myers_levenshtein,
    _pack_bits_to_uint64,
    _search_codebook,
)

__all__ = [
    "CodebookWeightedLevenshtein",
    "CodebookWeightedLevenshteinTriton",
    "indel_half_steps",
    "weighted_band",
    "weighted_distance_pair",
]

SUB = 2            # a flipped bit, in half-steps
FAR = 1 << 28      # outside the table; far above any distance (reads are a few hundred bits)


def indel_half_steps(indel_cost: float) -> int:
    """The cost of an inserted or deleted bit in half-steps (2λ); λ must be >= 1 and a multiple of 0.5."""
    doubled = 2 * float(indel_cost)
    if doubled < 2 or doubled != int(doubled):
        raise ValueError(f"indel cost {indel_cost}: it must be at least 1 and a multiple of 0.5")
    return int(doubled)


def weighted_band(bound: int, ind: int, m: int, u: int) -> Tuple[int, int, int]:
    """
    The diagonals a path of cost at most `bound` can use, for a read of m bits and codewords of u.

    Returns (dels, width, final_slot): slot s of the band is diagonal k = s - dels, the band has
    `width` slots, and the distance is read at slot final_slot (diagonal u - m).
    """
    steps = bound // ind                 # most insertions plus deletions within the bound
    delta = u - m
    ins = min((steps + delta) // 2, u)
    dels = min((steps - delta) // 2, m)
    if ins < max(delta, 0) or dels < max(-delta, 0):
        raise ValueError(f"bound {bound} is below any path from {m} bits to {u} bits")
    return dels, ins + dels + 1, delta + dels


# ---------------------------------------------------------------------------
# CPU (Numba)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _weighted_pair(query: np.ndarray, code: np.ndarray, ind: int, sub: int) -> int:
    """The full table of one read against one codeword (two rows), in half-steps."""
    m = query.shape[0]
    u = code.shape[0]
    prev = np.empty(u + 1, dtype=np.int64)
    cur = np.empty(u + 1, dtype=np.int64)
    for j in range(u + 1):
        prev[j] = j * ind
    for i in range(1, m + 1):
        cur[0] = i * ind
        qb = query[i - 1]
        for j in range(1, u + 1):
            best = prev[j - 1] + (0 if code[j - 1] == qb else sub)
            d = prev[j] + ind
            if d < best:
                best = d
            d = cur[j - 1] + ind
            if d < best:
                best = d
            cur[j] = best
        for j in range(u + 1):
            prev[j] = cur[j]
    return prev[u]


def weighted_distance_pair(read: Sequence[int] | np.ndarray, codeword: Sequence[int] | np.ndarray,
                           indel_cost: float) -> int:
    """The weighted Levenshtein distance of two bit sequences, in half-steps (full table, no band)."""
    a = (np.asarray(read, dtype=np.uint8).reshape(-1) != 0).astype(np.uint8)
    b = (np.asarray(codeword, dtype=np.uint8).reshape(-1) != 0).astype(np.uint8)
    return int(_weighted_pair(a, b, indel_half_steps(indel_cost), SUB))


@njit(cache=True, parallel=True)
def _band_scan_cpu(query, codebook_packed, u, ind, sub, dels, width, final_slot, out):
    """The banded table of one read against every codeword; out[c] = distance (exact up to the bound)."""
    N = codebook_packed.shape[0]
    m = query.shape[0]
    CHUNK = 1024
    num_chunks = (N + CHUNK - 1) // CHUNK
    for ch in prange(num_chunks):
        v = np.empty(width, dtype=np.int64)
        nv = np.empty(width, dtype=np.int64)
        code = np.empty(u, dtype=np.uint8)
        start = ch * CHUNK
        end = min(start + CHUNK, N)
        for row in range(start, end):
            for p in range(u):
                code[p] = np.uint8((codebook_packed[row, p >> 6] >> np.uint64(p & 63)) & np.uint64(1))
            for s in range(width):
                j = s - dels
                v[s] = j * ind if (j >= 0 and j <= u) else FAR
            for i in range(1, m + 1):
                qb = query[i - 1]
                left = FAR
                for s in range(width):
                    j = i + s - dels
                    if j < 0 or j > u:
                        val = FAR
                    elif j == 0:
                        val = i * ind
                    else:
                        val = v[s] + (0 if code[j - 1] == qb else sub)
                        if s + 1 < width:
                            d = v[s + 1] + ind
                            if d < val:
                                val = d
                        d = left + ind
                        if d < val:
                            val = d
                    nv[s] = val
                    left = val
                for s in range(width):
                    v[s] = nv[s]
            out[row] = min(v[final_slot], FAR)


@njit(cache=True, parallel=True)
def _myers_two_nearest(query_packed, query_len, codebook_packed, code_len):
    """Indices and standard distances of the two nearest codewords (two distinct entries)."""
    N = codebook_packed.shape[0]
    CHUNK = 65536
    num_chunks = (N + CHUNK - 1) // CHUNK
    far = query_len + code_len + 1
    b1i = np.zeros(num_chunks, dtype=np.int64)
    b1d = np.full(num_chunks, far, dtype=np.int64)
    b2i = np.zeros(num_chunks, dtype=np.int64)
    b2d = np.full(num_chunks, far, dtype=np.int64)
    for c in prange(num_chunks):
        start = c * CHUNK
        end = min(start + CHUNK, N)
        i1, d1, i2, d2 = start, far, start, far
        for i in range(start, end):
            d = _myers_levenshtein(query_packed, query_len, codebook_packed[i], code_len)
            if d < d1:
                i2, d2 = i1, d1
                i1, d1 = i, d
            elif d < d2:
                i2, d2 = i, d
        b1i[c], b1d[c], b2i[c], b2d[c] = i1, d1, i2, d2
    i1, d1, i2, d2 = b1i[0], b1d[0], b2i[0], b2d[0]
    for c in range(1, num_chunks):
        for i, d in ((b1i[c], b1d[c]), (b2i[c], b2d[c])):
            if d < d1:
                i2, d2 = i1, d1
                i1, d1 = i, d
            elif d < d2:
                i2, d2 = i, d
    return i1, d1, i2, d2


def _top_k(distances: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """The k smallest entries, closest first (ties by index)."""
    k = min(k, distances.shape[0])
    candidates = np.argpartition(distances, k - 1)[:k]
    order = np.lexsort((candidates, distances[candidates]))
    chosen = candidates[order]
    return chosen.astype(np.int64), distances[chosen].astype(np.int32)


# ---------------------------------------------------------------------------
# Shared search logic
# ---------------------------------------------------------------------------


class _WeightedSearch:
    """Bound, band and top-k selection; a back end supplies the two nearest by Myers and the band scan."""

    distance_unit = 0.5

    def __init__(self, base: CodebookBase, indel_cost: float, *, band_at_unit_cost: bool = False) -> None:
        self.base = base
        self.indel_cost = float(indel_cost)
        self.ind = indel_half_steps(indel_cost)
        # At λ = 1 the standard search gives the same ranking with half the distances; the band
        # can still be asked for (the check compares the two).
        self.band_at_unit_cost = band_at_unit_cost
        self.last_band: Optional[Tuple[int, int, int]] = None   # (dels, width, final_slot) of the last band scan

    @property
    def n(self) -> int:
        return self.base.n

    @property
    def u(self) -> int:
        return self.base.u

    def get_random_row(self, seed: int) -> Tuple[List[int], int]:
        return self.base.get_random_row(seed)

    # back end ---------------------------------------------------------
    def _myers_nearest(self, query: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _band_scan(self, query: np.ndarray, dels: int, width: int, final_slot: int,
                   top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    # search -----------------------------------------------------------
    def _search_one(self, query: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        """(indices, distances) of the top_k nearest codewords, closest first, distances in half-steps."""
        if top_k not in (1, 2):
            raise ValueError("the weighted search returns the best match and at most the runner-up (top_k 1 or 2)")
        m = int(query.shape[0])
        if m == 0:
            # every codeword is u insertions away: all tie
            return np.zeros(top_k, dtype=np.int64), np.full(top_k, self.u * self.ind, dtype=np.int32)
        if self.ind == SUB and not self.band_at_unit_cost:
            indices, distances = self._myers_nearest(query, top_k)
            return indices, (2 * distances).astype(np.int32)

        indices, _ = self._myers_nearest(query, 2)
        exact = [int(_weighted_pair(query, self.base.get_codeword_by_index(int(i)).astype(np.uint8), self.ind, SUB))
                 for i in indices]
        bound = max(exact) if top_k == 2 else min(exact)
        dels, width, final_slot = weighted_band(bound, self.ind, m, self.u)
        self.last_band = (dels, width, final_slot)
        return self._band_scan(query, dels, width, final_slot, top_k)

    @staticmethod
    def _as_bits(target: Sequence[int] | np.ndarray) -> np.ndarray:
        return (np.asarray(target, dtype=np.uint8).reshape(-1) != 0).astype(np.uint8)

    def find_closest_match(self, target_codeword: Sequence[int] | np.ndarray) -> Tuple[List[int], int, int]:
        """(closest codeword bits, watermark identity, distance in half-steps); the read may have any length."""
        indices, distances = self._search_one(self._as_bits(target_codeword), 1)
        idx = int(indices[0])
        bits = self.base.get_codeword_by_index(idx)
        return bits.tolist(), int(self.base.watermark_identities[idx]), int(distances[0])

    def find_closest_match_with_runner_up(
        self, target_codeword: Sequence[int] | np.ndarray
    ) -> Tuple[List[int], int, int, int]:
        """As find_closest_match, plus the runner-up distance (equal to the best one when two IDs tie)."""
        indices, distances = self._search_one(self._as_bits(target_codeword), 2)
        idx = int(indices[0])
        bits = self.base.get_codeword_by_index(idx)
        return bits.tolist(), int(self.base.watermark_identities[idx]), int(distances[0]), int(distances[1])

    def find_closest_match_batch(
        self,
        queries: list[np.ndarray] | np.ndarray,
        *,
        distances_only: bool = False,
        top_k: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
        """The same shapes as CodebookLevenshtein.find_closest_match_batch; top_k is 1 or 2."""
        if isinstance(queries, np.ndarray) and queries.ndim == 2:
            query_list = [queries[i] for i in range(queries.shape[0])]
        else:
            query_list = list(queries)
        shape = (len(query_list),) if top_k <= 1 else (len(query_list), top_k)
        best_indices = np.empty(shape, dtype=np.int64)
        best_distances = np.empty(shape, dtype=np.int32)
        for qi, q in enumerate(query_list):
            indices, distances = self._search_one(self._as_bits(q), max(top_k, 1))
            if top_k <= 1:
                best_indices[qi], best_distances[qi] = indices[0], distances[0]
            else:
                best_indices[qi], best_distances[qi] = indices, distances
        if distances_only:
            return best_distances
        return best_indices, self.base.watermark_identities[best_indices], best_distances


class CodebookWeightedLevenshtein(_WeightedSearch):
    """Weighted Levenshtein search on the CPU (Numba). Distances in half-steps."""

    def __init__(self, base: CodebookBase, indel_cost: float, *, cache_dir: Optional[str] = None,
                 band_at_unit_cost: bool = False) -> None:
        super().__init__(base, indel_cost, band_at_unit_cost=band_at_unit_cost)
        self.inner = CodebookLevenshtein(base, cache_dir=cache_dir)

    def _myers_nearest(self, query, top_k):
        packed = _pack_bits_to_uint64(query, query.shape[0])
        if top_k == 1:
            idx, dist = _search_codebook(packed, query.shape[0], self.inner.codebook_packed, self.u)
            return np.array([idx], dtype=np.int64), np.array([dist], dtype=np.int32)
        i1, d1, i2, d2 = _myers_two_nearest(packed, query.shape[0], self.inner.codebook_packed, self.u)
        return np.array([i1, i2], dtype=np.int64), np.array([d1, d2], dtype=np.int32)

    def _band_scan(self, query, dels, width, final_slot, top_k):
        out = np.empty(self.inner.codebook_packed.shape[0], dtype=np.int64)
        _band_scan_cpu(query, self.inner.codebook_packed, self.u, self.ind, SUB, dels, width, final_slot, out)
        return _top_k(out, top_k)

    def band_distances(self, read: Sequence[int] | np.ndarray, bound: int) -> np.ndarray:
        """The banded distance to every codeword for a given bound (exact where at most the bound); for checks."""
        query = self._as_bits(read)
        dels, width, final_slot = weighted_band(bound, self.ind, query.shape[0], self.u)
        out = np.empty(self.inner.codebook_packed.shape[0], dtype=np.int64)
        _band_scan_cpu(query, self.inner.codebook_packed, self.u, self.ind, SUB, dels, width, final_slot, out)
        return out


# ---------------------------------------------------------------------------
# GPU (Triton): one kernel source per band width
# ---------------------------------------------------------------------------

BLOCK = 128
_KERNELS: dict = {}


def _bucket(width: int) -> int:
    """Band widths are rounded up to a multiple of 8, so a handful of kernels serve every search."""
    return max(8, (width + 7) // 8 * 8)


def _band_kernel_source(width: int, words: int) -> str:
    """Triton source of the banded table for `width` diagonals and codewords of `words` 64-bit words.

    v<s> is the table on diagonal s - dels of the previous row, n<s> the same on the current one.
    A cell (i, j) on slot s takes the flip from v<s>, the deletion from v<s+1> and the insertion
    from n<s-1>; cells left of column 0 or right of column u are FAR, column 0 is i·ind.
    """
    out = [
        "# Generated by src/codebooks/weighted_levenshtein.py; do not edit.",
        "import triton",
        "import triton.language as tl",
        "",
        "",
        "@triton.jit(do_not_specialize=['N', 'num_cb_words', 'm', 'u', 'dels', 'final_slot', 'ind', 'sub'])",
        "def band_kernel(cb_ptr, q_ptr, out_ptr, N, num_cb_words, m, u, dels, final_slot, ind, sub,",
        "                BLOCK: tl.constexpr):",
        "    pid = tl.program_id(0)",
        "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
        "    mask = offs < N",
        "    row = offs.to(tl.int64) * num_cb_words",
    ]
    for w in range(words):
        out.append(f"    w{w} = tl.load(cb_ptr + row + {w}, mask=mask, other=0)")
    out += [
        "    zero = tl.zeros([BLOCK], dtype=tl.int32)",
        f"    far = zero + {FAR}",
    ]
    for s in range(width):
        out.append(f"    j = {s} - dels")
        out.append(f"    v{s} = tl.where((j >= 0) & (j <= u), zero + j * ind, far)")

    def word_of(p: str) -> str:
        expr = f"w{words - 1}"
        for w in range(words - 2, -1, -1):
            expr = f"tl.where(({p} >> 6) == {w}, w{w}, {expr})"
        return expr

    out += [
        "    for i in range(1, m + 1):",
        "        qb = tl.load(q_ptr + i - 1)",
        "        edge = zero + i * ind",
    ]
    for s in range(width):
        out.append(f"        j = i + {s} - dels")
        out.append("        p = tl.minimum(tl.maximum(j - 1, 0), u - 1)")
        out.append(f"        bit = (({word_of('p')} >> (p & 63).to(tl.int64)) & 1).to(tl.int32)")
        out.append(f"        c = v{s} + tl.where(bit == qb, 0, sub)")
        if s + 1 < width:
            out.append(f"        c = tl.minimum(c, v{s + 1} + ind)")
        if s > 0:
            out.append(f"        c = tl.minimum(c, n{s - 1} + ind)")
        out.append(f"        n{s} = tl.where(j == 0, edge, tl.where((j < 0) | (j > u), far, c))")
    for s in range(width):
        out.append(f"        v{s} = n{s}")
    out.append("    res = far")
    for s in range(width):
        out.append(f"    res = tl.where(final_slot == {s}, v{s}, res)")
    out.append("    tl.store(out_ptr + offs, tl.minimum(res, far), mask=mask)")
    return "\n".join(out) + "\n"


def _band_kernel(width: int, words: int):
    """The compiled-on-demand kernel for a band width (already a bucket) and a word count."""
    key = (width, words)
    if key in _KERNELS:
        return _KERNELS[key]
    source = _band_kernel_source(width, words)
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    folder = os.path.join(tempfile.gettempdir(), "llmwc_wlev_kernels")
    os.makedirs(folder, exist_ok=True)
    name = f"wlev_band_w{width}_words{words}_{digest}"
    path = os.path.join(folder, f"{name}.py")
    if not os.path.exists(path):
        temp_path = f"{path}.{os.getpid()}.tmp"
        with open(temp_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(source)
        os.replace(temp_path, path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    _KERNELS[key] = module.band_kernel
    return module.band_kernel


class CodebookWeightedLevenshteinTriton(_WeightedSearch):
    """Weighted Levenshtein search on the GPU (Triton). Distances in half-steps."""

    def __init__(self, base: CodebookBase, indel_cost: float, *, cache_dir: Optional[str] = None,
                 device=None, chunk_size: int = 1 << 22, band_at_unit_cost: bool = False) -> None:
        super().__init__(base, indel_cost, band_at_unit_cost=band_at_unit_cost)
        from .levenshtein_triton import CodebookLevenshteinTriton

        self.inner = CodebookLevenshteinTriton(base, cache_dir=cache_dir, device=device)
        self.device = self.inner._codebook_gpu.device   # with its index ("cuda:0"), as set_device needs
        self.chunk_size = chunk_size

    def _query_tensor(self, query: np.ndarray):
        import torch
        return torch.from_numpy(query.astype(np.int32)).to(self.device)

    def _myers_nearest(self, query, top_k):
        import torch
        from .levenshtein_triton import _myers_search_triton, _pack_query_to_int64

        packed = torch.from_numpy(_pack_query_to_int64(query, query.shape[0])).to(self.device)
        indices, distances = _myers_search_triton(
            packed, query.shape[0], self.inner._codebook_gpu, self.u, self.inner.chunk_size, top_k=2)
        return (np.asarray(indices, dtype=np.int64)[:top_k], np.asarray(distances, dtype=np.int32)[:top_k])

    def _scan_chunks(self, query, dels, width, final_slot):
        """Yield (start, distances tensor) per chunk of the codebook."""
        import torch
        import triton

        torch.cuda.set_device(self.device)
        codebook = self.inner._codebook_gpu
        N, words = codebook.shape
        kernel = _band_kernel(_bucket(width), words)
        q = self._query_tensor(query)
        m = int(query.shape[0])
        for start in range(0, N, self.chunk_size):
            end = min(start + self.chunk_size, N)
            out = torch.empty(end - start, dtype=torch.int32, device=self.device)
            grid = (triton.cdiv(end - start, BLOCK),)
            kernel[grid](codebook[start:end], q, out, int(end - start), int(words), m, int(self.u), int(dels),
                         int(final_slot), int(self.ind), int(SUB), BLOCK=BLOCK, num_warps=4)
            yield start, out

    def _band_scan(self, query, dels, width, final_slot, top_k):
        import torch

        best_d = np.full(top_k, FAR, dtype=np.int64)
        best_i = np.zeros(top_k, dtype=np.int64)
        for start, out in self._scan_chunks(query, dels, width, final_slot):
            k = min(top_k, out.shape[0])
            vals, local = torch.topk(out, k, largest=False)
            d = np.concatenate([best_d, vals.cpu().numpy().astype(np.int64)])
            i = np.concatenate([best_i, start + local.cpu().numpy().astype(np.int64)])
            order = np.lexsort((i, d))[:top_k]
            best_d, best_i = d[order], i[order]
        return best_i, best_d.astype(np.int32)

    def band_distances(self, read: Sequence[int] | np.ndarray, bound: int) -> np.ndarray:
        """The banded distance to every codeword for a given bound (exact where at most the bound); for checks."""
        query = self._as_bits(read)
        dels, width, final_slot = weighted_band(bound, self.ind, query.shape[0], self.u)
        return np.concatenate([out.cpu().numpy().astype(np.int64)
                               for _, out in self._scan_chunks(query, dels, width, final_slot)])

    def warm_up(self, max_width: int = 64) -> None:
        """Compile the kernels for band widths up to max_width, so that timing leaves compilation out."""
        query = np.zeros(self.u, dtype=np.uint8)
        for width in range(8, _bucket(max_width) + 1, 8):
            dels = min(width // 2, self.u)
            for _ in self._scan_chunks(query, dels, width, dels):
                break
