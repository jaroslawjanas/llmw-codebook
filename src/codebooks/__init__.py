"""
Codebook package initialization.

Exports:
- CodebookBase: canonical base codebook (NPZ) generator/loader
- CodebookHamming: FAISS-backed Hamming distance search consuming the base codebook
- CodebookLevenshtein / CodebookLevenshteinTriton: standard Levenshtein search (CPU / GPU)
- CodebookWeightedLevenshtein / CodebookWeightedLevenshteinTriton: insertions and deletions cost λ
- Generators: RNGCodewordGenerator, BCHCodewordGenerator (pluggable strategies)
"""

from .base import CodebookBase
from .hamming import CodebookHamming
from .levenshtein import CodebookLevenshtein
from .levenshtein_triton import CodebookLevenshteinTriton
from .weighted_levenshtein import CodebookWeightedLevenshtein, CodebookWeightedLevenshteinTriton
from .generation import CodewordGenerator, RNGCodewordGenerator, BCHCodewordGenerator, LinearCodeGenerator

__all__ = [
    "CodebookBase",
    "CodebookHamming",
    "CodebookLevenshtein",
    "CodebookLevenshteinTriton",
    "CodebookWeightedLevenshtein",
    "CodebookWeightedLevenshteinTriton",
    "CodewordGenerator",
    "RNGCodewordGenerator",
    "BCHCodewordGenerator",
    "LinearCodeGenerator",
]
