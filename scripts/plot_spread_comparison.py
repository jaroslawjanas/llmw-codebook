#!/usr/bin/env python3
"""
Codebook spread: linear against RNG codebooks, under Hamming and Levenshtein distance.

Draws the paper's spread figure from four outputs of scripts/spread_vs_n.py: one panel per
distance, the mean nearest-neighbour distance as a line and the min-max range as a band. A linear
code has no visible band under Hamming distance, because every codeword has the same
nearest-neighbour distance there.

Usage:
  python scripts/plot_spread_comparison.py \\
      --hamming output/spread/linear_hamming output/spread/rng_hamming \\
      --levenshtein output/spread/linear_levenshtein output/spread/rng_levenshtein \\
      --output output/spread/spread_u127.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METHODS = (("Linear", "#2166ac", "-"), ("RNG", "#b2182b", "--"))


def load(folder: str) -> pd.DataFrame:
    path = Path(folder) / "spread_vs_n.csv"
    if not path.is_file():
        raise SystemExit(f"Error: {path} not found (make it with scripts/spread_vs_n.py)")
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Codebook spread, linear against RNG")
    parser.add_argument("--hamming", nargs=2, metavar=("LINEAR", "RNG"), required=True,
                        help="spread_vs_n.py folders for Hamming distance: the linear one, then the RNG one")
    parser.add_argument("--levenshtein", nargs=2, metavar=("LINEAR", "RNG"), required=True,
                        help="the same for Levenshtein distance")
    parser.add_argument("--output", required=True, help="the image file to write")
    args = parser.parse_args()

    panels = (("Hamming", args.hamming), ("Levenshtein", args.levenshtein))
    fig, axes = plt.subplots(len(panels), 1, figsize=(6, 7), sharex=True)
    for ax, (distance, folders) in zip(axes, panels):
        for (name, color, style), folder in zip(METHODS, folders):
            table = load(folder)
            ax.fill_between(table["n"], table["min"], table["max"], color=color, alpha=0.15)
            ax.plot(table["n"], table["mean"], color=color, linestyle=style, linewidth=2, label=name)
        ax.set_ylabel("Minimum pairwise distance")
        ax.set_xlim(table["n"].min(), table["n"].max())
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
        ax.text(1.02, 0.5, distance, transform=ax.transAxes, rotation=270, va="center", fontweight="bold")
    axes[-1].set_xlabel("Watermark bits (n)")
    fig.tight_layout()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
