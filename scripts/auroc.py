"""
AUROC Analysis for Codebook-Based Watermarks (master branch).

Computes the ROC curve and AUROC of a single experiment directory: its watermarked texts against
negatives, texts that carry no watermark.

- A watermarked text counts as found at threshold T when its nearest ID is the right one and
  unique (a tie is a rejection) and its distance is at most T. TPR = found / all scored texts.
- A negative counts as a false positive at T when its nearest ID is unique and its distance is at
  most T. FPR = false positives / all negatives.
- Negatives (--negatives): generated (the texts of bias-0 runs of the same model, key, device,
  dataset and decoding under --negatives-root, read to the run's u bits), random (--z random bit
  strings), or both. With both, roc_curve.csv holds the generated curve and roc_curve_random.csv
  the random one.

Outputs: roc_curve.csv, results.txt, roc_curve.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import src.paths as paths
from scripts.utils.evaluation import acceptable, format_rate, threshold_at_most
from scripts.utils.loading import BIT_STRING_COLUMNS
from scripts.utils.negative_generation import (
    find_negative_runs,
    generated_negatives,
    load_or_generate_negatives,
)
from scripts.utils.search import create_triton_codebooks, resolve_triton_gpu_count
from src.codebooks import (
    BCHCodewordGenerator,
    CodebookBase,
    CodebookHamming,
    CodebookLevenshtein,
    LinearCodeGenerator,
    RNGCodewordGenerator,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate AUROC for codebook-based watermarks from an experiment directory"
    )
    parser.add_argument(
        "--input-dir", type=Path, required=True,
        help="Path to experiment directory containing config.json and generations.csv"
    )
    parser.add_argument(
        "--negatives", choices=["generated", "random", "both"], default="both",
        help="Negatives: bias-0 runs of the same model (generated), random bit strings (random), or both "
             "(default: both; roc_curve.csv then holds the generated curve)"
    )
    parser.add_argument(
        "--negatives-root", type=Path, default=None,
        help="Folder with the bias-0 runs (default: the folder that holds --input-dir)"
    )
    parser.add_argument(
        "--z", type=int, default=10000,
        help="Number of random negative samples (default: 10000, min: 1000)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for negative generation (default: 42)"
    )
    parser.add_argument(
        "--num-gpus", type=int, default=0,
        help="Number of GPUs for Triton search (0 = all available, default: 0)"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory (default: auto-generated under output/)"
    )
    parser.add_argument(
        "--distance", type=str, default=None,
        choices=["hamming", "levenshtein", "levenshtein-triton"],
        help="Search back end for the negatives (default: the run's). It must measure the same distance "
             "as the run (levenshtein and levenshtein-triton do); for another distance run re_search.py first."
    )
    args = parser.parse_args()

    if args.negatives in ("random", "both") and args.z < 1000:
        parser.error(f"--z must be at least 1000, got {args.z}")

    if not args.input_dir.exists():
        parser.error(f"--input-dir does not exist: {args.input_dir}")

    return args


def load_experiment(input_dir: Path) -> tuple[dict, pd.DataFrame]:
    """Load config.json and generations.csv from experiment directory."""
    config_path = input_dir / "config.json"
    generations_path = input_dir / "generations.csv"

    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {input_dir}")
    if not generations_path.exists():
        raise FileNotFoundError(f"generations.csv not found in {input_dir}")

    with open(config_path, "r") as f:
        config = json.load(f)

    df = pd.read_csv(generations_path, dtype=BIT_STRING_COLUMNS)
    return config, df


def found_distances(df: pd.DataFrame) -> tuple[np.ndarray, int]:
    """The distances of the texts found (right ID, unique nearest), and the number of scored texts."""
    runner_up = df["runner_up_distance"] if "runner_up_distance" in df.columns else None
    unique = acceptable(df["distance"], runner_up)
    found = unique & df["successful_watermark"].astype(bool).to_numpy()
    return df.loc[found, "distance"].to_numpy(dtype=np.int64), int(len(df))


def compute_roc_curve(
    positive_distances: np.ndarray,
    n_positive: int,
    negative_distances: np.ndarray,
    n_negative: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ROC curve over every distance either set takes. For each threshold T:
    - FPR = count(accepted negatives with distance <= T) / n_negative
    - TPR = count(found watermarked texts with distance <= T) / n_positive

    The curve starts at (0, 0) and is closed at (1, 1): texts never accepted (ties, wrong IDs)
    only come in when every read is taken.

    Returns:
        Tuple of (thresholds, fpr_array, tpr_array)
    """
    if n_positive == 0 or n_negative == 0:
        raise ValueError("No scored texts or no negatives: cannot compute an ROC curve")
    pos_sorted = np.sort(positive_distances)
    neg_sorted = np.sort(negative_distances)
    candidates = np.unique(np.concatenate([pos_sorted, neg_sorted]))
    if candidates.size == 0:
        candidates = np.array([0])
    fpr = np.searchsorted(neg_sorted, candidates, side="right") / n_negative
    tpr = np.searchsorted(pos_sorted, candidates, side="right") / n_positive

    thresholds = np.concatenate([[candidates[0] - 1], candidates])
    fpr = np.concatenate([[0.0], fpr])
    tpr = np.concatenate([[0.0], tpr])
    if fpr[-1] < 1.0 or tpr[-1] < 1.0:
        thresholds = np.append(thresholds, candidates[-1] + 1)
        fpr = np.append(fpr, 1.0)
        tpr = np.append(tpr, 1.0)
    return thresholds, fpr, tpr


def compute_auroc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Compute AUROC using the trapezoid rule."""
    return float(np.trapezoid(tpr, fpr))


def create_results_txt(
    args: argparse.Namespace,
    config: dict,
    input_dir: Path,
    distance: str,
    n_scored: int,
    n_found: int,
    curves: dict,
    output_path: Path,
) -> None:
    """Write detailed results to text file; the first 'AUROC:' line is the headline source's."""
    model = config["model"]["name"]
    n = config["watermark"]["n"]
    u = config["watermark"]["u"]
    codeword_generation = config["watermark"]["codeword_generation"]

    with open(output_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("AUROC Analysis for Codebook Watermarks\n")
        f.write("=" * 60 + "\n\n")

        f.write("Experiment:\n")
        f.write(f"  Input directory: {input_dir}\n")
        f.write(f"  Model: {model}\n")
        f.write(f"  Timestamp: {config['experiment']['timestamp']}\n\n")

        f.write("Parameters:\n")
        f.write(f"  n (watermark bits): {n}\n")
        f.write(f"  u (codeword length): {u}\n")
        f.write(f"  negatives: {args.negatives}\n")
        if "random" in curves:
            f.write(f"  z (random negatives): {args.z}, seed: {args.seed}\n")
        f.write(f"  codeword generation: {codeword_generation}\n")
        f.write(f"  distance metric: {distance}\n\n")

        f.write("Rules: a text is found when its nearest ID is the right one and unique (a tie is a\n"
                "rejection) and its distance is at most the threshold; TPR is over all scored texts.\n"
                "A negative is a false positive when its nearest ID is unique and within the threshold.\n\n")

        f.write("Results:\n")
        f.write(f"  Scored texts: {n_scored} (found at no limit: {n_found})\n")
        for source, curve in curves.items():
            f.write(f"  AUROC: {curve['auroc']:.6f}  ({source} negatives: {curve['n_negative']}"
                    f"{', ' + curve['note'] if curve.get('note') else ''})\n")
        f.write("\n")
        for source, curve in curves.items():
            t = curve["threshold"]
            f.write(f"Operating point at FPR <= 1% ({source} negatives, all of them; for reference):\n")
            f.write(f"  Threshold: {'no limit' if t.value is None else 'distance <= ' + str(t.value)}\n")
            f.write(f"  FPR: {format_rate(t.accepted, t.total)}\n")
            f.write(f"  TPR: {format_rate(curve['tpr_k'], n_scored)}\n\n")

        f.write("Note: See roc_curve.csv for full (threshold, fpr, tpr) data.\n")


def create_roc_csv(
    thresholds: np.ndarray,
    fpr: np.ndarray,
    tpr: np.ndarray,
    output_path: Path,
) -> None:
    """Write raw ROC curve data to CSV."""
    df = pd.DataFrame({
        "threshold": thresholds,
        "fpr": fpr,
        "tpr": tpr,
    })
    df.to_csv(output_path, index=False)


def create_roc_png(
    curves: dict,
    model_name: str,
    output_path: Path,
) -> None:
    """ROC curve plot: one curve per negative source, each with its 1% operating point."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not installed, skipping roc_curve.png")
        return

    fig, ax = plt.subplots(figsize=(8, 8))

    colors = {"generated": "darkblue", "random": "darkorange"}
    for source, curve in curves.items():
        color = colors.get(source, "gray")
        ax.plot(curve["fpr"], curve["tpr"], color=color, linewidth=2,
                label=f"{source} negatives (AUROC = {curve['auroc']:.4f})")
        t = curve["threshold"]
        ax.plot(t.accepted / t.total, curve["tpr_k"] / curve["n_scored"], marker="o", markersize=8, color=color,
                markeredgecolor="white", markeredgewidth=1.5, zorder=5, linestyle="None",
                label=f"FPR <= 1% ({source}): TPR = {curve['tpr_k'] / curve['n_scored'] * 100:.1f}%")

    # Plot diagonal reference (random classifier)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="Random (AUROC = 0.5)")

    ax.set_xlabel("False Positive Rate (FPR)", fontsize=12)
    ax.set_ylabel("True Positive Rate (TPR)", fontsize=12)
    ax.set_title(f"ROC Curve — {model_name}", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)

    # Remove top and right spines for a cleaner look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Zoom y-axis to where the curve actually varies
    meaningful_tpr = np.concatenate([c["tpr"][c["fpr"] > 0] for c in curves.values()])
    if len(meaningful_tpr) > 0:
        min_tpr = meaningful_tpr.min()
        # Headroom above 1.0 = 5% of the visible y-range, so the curve
        # never touches the border but wasted space scales with the zoom.
        y_range = 1.0 - min_tpr
        ax.set_ylim(min_tpr - y_range * 0.2, 1.0 + y_range * 0.05)
        ticks = ax.get_yticks()
        ticks = ticks[ticks <= 1.0]
        if 1.0 not in ticks:
            ticks = np.append(ticks, 1.0)
        ax.set_yticks(np.sort(ticks))
    else:
        ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()

    # Load experiment
    print(f"Loading experiment from: {args.input_dir}")
    config, df = load_experiment(args.input_dir)

    n = config["watermark"]["n"]
    u = config["watermark"]["u"]
    secret_key = config["watermark"]["secret_key"]
    codeword_generation = config["watermark"]["codeword_generation"]
    run_distance = config["watermark"]["distance"]
    distance = args.distance if args.distance else run_distance
    if distance.replace("-triton", "") != run_distance.replace("-triton", ""):
        print(f"Error: the run's distances are {run_distance}, the negatives would be {distance}. "
              f"Search the run again first: python scripts/re_search.py {args.input_dir} --distance {distance}")
        sys.exit(1)
    bch_m = config["watermark"].get("bch_m")
    model = config["model"]["name"]

    print(f"Model: {model}")
    print(f"n={n}, u={u}, generation={codeword_generation}, distance={distance}")

    positive_distances, n_scored = found_distances(df)
    print(f"Scored texts: {n_scored}; found (right ID, unique nearest): {len(positive_distances)}")
    if n_scored == 0:
        print("Error: the run has no scored texts")
        sys.exit(1)
    if "runner_up_distance" not in df.columns:
        print("Note: the run has no runner_up_distance (made before 2026-12): ties among its texts cannot be seen")

    negatives: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}

    # Generated negatives: bias-0 runs of the same model
    if args.negatives in ("generated", "both"):
        root = args.negatives_root or args.input_dir.resolve().parent
        generation = config.get("generation", {})
        runs, reasons = find_negative_runs(
            root, model, secret_key, u, str(config["experiment"].get("device", "cuda")).split(":")[0],
            datasets={config["dataset"]["name"]},
            decodings={(float(generation.get("temperature", 0.0) or 0.0), float(generation.get("top_p", 1.0) or 1.0))},
        )
        if not runs:
            print(f"Error: no usable bias-0 run of {model} under {root}")
            for reason in reasons:
                print(f"  left out {reason}")
            print("Make one with main.py and --bias 0 (same model, dataset, prompts, decoding and key), "
                  "or use --negatives random.")
            sys.exit(1)
        generator_cls, generator_kwargs = {
            "rng": (RNGCodewordGenerator, {}), "linear": (LinearCodeGenerator, {}),
            "bch": (BCHCodewordGenerator, {"m": bch_m}),
        }[codeword_generation]
        base = CodebookBase(n=n, u=u, secret_key=secret_key, generator_cls=generator_cls,
                            generator_kwargs=generator_kwargs)
        codebooks = None
        if distance == "hamming":
            codebook = CodebookHamming(base)
        elif distance == "levenshtein-triton":
            codebooks = create_triton_codebooks(base, resolve_triton_gpu_count(args.num_gpus))
            codebook = codebooks[0]
        else:
            codebook = CodebookLevenshtein(base)
        table, info = generated_negatives(runs, u, codebook, codebooks)
        if info["texts"] == 0:
            print("Error: the bias-0 runs hold no text of u tokens or more")
            sys.exit(1)
        negatives["generated"] = (table["distance"].to_numpy(), table["runner_up_distance"].to_numpy(),
                                  f"{info['texts']} texts from {len(runs)} bias-0 run(s)")

    # Random negatives
    if args.negatives in ("random", "both"):
        print(f"\nGenerating {args.z} random negative samples...")
        d, r = load_or_generate_negatives(
            prefix="negative_distances", n=n, u=u, secret_key=secret_key,
            codeword_generation=codeword_generation, distance=distance, bch_m=bch_m,
            z=args.z, seed=args.seed, num_gpus=args.num_gpus,
        )
        negatives["random"] = (d, r, "")

    # ROC per source
    curves = {}
    for source, (d, r, note) in negatives.items():
        unique = acceptable(d, r)
        neg_accepted = np.asarray(d)[unique].astype(np.int64)
        thresholds, fpr, tpr = compute_roc_curve(positive_distances, n_scored, neg_accepted, len(d))
        ref = threshold_at_most(d, unique, 0.01)
        tpr_k = int((positive_distances <= ref.value).sum()) if ref.value is not None else len(positive_distances)
        curves[source] = {"thresholds": thresholds, "fpr": fpr, "tpr": tpr, "auroc": compute_auroc(fpr, tpr),
                          "threshold": ref, "tpr_k": tpr_k, "n_scored": n_scored, "n_negative": int(len(d)),
                          "note": note}
        print(f"AUROC ({source} negatives): {curves[source]['auroc']:.6f}; at FPR <= 1% "
              f"(distance <= {ref.describe()}): TPR = {format_rate(tpr_k, n_scored)}")

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(paths.run_dir(
        args.output_dir,
        f"auroc_{model.replace('/', '_')}_n{n}_u{u}_{codeword_generation}_{distance}_neg-{args.negatives}_{timestamp}",
        Path(__file__).parent.parent / "output",
    ))

    # Generate outputs: roc_curve.csv is the first source's curve (generated when there is one)
    for i, (source, curve) in enumerate(curves.items()):
        name = "roc_curve.csv" if i == 0 else f"roc_curve_{source}.csv"
        create_roc_csv(curve["thresholds"], curve["fpr"], curve["tpr"], output_path=output_dir / name)
    create_results_txt(args, config, args.input_dir, distance, n_scored, len(positive_distances), curves,
                       output_dir / "results.txt")
    create_roc_png(curves, model, output_dir / "roc_curve.png")

    print(f"\nResults saved to: {output_dir}")
    print(f"  - roc_curve.csv  (raw curve data{', generated negatives' if len(curves) > 1 else ''})")
    print(f"  - results.txt    (summary)")
    print(f"  - roc_curve.png  (plot)")


if __name__ == "__main__":
    main()
