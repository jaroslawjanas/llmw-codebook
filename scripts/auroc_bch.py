"""
AUROC Analysis for BCH Watermarks.

Computes the ROC curve and AUROC of one BCH run: its watermarked texts against
negatives, texts of the same model generated without a watermark (main.py --bias 0),
random words, or both (--negatives).

Scores. A text with at least u bits read is scored. Its score is bit_errors when the
BCH decode succeeds (at most t bits corrected), and "no score" when it fails: a failed
decode is a rejected negative and a missed positive at every threshold. A positive also
counts as found only with its own payload; a wrong payload is missed. A negative counts
as a false positive with any payload.

The ROC curve runs over every threshold on bit_errors, from (0, 0) up to the point where
every successful decode is accepted, and then to (1, 1), the point that accepts every
text, failed decodes included. AUROC is the area under that curve (trapezoids), which
equals the probability that a positive has a lower score than a negative, with ties and
"no score" on both sides counted as half.

The operating point at --fpr-target uses the rule of matchrate_at_fpr.py: the threshold
comes from the calibration half of the negatives (odd prompt numbers or positions), its
false-positive rate is measured on the test half. AUROC uses all negatives.

Writes roc_curve.csv (columns negatives, threshold, fpr, tpr), results.txt,
results.json and roc_curve.png.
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
from scripts.utils.evaluation import format_rate, outcome_lines, outcome_record, outcomes, rate_record
from scripts.utils.loading import discover_experiments, experiment_record
from scripts.utils.negatives import (
    Negatives,
    Positives,
    add_negatives_arguments,
    describe_threshold,
    find_generated_runs,
    generated_negatives,
    load_positives,
    random_negatives,
    wanted_sources,
)
from scripts.utils.parallel import codec_parameters, create_bch_pool, resolve_workers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate AUROC for BCH watermarks from an experiment directory"
    )
    parser.add_argument(
        "--input-dir", type=Path, required=True,
        help="Path to experiment directory containing config.json and generations.csv"
    )
    add_negatives_arguments(parser, "the folder that holds --input-dir")
    parser.add_argument(
        "--z", type=int, default=10000,
        help="Number of random negative words (default: 10000, min: 1000); used when --negatives is random or both"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed of the random negatives (default: 42)"
    )
    parser.add_argument(
        "--fpr-target", type=float, default=0.01,
        help="Target FPR of the operating point reported beside the AUROC (default: 0.01 = 1%%)"
    )
    parser.add_argument(
        "--workers", type=int, default=0,
        help="Number of parallel decoding workers (default: 0 = auto = cpu_count)"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory (default: auto-generated under output/)"
    )
    args = parser.parse_args()

    args.sources = wanted_sources(args.negatives)
    if "random" in args.sources and args.z < 1000:
        parser.error(f"--z must be at least 1000, got {args.z}")

    if not args.input_dir.exists():
        parser.error(f"--input-dir does not exist: {args.input_dir}")

    if not (0 < args.fpr_target < 1):
        parser.error(f"--fpr-target must be between 0 and 1 (exclusive), got {args.fpr_target}")

    return args


def load_run(input_dir: Path) -> tuple[dict, pd.DataFrame]:
    """config.json of the run, and the run as a one-row table like discover_experiments gives."""
    config_path = input_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {input_dir}")
    if not (input_dir / "generations.csv").exists():
        raise FileNotFoundError(f"generations.csv not found in {input_dir}")
    with open(config_path, "r") as f:
        config = json.load(f)
    return config, pd.DataFrame([experiment_record(input_dir, config)])


# ---------------------------------------------------------------------------
# the curve
# ---------------------------------------------------------------------------

def positive_scores(pos: Positives) -> np.ndarray:
    """bit_errors of the texts decoded to their own payload; inf (no score) for the others."""
    hit = pos.decoded & (pos.found_ids == pos.true_ids)
    return np.where(hit, pos.bit_errors.astype(np.float64), np.inf)


def negative_scores(negatives: Negatives) -> np.ndarray:
    """bit_errors of the negatives decoded to any payload; inf (no score) for failed decodes."""
    return np.where(negatives.decoded, negatives.bit_errors.astype(np.float64), np.inf)


def compute_roc_curve(pos_scores: np.ndarray, neg_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(thresholds, fpr, tpr): a text is accepted at threshold T when its score is <= T.

    The thresholds are -1 (nothing accepted), every finite score, and inf (every text
    accepted, those without a score included).
    """
    if len(pos_scores) == 0:
        raise ValueError("No scored watermarked text: cannot compute a ROC curve")
    if len(neg_scores) == 0:
        raise ValueError("No negatives: cannot compute a ROC curve")
    finite = np.concatenate([pos_scores[np.isfinite(pos_scores)], neg_scores[np.isfinite(neg_scores)]])
    thresholds = np.concatenate([[-1.0], np.unique(finite), [np.inf]])
    pos_sorted, neg_sorted = np.sort(pos_scores), np.sort(neg_scores)
    tpr = np.searchsorted(pos_sorted, thresholds, side="right") / len(pos_sorted)
    fpr = np.searchsorted(neg_sorted, thresholds, side="right") / len(neg_sorted)
    return thresholds, fpr, tpr


def compute_auroc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Area under the ROC curve (trapezoid rule)."""
    return float(np.trapezoid(tpr, fpr))


def mann_whitney_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """P(positive score < negative score) + P(equal) / 2; 'no score' (inf) equals 'no score'."""
    neg_sorted = np.sort(neg_scores)
    below = np.searchsorted(neg_sorted, pos_scores, side="left")    # negatives with a lower score
    at_or_below = np.searchsorted(neg_sorted, pos_scores, side="right")
    above = len(neg_sorted) - at_or_below
    ties = at_or_below - below
    return float((above.sum() + 0.5 * ties.sum()) / (len(pos_scores) * len(neg_sorted)))


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------

def create_results_txt(args: argparse.Namespace, config: dict, pos: Positives, per_source: dict,
                       output_path: Path) -> None:
    model = config["model"]["name"]
    bch = config.get("bch", {})
    lines = ["=" * 60, "AUROC Analysis for BCH Watermarks", "=" * 60, ""]
    lines += [
        "Experiment:",
        f"  Input directory: {args.input_dir}",
        f"  Model: {model}",
        f"  Timestamp: {config['experiment']['timestamp']}",
        "",
        "Parameters:",
        f"  n (watermark bits): {config['watermark']['n']}",
        f"  u (codeword length): {config['watermark']['u']}",
        f"  negatives: {args.negatives}",
    ]
    if "random" in per_source:
        lines += [f"  z (random negatives): {args.z}", f"  seed: {args.seed}"]
    lines += [f"  target FPR of the operating point: {args.fpr_target * 100:.2f}%", ""]
    if bch:
        lines += [
            "BCH Configuration:",
            f"  m: {bch.get('m')}",
            f"  n0: {bch.get('n0')}",
            f"  k: {bch.get('k')}",
            f"  t (error correction): {bch.get('t')}",
            "",
        ]
    short = "unknown (no short_generations.csv)" if pos.short is None else pos.short
    lines += [
        "Watermarked texts:",
        f"  scored (u bits read): {pos.scored}, from {pos.distinct_prompts or 'an unknown number of'} distinct prompts; "
        f"secret keys: {pos.secret_keys}",
        f"  shorter than u bits (not scored): {short}",
        f"  decoded to their own payload (have a score): "
        f"{format_rate(int(np.isfinite(positive_scores(pos)).sum()), pos.scored)}",
        "",
        "A failed BCH decode has no score: a missed positive and a rejected negative at every threshold.",
        "A positive decoded to another payload is missed too. Intervals: 95% Wilson.",
        "",
    ]
    for source, r in per_source.items():
        lines += [
            f"Negatives: {source}",
            f"  texts: {r['negatives']['texts']} (BCH decode succeeded for {r['negatives']['bch_decoded']})",
        ]
        if source == "generated":
            lines.append(f"  runs: {len(r['negatives']['runs'])}; distinct prompts: {r['negatives']['distinct_prompts']}; "
                         f"left out (fewer than u bits read): {r['negatives']['left_out_fewer_than_u_bits']}")
        op = r["operating_point"]
        lines += [
            f"  AUROC: {r['auroc']:.6f} (Mann-Whitney check: {r['auroc_mann_whitney']:.6f})",
            f"  Operating point at FPR <= {args.fpr_target * 100:.2f}%:",
            f"    threshold: {describe_threshold(op['threshold'])}",
            f"    FPR on the calibration half: {format_rate(op['calibration_fpr']['k'], op['calibration_fpr']['n'])}",
            f"    FPR on the test half: {format_rate(op['fpr_test']['k'], op['fpr_test']['n'])}",
        ]
        o = op["outcomes"]
        lines += outcome_lines({"scored": o["scored"], "correct": o["correct"]["k"], "wrong": o["wrong"]["k"],
                                "rejected": o["rejected"]["k"], "decode_failed": o["decode_failed"]}, "    ")
        lines.append("")
    lines.append("Note: See roc_curve.csv for the full (negatives, threshold, fpr, tpr) data.")
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def create_roc_png(curves: dict, model_name: str, output_path: Path) -> None:
    """ROC curve of each source of negatives, with its operating point."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not installed, skipping roc_curve.png")
        return

    colors = {"generated": "darkorange", "random": "darkblue"}
    fig, ax = plt.subplots(figsize=(8, 8))
    all_tpr, all_fpr = [], []
    for source, c in curves.items():
        ax.plot(c["fpr"], c["tpr"], color=colors[source], linewidth=2,
                label=f"{source} negatives (AUROC = {c['auroc']:.4f})")
        ax.plot(c["op_fpr"], c["op_tpr"], marker="o", markersize=8, color=colors[source],
                markeredgecolor="white", markeredgewidth=1.5, zorder=5, linestyle="None",
                label=f"{source}: threshold {c['op_label']} (correct ID {c['op_tpr'] * 100:.1f}%)")
        all_tpr.append(c["tpr"])
        all_fpr.append(c["fpr"])

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="Random (AUROC = 0.5)")
    ax.set_xlabel("False Positive Rate (FPR)", fontsize=12)
    ax.set_ylabel("True Positive Rate (correct ID accepted)", fontsize=12)
    ax.set_title(f"ROC Curve — {model_name}", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Zoom the y-axis to where the curves vary
    tpr = np.concatenate(all_tpr)
    fpr = np.concatenate(all_fpr)
    meaningful_tpr = tpr[fpr > 0]
    if len(meaningful_tpr) > 0:
        min_tpr = meaningful_tpr.min()
        padding = (1.0 - min_tpr) * 0.2
        y_min = max(0, min_tpr - padding)
        y_range = 1.0 - y_min
        ax.set_ylim(y_min, 1.0 + y_range * 0.05)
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

    print(f"Loading experiment from: {args.input_dir}")
    config, run = load_run(args.input_dir)
    row = run.iloc[0]
    n, u, model = int(row["n"]), int(row["u"]), row["model"]
    bch = config.get("bch") or {}
    if not row["watermarked"]:
        print(f"Error: {args.input_dir} was made with bias 0: its texts carry no watermark")
        sys.exit(1)
    if "t" not in bch:
        print(f"Error: config.json of {args.input_dir} has no 'bch' block with the code's t")
        sys.exit(1)
    t = int(bch["t"])

    print(f"Model: {model}")
    print(f"n={n}, u={u}, bch_m={bch.get('m')}, t={t}")

    pos = load_positives(model, run, t)
    print(f"Scored watermarked texts: {pos.scored}")
    if pos.scored == 0:
        print("Error: No scored watermarked text in the experiment")
        sys.exit(1)

    generated_runs = None
    if "generated" in args.sources:
        root = args.negatives_root if args.negatives_root is not None else args.input_dir.resolve().parent
        settings = {name: row[name] for name in ("secret_key", "device", "green_fraction")}
        generated_runs = find_generated_runs(discover_experiments(root), model, n, u, settings, root, "--negatives")
        print(f"Runs without a watermark of {model} in {root}: {len(generated_runs)}")

    workers = resolve_workers(args.workers)
    print(f"\nDecoding the negatives ({workers} workers)...")
    with create_bch_pool(n=n, u=u, workers=workers, bch_m=bch.get("m")) as pool:
        params = codec_parameters(pool)
        assert (params["k"], params["t"]) == (bch.get("k"), t), f"the decoder's BCH code {params} is not the run's {bch}"
        negative_sets = {}
        if generated_runs is not None:
            negative_sets["generated"] = generated_negatives(pool, model, generated_runs, u, t)
        if "random" in args.sources:
            negative_sets["random"] = random_negatives(pool, u, args.z, args.seed, t)

    pos_scores = positive_scores(pos)
    per_source, curves, csv_parts = {}, {}, []
    for source, negatives in negative_sets.items():
        neg_scores = negative_scores(negatives)
        thresholds, fpr, tpr = compute_roc_curve(pos_scores, neg_scores)
        auroc = compute_auroc(fpr, tpr)
        auroc_mw = mann_whitney_auroc(pos_scores, neg_scores)
        assert abs(auroc - auroc_mw) < 1e-9, (auroc, auroc_mw)

        threshold = negatives.threshold(args.fpr_target)
        fp, total = negatives.false_positives(threshold.value)
        counts = outcomes(pos.true_ids, pos.found_ids, pos.bit_errors, pos.decoded, threshold.value)
        op = threshold.record()
        op["fpr_test"] = rate_record(fp, total)
        op["outcomes"] = outcome_record(counts)
        per_source[source] = {
            "negatives": negatives.summary(),
            "auroc": auroc,
            "auroc_mann_whitney": auroc_mw,
            "roc_points": int(len(thresholds)),
            "operating_point": op,
        }
        curves[source] = {
            "fpr": fpr, "tpr": tpr, "auroc": auroc,
            "op_fpr": fp / total if total else 0.0,
            "op_tpr": counts["correct"] / counts["scored"],
            "op_label": "none" if threshold.value is None else f"<= {threshold.value}",
        }
        csv_parts.append(pd.DataFrame({"negatives": source, "threshold": thresholds, "fpr": fpr, "tpr": tpr}))
        print(f"{source} negatives: AUROC {auroc:.6f}; at FPR <= {args.fpr_target * 100:.2f}% "
              f"({describe_threshold(threshold.value)}): correct ID {format_rate(counts['correct'], counts['scored'])}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(paths.run_dir(
        args.output_dir,
        f"auroc_bch_{model.replace('/', '_')}_n{n}_u{u}_{timestamp}",
        Path(__file__).parent.parent / "output",
    ))

    pd.concat(csv_parts, ignore_index=True).to_csv(output_dir / "roc_curve.csv", index=False, lineterminator="\n")
    create_results_txt(args, config, pos, per_source, output_dir / "results.txt")
    document = {
        "input_dir": str(args.input_dir),
        "model": model,
        "n": n,
        "u": u,
        "bch": bch,
        "negatives": args.negatives,
        "z": args.z if "random" in negative_sets else None,
        "seed": args.seed if "random" in negative_sets else None,
        "fpr_target": args.fpr_target,
        "texts_scored": pos.scored,
        "texts_short": pos.short,
        "distinct_prompts": pos.distinct_prompts,
        "sources": per_source,
    }
    with open(output_dir / "results.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(document, f, indent=2)
        f.write("\n")
    create_roc_png(curves, model, output_dir / "roc_curve.png")

    print(f"\nResults saved to: {output_dir}")
    print("  - roc_curve.csv  (raw curve data, one curve per source of negatives)")
    print("  - results.txt    (summary)")
    print("  - results.json   (the numbers of results.txt)")
    print("  - roc_curve.png  (plot)")


if __name__ == "__main__":
    main()
