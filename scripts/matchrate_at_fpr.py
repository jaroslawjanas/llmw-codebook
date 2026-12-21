#!/usr/bin/env python3
"""
Match Rate @ Target FPR Analysis

For every model, the watermarked texts of the matching runs under --output-root end in one of
three outcomes at a threshold: correct ID accepted, wrong ID accepted, rejected. A read is
accepted when its nearest ID is unique (a tie is a rejection) and its distance is at most the
threshold. The rules are in scripts/utils/evaluation.py.

The threshold is the largest one whose false positive rate on calibration negatives is at most
--fpr-target. Negatives come from two sources (--negatives):

- generated: texts generated without a watermark, i.e. runs of main.py with --bias 0 under
  --negatives-root, of the same model, key, device, dataset and decoding settings. The read
  depends on the model, so each model gets its own threshold. Odd prompt numbers calibrate,
  even ones test.
- random: --z random bit strings (cached), split the same way by position.

With both, the generated threshold drives the headline outcomes, and the comparison section
shows each source's threshold and the false positive rate it gives on both test halves.

Outputs: results.txt, results.json, table.png, histogram.png.

Usage examples:
  python scripts/matchrate_at_fpr.py --n 24 --u 127 --distance hamming --output-root output/fpr_table
  python scripts/matchrate_at_fpr.py --n 24 --u 127 --distance levenshtein-triton --negatives random --z 10000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

# Project root (one level up from scripts/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import src.paths as paths
from scripts.utils import (
    build_search_codebook,
    discover_experiments,
)
from src.codebooks.distances import DISTANCE_HELP, distance_unit_note, parse_distance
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
from scripts.utils.loading import BIT_STRING_COLUMNS
from scripts.utils.negative_generation import (
    find_negative_runs,
    generated_negatives,
    load_or_generate_negatives,
)
from src.codebooks import (
    BCHCodewordGenerator,
    CodebookBase,
    LinearCodeGenerator,
    RNGCodewordGenerator,
)


def sanitize_filename(name: str) -> str:
    """Replace non-alphanumeric characters (except dash/underscore) with dash."""
    return re.sub(r"[^A-Za-z0-9_\-]+", "-", name)


def shorten_model_name(name: str) -> str:
    """Extract short model name from canonical HuggingFace name (last component after /)."""
    return name.split("/")[-1] if "/" in name else name


# ---------------------------------------------------------------------------
# Watermarked texts
# ---------------------------------------------------------------------------

def _read_scored(run_dir: Path) -> pd.DataFrame:
    """The scored texts of a run with uniform column names (older runs used other names)."""
    table = pd.read_csv(run_dir / "generations.csv", dtype=BIT_STRING_COLUMNS)
    found = "retrieved_watermark" if "retrieved_watermark" in table.columns else "recovered_watermark"
    distance = "distance" if "distance" in table.columns else "bit_errors"
    out = pd.DataFrame({
        "run": run_dir.name,
        "prompt_number": table["prompt_number"] if "prompt_number" in table.columns else np.arange(1, len(table) + 1),
        # the prompt itself identifies it across runs; older runs only have their own numbering
        "prompt_key": (table["prompt_text"].astype(str) if "prompt_text" in table.columns
                       else run_dir.name + ":" + pd.Series(np.arange(1, len(table) + 1)).astype(str)),
        "watermark": table["watermark"].astype(np.int64),
        "found": table[found].astype(np.int64),
        "distance": table[distance].astype(np.int64),
        "runner_up_distance": (table["runner_up_distance"] if "runner_up_distance" in table.columns
                               else np.full(len(table), np.nan)),
        "successful_watermark": table["successful_watermark"].astype(bool),
    })
    return out


def load_positive_data(args: argparse.Namespace) -> dict[str, dict]:
    """Discover the watermarked runs that match the settings, grouped by model.

    Runs with bias 0 carry no watermark and are left out here (they are negatives). Returns
    model -> {"table", "runs", "short", "datasets", "decodings", "device", "keys"}.
    """
    exps = discover_experiments(args.output_root, args.runs)
    if exps.empty:
        return {}

    # levenshtein-triton is the same metric as levenshtein (just a faster backend)
    distance_filter = args.distance.replace("-triton", "")
    mask = (
        (exps["n"] == args.n)
        & (exps["u"] == args.u)
        & (exps["distance"] == distance_filter)
        & (exps["codeword_generation"] == args.codebook_generation)
        & (exps["bias"] != 0)
    )
    filtered = exps[mask]
    other_key = filtered[filtered["secret_key"] != str(args.secret_key)]
    for _, run in other_key.iterrows():
        print(f"Warning: left out {Path(run['path']).name}: secret key differs from --secret-key")
    filtered = filtered[filtered["secret_key"] == str(args.secret_key)]
    if args.runs and len(filtered) < len(args.runs):
        used = {Path(p).resolve() for p in filtered["path"]}
        for run in args.runs:
            if Path(run).resolve() not in used:
                print(f"ERROR: --runs: {run} is not a watermarked run with n={args.n}, u={args.u}, "
                      f"distance={args.distance}, codebook={args.codebook_generation} and this secret key")
        sys.exit(1)

    if args.include_models:
        def matches_any(model: str) -> bool:
            target = model.lower()
            return any(s.lower() in target for s in args.include_models)
        filtered = filtered[filtered["model"].apply(matches_any)]

    models: dict[str, dict] = {}
    for model, group in filtered.groupby("model"):
        devices = set(group["device"])
        if len(devices) > 1:
            print(f"Warning: {model}: runs read on several device types ({sorted(devices)}); "
                  f"generated negatives must match one of them, so the model is left out")
            continue
        tables, short, short_known = [], 0, True
        for path in group["path"]:
            tables.append(_read_scored(Path(path)))
            short_file = Path(path) / "short_generations.csv"
            if short_file.is_file():
                short += len(pd.read_csv(short_file))
            else:
                short_known = False
        table = pd.concat(tables, ignore_index=True)
        if table.empty:
            continue
        models[str(model)] = {
            "table": table,
            "runs": [Path(p).name for p in group["path"]],
            "short": short if short_known else None,
            "datasets": set(group["dataset"]),
            "decodings": set(zip(group["temperature"], group["top_p"])),
            "device": devices.pop(),
            "keys": sorted(set(group["secret_key"])),
        }
    return models


def discover_runs_datasets(run_dirs: list[Path]) -> set[str]:
    """The dataset names of the given run folders, from their config.json."""
    names = set()
    for run_dir in run_dirs:
        with open(Path(run_dir) / "config.json", "r", encoding="utf-8") as f:
            names.add(json.load(f)["dataset"]["name"])
    return names


# ---------------------------------------------------------------------------
# Per-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(info: dict, thresholds: dict, negatives: dict) -> dict:
    """Outcomes at each source's threshold, and each threshold's false positive rate on each test half."""
    table = info["table"]
    unique = acceptable(table["distance"], table["runner_up_distance"])
    result = {
        "texts": int(len(table)),
        "short_texts": info["short"],
        "prompts": int(table["prompt_key"].nunique()),
        "runs": info["runs"],
        "keys": info["keys"],
        "runner_up_saved": bool(table["runner_up_distance"].notna().all()),
        # Appendix B's definition: the nearest ID is the right one, before any threshold
        "nearest_correct": rate_record(int(table["successful_watermark"].sum()), len(table)),
        "by_source": {},
    }
    for source, threshold in thresholds.items():
        counts = outcomes(table["watermark"], table["found"], table["distance"], unique, threshold.value)
        entry = {**threshold.record(), "outcomes": outcome_record(counts), "_counts": counts, "test_fpr": {}}
        for test_source, negs in negatives.items():
            test = negs[~negs["calibration"]]
            k, n = false_positives(test["distance"], test["unique"], threshold.value)
            entry["test_fpr"][test_source] = rate_record(k, n)
        result["by_source"][source] = entry
    return result


# ---------------------------------------------------------------------------
# results.txt / results.json
# ---------------------------------------------------------------------------

def write_results(models: dict[str, dict], headline: str, random_info: dict | None,
                  args: argparse.Namespace, save_dir: str) -> None:
    lines = ["=" * 72, f"Match Rate @ FPR <= {args.fpr_target * 100:.2f}% Analysis", "=" * 72, "",
             "Parameters:",
             f"  n (watermark bits): {args.n}",
             f"  u (codeword length): {args.u}",
             f"  distance: {args.distance}",
             *([f"  {distance_unit_note(args.distance)}"] if distance_unit_note(args.distance) else []),
             f"  codeword generation: {args.codebook_generation}",
             f"  target FPR: at most {args.fpr_target * 100:.2f}%",
             f"  negatives: {args.negatives} (headline threshold from: {headline})"]
    if random_info:
        lines.append(f"  random negatives: z={args.z}, seed={args.seed}")
    lines += [
        "",
        "Rules: a read is accepted when its nearest ID is unique (a tie is a rejection) and its",
        "distance is at most the threshold. The threshold is the largest whose false positive rate",
        "on the calibration negatives (odd prompt numbers) is at most the target; the rate is then",
        "measured on the test negatives (even prompt numbers). Shares are of the scored texts (those",
        "that reached u tokens); texts that ended earlier are counted beside them. Intervals: 95% Wilson.",
        "",
    ]

    json_models = {}
    for model, res in models.items():
        lines.append("-" * 72)
        lines.append(f"Model: {model}")
        short = "unknown (a run has no short_generations.csv)" if res["short_texts"] is None else res["short_texts"]
        lines.append(f"  texts scored: {res['texts']} | shorter than u, not scored: {short} | "
                     f"prompts: {res['prompts']} | keys: {len(res['keys'])} | runs: {len(res['runs'])}")
        if res["prompts"] < res["texts"]:
            lines.append(f"  NOTE: {res['texts']} texts come from {res['prompts']} distinct prompts (runs over the same"
                         f" prompts are pooled); the Wilson intervals assume independent texts and are then too"
                         f" narrow: a bootstrap by prompt is needed")
        if not res["runner_up_saved"]:
            lines.append("  NOTE: some runs have no runner_up_distance (made before 2026-12): ties among their"
                         " texts cannot be seen; run re_search.py on them to add it")
        neg = res.get("negatives_info")
        if neg:
            lines.append(f"  generated negatives: {neg['texts']} texts from {len(neg['runs'])} bias-0 run(s)"
                         f" ({neg['shorter_than_u']} shorter than u left out)")
        lines.append(f"  nearest ID correct, before any threshold: "
                     f"{format_rate(res['nearest_correct']['k'], res['nearest_correct']['n'])}")
        head = res["by_source"][headline]
        lines.append(f"  threshold ({headline} negatives): {head['threshold'] if head['threshold'] is not None else 'no limit'}"
                     f" | calibration FPR {format_rate(head['calibration_fpr']['k'], head['calibration_fpr']['n'])}")
        for test_source, fpr in head["test_fpr"].items():
            lines.append(f"  FPR on the {test_source} test half: {format_rate(fpr['k'], fpr['n'])}")
        lines += outcome_lines(head["_counts"], indent="    ")
        if len(res["by_source"]) > 1:
            lines.append("  Comparison of the negative sources:")
            for source, entry in res["by_source"].items():
                t = entry["threshold"] if entry["threshold"] is not None else "no limit"
                lines.append(f"    threshold from {source} negatives: {t}")
                for test_source, fpr in entry["test_fpr"].items():
                    lines.append(f"      FPR on the {test_source} test half: {format_rate(fpr['k'], fpr['n'])}")
                lines += outcome_lines(entry["_counts"], indent="      ")
        json_models[model] = {k: v for k, v in res.items() if k != "by_source"}
        json_models[model]["by_source"] = {
            s: {k: v for k, v in e.items() if k != "_counts"} for s, e in res["by_source"].items()}

    lines.append("-" * 72)
    lines.append("")
    lines.append(f"Summary (threshold from {headline} negatives):")
    width = max([len(m) for m in models] + [5]) + 2
    lines.append(f"  {'Model':<{width}} {'t':>8} {'correct':>9} {'wrong':>8} {'rejected':>9} {'test FPR':>9}")
    for model, res in models.items():
        head = res["by_source"][headline]
        c, n = head["_counts"], head["_counts"]["scored"]
        fpr = head["test_fpr"].get(headline, {"k": 0, "n": 0})
        pct = lambda k, m: f"{k / m * 100:.2f}%" if m else "n/a"
        t = head["threshold"] if head["threshold"] is not None else "none"
        lines.append(f"  {model:<{width}} {t:>8} {pct(c['correct'], n):>9} {pct(c['wrong'], n):>8} "
                     f"{pct(c['rejected'], n):>9} {pct(fpr['k'], fpr['n']):>9}")
    lines.append("")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(save_dir, "results.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    payload = {
        "parameters": {"n": args.n, "u": args.u, "distance": args.distance,
                       "codeword_generation": args.codebook_generation, "secret_key": args.secret_key,
                       "target_fpr": args.fpr_target, "negatives": args.negatives, "headline_source": headline,
                       "z": args.z if random_info else None, "seed": args.seed if random_info else None,
                       "split": "odd prompt numbers (random: odd positions) calibrate, even ones test",
                       "tie_rule": "a tie for nearest is a rejection"},
        "random_negatives": random_info,
        "models": json_models,
    }
    with open(os.path.join(save_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=lambda o: sorted(o) if isinstance(o, set) else str(o))
    print(f"Results saved to: {save_dir}")


# ---------------------------------------------------------------------------
# Table image
# ---------------------------------------------------------------------------

def create_table_image(models: dict[str, dict], headline: str, args: argparse.Namespace, save_path: str) -> None:
    """The headline outcomes per model as a PNG table."""
    col_labels = ["Model", "Scored", "Threshold", "Correct ID", "Wrong ID", "Rejected", "Test FPR"]
    cell_text = []
    for model, res in models.items():
        head = res["by_source"][headline]
        c, n = head["_counts"], head["_counts"]["scored"]
        fpr = head["test_fpr"].get(headline, {"k": 0, "n": 0})
        pct = lambda k, m: f"{k / m * 100:.1f}%" if m else "n/a"
        cell_text.append([shorten_model_name(model), str(n),
                          "none" if head["threshold"] is None else str(head["threshold"]),
                          pct(c["correct"], n), pct(c["wrong"], n), pct(c["rejected"], n),
                          pct(fpr["k"], fpr["n"])])

    fig, ax = plt.subplots(figsize=(10, max(2, len(cell_text) * 0.5 + 1)))
    ax.axis("off")
    table = ax.table(cellText=cell_text, colLabels=col_labels, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.5)
    for j, width in enumerate([0.28, 0.09, 0.1, 0.12, 0.11, 0.11, 0.11]):
        for i in range(len(cell_text) + 1):
            table[(i, j)].set_width(width)
    for j in range(len(col_labels)):
        table[(0, j)].set_facecolor("#4472C4")
        table[(0, j)].set_text_props(color="white", weight="bold")
    for i in range(1, len(cell_text) + 1):
        for j in range(len(col_labels)):
            table[(i, j)].set_facecolor("#D9E2F3" if i % 2 == 0 else "white")
    plt.title(f"Outcomes at FPR <= {args.fpr_target * 100:.2f}% ({headline} negatives; n={args.n}, u={args.u})",
              fontsize=11, fontweight="bold", pad=20)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Table image saved to: {save_path}")


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------

def create_histogram(models: dict[str, dict], negatives_by_model: dict[str, dict], headline: str,
                     args: argparse.Namespace, save_path: str) -> None:
    """Per model: distances of correctly found watermarked texts and of each negative source."""
    names = sorted(models)
    if not names:
        return
    n_cols = 2
    n_rows = math.ceil(len(names) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows), squeeze=False)
    colors = {"random": "tab:red", "generated": "tab:orange"}

    for idx, model in enumerate(names):
        ax = axes[idx // n_cols, idx % n_cols]
        table = models[model]["table"]
        correct = table.loc[table["successful_watermark"], "distance"].to_numpy()
        series = {f"watermarked, nearest correct (n={len(correct)})": (correct, "darkgreen")}
        for source, negs in negatives_by_model[model].items():
            d = negs.loc[negs["distance"] >= 0, "distance"].to_numpy()
            series[f"{source} negatives (n={len(d)})"] = (d, colors.get(source, "gray"))
        top = max([int(v.max()) for v, _ in series.values() if len(v)] + [1])
        bins = np.arange(0, top + 2) - 0.5
        for label, (values, color) in series.items():
            if len(values):
                ax.hist(values, bins=bins, density=True, alpha=0.45, color=color, label=label)
        threshold = models[model]["by_source"][headline]["threshold"]
        if threshold is not None:
            ax.axvline(x=threshold + 0.5, color="black", linestyle="--", linewidth=1.5,
                       label=f"threshold={threshold} ({headline})")
        ax.set_xlabel("Distance")
        ax.set_ylabel("Density")
        ax.set_title(shorten_model_name(model))
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    for idx in range(len(names), n_rows * n_cols):
        axes[idx // n_cols, idx % n_cols].axis("off")
    plt.suptitle(f"Distance distributions (n={args.n}, u={args.u})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Histogram saved to: {save_path}")
    if args.show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Match Rate @ Target FPR Analysis")

    # Required
    parser.add_argument("--n", type=int, required=True, help="Codebook size parameter (2^n entries)")
    parser.add_argument("--u", type=int, required=True, help="Code length in bits")
    parser.add_argument("--distance", type=parse_distance, required=True, help=DISTANCE_HELP)

    # Optional
    parser.add_argument("--codebook-generation", type=str, default="linear", choices=["rng", "bch", "linear"], help="Codeword generation algorithm (default: linear)")
    parser.add_argument("--negatives", choices=["generated", "random", "both"], default="both",
                        help="Where negatives come from: bias-0 runs of each model (generated), random bit strings "
                             "(random), or both, compared side by side (default: both; the generated threshold "
                             "drives the headline outcomes)")
    parser.add_argument("--negatives-root", type=str, default=None,
                        help="Folder with the bias-0 runs (default: --output-root)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for random negatives (default: 42)")
    parser.add_argument("--z", type=int, default=10000, help="Number of random negatives (default: 10000)")
    parser.add_argument("--fpr-target", type=float, default=0.01, help="Largest allowed FPR (default: 0.01)")
    parser.add_argument("--secret-key", type=str, default="25111915", help="Codebook secret key (default: 25111915)")
    parser.add_argument("--bch-m", type=int, default=None, help="BCH field degree m (n0=2^m-1). If None, auto-select optimal")
    parser.add_argument("--output-root", type=str, default="output", help="Root directory with experiment outputs (default: output)")
    parser.add_argument("--runs", type=str, nargs="+", default=None,
                        help="Evaluate exactly these run folders, instead of every matching one under --output-root")
    parser.add_argument("--save-dir", type=str, default="output", help="Directory to save analysis outputs (default: output)")
    parser.add_argument("--output-dir", type=str, default=None, help="Write the results to exactly this folder (default: a new timestamped folder under --save-dir)")
    parser.add_argument("--include-models", type=str, nargs="+", default=None, help="Substring filter for model names")
    parser.add_argument("--num-gpus", type=int, default=0, help="Number of GPUs for Triton search (0 = all available, default: 0)")
    parser.add_argument("--verbose", action="store_true", help="Show detailed progress")
    parser.add_argument("--show", action="store_true", help="Display plots interactively")

    args = parser.parse_args()
    if not 0 < args.fpr_target < 1:
        parser.error("--fpr-target must be between 0 and 1")
    if args.negatives in ("random", "both") and args.z < 2:
        parser.error("--z must be at least 2 (one calibration and one test negative)")
    negatives_root = args.negatives_root or args.output_root

    paths.ensure_directories()

    # Step 1: the watermarked runs
    models = load_positive_data(args)
    if not models:
        print(f"No matching experiments found (n={args.n}, u={args.u}, distance={args.distance}, "
              f"codebook={args.codebook_generation}, bias > 0)")
        sys.exit(1)

    # Step 2: the codebook
    if args.codebook_generation == "rng":
        generator_cls, generator_kwargs = RNGCodewordGenerator, {}
    elif args.codebook_generation == "linear":
        generator_cls, generator_kwargs = LinearCodeGenerator, {}
    else:
        generator_cls, generator_kwargs = BCHCodewordGenerator, {"m": args.bch_m}
    base_codebook = CodebookBase(n=args.n, u=args.u, secret_key=args.secret_key,
                                 generator_cls=generator_cls, generator_kwargs=generator_kwargs)

    # Step 3: generated negatives, per model (searched before any random ones, so a missing
    # bias-0 run stops the script before the long part)
    generated: dict[str, tuple[pd.DataFrame, dict]] = {}
    if args.negatives in ("generated", "both"):
        codebook, codebooks = build_search_codebook(base_codebook, args.distance, args.num_gpus)
        missing = []
        for model, info in models.items():
            runs, reasons = find_negative_runs(negatives_root, model, args.secret_key, args.u, info["device"],
                                               datasets=info["datasets"], decodings=info["decodings"])
            if not runs:
                missing.append((model, reasons))
                continue
            print(f"{model}: generated negatives from {len(runs)} bias-0 run(s)")
            covered = {str(r) for r in discover_runs_datasets(runs)}
            uncovered = sorted(set(info["datasets"]) - covered)
            if uncovered:
                print(f"Warning: {model}: no bias-0 run for the dataset(s) {', '.join(uncovered)}; the threshold "
                      f"comes from the other datasets' texts only")
            generated[model] = generated_negatives(runs, args.u, codebook, codebooks)
        if missing:
            for model, reasons in missing:
                print(f"ERROR: no usable bias-0 run for {model} under {negatives_root}.")
                for reason in reasons:
                    print(f"  left out {reason}")
            print("Make one with main.py and --bias 0 (same model, dataset, prompts, decoding settings and key, "
                  "--u at least this u), or use --negatives random.")
            sys.exit(1)

    # Step 4: random negatives
    random_table, random_info = None, None
    if args.negatives in ("random", "both"):
        print(f"Random negatives: {args.z} (distance={args.distance}, codebook={args.codebook_generation})...")
        d, r = load_or_generate_negatives(
            prefix="negative_distances", n=args.n, u=args.u, secret_key=args.secret_key,
            codeword_generation=args.codebook_generation, distance=args.distance, bch_m=args.bch_m,
            z=args.z, seed=args.seed, num_gpus=args.num_gpus,
        )
        random_table = pd.DataFrame({"prompt_number": np.arange(1, len(d) + 1), "distance": d,
                                     "runner_up_distance": r})
        random_info = {"z": int(len(d)), "ties": int((r == d).sum())}

    # Step 5: thresholds and outcomes per model
    headline = "generated" if args.negatives in ("generated", "both") else "random"
    negatives_by_model: dict[str, dict] = {}
    for model, info in models.items():
        negs = {}
        if model in generated:
            negs["generated"] = generated[model][0]
        if random_table is not None:
            negs["random"] = random_table
        for table in negs.values():
            table["calibration"] = calibration_mask(table["prompt_number"])
            table["unique"] = acceptable(table["distance"], table["runner_up_distance"])
        thresholds = {}
        for source, table in negs.items():
            cal = table[table["calibration"]]
            thresholds[source] = threshold_at_most(cal["distance"], cal["unique"], args.fpr_target)
        result = evaluate_model(info, thresholds, negs)
        if model in generated:
            result["negatives_info"] = generated[model][1]
        info.update(result)
        info["by_source"] = result["by_source"]
        negatives_by_model[model] = negs

    # Step 6: outputs
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir_name = (
        f"matchrate_at_fpr_n{args.n}_u{args.u}_neg-{args.negatives}"
        f"_dist-{args.distance}_c-{args.codebook_generation}"
        f"_fpr{args.fpr_target}_{timestamp}"
    )
    run_save_dir = paths.run_dir(args.output_dir, run_dir_name, args.save_dir)
    results = {model: {k: v for k, v in info.items()
                       if k not in ("table", "datasets", "decodings", "device", "short")}
               for model, info in sorted(models.items())}
    write_results(results, headline, random_info, args, run_save_dir)
    create_table_image(results, headline, args, os.path.join(run_save_dir, "table.png"))
    create_histogram({m: models[m] for m in results}, negatives_by_model, headline, args,
                     os.path.join(run_save_dir, "histogram.png"))
    print(f"\nOutputs saved to: {run_save_dir}")


if __name__ == "__main__":
    main()
