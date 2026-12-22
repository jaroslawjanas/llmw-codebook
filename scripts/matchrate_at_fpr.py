"""
Match Rate @ FPR Analysis Script.

Scores every watermarked run with the given n and u, model by model, at a threshold
on bit_errors whose false positive rate (FPR) is at most the target.

1. Positives: the runs with a watermark (bias other than 0). A text is scored when u
   bits were read from it; shorter texts are counted apart.
2. Negatives (--negatives): texts of the same model generated without a watermark
   (main.py --bias 0, found under --negatives-root), --z random words, or both. Each is
   BCH-decoded with the code of the positives; a negative is a false positive when the
   decoder assigns it any payload at the threshold.
3. The negatives are split: odd prompt numbers (random words: odd positions) set the
   threshold, even ones test it. The threshold is the largest one whose FPR on the
   calibration half is at most the target; the FPR is reported on the test halves.
4. Each scored text ends in one of three outcomes: its own payload accepted (correct),
   another payload accepted (wrong), or none (rejected; a failed BCH decode is always
   rejected). Every rate comes with its counts and a 95% Wilson interval.

Writes results.txt, results.json (every number of results.txt), table.png and histogram.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import src.paths as paths
from scripts.utils import discover_experiments
from scripts.utils.evaluation import format_rate, outcome_lines, outcome_record, outcomes, rate_record
from scripts.utils.negatives import (
    Negatives,
    Positives,
    add_negatives_arguments,
    bch_code_of,
    describe_threshold,
    find_generated_runs,
    generated_negatives,
    load_positives,
    random_negatives,
    reading_settings,
    select_positives,
    wanted_sources,
)
from scripts.utils.parallel import codec_parameters, create_bch_pool, resolve_workers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate the three outcomes of watermarked texts at a threshold whose FPR is at most a target"
    )
    parser.add_argument(
        "--n", type=int, required=True,
        help="Watermark bits (must match experiment n)"
    )
    parser.add_argument(
        "--u", type=int, required=True,
        help="Codeword length (must match experiment u)"
    )
    parser.add_argument(
        "--z", type=int, default=10000,
        help="Number of random negative words (default: 10000, min: 1000); used when --negatives is random or both"
    )
    parser.add_argument(
        "--fpr-target", type=float, default=0.01,
        help="Target FPR: the threshold's FPR on the calibration negatives is at most this (default: 0.01 = 1%%)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed of the random negatives (default: 42)"
    )
    parser.add_argument(
        "--workers", type=int, default=0,
        help="Number of parallel decoding workers (default: 0 = auto = cpu_count)"
    )
    parser.add_argument(
        "--output-root", type=Path, default=None,
        help="Folder whose sub-folders are the runs to analyse (default: output/). "
             "Every watermarked run in it with this n and u is pooled, so give an experiment a folder of its own."
    )
    parser.add_argument(
        "--runs", type=Path, nargs="+", default=None,
        help="Analyse exactly these run folders, instead of every matching one under --output-root"
    )
    add_negatives_arguments(parser, "the folder of --output-root")
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Write the results to exactly this folder (default: a new timestamped folder under output/)"
    )
    args = parser.parse_args()

    args.sources = wanted_sources(args.negatives)
    if "random" in args.sources and args.z < 1000:
        parser.error(f"--z must be at least 1000, got {args.z}")

    if not (0 < args.fpr_target < 1):
        parser.error(f"--fpr-target must be between 0 and 1 (exclusive), got {args.fpr_target}")

    return args


def shorten_model_name(name: str) -> str:
    """Shorten model name by removing org prefix."""
    if "/" in name:
        return name.split("/")[-1]
    return name


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def outcome_counts(pos: Positives, threshold: Optional[int]) -> dict:
    return outcomes(pos.true_ids, pos.found_ids, pos.bit_errors, pos.decoded, threshold)


def evaluate_model(pos: Positives, negative_sets: dict[str, Negatives], target: float) -> dict:
    """Thresholds from each source of negatives, their FPR on every test half, and the outcomes."""
    thresholds = {}
    for source, negatives in negative_sets.items():
        threshold = negatives.threshold(target)
        record = threshold.record()
        record["calibration_decoded"] = int(negatives.half(True)[1].sum())
        record["fpr_test"] = {test_source: rate_record(*test_negatives.false_positives(threshold.value))
                              for test_source, test_negatives in negative_sets.items()}
        record["outcomes"] = outcome_record(outcome_counts(pos, threshold.value))
        thresholds[source] = record
    headline = "generated" if "generated" in negative_sets else "random"
    return {
        "model": pos.model,
        "runs": pos.runs,
        "datasets": pos.datasets,
        "secret_keys": pos.secret_keys,
        "texts_scored": pos.scored,
        "texts_short": pos.short,
        "distinct_prompts": pos.distinct_prompts,
        "bch_decoded": rate_record(int(pos.decoded.sum()), pos.scored),
        "without_threshold": outcome_record(outcome_counts(pos, None)),
        "negatives": {source: negatives.summary() for source, negatives in negative_sets.items()},
        "thresholds": thresholds,
        "headline_source": headline,
    }


def check_consistency(result: dict) -> None:
    """The numbers of one model add up (docker/check_env.py runs the same checks on results.json)."""
    scored = result["texts_scored"]
    blocks = [("without threshold", result["without_threshold"])]
    blocks += [(f"threshold from {s}", r["outcomes"]) for s, r in result["thresholds"].items()]
    for name, block in blocks:
        parts = [block[key]["k"] for key in ("correct", "wrong", "rejected")]
        assert sum(parts) == block["scored"] == scored, (name, block)
        assert block["wrong_among_accepted"]["n"] == parts[0] + parts[1], (name, block)
    for source, record in result["thresholds"].items():
        cal = record["calibration_fpr"]
        assert cal["k"] <= np.floor(record["target_fpr"] * cal["n"] + 1e-9), (source, record)


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------

SOURCE_TITLES = {
    "generated": "generated text without a watermark (bias-0 runs of this model)",
    "random": "random words",
}


def _rate(record: dict) -> str:
    return format_rate(record["k"], record["n"])


def _counts(block: dict) -> dict:
    """outcome_record back to the counts outcome_lines takes."""
    return {"scored": block["scored"], "correct": block["correct"]["k"], "wrong": block["wrong"]["k"],
            "rejected": block["rejected"]["k"], "decode_failed": block["decode_failed"]}


def results_lines(args: argparse.Namespace, code: dict, results: list[dict], random_set: Optional[Negatives]) -> list[str]:
    target = f"{args.fpr_target * 100:.2f}%"
    lines = ["=" * 70, f"Match Rate @ FPR <= {target} Analysis", "=" * 70, ""]
    lines += [
        "Parameters:",
        f"  n (watermark bits): {args.n}",
        f"  u (codeword length): {args.u}",
        f"  BCH code: m={code['m']}, k={code['k']}, corrects t={code['t']} bits; a decode with more than t "
        f"wrong bits fails and is never accepted",
        f"  negatives: {args.negatives}",
        f"  target FPR: {target} (the threshold's FPR on the calibration negatives is at most this)",
    ]
    if random_set is not None:
        lines += [f"  z (random negatives): {args.z}", f"  seed (random negatives): {args.seed}"]
    lines += [
        "",
        "Rules:",
        "  A text is scored when u bits were read from it; shorter texts are counted apart, not in the shares.",
        "  A text is accepted when its BCH decode succeeds and bit_errors <= threshold.",
        "  Outcomes of a scored watermarked text: correct ID accepted, wrong ID accepted, rejected.",
        "  FPR: share of non-watermarked texts accepted with any ID (failed decodes count in the denominator).",
        "  Negatives with odd prompt numbers (random words: odd positions) set the threshold; even ones test it.",
        "  Intervals: 95% Wilson.",
        "",
    ]
    if random_set is not None:
        s = random_set.summary()
        lines += [
            "Random negatives (the same for every model):",
            f"  words: {s['texts']} (calibration {s['calibration']}, test {s['test']}); "
            f"BCH decode succeeded for {s['bch_decoded']}",
            "",
        ]

    lines += ["Model Results:", "-" * 70]
    for r in results:
        short = "unknown (a run has no short_generations.csv)" if r["texts_short"] is None else r["texts_short"]
        lines += [
            f"Model: {r['model']}",
            f"  Watermarked runs: {len(r['runs'])} (datasets: {', '.join(r['datasets'])}); secret keys: {r['secret_keys']}",
            f"  Texts scored (u bits read): {r['texts_scored']}, from "
            f"{'an unknown number of' if r['distinct_prompts'] is None else r['distinct_prompts']} distinct prompts",
            f"  Texts shorter than u bits (not scored): {short}",
            f"  BCH decode succeeded: {_rate(r['bch_decoded'])}",
            "  Without a threshold (every successful decode accepted):",
        ]
        lines += outcome_lines(_counts(r["without_threshold"]), "    ")
        if "generated" in r["negatives"]:
            g = r["negatives"]["generated"]
            lines += [
                "  Generated negatives:",
                f"    runs: {len(g['runs'])}; texts: {g['texts']} from {g['distinct_prompts']} distinct prompts; "
                f"secret keys: {g['secret_keys']}",
                f"    calibration {g['calibration']}, test {g['test']}; BCH decode succeeded for {g['bch_decoded']}; "
                f"left out (fewer than u bits read): {g['left_out_fewer_than_u_bits']}",
            ]
        for source, record in r["thresholds"].items():
            headline = "  [headline]" if source == r["headline_source"] else ""
            lines += [
                f"  Threshold from {SOURCE_TITLES[source]}:{headline}",
                f"    {describe_threshold(record['threshold'])}",
                f"    FPR on the calibration negatives: {_rate(record['calibration_fpr'])} "
                f"({record['calibration_decoded']} of them decoded at all)",
            ]
            for test_source, fpr in record["fpr_test"].items():
                lines.append(f"    FPR on the {test_source} test negatives: {_rate(fpr)}")
            lines += outcome_lines(_counts(record["outcomes"]), "    ")
        lines.append("-" * 70)

    lines += ["", "Summary (headline threshold of each model):"]
    width = max(len(shorten_model_name(r["model"])) for r in results) + 2
    lines.append(f"  {'Model':<{width}}{'Negatives':<11}{'Threshold':<11}Correct ID accepted")
    for r in results:
        record = r["thresholds"][r["headline_source"]]
        t = "none" if record["threshold"] is None else str(record["threshold"])
        lines.append(f"  {shorten_model_name(r['model']):<{width}}{r['headline_source']:<11}{t:<11}"
                     f"{_rate(record['outcomes']['correct'])}")
    return lines


def _short_rate(record: dict) -> str:
    if record["n"] == 0:
        return "n/a"
    low, high = record["wilson95"]
    return f"{100 * record['rate']:.1f}% [{100 * low:.1f}, {100 * high:.1f}]"


def create_table_png(results: list[dict], args: argparse.Namespace, output_path: Path) -> None:
    """Create summary table as PNG image (headline threshold of each model)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not installed, skipping table.png")
        return

    cell_data = []
    for r in results:
        record = r["thresholds"][r["headline_source"]]
        o = record["outcomes"]
        fpr = record["fpr_test"][r["headline_source"]]
        cell_data.append([
            shorten_model_name(r["model"]),
            f"{r['texts_scored']}" + ("" if r["texts_short"] is None else f" (+{r['texts_short']} short)"),
            f"{r['headline_source']}: " + ("none" if record["threshold"] is None else f"<= {record['threshold']}"),
            _short_rate(o["correct"]),
            _short_rate(o["wrong"]),
            _short_rate(o["rejected"]),
            f"{fpr['k']}/{fpr['n']}",
        ])

    col_labels = ["Model", "Scored texts", "Threshold", "Correct ID", "Wrong ID", "Rejected", "FPR (test)"]

    fig, ax = plt.subplots(figsize=(14, max(2, len(results) * 0.5 + 1)))
    ax.axis("off")

    table = ax.table(
        cellText=cell_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.5)

    col_widths = [0.20, 0.12, 0.13, 0.15, 0.15, 0.15, 0.10]
    for i, width in enumerate(col_widths):
        for row in range(len(cell_data) + 1):
            table[(row, i)].set_width(width)

    for i in range(len(col_labels)):
        table[(0, i)].set_facecolor("#4472C4")
        table[(0, i)].set_text_props(color="white", weight="bold")

    for i in range(1, len(cell_data) + 1):
        color = "#D9E2F3" if i % 2 == 0 else "white"
        for j in range(len(col_labels)):
            table[(i, j)].set_facecolor(color)

    plt.title(
        f"Outcomes at FPR <= {args.fpr_target * 100:.2f}% (n={args.n}, u={args.u}; 95% Wilson intervals)",
        fontsize=11,
        fontweight="bold",
        pad=20
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def create_histogram_png(
    positives: dict[str, Positives],
    generated: dict[str, Negatives],
    random_set: Optional[Negatives],
    results: list[dict],
    code: dict,
    args: argparse.Namespace,
    output_path: Path,
) -> None:
    """Per model: bit_errors of the watermarked texts against those of each source of negatives."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not installed, skipping histogram.png")
        return

    n_models = len(results)
    if n_models == 0:
        return

    n_cols = 2
    n_rows = (n_models + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows), squeeze=False)

    arrays = [p.bit_errors for p in positives.values()] + [g.bit_errors for g in generated.values()]
    if random_set is not None:
        arrays.append(random_set.bit_errors)
    max_errors = max([int(a.max()) for a in arrays if len(a)] + [code["t"] + 1])
    bins = np.arange(0, max_errors + 2) - 0.5
    styles = {"generated": dict(color="darkorange", linestyle="-."), "random": dict(color="red", linestyle=":")}

    for idx, r in enumerate(results):
        ax = axes[idx // n_cols, idx % n_cols]
        model = r["model"]
        pos = positives[model]
        if random_set is not None:
            ax.hist(random_set.bit_errors, bins=bins, alpha=0.35, color="red", density=True,
                    label=f"Random words (n={random_set.total})")
        if model in generated:
            ax.hist(generated[model].bit_errors, bins=bins, alpha=0.45, color="darkorange", density=True,
                    label=f"Generated, no watermark (n={generated[model].total})")
        if pos.scored:
            ax.hist(pos.bit_errors, bins=bins, alpha=0.6, color="darkgreen", density=True,
                    label=f"Watermarked (n={pos.scored})")
        ax.axvline(code["t"] + 0.5, color="black", linestyle="--", linewidth=1.5,
                   label=f"BCH limit t={code['t']} (beyond: decode fails)")
        for source, record in r["thresholds"].items():
            if record["threshold"] is not None and record["threshold"] < code["t"]:
                ax.axvline(record["threshold"] + 0.5, linewidth=1.5, **styles[source],
                           label=f"Threshold from {source} = {record['threshold']}")
        ax.set_xlabel("Bit Errors")
        ax.set_ylabel("Density")
        ax.set_title(shorten_model_name(model))
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    for idx in range(n_models, n_rows * n_cols):
        axes[idx // n_cols, idx % n_cols].axis("off")

    plt.suptitle(
        f"Bit Error Distributions (n={args.n}, u={args.u}, target FPR {args.fpr_target * 100:.2f}%)",
        fontsize=14,
        fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------

def negative_experiments_for(args: argparse.Namespace, experiments):
    """The runs among which the runs without a watermark are looked for."""
    if args.negatives_root is None:
        return experiments
    if args.output_root is not None and Path(args.negatives_root).resolve() == Path(args.output_root).resolve():
        return experiments
    return discover_experiments(args.negatives_root)


def main() -> None:
    args = parse_args()

    experiments = discover_experiments(args.output_root, args.runs)
    if experiments.empty:
        print("Error: No experiments found in output directory")
        sys.exit(1)

    matching = select_positives(experiments, args.n, args.u)
    if matching.empty:
        available = experiments[experiments["watermarked"]][["n", "u"]].drop_duplicates().values.tolist()
        print(f"Error: No watermarked experiments found with n={args.n}, u={args.u}")
        print(f"Available (n, u) combinations: {available}")
        sys.exit(1)

    if args.runs is not None and len(matching) < len(args.runs):
        used = {Path(p).resolve() for p in matching["path"]}
        for run in args.runs:
            if run.resolve() not in used:
                print(f"Error: --runs: {run} is not a watermarked run with n={args.n}, u={args.u}")
        sys.exit(1)

    code = bch_code_of(matching)
    models = sorted(matching["model"].unique())
    print(f"Found {len(models)} models with n={args.n}, u={args.u} (BCH m={code['m']}, k={code['k']}, t={code['t']}):")
    for m in models:
        print(f"  - {m}")
    print()

    settings = {model: reading_settings(model, matching[matching["model"] == model]) for model in models}

    # Every model's runs without a watermark are found before any slow work
    generated_runs = {}
    if "generated" in args.sources:
        root = args.negatives_root if args.negatives_root is not None else args.output_root
        # with --runs, experiments holds only the named runs, so the negatives are looked for on their own
        negative_experiments = (negative_experiments_for(args, experiments) if args.runs is None
                                else discover_experiments(root))
        for model in models:
            # Texts without a watermark of the same datasets, where there are any
            datasets = set(matching.loc[matching["model"] == model, "dataset"])
            candidates = negative_experiments
            if not candidates.empty:
                same = candidates[candidates["dataset"].isin(datasets)]
                if ((same["model"] == model) & ~same["watermarked"]).any():
                    candidates = same
                else:
                    print(f"Warning: {model}: no run without a watermark on {', '.join(sorted(datasets))}; "
                          f"those of other datasets set its threshold")
            generated_runs[model] = find_generated_runs(
                candidates, model, args.n, args.u, settings[model], root, "--negatives")
            print(f"Runs without a watermark of {model}: {len(generated_runs[model])}")

    workers = resolve_workers(args.workers)
    print(f"Decoding the negatives with the positives' BCH code ({workers} workers)...")
    with create_bch_pool(n=args.n, u=args.u, workers=workers, bch_m=code["m"]) as pool:
        params = codec_parameters(pool)
        assert (params["m"], params["k"], params["t"]) == (code["m"], code["k"], code["t"]), (
            f"the decoder's BCH code {params} is not the one of the runs {code}")
        random_set = random_negatives(pool, args.u, args.z, args.seed, code["t"]) if "random" in args.sources else None
        generated = {model: generated_negatives(pool, model, runs, args.u, code["t"])
                     for model, runs in generated_runs.items()}

    results, positives = [], {}
    for model in models:
        pos = load_positives(model, matching[matching["model"] == model], code["t"])
        positives[model] = pos
        negative_sets = {}
        if model in generated:
            negative_sets["generated"] = generated[model]
        if random_set is not None:
            negative_sets["random"] = random_set
        result = evaluate_model(pos, negative_sets, args.fpr_target)
        check_consistency(result)
        results.append(result)

    # Highest headline match rate first
    results.sort(key=lambda r: -(r["thresholds"][r["headline_source"]]["outcomes"]["correct"]["rate"] or 0.0))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    z_part = f"_z{args.z}" if random_set is not None else ""
    output_dir = Path(paths.run_dir(
        args.output_dir,
        f"matchrate_at_fpr_n{args.n}_u{args.u}_{args.negatives}{z_part}_fpr{args.fpr_target}_{timestamp}",
        Path(__file__).parent.parent / "output",
    ))

    lines = results_lines(args, code, results, random_set)
    with open(output_dir / "results.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    document = {
        "parameters": {
            "n": args.n,
            "u": args.u,
            "bch": code,
            "fpr_target": args.fpr_target,
            "negatives": args.negatives,
            "z": args.z if random_set is not None else None,
            "seed": args.seed if random_set is not None else None,
            "output_root": str(args.output_root) if args.output_root is not None else None,
            "runs": [str(run) for run in args.runs] if args.runs is not None else None,
            "negatives_root": str(args.negatives_root) if args.negatives_root is not None else None,
        },
        "random_negatives": random_set.summary() if random_set is not None else None,
        "models": results,
    }
    with open(output_dir / "results.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(document, f, indent=2)
        f.write("\n")

    create_table_png(results, args, output_dir / "table.png")
    create_histogram_png(positives, generated, random_set, results, code, args, output_dir / "histogram.png")

    print(f"\nResults saved to: {output_dir}")
    print("\nSummary (headline threshold of each model):")
    print("-" * 70)
    for r in results:
        record = r["thresholds"][r["headline_source"]]
        print(f"  {shorten_model_name(r['model']):<30} from {r['headline_source']} negatives: "
              f"{describe_threshold(record['threshold'])}")
        print(f"    correct ID accepted: {_rate(record['outcomes']['correct'])}")
        print("    FPR on test negatives: "
              + "; ".join(f"{s} {_rate(v)}" for s, v in record["fpr_test"].items()))


if __name__ == "__main__":
    main()
