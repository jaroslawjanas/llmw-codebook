"""
BCH Attack Robustness Analysis Script.

Tests how watermark detection degrades under substitution, insertion and deletion
attacks applied to the bits read from each text (not to the text itself).

For each attack type and every budget from 0 to the maximum, every scored watermarked
text (u bits read) is attacked and BCH-decoded, and ends in one of three outcomes at
the threshold: correct payload accepted, wrong payload accepted, rejected (a failed
decode is always rejected). Every rate comes with its counts and a 95% Wilson interval.

The threshold comes from negatives as in matchrate_at_fpr.py (--negatives: texts of the
same model generated without a watermark, random words, or both): the largest one whose
false-positive rate on the calibration half is at most --fpr-target. By default it is
set once, on negatives as they are read. With --calibrate-on-attacked, the negatives are
attacked like the watermarked texts, and each attack and budget gets a threshold of its
own from its attacked calibration half, with its false-positive rate measured on its
attacked test half.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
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
    decoded,
    describe_threshold,
    find_generated_runs,
    generated_negatives,
    load_positives,
    random_negatives,
    reading_settings,
    select_positives,
    wanted_sources,
)
from scripts.utils.parallel import (
    attack_and_decode_parallel,
    codec_parameters,
    create_bch_pool,
    resolve_workers,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test BCH watermark robustness against substitution, insertion, and deletion attacks"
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
        "--attack-budget", type=float, default=0.1,
        help="Attack budget: if < 1.0, percentage of u; if >= 1, absolute number of bits (default: 0.1 = 10%%)"
    )
    parser.add_argument(
        "--z", type=int, default=50000,
        help="Number of random negative words (default: 50000, min: 1000); used when --negatives is random or both"
    )
    parser.add_argument(
        "--fpr-target", type=float, default=0.01,
        help="Target FPR: the threshold's FPR on the calibration negatives is at most this (default: 0.01 = 1%%)"
    )
    add_negatives_arguments(parser, "the folder of --output-root")
    parser.add_argument(
        "--calibrate-on-attacked", action="store_true",
        help="Attack the negatives too, and set the threshold of every attack and budget on its attacked "
             "calibration half (default: one threshold, set on the negatives as they are read)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--workers", type=int, default=0,
        help="Number of parallel workers (default: 0 = auto = cpu_count)"
    )
    parser.add_argument(
        "--output-root", type=Path, default=None,
        help="Folder whose sub-folders are the runs to analyse (default: output/). "
             "Every watermarked run in it with this n and u is pooled, so give an experiment a folder of its own."
    )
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

    # Convert budget to integer
    if args.attack_budget < 1.0:
        args.max_budget = math.ceil(args.attack_budget * args.u)
    else:
        args.max_budget = int(args.attack_budget)

    if args.max_budget <= 0:
        parser.error(f"Attack budget must result in at least 1 bit, got {args.max_budget}")

    return args


def shorten_model_name(name: str) -> str:
    """Shorten model name by removing org prefix."""
    if "/" in name:
        return name.split("/")[-1]
    return name


def apply_substitution_attack(
    codeword: np.ndarray,
    budget: int,
    rng: np.random.Generator
) -> np.ndarray:
    """
    Flip `budget` random bits in the codeword.

    Args:
        codeword: Binary array of length u
        budget: Number of bits to flip
        rng: Random number generator

    Returns:
        Attacked codeword (copy with bits flipped)
    """
    if budget == 0:
        return codeword.copy()

    attacked = codeword.copy()
    indices = rng.choice(len(codeword), size=budget, replace=False)
    attacked[indices] = 1 - attacked[indices]  # Flip bits
    return attacked


def apply_insertion_attack(
    codeword: np.ndarray,
    budget: int,
    rng: np.random.Generator
) -> np.ndarray:
    """
    Insert `budget` random bits at random positions, then truncate to original length.

    This simulates an attacker inserting extra tokens/bits, which shifts the alignment.
    After insertion, we truncate from the end to maintain length u.

    Args:
        codeword: Binary array of length u
        budget: Number of bits to insert
        rng: Random number generator

    Returns:
        Attacked codeword (with insertions and truncated to length u)
    """
    if budget == 0:
        return codeword.copy()

    u = len(codeword)
    result = list(codeword)

    # Generate random positions and bits to insert
    # Insert one at a time to avoid index shifting complexity
    for _ in range(budget):
        pos = rng.integers(0, len(result) + 1)
        bit = rng.integers(0, 2)
        result.insert(pos, bit)

    # Truncate to original length u
    return np.array(result[:u], dtype=np.uint8)


def apply_deletion_attack(
    codeword: np.ndarray,
    budget: int,
    rng: np.random.Generator
) -> np.ndarray:
    """
    Delete `budget` random bits, then pad with 0s to original length.

    This simulates an attacker deleting tokens/bits from the watermarked text.
    After deletion, we pad with zeros at the end to maintain length u.

    Args:
        codeword: Binary array of length u
        budget: Number of bits to delete
        rng: Random number generator

    Returns:
        Attacked codeword (with deletions and padded to length u)
    """
    if budget == 0:
        return codeword.copy()

    u = len(codeword)

    # Select indices to delete (ensure we don't delete more than available)
    n_to_delete = min(budget, u)
    delete_indices = set(rng.choice(u, size=n_to_delete, replace=False))

    # Keep non-deleted bits
    result = [codeword[i] for i in range(u) if i not in delete_indices]

    # Pad with zeros to reach original length
    while len(result) < u:
        result.append(0)

    return np.array(result, dtype=np.uint8)


ATTACK_NAMES = ["Substitution", "Insertion", "Deletion"]
ATTACKS = {
    "substitution": apply_substitution_attack,
    "insertion": apply_insertion_attack,
    "deletion": apply_deletion_attack,
}


def seed_entropy(seed: int, budget: int, stream: str):
    """The random stream of one attack job: seed + budget for the watermarked texts (the
    same for the three attacks, as before), and a stream of its own for each set of
    negatives. Since every scored text is attacked now, not only the ones recovered
    before the attack, a text can draw other positions than in earlier versions."""
    if stream == "positives":
        return seed + budget
    return [seed, budget, {"generated": 1, "random": 2}[stream]]


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def evaluate(pos: Positives, sets: dict[str, Negatives], thresholds: dict, target: float,
             attacked_pos: dict, attacked_neg: dict, args: argparse.Namespace, t_code: int) -> dict:
    """{attack: {budget: {source: record}}} for one model.

    thresholds: the thresholds set on unattacked negatives, used unless --calibrate-on-attacked.
    attacked_pos: {(attack, budget): (found, bit_errors)} of this model's texts.
    attacked_neg: {(source, attack, budget): (found, bit_errors)} of the negatives (only with
    --calibrate-on-attacked).
    """
    out = {}
    for name in ATTACK_NAMES:
        attack = name.lower()
        out[name] = {}
        for budget in range(args.max_budget + 1):
            found, errors = attacked_pos[(attack, budget)]
            ok = decoded(errors, t_code)
            records = {}
            if args.calibrate_on_attacked:
                attacked_sets = {
                    source: dataclasses.replace(
                        negatives,
                        bit_errors=attacked_neg[(source, attack, budget)][1],
                        decoded=decoded(attacked_neg[(source, attack, budget)][1], t_code))
                    for source, negatives in sets.items()
                }
            for source in sets:
                if args.calibrate_on_attacked:
                    threshold = attacked_sets[source].threshold(target)
                    record = threshold.record()
                    record["fpr_test"] = {s: rate_record(*n.false_positives(threshold.value))
                                          for s, n in attacked_sets.items()}
                    value = threshold.value
                else:
                    value = thresholds[source].value
                    record = {"threshold": value}
                counts = outcomes(pos.true_ids, found, errors, ok, value)
                record["outcomes"] = outcome_record(counts)
                records[source] = record
            out[name][budget] = records
    return out


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------

def _counts(block: dict) -> dict:
    return {"scored": block["scored"], "correct": block["correct"]["k"], "wrong": block["wrong"]["k"],
            "rejected": block["rejected"]["k"], "decode_failed": block["decode_failed"]}


def _rate(record: dict) -> str:
    return format_rate(record["k"], record["n"])


def create_model_plot(model: str, attacks: dict, headline: str, args: argparse.Namespace, output_path: Path) -> None:
    """
    A PNG with 3 subplots (substitution, insertion, deletion).

    X-axis: number of adversarial interventions. Y-axis: share of texts whose own payload
    is accepted, with the 95% Wilson band of the headline source of negatives. The green
    dashed line is the budget-0 value.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not installed, skipping plot generation")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = {"generated": "#4A90D9", "random": "#D9534F"}

    for ax, attack_name in zip(axes, ATTACK_NAMES):
        results = attacks[attack_name]
        budgets = sorted(results.keys())
        sources = list(results[budgets[0]].keys())
        for source in sources:
            correct = [results[b][source]["outcomes"]["correct"] for b in budgets]
            rates = [100 * (c["rate"] or 0.0) for c in correct]
            style = "-" if source == headline else "--"
            ax.plot(budgets, rates, style, color=colors[source], linewidth=1.5, label=f"threshold from {source}")
            ax.plot(budgets[1:], rates[1:], "o", color=colors[source], markersize=4)
            if source == headline:
                low = [100 * c["wilson95"][0] if c["wilson95"] else 0.0 for c in correct]
                high = [100 * c["wilson95"][1] if c["wilson95"] else 0.0 for c in correct]
                ax.fill_between(budgets, low, high, color=colors[source], alpha=0.15, linewidth=0)
                baseline = rates[0]
                ax.axhline(y=baseline, color="green", linestyle="--", linewidth=1.5, alpha=0.8)
                ax.text(budgets[-1] - 0.5, baseline - 4, f"{baseline:.1f}%",
                        color="green", fontsize=9, ha="right", va="top")
                for x, y in zip(budgets[1:], rates[1:]):
                    y_offset = 5 if y < 90 else -12
                    ax.annotate(f"{y:.0f}%", (x, y), textcoords="offset points",
                                xytext=(0, y_offset), ha="center", fontsize=7, color="#333333")

        ax.set_xlabel("Number of adversarial interventions")
        ax.set_ylabel(f"Correct ID accepted (%) @ FPR <= {args.fpr_target * 100:.2f}%")
        ax.set_title(attack_name)
        ax.set_ylim(0, 100)
        ax.set_xlim(budgets[0], budgets[-1])
        max_ticks = 20
        if len(budgets) > max_ticks:
            step = len(budgets) // max_ticks + 1
            ax.set_xticks(budgets[::step])
        else:
            ax.set_xticks(budgets)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")

    calibration = "attacked negatives" if args.calibrate_on_attacked else "unattacked negatives"
    plt.suptitle(
        f"Attack Robustness: {shorten_model_name(model)} (n={args.n}, u={args.u}, "
        f"FPR <= {args.fpr_target * 100:.2f}% on {calibration})",
        fontsize=12,
        fontweight="bold"
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def results_lines(args: argparse.Namespace, code: dict, models: list[str], per_model: dict) -> list[str]:
    lines = ["=" * 70, "BCH Attack Robustness Analysis", "=" * 70, ""]
    lines += [
        "Parameters:",
        f"  n (watermark bits): {args.n}",
        f"  u (codeword length): {args.u}",
        f"  BCH code: m={code['m']}, k={code['k']}, corrects t={code['t']} bits; a failed decode is never accepted",
        f"  max attack budget: {args.max_budget} bits",
        f"  negatives: {args.negatives}",
    ]
    if "random" in args.sources:
        lines.append(f"  z (random negatives): {args.z}")
    lines += [
        f"  target FPR: {args.fpr_target * 100:.2f}% (on the calibration half of the negatives)",
        f"  thresholds set on: "
        + ("the attacked negatives, one per attack and budget" if args.calibrate_on_attacked
           else "the negatives as read, one per model and source"),
        f"  seed: {args.seed}",
        "",
        "Every scored text (u bits read) is attacked. Outcomes: correct ID accepted, wrong ID accepted, rejected.",
        "Intervals: 95% Wilson.",
        "",
    ]

    short_names = {m: shorten_model_name(m) for m in models}
    width = max(len(s) for s in short_names.values()) + 2
    budgets = list(range(args.max_budget + 1))

    for model in models:
        r = per_model[model]
        short = "unknown" if r["texts_short"] is None else r["texts_short"]
        lines += [
            f"Model: {model}",
            f"  texts scored: {r['texts_scored']} from {r['distinct_prompts'] or 'an unknown number of'} distinct prompts "
            f"(runs: {len(r['runs'])}, secret keys: {r['secret_keys']}); shorter than u bits: {short}",
        ]
        for source, record in r["thresholds_unattacked"].items():
            lines.append(f"  threshold from {source} negatives as read: {describe_threshold(record['threshold'])}; "
                         f"calibration FPR {_rate(record['calibration_fpr'])}")
            for test_source, fpr in record["fpr_test"].items():
                lines.append(f"    FPR on the {test_source} test negatives as read: {_rate(fpr)}")
        lines.append("")

    for attack_name in ATTACK_NAMES:
        for source in per_model[models[0]]["thresholds_unattacked"]:
            lines.append(f"Correct ID accepted (%) at FPR <= {args.fpr_target * 100:.2f}%, threshold from "
                         f"{source} negatives — {attack_name}")
            header = " " * width + "".join(f"{b:>7}" for b in budgets)
            lines.append(header)
            lines.append("-" * len(header))
            for model in models:
                attack = per_model[model]["attacks"][attack_name]
                row = f"{short_names[model]:<{width}}"
                row += "".join(f"{100 * (attack[b][source]['outcomes']['correct']['rate'] or 0.0):>7.2f}"
                               for b in budgets)
                lines.append(row)
            lines.append("")

    lines += ["Outcomes per budget (headline threshold of each model):", ""]
    for model in models:
        r = per_model[model]
        headline = r["headline_source"]
        for attack_name in ATTACK_NAMES:
            lines.append(f"{model} — {attack_name} — threshold from {headline} negatives")
            for budget in budgets:
                record = r["attacks"][attack_name][budget][headline]
                head = f"  budget {budget}: {describe_threshold(record['threshold'])}"
                if args.calibrate_on_attacked:
                    head += f"; calibration FPR {_rate(record['calibration_fpr'])}; test FPR " + "; ".join(
                        f"{s} {_rate(v)}" for s, v in record["fpr_test"].items())
                lines.append(head)
                lines += outcome_lines(_counts(record["outcomes"]), "    ")
            lines.append("")
    return lines


def main() -> None:
    args = parse_args()

    experiments = discover_experiments(args.output_root)
    if experiments.empty:
        print("Error: No experiments found in output directory")
        sys.exit(1)

    matching = select_positives(experiments, args.n, args.u)
    if matching.empty:
        available = experiments[experiments["watermarked"]][["n", "u"]].drop_duplicates().values.tolist()
        print(f"Error: No watermarked experiments found with n={args.n}, u={args.u}")
        print(f"Available (n, u) combinations: {available}")
        sys.exit(1)

    code = bch_code_of(matching)
    models = sorted(matching["model"].unique())
    print(f"Found {len(models)} models with n={args.n}, u={args.u}:")
    for m in models:
        print(f"  - {m}")
    print()

    settings = {model: reading_settings(model, matching[matching["model"] == model]) for model in models}
    generated_runs = {}
    if "generated" in args.sources:
        from scripts.matchrate_at_fpr import negative_experiments_for
        negative_experiments = negative_experiments_for(args, experiments)
        root = args.negatives_root if args.negatives_root is not None else args.output_root
        for model in models:
            generated_runs[model] = find_generated_runs(
                negative_experiments, model, args.n, args.u, settings[model], root, "--negatives")

    positives = {model: load_positives(model, matching[matching["model"] == model], code["t"]) for model in models}
    for model, pos in positives.items():
        print(f"  {shorten_model_name(model)}: {pos.scored} scored texts")

    workers = resolve_workers(args.workers)
    print(f"Using {workers} parallel workers\n")

    with create_bch_pool(n=args.n, u=args.u, workers=workers, bch_m=code["m"]) as pool:
        params = codec_parameters(pool)
        assert (params["m"], params["k"], params["t"]) == (code["m"], code["k"], code["t"]), (
            f"the decoder's BCH code {params} is not the one of the runs {code}")
        random_set = random_negatives(pool, args.u, args.z, args.seed, code["t"]) if "random" in args.sources else None
        generated = {model: generated_negatives(pool, model, runs, args.u, code["t"])
                     for model, runs in generated_runs.items()}

        jobs = []
        for name in ATTACK_NAMES:
            attack = name.lower()
            for budget in range(args.max_budget + 1):
                for model, pos in positives.items():
                    jobs.append((("positives", model), attack, budget, pos.words,
                                 seed_entropy(args.seed, budget, "positives")))
                if args.calibrate_on_attacked:
                    for model, negatives in generated.items():
                        jobs.append((("generated", model), attack, budget, negatives.words,
                                     seed_entropy(args.seed, budget, "generated")))
                    if random_set is not None:
                        jobs.append((("random", None), attack, budget, random_set.words,
                                     seed_entropy(args.seed, budget, "random")))
        attacked = attack_and_decode_parallel(pool, jobs)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(paths.run_dir(
        args.output_dir,
        f"attack_robustness_n{args.n}_u{args.u}_budget{args.max_budget}_{timestamp}",
        Path(__file__).parent.parent / "output",
    ))

    per_model = {}
    for model in models:
        pos = positives[model]
        sets = {}
        if model in generated:
            sets["generated"] = generated[model]
        if random_set is not None:
            sets["random"] = random_set
        thresholds = {source: negatives.threshold(args.fpr_target) for source, negatives in sets.items()}
        unattacked = {}
        for source, threshold in thresholds.items():
            record = threshold.record()
            record["fpr_test"] = {s: rate_record(*n.false_positives(threshold.value)) for s, n in sets.items()}
            unattacked[source] = record
        attacked_pos = {(attack, budget): value for (tag, attack, budget), value in attacked.items()
                        if tag == ("positives", model)}
        attacked_neg = {}
        if args.calibrate_on_attacked:
            for (tag, attack, budget), value in attacked.items():
                if tag == ("generated", model) or tag == ("random", None):
                    attacked_neg[(tag[0], attack, budget)] = value
        attacks = evaluate(pos, sets, thresholds, args.fpr_target, attacked_pos, attacked_neg, args, code["t"])
        for name in ATTACK_NAMES:
            for budget, records in attacks[name].items():
                for record in records.values():
                    o = record["outcomes"]
                    assert o["correct"]["k"] + o["wrong"]["k"] + o["rejected"]["k"] == o["scored"] == pos.scored
        per_model[model] = {
            "model": model,
            "runs": pos.runs,
            "secret_keys": pos.secret_keys,
            "texts_scored": pos.scored,
            "texts_short": pos.short,
            "distinct_prompts": pos.distinct_prompts,
            "negatives": {source: negatives.summary() for source, negatives in sets.items()},
            "thresholds_unattacked": unattacked,
            "headline_source": "generated" if "generated" in sets else "random",
            "attacks": attacks,
        }

        short_model = model.replace("/", "_")
        create_model_plot(model, attacks, per_model[model]["headline_source"], args,
                          output_dir / f"{short_model}_robustness.png")
        print(f"  Saved plot: {short_model}_robustness.png")

    lines = results_lines(args, code, models, per_model)
    text = "\n".join(lines) + "\n"
    print(text)
    with open(output_dir / "results.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    document = {
        "parameters": {
            "n": args.n, "u": args.u, "bch": code, "max_budget": args.max_budget,
            "fpr_target": args.fpr_target, "negatives": args.negatives,
            "calibrate_on_attacked": args.calibrate_on_attacked,
            "z": args.z if random_set is not None else None, "seed": args.seed,
        },
        "random_negatives": random_set.summary() if random_set is not None else None,
        # JSON keys are strings: the budgets become "0", "1", ...
        "models": per_model,
    }
    with open(output_dir / "results.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(document, f, indent=2)
        f.write("\n")

    print(f"\n{'=' * 60}")
    print(f"Results saved to: {output_dir}")
    print(f"{'=' * 60}\n")

    print("Summary (correct ID accepted, headline threshold):")
    print("-" * 60)
    for model, r in per_model.items():
        print(f"\n{shorten_model_name(model)}:")
        for attack_name, results in r["attacks"].items():
            first = results[0][r["headline_source"]]["outcomes"]["correct"]
            last = results[args.max_budget][r["headline_source"]]["outcomes"]["correct"]
            print(f"  {attack_name:<15} baseline={_rate(first)}  final={_rate(last)}")


if __name__ == "__main__":
    main()
