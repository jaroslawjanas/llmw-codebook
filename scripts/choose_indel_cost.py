#!/usr/bin/env python3
"""
Choose the weight λ of the weighted Levenshtein decoder, and report it on held-out texts.

Every decoder searches the same saved reads; nothing is generated or attacked here.
- Unedited texts: the reads of watermarked runs of main.py (--unedited). Without them, the
  unattacked reads saved in the attack folders stand for the unedited texts.
- Edited texts: the attacked reads saved by scripts/attack_robustness.py (--attacked), one
  setting per attack.
- Negatives: the same kinds of reads from runs without a watermark (bias 0): --unedited-negatives
  (runs of main.py) and --attacked-negatives (their attack folders, attacked the same way).

Decoders: the weighted Levenshtein distance at each λ of --indel-costs (λ = 1 is the standard
Levenshtein distance) and, as a baseline, Hamming (on reads cut or padded to u bits; it cannot
search a full read longer than u, so it is left out with --length-policy full).

Split by prompt number, the same for every decoder and setting:
- odd prompt numbers are the validation half: their negatives set each decoder's threshold in
  each setting (FPR at most --fpr-target), and their watermarked texts choose λ;
- even prompt numbers are the held-out half: the report gives their three outcomes (correct ID,
  wrong ID, rejected) at that threshold, the FPR of their negatives, every lambda against
  lambda = 1 and against Hamming on the same texts (a bootstrap by prompt), and the search time.

Rule for λ: the largest mean, over the settings, of the validation share of correct IDs at the
threshold; a tie goes to the smaller mean share of wrong IDs, then to the smaller λ. The revision
plan gives no rule; this one weighs unedited and edited texts equally, setting by setting.

Outputs: results.txt, results.json, and texts.csv (every scored read under every decoder).

Usage:
  python scripts/choose_indel_cost.py \\
      --unedited output/instr/wm --unedited-negatives output/instr/bias0 \\
      --attacked output/instr/wm_attacks --attacked-negatives output/instr/bias0_attacks \\
      --indel-costs 1 1.5 2 3 --output-dir output/instr/choose
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

import src.paths as paths
from scripts.attack_robustness import (
    ATTACK_CONFIG,
    LENGTH_POLICIES,
    SHORT_READ_POLICIES,
    Scorer,
    load_attack_negatives,
    rescore_saved,
)
from scripts.utils.evaluation import (
    acceptable,
    accepted,
    calibration_mask,
    false_positives,
    format_difference,
    format_rate,
    outcome_record,
    outcomes,
    paired_difference,
    rate_record,
    threshold_at_most,
)
from scripts.utils.loading import BIT_STRING_COLUMNS
from scripts.utils.negative_generation import generated_negatives
from scripts.utils.search import build_search_codebook
from src.codebooks import BCHCodewordGenerator, CodebookBase, LinearCodeGenerator, RNGCodewordGenerator
from src.codebooks.distances import weighted_distance_name

UNEDITED = "unedited"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Choose the indel cost (lambda) of the weighted Levenshtein decoder on validation texts "
                    "and report all decoders on held-out texts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--unedited", nargs="+", default=[], help="Watermarked runs of main.py")
    parser.add_argument("--unedited-negatives", nargs="+", default=[],
                        help="Runs of main.py with --bias 0: same model, key and device, u at least the runs' u")
    parser.add_argument("--attacked", nargs="+", default=[],
                        help="Attack folders of scripts/attack_robustness.py made from the watermarked runs")
    parser.add_argument("--attacked-negatives", nargs="+", default=[],
                        help="Attack folders made the same way (budget, attacks, u) from the bias-0 runs")
    parser.add_argument("--indel-costs", type=float, nargs="+", default=[1, 1.5, 2, 3],
                        help="The weights to compare (default: 1 1.5 2 3); 1 is the standard Levenshtein distance")
    parser.add_argument("--no-hamming", action="store_true", help="Leave out the Hamming baseline")
    parser.add_argument("--cpu", action="store_true", help="Search on the CPU (Numba) instead of the GPU (Triton)")
    parser.add_argument("--num-gpus", type=int, default=1, help="GPUs for the search (0 = all; default 1)")
    parser.add_argument("--length-policy", choices=LENGTH_POLICIES, default="cut",
                        help="Attacked reads longer than u: 'cut' to their first u bits (default) or searched 'full'")
    parser.add_argument("--short-reads", choices=SHORT_READ_POLICIES, default="pad",
                        help="Hamming only, attacked reads shorter than u: 'pad' with zeros (default) or 'reject'")
    parser.add_argument("--fpr-target", type=float, default=0.01, help="Largest FPR a threshold may give (default 0.01)")
    parser.add_argument("--save-dir", type=str, default="output", help="Parent of the default output folder")
    parser.add_argument("--output-dir", type=str, default=None, help="Write the results to exactly this folder")
    args = parser.parse_args()

    if bool(args.unedited) != bool(args.unedited_negatives):
        parser.error("--unedited and --unedited-negatives go together")
    if bool(args.attacked) != bool(args.attacked_negatives):
        parser.error("--attacked and --attacked-negatives go together")
    if not args.unedited and not args.attacked:
        parser.error("give --unedited (with --unedited-negatives), --attacked (with --attacked-negatives), or both")
    for cost in args.indel_costs:
        if cost < 1 or 2 * cost != int(2 * cost):
            parser.error(f"--indel-costs: {cost} is not at least 1 and a multiple of 0.5")
    args.indel_costs = sorted(set(args.indel_costs))
    return args


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def _json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def describe_sources(args: argparse.Namespace) -> dict:
    """The codebook settings all sources share, and the settings (unedited, attacks) to evaluate."""
    watermarks, models, devices = [], set(), set()
    for run in args.unedited:
        config = _json(Path(run) / "config.json")
        watermarks.append(config["watermark"])
        models.add(config["model"]["name"])
        devices.add(config.get("experiment", {}).get("device", "cpu"))
        if float(config["watermark"].get("bias", 1)) == 0:
            raise ValueError(f"{run} has bias 0: it carries no watermark (give it as a negative)")
    attack_settings = []
    for folder in args.attacked:
        stored = _json(Path(folder) / ATTACK_CONFIG)
        watermarks.append(stored["watermark"])
        models.add(stored["model"])
        devices.add(stored["device"])
        attack_settings.append({"model": stored["model"], "device": stored["device"],
                                "watermark": stored["watermark"], "budget": stored["attack"]["budget"],
                                "attacks": stored["attack"]["attacks"]})
    keys = {(w["n"], w["u"], str(w["secret_key"]), w["codeword_generation"], w.get("bch_m")) for w in watermarks}
    if len(keys) != 1:
        raise ValueError(f"the sources use different codebooks (n, u, key, generator, bch_m): {sorted(keys)}")
    if len(models) != 1 or len(devices) != 1:
        raise ValueError(f"the sources come from different models or devices: {sorted(models)}, {sorted(devices)}")
    n, u, key, generation, bch_m = keys.pop()

    for run in args.unedited_negatives:
        config = _json(Path(run) / "config.json")
        problems = []
        if float(config["watermark"].get("bias", 1)) != 0:
            problems.append(f"bias {config['watermark'].get('bias')}, not 0")
        if config["model"]["name"] not in models:
            problems.append(f"model {config['model']['name']}")
        if config.get("experiment", {}).get("device", "cpu") not in devices:
            problems.append(f"device {config.get('experiment', {}).get('device')}")
        if str(config["watermark"]["secret_key"]) != key:
            problems.append("another secret key")
        if int(config["watermark"]["u"]) < u:
            problems.append(f"u={config['watermark']['u']} is shorter than {u}")
        if problems:
            raise ValueError(f"{run} cannot serve as negatives: " + "; ".join(problems))

    attacks = []
    if attack_settings:
        attacks = [a for a in attack_settings[0]["attacks"] if all(a in s["attacks"] for s in attack_settings)]
    return {"n": n, "u": u, "secret_key": key, "codeword_generation": generation, "bch_m": bch_m,
            "model": models.pop(), "device": devices.pop(), "attack_settings": attack_settings, "attacks": attacks}


def base_codebook(sources: dict) -> CodebookBase:
    generator_cls, kwargs = {"rng": (RNGCodewordGenerator, {}), "linear": (LinearCodeGenerator, {}),
                             "bch": (BCHCodewordGenerator, {"m": sources["bch_m"]})}[sources["codeword_generation"]]
    return CodebookBase(n=sources["n"], u=sources["u"], secret_key=sources["secret_key"],
                        generator_cls=generator_cls, generator_kwargs=kwargs)


def unedited_reads(runs: list[str]) -> pd.DataFrame:
    """The scored texts of watermarked runs: source, prompt number, payload, read (u bits)."""
    rows = []
    for run in runs:
        table = pd.read_csv(Path(run) / "generations.csv", dtype=BIT_STRING_COLUMNS)
        if "prompt_number" not in table.columns:
            raise ValueError(f"{run}: generations.csv has no prompt_number (made before 2026-12): it cannot be split")
        for number, payload, bits in zip(table["prompt_number"], table["watermark"], table["decoded_codeword"].fillna("")):
            rows.append({"source": Path(run).name, "prompt_number": int(number), "true": int(payload),
                         "bits": np.frombuffer(str(bits).encode("ascii"), dtype=np.uint8) - ord("0")})
    return pd.DataFrame(rows, columns=["source", "prompt_number", "true", "bits"])


# ---------------------------------------------------------------------------
# Scoring: one decoder over every source
# ---------------------------------------------------------------------------

def _positive_table(source: str, prompt_numbers, true, outcomes_list: list[dict], skipped=None) -> pd.DataFrame:
    return pd.DataFrame({
        "source": source,
        "prompt_number": pd.to_numeric(pd.Series(list(prompt_numbers))).astype(int).to_numpy(),
        "true": pd.to_numeric(pd.Series(list(true))).astype(int).to_numpy(),
        "found": [int(o["recovered_watermark"]) for o in outcomes_list],
        "distance": [int(o["distance"]) for o in outcomes_list],
        "runner_up": [int(o["runner_up_distance"]) for o in outcomes_list],
        "skipped": list(skipped) if skipped is not None else False,
    })


def _from_detail(source: str, detail: pd.DataFrame, true_column: str) -> pd.DataFrame:
    """A scored baseline or detail table of an attack folder, in the columns of this script."""
    skipped = detail["skipped"].astype(bool).to_numpy() if "skipped" in detail.columns else np.zeros(len(detail), bool)
    num = lambda column: pd.to_numeric(detail[column], errors="coerce").fillna(-1).astype(int).to_numpy()
    return pd.DataFrame({"source": source, "prompt_number": num("prompt_number"), "true": num(true_column),
                         "found": num("recovered_watermark"), "distance": num("distance"),
                         "runner_up": num("runner_up_distance"), "skipped": skipped})


def score_decoder(distance: str, base: CodebookBase, sources: dict, args: argparse.Namespace,
                  unedited: pd.DataFrame | None) -> tuple[dict, dict]:
    """
    Every setting's positives and negatives under one decoder, and the search time.

    Returns ({setting: (positives, negatives)}, {"seconds": .., "reads": ..}).
    """
    codebook, codebooks = build_search_codebook(base, distance, 0 if args.cpu else args.num_gpus)
    for search in codebooks or [codebook]:
        if hasattr(search, "warm_up"):
            search.warm_up()   # compile the band kernels before the clock runs
    u = sources["u"]
    hamming = distance == "hamming"
    scorer = Scorer(codebook, codebooks, base, u, distance, "cut" if hamming else args.length_policy, args.short_reads)
    settings: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    seconds, reads = 0.0, 0

    if unedited is not None:
        start = time.perf_counter()
        scored = scorer.score(list(unedited["bits"]))
        negatives, _ = generated_negatives([Path(r) for r in args.unedited_negatives], u, codebook, codebooks)
        seconds += time.perf_counter() - start
        reads += len(scored) + len(negatives)
        positives = _positive_table("", unedited["prompt_number"], unedited["true"], scored)
        positives["source"] = unedited["source"].to_numpy()
        negatives = pd.DataFrame({"source": negatives["run"], "prompt_number": negatives["prompt_number"],
                                  "distance": negatives["distance"], "runner_up": negatives["runner_up_distance"],
                                  "skipped": False})
        settings[UNEDITED] = (positives, negatives)

    if args.attacked:
        pos_parts: dict[str, list] = {}
        neg_parts: dict[str, list] = {}
        for folder, negative_folder, stored in zip(args.attacked, args.attacked_negatives, sources["attack_settings"]):
            start = time.perf_counter()
            baseline, attacked = rescore_saved(Path(folder), sources["attacks"], scorer)
            neg_baseline, neg_attacked = load_attack_negatives(Path(negative_folder), stored, scorer, sources["attacks"])
            seconds += time.perf_counter() - start
            reads += len(baseline) + len(neg_baseline) + sum(len(t) for t in attacked.values()) \
                + sum(len(t) for t in neg_attacked.values())
            name = Path(folder).name
            if unedited is None:
                pos_parts.setdefault(UNEDITED, []).append(_from_detail(name, baseline, "watermark"))
                neg_parts.setdefault(UNEDITED, []).append(_from_detail(Path(negative_folder).name, neg_baseline, "watermark"))
            for attack in sources["attacks"]:
                pos_parts.setdefault(attack, []).append(_from_detail(name, attacked[attack], "original_watermark"))
                neg_parts.setdefault(attack, []).append(
                    _from_detail(Path(negative_folder).name, neg_attacked[attack], "original_watermark"))
        for setting in pos_parts:
            settings[setting] = (pd.concat(pos_parts[setting], ignore_index=True),
                                 pd.concat(neg_parts[setting], ignore_index=True))

    del codebook, codebooks, scorer
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return settings, {"seconds": seconds, "reads": reads}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(positives: pd.DataFrame, negatives: pd.DataFrame, target: float) -> dict:
    """Threshold from the odd negatives; outcomes of the odd (validation) and even (held-out) positives."""
    for kind, table in (("watermarked", positives), ("negative", negatives)):
        if (table["prompt_number"] < 1).any():
            raise ValueError(f"some {kind} texts have no prompt number (made before 2026-12): they cannot be split")
    neg = negatives[~negatives["skipped"]]
    neg_d = neg["distance"].to_numpy()
    neg_unique = acceptable(neg_d, neg["runner_up"].to_numpy())
    calibration = calibration_mask(neg["prompt_number"].to_numpy())
    threshold = threshold_at_most(neg_d[calibration], neg_unique[calibration], target)
    k, n = false_positives(neg_d[~calibration], neg_unique[~calibration], threshold.value)

    pos = positives[~positives["skipped"]]
    d = pos["distance"].to_numpy()
    unique = acceptable(d, pos["runner_up"].to_numpy())
    validation = calibration_mask(pos["prompt_number"].to_numpy())
    result = {"threshold": threshold.value, "calibration": threshold.record(), "test_fpr": rate_record(k, n),
              "skipped": int(len(positives) - len(pos)), "negatives_skipped": int(len(negatives) - len(neg))}
    for fold, mask in (("validation", validation), ("held_out", ~validation)):
        result[fold] = {}
        for label, value in (("at_threshold", threshold.value), ("no_threshold", None)):
            result[fold][label] = outcomes(pos["true"].to_numpy()[mask], pos["found"].to_numpy()[mask],
                                           d[mask], unique[mask], value)
    # per text, for paired comparisons between decoders (the rows are the same reads for every decoder)
    found_right = pos["found"].to_numpy() == pos["true"].to_numpy()
    result["_correct"] = accepted(d, unique, threshold.value) & found_right
    result["_correct_no_threshold"] = accepted(d, unique, None) & found_right
    result["_held_out"] = ~validation
    # a prompt belongs to its source: prompt 7 of two datasets is two prompts
    result["_prompt"] = (pos["source"].astype(str) + "#" + pos["prompt_number"].astype(str)).to_numpy()
    return result


def share(counts: dict, key: str) -> float:
    return counts[key] / counts["scored"] if counts["scored"] else 0.0


def choose(costs: list[float], names: dict[float, str], results: dict) -> tuple[float, dict]:
    """The λ with the largest mean validation share of correct IDs (then fewest wrong IDs, then smallest λ)."""
    scores = {}
    for cost in costs:
        per_setting = results[names[cost]]
        correct = np.mean([share(r["validation"]["at_threshold"], "correct") for r in per_setting.values()])
        wrong = np.mean([share(r["validation"]["at_threshold"], "wrong") for r in per_setting.values()])
        scores[cost] = {"mean_correct": float(correct), "mean_wrong": float(wrong)}
    chosen = max(costs, key=lambda c: (scores[c]["mean_correct"], -scores[c]["mean_wrong"], -c))
    return chosen, scores


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def paired(results: dict, a: str, b: str, setting: str, key: str) -> dict:
    """Decoder a against decoder b on the held-out texts of a setting (see paired_difference)."""
    ra, rb = results[a][setting], results[b][setting]
    mask = ra["_held_out"]
    return paired_difference(ra[key][mask], rb[key][mask], ra["_prompt"][mask])


def paired_comparisons(results: dict, names: dict[float, str]) -> list[dict]:
    """Every lambda against lambda = 1 and against Hamming, in every setting, with and without the threshold."""
    rows = []
    for reference in (names.get(1.0), "hamming"):
        if reference not in results:
            continue
        for name in names.values():
            if name == reference:
                continue
            for setting in results[name]:
                rows.append({"decoder": name, "against": reference, "setting": setting,
                             "at_threshold": paired(results, name, reference, setting, "_correct"),
                             "no_threshold": paired(results, name, reference, setting, "_correct_no_threshold")})
    return rows


def write_outputs(args, sources, decoders, names, results, timing, chosen, scores, texts, save_dir):
    settings = list(next(iter(results.values())).keys())
    lines = ["=" * 78, "Choosing the indel cost (lambda) of the weighted Levenshtein decoder", "=" * 78, "",
             f"Model: {sources['model']} ({sources['device']}); n={sources['n']}, u={sources['u']}, "
             f"codebook {sources['codeword_generation']}, key {sources['secret_key']}",
             f"Unedited: {', '.join(args.unedited) or 'the unattacked reads of the attack folders'}",
             f"  negatives: {', '.join(args.unedited_negatives) or 'the unattacked reads of the negative attack folders'}"]
    if args.attacked:
        lines += [f"Attacked: {', '.join(args.attacked)} ({', '.join(sources['attacks'])})",
                  f"  negatives: {', '.join(args.attacked_negatives)}",
                  f"  length policy: {args.length_policy} (Hamming: cut, short reads {args.short_reads})"]
    lines += ["",
              f"Split: odd prompt numbers are the validation half (their negatives set each decoder's threshold, "
              f"FPR at most {args.fpr_target * 100:.2f}%, and their texts choose lambda); even prompt numbers "
              f"are the held-out half reported below.",
              "Rule: the largest mean over the settings of the validation share of correct IDs at the threshold; "
              "then the smaller mean share of wrong IDs; then the smaller lambda.",
              "A read is accepted when its nearest ID is unique (a tie is a rejection) and within the threshold.",
              "Distances of wlev decoders are in half-steps (divide by 2); Hamming and lambda are compared by "
              "their outcomes only.", ""]

    width = max(len(n) for n in decoders) + 2
    header = "decoder".ljust(width) + "".join(f"{s[:11]:>12}" for s in settings) + f"{'mean':>9}"
    lines += ["VALIDATION (odd prompt numbers): share of correct IDs at the threshold", header]
    for name in decoders:
        values = [share(results[name][s]["validation"]["at_threshold"], "correct") for s in settings]
        lines.append(name.ljust(width) + "".join(f"{v * 100:>11.1f}%" for v in values) + f"{np.mean(values) * 100:>8.1f}%")
    lines += ["", f"CHOSEN: lambda = {chosen:g} ({names[chosen]}): mean validation correct "
                  f"{scores[chosen]['mean_correct'] * 100:.1f}%, wrong {scores[chosen]['mean_wrong'] * 100:.1f}%", ""]

    lines += ["HELD-OUT (even prompt numbers): three outcomes at each decoder's threshold, and without one"]
    for setting in settings:
        lines.append(f"  [{setting}]")
        for name in decoders:
            r = results[name][setting]
            t = "no limit" if r["threshold"] is None else r["threshold"]
            held = r["held_out"]["at_threshold"]
            free = r["held_out"]["no_threshold"]
            mark = "  <- chosen" if name == names[chosen] else ""
            lines.append(f"    {name}{mark}: threshold {t} | test FPR {format_rate(r['test_fpr']['k'], r['test_fpr']['n'])}")
            lines.append(f"      correct  {format_rate(held['correct'], held['scored'])}")
            lines.append(f"      wrong    {format_rate(held['wrong'], held['scored'])}")
            lines.append(f"      rejected {format_rate(held['rejected'], held['scored'])} (ties: {held['ties']})")
            lines.append(f"      without a threshold: correct {format_rate(free['correct'], free['scored'])}, "
                         f"wrong {format_rate(free['wrong'], free['scored'])}")
    lines.append("")

    comparisons = paired_comparisons(results, names)
    if comparisons:
        lines += ["PAIRED (held-out texts): share of correct IDs, first decoder minus second, on the same texts;",
                  "95% interval from a bootstrap by prompt. An interval that holds 0 shows no difference."]
        for row in comparisons:
            mark = "  <- chosen" if row["decoder"] == names[chosen] else ""
            lines.append(f"  {row['decoder']} against {row['against']}, {row['setting']}{mark}")
            lines.append(f"      at the threshold:    {format_difference(row['at_threshold'])}")
            lines.append(f"      without a threshold: {format_difference(row['no_threshold'])}")
        lines.append("")

    lines.append("SEARCH TIME per read (this machine; positives and negatives of every setting)")
    for name in decoders:
        t = timing[name]
        lines.append(f"  {name}: {t['seconds'] / max(t['reads'], 1) * 1000:.1f} ms ({t['reads']} reads, {t['seconds']:.1f} s)")

    with open(os.path.join(save_dir, "results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    public = {name: {setting: {k: (outcome_record(v) if isinstance(v, dict) and "scored" in v else v)
                               for k, v in r.items() if not k.startswith("_") and k not in ("validation", "held_out")}
                     | {fold: {label: outcome_record(c) for label, c in r[fold].items()}
                        for fold in ("validation", "held_out")}
                     for setting, r in per.items()}
              for name, per in results.items()}
    summary = {"model": sources["model"], "device": sources["device"], "n": sources["n"], "u": sources["u"],
               "fpr_target": args.fpr_target, "indel_costs": args.indel_costs, "decoders": decoders,
               "chosen": {"indel_cost": chosen, "decoder": names[chosen], **scores[chosen]},
               "validation_scores": {f"{c:g}": s for c, s in scores.items()},
               "results": public,
               "paired": comparisons,
               "search_time": {name: {**t, "ms_per_read": t["seconds"] / max(t["reads"], 1) * 1000}
                               for name, t in timing.items()},
               "sources": {"unedited": args.unedited, "unedited_negatives": args.unedited_negatives,
                           "attacked": args.attacked, "attacked_negatives": args.attacked_negatives,
                           "length_policy": args.length_policy, "short_reads": args.short_reads}}
    with open(os.path.join(save_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    texts.to_csv(os.path.join(save_dir, "texts.csv"), index=False)


def main() -> None:
    args = parse_args()
    sources = describe_sources(args)
    base = base_codebook(sources)
    unedited = unedited_reads(args.unedited) if args.unedited else None

    gpu = not args.cpu
    names = {cost: weighted_distance_name(cost, gpu) for cost in args.indel_costs}
    decoders = ([] if args.no_hamming or args.length_policy == "full" else ["hamming"]) + [names[c] for c in args.indel_costs]
    if args.length_policy == "full" and not args.no_hamming:
        print("Note: Hamming is left out: it cannot search a full read longer than u (--length-policy full)")

    results, timing, text_rows = {}, {}, []
    for name in decoders:
        print(f"\n== {name}")
        settings, timing[name] = score_decoder(name, base, sources, args, unedited)
        results[name] = {}
        for setting, (positives, negatives) in settings.items():
            results[name][setting] = evaluate(positives, negatives, args.fpr_target)
            for kind, table in (("watermarked", positives), ("negative", negatives)):
                part = table.copy()
                part.insert(0, "kind", kind)
                part.insert(0, "setting", setting)
                part.insert(0, "decoder", name)
                part["fold"] = np.where(calibration_mask(part["prompt_number"].to_numpy()), "validation", "held_out")
                text_rows.append(part)
            r = results[name][setting]
            print(f"  {setting}: threshold {r['threshold']}, held-out correct "
                  f"{format_rate(r['held_out']['at_threshold']['correct'], r['held_out']['at_threshold']['scored'])}")

    chosen, scores = choose(args.indel_costs, names, results)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = paths.run_dir(args.output_dir, f"choose_indel_cost_n{sources['n']}_u{sources['u']}_{timestamp}",
                             args.save_dir)
    write_outputs(args, sources, decoders, names, results, timing, chosen, scores,
                  pd.concat(text_rows, ignore_index=True), save_dir)
    print(f"\nResults saved to {save_dir}")


if __name__ == "__main__":
    main()
