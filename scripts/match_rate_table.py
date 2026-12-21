#!/usr/bin/env python3
"""
One table from several outputs of scripts/matchrate_at_fpr.py.

matchrate_at_fpr.py scores one codebook size, one text length and one decoder at a time; a table
puts several side by side. This script reads their results.json files and
writes one row per output and model:

- match rate: the nearest ID is the right one, before any threshold;
- correct, wrong, rejected: the three outcomes at FPR at most the target. "Correct" is the paper's
  match rate at FPR;
- test FPR: the false positive rate on the negatives that did not set the threshold.

Usage:
  python scripts/match_rate_table.py --output output/paper/results/match-rate-payload-sizes.md \\
      --row "16 bits, Hamming" output/paper/results/match-rate-payload-sizes/n16_hamming \\
      --row "16 bits, Levenshtein" output/paper/results/match-rate-payload-sizes/n16_levenshtein-triton
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

COLUMNS = ["setting", "model", "texts", "short", "match rate", "correct at FPR", "wrong at FPR",
           "rejected at FPR", "test FPR", "threshold", "negatives"]


def percent(record: dict | None, interval: bool = False) -> str:
    if not record or record.get("rate") is None:
        return "n/a"
    text = f"{record['rate'] * 100:.2f}"
    if interval:
        low, high = record["wilson95"]
        text += f" [{low * 100:.2f}, {high * 100:.2f}]"
    return text


def rows_of(label: str, folder: str) -> list[dict]:
    path = Path(folder) / "results.json"
    if not path.is_file():
        raise SystemExit(f"Error: {path} not found (make it with scripts/matchrate_at_fpr.py)")
    with open(path, encoding="utf-8") as f:
        results = json.load(f)
    source = results["parameters"]["headline_source"]
    rows = []
    for model, entry in results["models"].items():
        chosen = entry["by_source"][source]
        outcomes = chosen["outcomes"]
        rows.append({
            "setting": label, "model": model.split("/")[-1], "texts": outcomes["scored"],
            "short": entry["short_texts"], "match rate": percent(entry["nearest_correct"], True),
            "correct at FPR": percent(outcomes["correct"], True), "wrong at FPR": percent(outcomes["wrong"]),
            "rejected at FPR": percent(outcomes["rejected"]),
            "test FPR": percent(chosen["test_fpr"][source], True),
            "threshold": "no limit" if chosen["threshold"] is None else chosen["threshold"],
            "negatives": source,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="One table from several matchrate_at_fpr.py outputs")
    parser.add_argument("--row", nargs=2, action="append", required=True, metavar=("LABEL", "FOLDER"),
                        help="a label and an output folder of matchrate_at_fpr.py; repeat for every row")
    parser.add_argument("--output", required=True, help="the Markdown file to write; a .csv is written beside it")
    args = parser.parse_args()

    rows = [row for label, folder in args.row for row in rows_of(label, folder)]
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(str(row[c]) for c in COLUMNS) + " |" for row in rows]
    lines += ["", "Rates in percent, with 95% Wilson intervals. Short texts ended before u tokens and are not scored."]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(output.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(lines))
    print(f"Saved {output} and {output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
