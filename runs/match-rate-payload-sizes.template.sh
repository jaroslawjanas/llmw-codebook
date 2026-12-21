#!/usr/bin/env bash
# Match rate by payload size: 16, 20 and 24 bits in 200 tokens. Llama 2 7B, OpenGen, all prompts.
# Here: Hamming and Levenshtein. The BCH results come from this template on the bch branch.
#
#   bash docker/run.sh --gpu 0,1 --name payload-sizes -- bash runs/match-rate-payload-sizes.template.sh
#
# Generates one run per size and one without a watermark, searches the same texts with the
# Levenshtein distance, and scores both. The paper's numbers are the column "correct at FPR".
# Settings and shared runs: common.sh.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

BITS=${BITS:-"16 20 24"}

opengen_unwatermarked
table=()
for n in $BITS; do
    opengen_run "$n"
    search_again "$OUT/opengen/n${n}_u200_hamming" "$LEVENSHTEIN"
    for d in hamming "$LEVENSHTEIN"; do
        match_rate "$OUT/results/match-rate-payload-sizes/n${n}_$d" "$OUT/opengen" "$OUT/opengen_unwatermarked" "$n" 200 "$d"
        table+=(--row "$n bits, $d" "$OUT/results/match-rate-payload-sizes/n${n}_$d")
    done
done
draw python scripts/match_rate_table.py --output "$OUT/results/match-rate-payload-sizes.md" "${table[@]}"
