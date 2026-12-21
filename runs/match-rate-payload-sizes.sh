#!/usr/bin/env bash
# Match rate by payload size: 16, 20 and 24 bits in 200 tokens. Llama 2 7B, OpenGen, all prompts.
# Here: Hamming and Levenshtein. The BCH results come from the script of this name on the bch branch.
#
#   bash docker/run.sh --gpu 0,1 --name payload-sizes -- bash runs/match-rate-payload-sizes.sh
#
# Generates one run per size and one without a watermark, searches the same texts with the
# Levenshtein distance, and scores both. The paper's numbers are the column "correct at FPR".

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/match-rate-payload-sizes.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                              # results folder; the tables and figures are in its results/
MODEL=${MODEL:-meta-llama/Llama-2-7b-hf}
DATASET=${DATASET:-opengen}                           # opengen, essays, hc3, sar, or in full: "PATH CONFIG SPLIT COLUMN"
PROMPTS=${PROMPTS:-all}                               # watermarked texts per size; all: 7,711
BITS=${BITS:-"16 20 24"}                              # payload sizes
TOKENS=${TOKENS:-200}                                 # length of a text
BIAS=${BIAS:-6}                                       # strength of the watermark (delta)
DISTANCES=${DISTANCES:-"hamming levenshtein-triton"}  # also levenshtein (CPU) and wlev-<lambda>-triton
NEGATIVE_PROMPTS=${NEGATIVE_PROMPTS:-2000}            # texts without a watermark: half set the threshold, half measure the FPR
RANDOM_NEGATIVES=${RANDOM_NEGATIVES:-10000}           # random bit strings, reported beside them
FPR=${FPR:-0.01}                                      # highest allowed false-positive rate
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
MAIN_OPTIONS=${MAIN_OPTIONS:-}                        # more options of main.py, such as --seed 7

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

unwatermarked_run "$TOKENS"
table=()
for n in $BITS; do
    watermarked_run "$n" "$TOKENS"
    run="$OUT/$(short "$DATASET")/n${n}_u$TOKENS"
    for d in $DISTANCES; do
        search_again "${run}_hamming" "$d"
        match_rate "$RESULTS/n${n}_$d" "$OUT/$(short "$DATASET")_unwatermarked" "$n" "$TOKENS" "$d" "${run}_$d"
        table+=(--row "$n bits, $d" "$RESULTS/n${n}_$d")
    done
done
draw "$RESULTS.md" python scripts/match_rate_table.py "${table[@]}"
