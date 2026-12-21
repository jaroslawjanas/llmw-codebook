#!/usr/bin/env bash
# Match rate by payload size of the BCH variant: 16, 20 and 24 bits in 127 tokens (the code's native length)
# and 32 bits in 200 tokens (a shortened code). Llama 2 7B, OpenGen, all prompts.
#
#   bash docker/run.sh --gpu 0,1 --name payload-sizes -- bash runs/match-rate-payload-sizes.sh

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/match-rate-payload-sizes.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                       # results folder; the tables are in its results/
MODEL=${MODEL:-meta-llama/Llama-2-7b-hf}
DATASET=${DATASET:-opengen}                    # opengen, essays, hc3, or in full: "PATH CONFIG SPLIT COLUMN"
PROMPTS=${PROMPTS:-all}                        # watermarked texts per size; all: 7,711
SIZES=${SIZES:-"16:127 20:127 24:127 32:200"}  # BITS:TOKENS
BIAS=${BIAS:-6}                                # strength of the watermark (delta)
NEGATIVE_PROMPTS=${NEGATIVE_PROMPTS:-2000}     # texts without a watermark: half set the threshold, half measure the FPR
NEGATIVE_TOKENS=${NEGATIVE_TOKENS:-200}        # their length, which serves every shorter one
RANDOM_NEGATIVES=${RANDOM_NEGATIVES:-50000}    # random bit strings, reported beside them
FPR=${FPR:-0.01}                               # highest allowed false-positive rate
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
MAIN_OPTIONS=${MAIN_OPTIONS:-}                 # more options of main.py, such as --seed 7

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

unwatermarked_run
for size in $SIZES; do
    n=${size%:*}; u=${size#*:}
    watermarked_run "$n" "$u"
    match_rate "$RESULTS/n${n}_u$u" "$OUT/$(short "$DATASET")_unwatermarked" "$n" "$u" "$OUT/$(short "$DATASET")/n${n}_u$u"
done
for size in $SIZES; do show cat "$RESULTS/n${size%:*}_u${size#*:}/results.txt"; done
