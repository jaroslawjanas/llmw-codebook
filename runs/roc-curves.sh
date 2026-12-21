#!/usr/bin/env bash
# ROC curve and AUROC (appendix), the BCH curve: 24 bits in 127 tokens, Llama 2 7B, OpenGen.
#
#   bash docker/run.sh --gpu 0,1 --name roc -- bash runs/roc-curves.sh
#
# The figure with all three curves is drawn on master: copy the folder results/roc-curves/bch of
# this script to the same place there and start master's roc-curves.sh.

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/roc-curves.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                     # results folder; the tables are in its results/
MODEL=${MODEL:-meta-llama/Llama-2-7b-hf}
DATASET=${DATASET:-opengen}                  # opengen, essays, hc3, or in full: "PATH CONFIG SPLIT COLUMN"
PROMPTS=${PROMPTS:-all}                      # watermarked texts; all: 7,711
BITS=${BITS:-24}
TOKENS=${TOKENS:-127}                        # length of a text
BIAS=${BIAS:-6}                              # strength of the watermark (delta)
NEGATIVE_PROMPTS=${NEGATIVE_PROMPTS:-2000}   # texts without a watermark: half set the threshold, half measure the FPR
NEGATIVE_TOKENS=${NEGATIVE_TOKENS:-200}      # their length, which serves every shorter one
RANDOM_NEGATIVES=${RANDOM_NEGATIVES:-50000}  # random bit strings, reported beside them
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
MAIN_OPTIONS=${MAIN_OPTIONS:-}               # more options of main.py, such as --seed 7

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

unwatermarked_run
watermarked_run "$BITS" "$TOKENS"
step "$RESULTS/bch" python scripts/auroc_bch.py --input-dir "$OUT/$(short "$DATASET")/n${BITS}_u$TOKENS" \
    --negatives both --negatives-root "$OUT/$(short "$DATASET")_unwatermarked" --z "$RANDOM_NEGATIVES"
show cat "$RESULTS/bch/results.txt"
