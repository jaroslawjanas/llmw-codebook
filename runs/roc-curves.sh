#!/usr/bin/env bash
# ROC curves and AUROC (appendix): 24 bits, Llama 2 7B, OpenGen, Hamming and Levenshtein at 200 tokens.
#
#   bash docker/run.sh --gpu 0,1 --name roc -- bash runs/roc-curves.sh
#
# The BCH curve (127 tokens) comes from the script of this name on the bch branch. Copy its folder
# results/roc-curves/bch to the same place here and start this script again: it joins the figure.
# Until then the drawing warns that this folder is missing.

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/roc-curves.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                              # results folder; the tables and figures are in its results/
MODEL=${MODEL:-meta-llama/Llama-2-7b-hf}
DATASET=${DATASET:-opengen}                           # opengen, essays, hc3, sar, or in full: "PATH CONFIG SPLIT COLUMN"
PROMPTS=${PROMPTS:-all}                               # watermarked texts; all: 7,711
BITS=${BITS:-24}
TOKENS=${TOKENS:-200}                                 # length of a text
BIAS=${BIAS:-6}                                       # strength of the watermark (delta)
DISTANCES=${DISTANCES:-"hamming levenshtein-triton"}  # also levenshtein (CPU) and wlev-<lambda>-triton
NEGATIVE_PROMPTS=${NEGATIVE_PROMPTS:-2000}            # texts without a watermark: half set the threshold, half measure the FPR
RANDOM_NEGATIVES=${RANDOM_NEGATIVES:-50000}           # random bit strings, more than elsewhere for a smooth curve
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
MAIN_OPTIONS=${MAIN_OPTIONS:-}                        # more options of main.py, such as --seed 7

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

unwatermarked_run "$TOKENS"
watermarked_run "$BITS" "$TOKENS"
run="$OUT/$(short "$DATASET")/n${BITS}_u$TOKENS"
curves=()
for d in $DISTANCES; do
    search_again "${run}_hamming" "$d"
    step "$RESULTS/$d" python scripts/auroc.py --input-dir "${run}_$d" \
        --negatives both --negatives-root "$OUT/$(short "$DATASET")_unwatermarked" --z "$RANDOM_NEGATIVES"
    label="${d%-triton}"
    curves+=(--input-dir "$RESULTS/$d" --label "${label^}")
done
draw "$RESULTS.png" python scripts/combine_auroc.py "${curves[@]}" --input-dir "$RESULTS/bch" --label BCH
