#!/usr/bin/env bash
# Codebook spread (appendix): nearest-neighbour distances of linear and RNG codebooks for 4 to 24
# bits, at 127 and 200 tokens, under Hamming and Levenshtein distance.
#
#   bash docker/run.sh --gpu 0,1 --name spread -- bash runs/codebook-spread.sh
#
# It generates no text. It builds every codebook up to MAX_BITS in the cache folder (several GB),
# and the Levenshtein sweeps at 200 tokens take most of the time.

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/codebook-spread.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                        # results folder; the tables and figures are in its results/
MAX_BITS=${MAX_BITS:-24}                        # every payload size from 4 to this one
TOKENS=${TOKENS:-"127 200"}                     # code lengths, a figure each
SAMPLES=${SAMPLES:-50000}                       # codewords per codebook whose nearest neighbour is searched
LEVENSHTEIN=${LEVENSHTEIN:-levenshtein-triton}  # or levenshtein (CPU)

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

for u in $TOKENS; do
    for d in hamming "$LEVENSHTEIN"; do
        for code in linear rng; do
            step "$RESULTS/u${u}_${code}_$d" python scripts/spread_vs_n.py --n "$MAX_BITS" --u "$u" \
                --z "$SAMPLES" --distance "$d" --codebook-generation "$code"
        done
    done
    draw "${RESULTS}_u$u.png" python scripts/plot_spread_comparison.py \
        --hamming "$RESULTS/u${u}_linear_hamming" "$RESULTS/u${u}_rng_hamming" \
        --levenshtein "$RESULTS/u${u}_linear_$LEVENSHTEIN" "$RESULTS/u${u}_rng_$LEVENSHTEIN"
done
