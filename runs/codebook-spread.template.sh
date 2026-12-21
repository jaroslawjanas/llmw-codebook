#!/usr/bin/env bash
# Codebook spread (appendix): nearest-neighbour distances of linear and RNG codebooks for 4 to 24
# bits, at 127 and 200 tokens, under Hamming and Levenshtein distance.
#
#   bash docker/run.sh --gpu 0,1 --name spread -- bash runs/codebook-spread.template.sh
#
# It generates no text. It builds every codebook up to MAX_BITS in the cache folder (several GB),
# and the Levenshtein sweeps at 200 tokens take most of the time.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

MAX_BITS=${MAX_BITS:-24}
TOKENS=${TOKENS:-"127 200"}
SAMPLES=${SAMPLES:-50000}

for u in $TOKENS; do
    for d in hamming "$LEVENSHTEIN"; do
        for code in linear rng; do
            step "$OUT/results/codebook-spread/u${u}_${code}_$d" python scripts/spread_vs_n.py --n "$MAX_BITS" --u "$u" \
                --z "$SAMPLES" --distance "$d" --codebook-generation "$code"
        done
    done
    s="$OUT/results/codebook-spread/u$u"
    draw python scripts/plot_spread_comparison.py --hamming "${s}_linear_hamming" "${s}_rng_hamming" \
        --levenshtein "${s}_linear_$LEVENSHTEIN" "${s}_rng_$LEVENSHTEIN" --output "$OUT/results/codebook-spread_u$u.png"
done
