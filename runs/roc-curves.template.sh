#!/usr/bin/env bash
# ROC curves and AUROC (appendix): 24 bits, Llama 2 7B, OpenGen, Hamming and Levenshtein at 200 tokens.
#
#   bash docker/run.sh --gpu 0,1 --name roc -- bash runs/roc-curves.template.sh
#
# The BCH curve (127 tokens) comes from this template on the bch branch. Copy its folder
# results/roc-curves/bch to the same place here, start this template again, and it joins the figure.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

BITS=${BITS:-24}
ROC_RANDOM_NEGATIVES=${ROC_RANDOM_NEGATIVES:-50000}   # more than elsewhere, for a smooth curve

run="$OUT/opengen/n${BITS}_u200"
opengen_unwatermarked
opengen_run "$BITS"
search_again "${run}_hamming" "$LEVENSHTEIN"
for d in hamming "$LEVENSHTEIN"; do
    step "$OUT/results/roc-curves/$d" python scripts/auroc.py --input-dir "${run}_$d" \
        --negatives both --negatives-root "$OUT/opengen_unwatermarked" --z "$ROC_RANDOM_NEGATIVES"
done
curves=(--input-dir "$OUT/results/roc-curves/hamming" --label Hamming --input-dir "$OUT/results/roc-curves/$LEVENSHTEIN" --label Levenshtein)
if [ -d "$OUT/results/roc-curves/bch" ]; then curves+=(--input-dir "$OUT/results/roc-curves/bch" --label BCH); fi
draw python scripts/combine_auroc.py "${curves[@]}" --output "$OUT/results/roc-curves.png"
