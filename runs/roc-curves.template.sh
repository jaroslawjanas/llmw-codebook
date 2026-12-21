#!/usr/bin/env bash
# ROC curve and AUROC (appendix), the BCH curve: 24 bits in 127 tokens, Llama 2 7B, OpenGen.
#
#   bash docker/run.sh --gpu 0,1 --name roc -- bash runs/roc-curves.template.sh
#
# The figure with all three curves is drawn on master: copy this template's folder
# results/roc-curves/bch to the same place there and start master's roc.template.sh.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

BITS=${BITS:-24}

opengen_unwatermarked
opengen_run "$BITS" 127
step "$OUT/results/roc-curves/bch" python scripts/auroc_bch.py --input-dir "$OUT/opengen/n${BITS}_u127" \
    --negatives both --negatives-root "$OUT/opengen_unwatermarked" --z "$RANDOM_NEGATIVES"
draw cat "$OUT/results/roc-curves/bch/results.txt"
