#!/usr/bin/env bash
# Extraction time of the BCH variant: decoding time per read for 24 bits, at 127 and 200 tokens. The results
# also state the code itself (field degree, message length, bits it corrects).
#
#   bash docker/run.sh --gpu none --name extraction-time -- bash runs/extraction-time.template.sh
#
# It needs no card. Times depend on the machine and on what else runs on it.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

BITS=${BITS:-24}
TOKENS=${TOKENS:-"127 200"}
QUERIES=${QUERIES:-10000}

for u in $TOKENS; do
    step "$OUT/results/extraction-time/u$u" python scripts/benchmark_bch_decode.py --n "$BITS" --u "$u" --z "$QUERIES"
done
for u in $TOKENS; do draw cat "$OUT/results/extraction-time/u$u/results.txt"; done
