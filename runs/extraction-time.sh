#!/usr/bin/env bash
# Extraction time of the BCH variant: decoding time per read for 24 bits, at 127 and 200 tokens. The results
# also state the code itself (field degree, message length, bits it corrects).
#
#   bash docker/run.sh --gpu none --name extraction-time -- bash runs/extraction-time.sh
#
# It needs no card. Times depend on the machine and on what else runs on it.

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/extraction-time.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}     # results folder; the tables are in its results/
BITS=${BITS:-24}
TOKENS=${TOKENS:-"127 200"}  # lengths of a read
QUERIES=${QUERIES:-10000}    # reads that are timed

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

for u in $TOKENS; do
    step "$RESULTS/u$u" python scripts/benchmark_bch_decode.py --n "$BITS" --u "$u" --z "$QUERIES"
done
for u in $TOKENS; do show cat "$RESULTS/u$u/results.txt"; done
