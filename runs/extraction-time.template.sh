#!/usr/bin/env bash
# Extraction time: search time per read for 24 bits, at 127 and 200 tokens.
# Here: Hamming (CPU) and Levenshtein (card). The BCH decoder is timed by this template on the bch branch.
#
#   bash docker/run.sh --gpu 0 --name extraction-time -- bash runs/extraction-time.template.sh
#
# TOP_K=1 times the search for the best match only, as in the paper. The evaluation also needs
# the runner-up (TOP_K=2). To time the weighted decoder: DISTANCES="wlev-2-triton" QUERIES=1000.
# Times depend on the machine and on what else runs on it.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

BITS=${BITS:-24}
TOKENS=${TOKENS:-"127 200"}
DISTANCES=${DISTANCES:-"hamming $LEVENSHTEIN"}
QUERIES=${QUERIES:-10000}
FAISS_THREADS=${FAISS_THREADS:-8}
TOP_K=${TOP_K:-1}

for u in $TOKENS; do
    for d in $DISTANCES; do
        step "$OUT/results/extraction-time/u${u}_${d}_top$TOP_K" python scripts/benchmark_search.py --n "$BITS" --u "$u" \
            --z "$QUERIES" --distance "$d" --faiss-threads "$FAISS_THREADS" --top-k "$TOP_K"
    done
done
draw grep -H "Per-query average" "$OUT"/results/extraction-time/*/results.txt
