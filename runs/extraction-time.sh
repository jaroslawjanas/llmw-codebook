#!/usr/bin/env bash
# Extraction time: search time per read for 24 bits, at 127 and 200 tokens. Here: Hamming (CPU) and
# Levenshtein (card). The BCH decoder is timed by the script of this name on the bch branch.
#
#   bash docker/run.sh --gpu 0 --name extraction-time -- bash runs/extraction-time.sh
#
# Times depend on the machine and on what else runs on it.

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/extraction-time.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                              # results folder; the tables and figures are in its results/
BITS=${BITS:-24}
TOKENS=${TOKENS:-"127 200"}                           # lengths of a read
DISTANCES=${DISTANCES:-"hamming levenshtein-triton"}  # also levenshtein (CPU) and wlev-<lambda>-triton, with fewer QUERIES
QUERIES=${QUERIES:-10000}                             # searches that are timed
FAISS_THREADS=${FAISS_THREADS:-8}                     # CPU threads of the Hamming search
TOP_K=${TOP_K:-1}                                     # 1: only the best match, as in the paper; 2: with the runner-up, as in the evaluation

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

for u in $TOKENS; do
    for d in $DISTANCES; do
        step "$RESULTS/u${u}_${d}_top$TOP_K" python scripts/benchmark_search.py --n "$BITS" --u "$u" \
            --z "$QUERIES" --distance "$d" --faiss-threads "$FAISS_THREADS" --top-k "$TOP_K"
    done
done
show grep -H "Per-query average" "$RESULTS"/*/results.txt
