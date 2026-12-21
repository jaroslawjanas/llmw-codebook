#!/usr/bin/env bash
# Match rate by payload size of the BCH variant: 16, 20 and 24 bits in 127 tokens (the code's native length)
# and for 32 bits in 200 tokens (a shortened code). Llama 2 7B, OpenGen, all prompts.
#
#   bash docker/run.sh --gpu 0,1 --name payload-sizes -- bash runs/match-rate-payload-sizes.template.sh
#
# Settings and shared runs: common.sh.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SIZES=${SIZES:-"16:127 20:127 24:127 32:200"}     # BITS:TOKENS

opengen_unwatermarked
for size in $SIZES; do
    n=${size%:*}; u=${size#*:}
    opengen_run "$n" "$u"
    match_rate "$OUT/results/match-rate-payload-sizes/n${n}_u$u" "$OUT/opengen" "$OUT/opengen_unwatermarked" "$n" "$u"
done
for size in $SIZES; do draw cat "$OUT/results/match-rate-payload-sizes/n${size%:*}_u${size#*:}/results.txt"; done
