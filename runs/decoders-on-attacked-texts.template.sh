#!/usr/bin/env bash
# Hamming against the weighted Levenshtein decoder on attacked texts: those of attack-robustness
# (Llama 2 7B, OpenGen, 20 bits, 200 tokens, 10% of the tokens), read two ways: cut to 200 bits,
# and whole.
#
#   bash docker/run.sh --gpu 0,1 --name decoders-attacked -- bash runs/decoders-on-attacked-texts.template.sh
#
# First the check the revision plan asks for: standard Levenshtein, reads cut to 200 bits, word
# insertion, has to give the paper's 57.3% again (within the noise of a new run). Hamming has no
# value for a read that is not 200 bits long, so it is missing from the whole reads. The search
# time per read is at the end of each results.txt. PARAPHRASE=0 leaves out the paraphrases.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

LAMBDAS=${LAMBDAS:-"1 1.5 2 3"}

opengen_attacks
draw grep -E "^(Attack|No Attack|deletion|insertion|synonym|paraphrase) " "$OUT/attacks/watermarked/results.txt"
for policy in cut full; do
    # shellcheck disable=SC2086
    step "$OUT/results/decoders-on-attacked-texts/$policy" python scripts/choose_indel_cost.py \
        --attacked "$OUT/attacks/watermarked" --attacked-negatives "$OUT/attacks/unwatermarked" \
        --length-policy "$policy" --indel-costs $LAMBDAS
done
