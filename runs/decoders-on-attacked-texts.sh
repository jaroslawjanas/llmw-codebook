#!/usr/bin/env bash
# Hamming against the weighted Levenshtein decoder on attacked texts: those of attack-robustness
# (Llama 2 7B, OpenGen, 20 bits, 200 tokens, 10% of the tokens), read two ways: cut to 200 bits,
# and whole.
#
#   bash docker/run.sh --gpu 0,1 --name decoders-attacked -- bash runs/decoders-on-attacked-texts.sh
#
# First the check the revision plan asks for: standard Levenshtein, reads cut to 200 bits, word
# insertion, has to give the paper's 57.3% again (within the noise of a new run). Hamming has no
# value for a read that is not 200 bits long, so it is missing from the whole reads. The search
# time per read is at the end of each results.txt.

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/decoders-on-attacked-texts.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                                     # results folder; the tables and figures are in its results/
MODEL=${MODEL:-meta-llama/Llama-2-7b-hf}
DATASET=${DATASET:-opengen}                                  # opengen, essays, hc3, sar, or in full: "PATH CONFIG SPLIT COLUMN"
PROMPTS=${PROMPTS:-all}                                      # watermarked texts; all: 7,711
BITS=${BITS:-20}
TOKENS=${TOKENS:-200}                                        # length of a text
BIAS=${BIAS:-6}                                              # strength of the watermark (delta)
LAMBDAS=${LAMBDAS:-"1 1.5 2 3"}                              # cost of an inserted or deleted bit; 1 is the standard Levenshtein distance
DISTANCE=${DISTANCE:-levenshtein-triton}                     # of the check named above; attack-robustness makes the same step
LENGTHS=${LENGTHS:-"cut full"}                               # how a read longer than TOKENS is searched: cut to its first TOKENS bits (the paper) or in full
ATTACKS=${ATTACKS:-"deletion insertion synonym paraphrase"}  # paraphrase calls a paid outside service
ATTACK_BUDGET=${ATTACK_BUDGET:-0.1}                          # share of the tokens that is changed
PARAPHRASE_MODEL=${PARAPHRASE_MODEL:-z-ai/glm-5.3-flash}     # name at the service; the paper's was openai/gpt-oss-120b
PARAPHRASE_HOST=${PARAPHRASE_HOST:-siliconflow/fp8}          # the one company that answers, and the precision of its weights
PARAPHRASE_THINKING=${PARAPHRASE_THINKING:-low}              # how much the model thinks first: low, high or max
API_URL=${API_URL:-https://openrouter.ai/api/v1}             # the service; its key is OPENROUTER_API_KEY in .env
NEGATIVE_PROMPTS=${NEGATIVE_PROMPTS:-2000}                   # texts without a watermark: half set the threshold, half measure the FPR
FPR=${FPR:-0.01}                                             # highest allowed false-positive rate
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
MAIN_OPTIONS=${MAIN_OPTIONS:-}                               # more options of main.py, such as --seed 7

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

check_lengths
attacked_texts
show grep -E "^(Attack|No Attack|deletion|insertion|synonym|paraphrase) " "$OUT/attacks/watermarked/results.txt"
for length in $LENGTHS; do
    # shellcheck disable=SC2086
    step "$RESULTS/$length" python scripts/choose_indel_cost.py \
        --attacked "$OUT/attacks/watermarked" --attacked-negatives "$OUT/attacks/unwatermarked" \
        --length-policy "$length" --indel-costs $LAMBDAS --fpr-target "$FPR"
done
