#!/usr/bin/env bash
# Hamming against the weighted Levenshtein decoder on unedited texts of the two Instruct models. 24
# bits, 127 tokens, Essays and HC3; the runs are shared with match-rate-across-models.
#
#   bash docker/run.sh --gpu 0,1 --name decoders-unedited -- bash runs/decoders-on-unedited-texts.sh
#
# Every decoder searches the same saved reads. results/decoders-on-unedited-texts/<model>/results.txt
# has the choice of lambda on one half of the prompts, and on the other half the three outcomes and
# the paired differences with 95% intervals.

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/decoders-on-unedited-texts.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                    # results folder; the tables and figures are in its results/
MODELS=${MODELS:-"meta-llama/Llama-3.2-3B-Instruct mistralai/Mistral-7B-Instruct-v0.1"}
DATASETS=${DATASETS:-"essays hc3"}          # of opengen, essays, hc3 and sar
PROMPTS=${PROMPTS:-2064}                    # watermarked texts per model and dataset: all of Essays, and as many of HC3 (always the same ones)
BITS=${BITS:-24}
TOKENS=${TOKENS:-127}                       # length of a text
BIAS=${BIAS:-6}                             # strength of the watermark (delta)
LAMBDAS=${LAMBDAS:-"1 1.5 2 3"}             # cost of an inserted or deleted bit; 1 is the standard Levenshtein distance
NEGATIVE_PROMPTS=${NEGATIVE_PROMPTS:-2000}  # texts without a watermark per model and dataset: half set the threshold, half measure the FPR
NEGATIVE_TOKENS=${NEGATIVE_TOKENS:-200}     # their length, which serves every shorter one
FPR=${FPR:-0.01}                            # highest allowed false-positive rate
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
MAIN_OPTIONS=${MAIN_OPTIONS:-}              # more options of main.py, such as --seed 7

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

for model in $MODELS; do
    runs=(); negatives=()
    for data in $DATASETS; do
        cross_model_run "$model" "$data" "$TOKENS"
        cross_model_unwatermarked "$model" "$data"
        runs+=("$OUT/cross_model/u$TOKENS/$(short "$model")_$(short "$data")_hamming")
        negatives+=("$OUT/cross_model_unwatermarked/$(short "$model")_$(short "$data")")
    done
    # shellcheck disable=SC2086
    step "$RESULTS/$(short "$model")" python scripts/choose_indel_cost.py --unedited "${runs[@]}" \
        --unedited-negatives "${negatives[@]}" --indel-costs $LAMBDAS --fpr-target "$FPR"
done
