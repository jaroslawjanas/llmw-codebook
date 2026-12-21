#!/usr/bin/env bash
# Hamming against the weighted Levenshtein decoder on unedited texts of the two Instruct models. 24
# bits, 127 tokens, Essays and HC3; the runs are shared with match-rate-across-models.
#
#   bash docker/run.sh --gpu 0,1 --name decoders-unedited -- bash runs/decoders-on-unedited-texts.template.sh
#
# Lambda is the cost of an inserted or deleted bit; 1 is the standard Levenshtein distance. Every
# decoder searches the same saved reads. results/decoders-on-unedited-texts/<model>/results.txt has the choice of lambda
# on one half of the prompts, and on the other half the three outcomes and the paired differences
# with 95% intervals.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

MODELS=${MODELS:-"meta-llama/Llama-3.2-3B-Instruct mistralai/Mistral-7B-Instruct-v0.1"}
DATASETS=${DATASETS:-"essays hc3"}
LAMBDAS=${LAMBDAS:-"1 1.5 2 3"}

for model in $MODELS; do
    runs=(); negatives=()
    for data in $DATASETS; do
        cross_model_run "$model" "$data" 127
        cross_model_unwatermarked "$model" "$data"
        runs+=("$OUT/cross_model/u127/${model##*/}_${data}_hamming")
        negatives+=("$OUT/cross_model_unwatermarked/${model##*/}_$data")
    done
    # shellcheck disable=SC2086
    step "$OUT/results/decoders-on-unedited-texts/${model##*/}" python scripts/choose_indel_cost.py \
        --unedited "${runs[@]}" --unedited-negatives "${negatives[@]}" --indel-costs $LAMBDAS
done
