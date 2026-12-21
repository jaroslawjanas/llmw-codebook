#!/usr/bin/env bash
# Match rate across models, at FPR at most 1%: 24 bits in 127 and in 200 tokens. Six models,
# Essays and HC3 pooled per model.
# Here: Hamming and Levenshtein. The BCH results come from the script of this name on the bch branch.
#
#   bash docker/run.sh --gpu 0,1 --name across-models -- bash runs/match-rate-across-models.sh
#
# Most of the time goes into the texts without a watermark, which set each model's threshold.

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/match-rate-across-models.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                              # results folder; the tables and figures are in its results/
MODELS=${MODELS:-"meta-llama/Llama-2-7b-hf meta-llama/Llama-3.1-8B meta-llama/Llama-3.2-3B
    meta-llama/Llama-3.2-3B-Instruct mistralai/Mistral-7B-v0.1 mistralai/Mistral-7B-Instruct-v0.1"}
DATASETS=${DATASETS:-"essays hc3"}                    # of opengen, essays, hc3 and sar
PROMPTS=${PROMPTS:-200}                               # watermarked texts per model, dataset and length
BITS=${BITS:-24}
TOKENS=${TOKENS:-"127 200"}                           # lengths of a text
BIAS=${BIAS:-6}                                       # strength of the watermark (delta)
DISTANCES=${DISTANCES:-"hamming levenshtein-triton"}  # also levenshtein (CPU) and wlev-<lambda>-triton
NEGATIVE_PROMPTS=${NEGATIVE_PROMPTS:-2000}            # texts without a watermark per model and dataset: half set the threshold, half measure the FPR
NEGATIVE_TOKENS=${NEGATIVE_TOKENS:-200}               # their length, which serves every shorter one
RANDOM_NEGATIVES=${RANDOM_NEGATIVES:-10000}           # random bit strings, reported beside them
FPR=${FPR:-0.01}                                      # highest allowed false-positive rate
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
MAIN_OPTIONS=${MAIN_OPTIONS:-}                        # more options of main.py, such as --seed 7

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

for model in $MODELS; do
    for data in $DATASETS; do
        for u in $TOKENS; do
            cross_model_run "$model" "$data" "$u"
            for d in $DISTANCES; do search_again "$OUT/cross_model/u$u/$(short "$model")_$(short "$data")_hamming" "$d"; done
        done
        cross_model_unwatermarked "$model" "$data"
    done
done
table=()
for u in $TOKENS; do
    for d in $DISTANCES; do
        runs=()
        for model in $MODELS; do
            for data in $DATASETS; do runs+=("$OUT/cross_model/u$u/$(short "$model")_$(short "$data")_$d"); done
        done
        match_rate "$RESULTS/u${u}_$d" "$OUT/cross_model_unwatermarked" "$BITS" "$u" "$d" "${runs[@]}"
        table+=(--row "$u tokens, $d" "$RESULTS/u${u}_$d")
    done
done
draw "$RESULTS.md" python scripts/match_rate_table.py "${table[@]}"
