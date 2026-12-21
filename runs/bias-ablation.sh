#!/usr/bin/env bash
# Bias ablation: what the logit bias (delta) buys and costs. Llama 3.2 3B and its Instruct
# variant, 24 bits, 127 tokens, Essays; delta 0, 2, 4 and 6; greedy and nucleus sampling; the same
# prompts throughout.
#
#   bash docker/run.sh --gpu 0,1 --name bias -- bash runs/bias-ablation.sh
#
# The delta 0 run of each model and decoding is the text without a watermark: it sets the
# thresholds, measures the FPR, and is the baseline for perplexity and diversity.
# Short of time, as the plan suggests: BIASES="6" DECODINGS="greedy" (delta 0 is always made).

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/bias-ablation.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                              # results folder; the tables and figures are in its results/
MODELS=${MODELS:-"meta-llama/Llama-3.2-3B meta-llama/Llama-3.2-3B-Instruct"}
DATASET=${DATASET:-essays}                            # opengen, essays, hc3, sar, or in full: "PATH CONFIG SPLIT COLUMN"
PROMPTS=${PROMPTS:-1000}                              # texts per model, decoding and delta
BITS=${BITS:-24}
TOKENS=${TOKENS:-127}                                 # length of a text
BIASES=${BIASES:-"2 4 6"}                             # delta; 0 is always made
DECODINGS=${DECODINGS:-"greedy nucleus"}
NUCLEUS=${NUCLEUS:-"--temperature 0.6 --top-p 0.9"}   # what nucleus means
DISTANCES=${DISTANCES:-"hamming levenshtein-triton"}  # also levenshtein (CPU) and wlev-<lambda>-triton
RANDOM_NEGATIVES=${RANDOM_NEGATIVES:-10000}           # random bit strings, reported beside them
FPR=${FPR:-0.01}                                      # highest allowed false-positive rate
QUALITY=${QUALITY:-1}                                 # 0: leave out perplexity
EVALUATOR=${EVALUATOR:-google/gemma-4-31B}            # perplexity; needs about 65 GB of card memory
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
MAIN_OPTIONS=${MAIN_OPTIONS:-}                        # more options of main.py, such as --seed 7

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

table=()
for model in $MODELS; do
    for name in $DECODINGS; do
        decoding "$name"
        base="$OUT/bias_ablation/$(short "$model")_$name"
        results="$RESULTS/$(short "$model")_$name"
        generate "$base/delta0/run_hamming" "$model" "$DATASET" "$BITS" "$TOKENS" 0 "$PROMPTS" "${options[@]}"
        for bias in $BIASES; do
            generate "$base/delta$bias/run_hamming" "$model" "$DATASET" "$BITS" "$TOKENS" "$bias" "$PROMPTS" "${options[@]}"
            for d in $DISTANCES; do
                search_again "$base/delta$bias/run_hamming" "$d"
                match_rate "${results}_delta${bias}_$d" "$base/delta0" "$BITS" "$TOKENS" "$d" "$base/delta$bias/run_$d"
                table+=(--row "$name, delta $bias, $d" "${results}_delta${bias}_$d")
            done
            pair=(--no-watermark-text "$base/delta0/run_hamming" --watermarked-text "$base/delta$bias/run_hamming")
            step "${results}_delta${bias}_diversity" python scripts/diversity.py "${pair[@]}"
            if [ "$QUALITY" = 1 ]; then
                step "${results}_delta${bias}_perplexity" python scripts/perplexity.py "${pair[@]}" --model "$EVALUATOR"
            fi
        done
    done
done
draw "$RESULTS.md" python scripts/match_rate_table.py "${table[@]}"
