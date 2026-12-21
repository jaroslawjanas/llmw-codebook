#!/usr/bin/env bash
# Bias ablation: what the logit bias (delta) buys and costs. Llama 3.2 3B and its Instruct
# variant, 24 bits, 127 tokens, Essays; delta 0, 2, 4 and 6; greedy and nucleus sampling
# (temperature 0.6, top-p 0.9); the same prompts throughout.
#
#   bash docker/run.sh --gpu 0,1 --name bias -- bash runs/bias-ablation.template.sh
#
# The delta 0 run of each model and decoding is the text without a watermark: it sets the
# thresholds, measures the FPR, and is the baseline for perplexity and diversity.
# Short of time, as the plan suggests: BIASES="6" DECODINGS="greedy" (delta 0 is always made).
# QUALITY=0 leaves out perplexity, whose evaluator needs about 65 GB of card memory.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

MODELS=${MODELS:-"meta-llama/Llama-3.2-3B meta-llama/Llama-3.2-3B-Instruct"}
BIASES=${BIASES:-"2 4 6"}
DECODINGS=${DECODINGS:-"greedy nucleus"}
BITS=${BITS:-24}
PROMPTS=${PROMPTS:-1000}
QUALITY=${QUALITY:-1}

table=()
for model in $MODELS; do
    for decoding in $DECODINGS; do
        case "$decoding" in
            greedy)  options=() ;;
            nucleus) options=(--temperature 0.6 --top-p 0.9) ;;
            *)       echo "unknown decoding '$decoding' (greedy or nucleus)" >&2; exit 2 ;;
        esac
        # a folder per delta: matchrate_at_fpr.py pools all runs of one folder
        base="$OUT/bias_ablation/${model##*/}_$decoding"
        results="$OUT/results/bias-ablation/${model##*/}_$decoding"
        generate "$base/delta0/run_hamming" "$model" essays "$BITS" 127 0 "$PROMPTS" "${options[@]}"
        for bias in $BIASES; do
            generate "$base/delta$bias/run_hamming" "$model" essays "$BITS" 127 "$bias" "$PROMPTS" "${options[@]}"
            search_again "$base/delta$bias/run_hamming" "$LEVENSHTEIN"
            for d in hamming "$LEVENSHTEIN"; do
                match_rate "${results}_delta${bias}_$d" "$base/delta$bias" "$base/delta0" "$BITS" 127 "$d"
                table+=(--row "$decoding, delta $bias, $d" "${results}_delta${bias}_$d")
            done
            pair=(--no-watermark-text "$base/delta0/run_hamming" --watermarked-text "$base/delta$bias/run_hamming")
            step "${results}_delta${bias}_diversity" python scripts/diversity.py "${pair[@]}"
            if [ "$QUALITY" = 1 ]; then
                step "${results}_delta${bias}_perplexity" python scripts/perplexity.py "${pair[@]}" --model "$EVALUATOR"
            fi
        done
    done
done
draw python scripts/match_rate_table.py --output "$OUT/results/bias-ablation.md" "${table[@]}"
