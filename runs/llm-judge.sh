#!/usr/bin/env bash
# LLM judge: compares texts with and without a watermark that differ in nothing else. Mistral 7B
# Instruct, SAR Prompts, 20 bits, 127 and 200 tokens; judge GLM 5.3 Flash, the two texts of a pair
# in random order.
#
#   bash docker/run.sh --gpu 0,1 --name judge -- bash runs/llm-judge.sh
#
# The judge is a paid outside service, one call per pair, at most one per prompt, length and decoding.
# DECODINGS="greedy nucleus" adds a second matched pair, both sampled.

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/llm-judge.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                             # results folder; the tables and figures are in its results/
MODEL=${MODEL:-mistralai/Mistral-7B-Instruct-v0.1}
DATASET=${DATASET:-sar}                              # opengen, essays, hc3, sar, or in full: "PATH CONFIG SPLIT COLUMN"
PROMPTS=${PROMPTS:-all}                              # all: 5,000
BITS=${BITS:-20}
TOKENS=${TOKENS:-"127 200"}                          # lengths of a text
BIAS=${BIAS:-6}                                      # strength of the watermark (delta)
DECODINGS=${DECODINGS:-greedy}                       # greedy, nucleus or both
NUCLEUS=${NUCLEUS:-"--temperature 0.6 --top-p 0.9"}  # what nucleus means
JUDGE_MODEL=${JUDGE_MODEL:-z-ai/glm-5.3-flash}       # name at the service; the paper's was google/gemma-4-31b-it
JUDGE_HOST=${JUDGE_HOST:-siliconflow/fp8}            # the one company that answers, and the precision of its weights
JUDGE_THINKING=${JUDGE_THINKING:-high}               # how much the judge thinks first: low, high or max
JUDGE_MAX_TOKENS=${JUDGE_MAX_TOKENS:-4000}           # the longest answer, thinking included
API_URL=${API_URL:-https://openrouter.ai/api/v1}     # the service; its key is OPENROUTER_API_KEY in .env
EVALUATOR=${EVALUATOR:-google/gemma-4-31B}           # perplexity; needs about 65 GB of card memory
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
MAIN_OPTIONS=${MAIN_OPTIONS:-}                       # more options of main.py, such as --seed 7

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

need_key "the judge"
for u in $TOKENS; do
    for name in $DECODINGS; do
        decoding "$name"
        suffix="_$name"
        if [ "$name" = greedy ]; then suffix=""; fi
        for bias in "$BIAS" 0; do
            matched_run "$MODEL" "$DATASET" "$BITS" "$u" "$bias" "$PROMPTS" "$suffix" "${options[@]}"
        done
        run="$OUT/$(short "$DATASET")/u${u}_bias"
        pair=(--no-watermark-text "${run}0$suffix" --watermarked-text "$run$BIAS$suffix")
        step "$RESULTS/u$u$suffix" python scripts/llm_judge.py "${pair[@]}" \
            --judge-backend openai --judge-model "$JUDGE_MODEL" --api-base-url "$API_URL" \
            --provider "$JUDGE_HOST" --thinking "$JUDGE_THINKING" --judge-max-tokens "$JUDGE_MAX_TOKENS"
        step "$RESULTS/diversity_u$u$suffix" python scripts/diversity.py "${pair[@]}"
        step "$RESULTS/perplexity_u$u$suffix" python scripts/perplexity.py "${pair[@]}" --model "$EVALUATOR"
        show cat "$RESULTS/u$u$suffix/results.txt"
    done
done
