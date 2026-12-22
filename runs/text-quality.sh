#!/usr/bin/env bash
# Text quality (appendix): perplexity of Llama 2 7B on OpenGen, and lexical diversity of the same
# texts and of Mistral 7B Instruct on SAR Prompts. 20 bits, 200 tokens.
#
#   bash docker/run.sh --gpu 0,1 --name quality -- bash runs/text-quality.sh
#
# The baseline differs from the watermarked run only in the watermark: same prompts, greedy
# decoding, bias 0. (The paper's baseline was sampled, temperature 0.6 and top-p 0.9.) It has all
# prompts, unlike the shorter run that sets the thresholds. The judge study is llm-judge.sh.

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/text-quality.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                     # results folder; the tables and figures are in its results/
MODEL=${MODEL:-meta-llama/Llama-2-7b-hf}     # perplexity and diversity
DATASET=${DATASET:-opengen}                  # opengen, essays, hc3, sar, or in full: "PATH CONFIG SPLIT COLUMN"
PROMPTS=${PROMPTS:-all}                      # texts with and without the watermark; all: 7,711
SECOND_PAIR=${SECOND_PAIR:-1}                # 0: leave out the second pair of texts, set by the next five (diversity only)
DIVERSITY_MODEL=${DIVERSITY_MODEL:-mistralai/Mistral-7B-Instruct-v0.1}  # the second pair, diversity only
DIVERSITY_DATASET=${DIVERSITY_DATASET:-sar}
DIVERSITY_PROMPTS=${DIVERSITY_PROMPTS:-all}  # all: 5,000
DIVERSITY_WORDS=${DIVERSITY_WORDS:-300}      # how many words the model is asked for, and
MAX_TOKENS=${MAX_TOKENS:-300}                # the limit of a text that goes on to its sentence end: as in llm-judge.sh, which has the same texts
BITS=${BITS:-20}
TOKENS=${TOKENS:-200}                        # length of a text
BIAS=${BIAS:-6}                              # strength of the watermark (delta)
QUALITY=${QUALITY:-1}                        # 0: leave out perplexity
EVALUATOR=${EVALUATOR:-google/gemma-4-31B}   # perplexity; needs about 65 GB of card memory
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
MAIN_OPTIONS=${MAIN_OPTIONS:-}               # more options of main.py, such as --seed 7

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

watermarked_run "$BITS" "$TOKENS"
with="$OUT/$(short "$DATASET")/n${BITS}_u${TOKENS}_hamming"
without="$OUT/$(short "$DATASET")_baseline/u$TOKENS"
generate "$without" "$MODEL" "$DATASET" 16 "$TOKENS" 0 "$PROMPTS"
name="$(short "$DATASET")"
if [ "$QUALITY" = 1 ]; then
    step "$RESULTS/perplexity_$name" python scripts/perplexity.py \
        --no-watermark-text "$without" --watermarked-text "$with" --model "$EVALUATOR" --max-length "$TOKENS"
    draw "$RESULTS/perplexity_$name.png" python scripts/perplexity_boxplot.py --input "$RESULTS/perplexity_$name"
    show cat "$RESULTS/perplexity_$name/results.txt"
fi
step "$RESULTS/diversity_$name" python scripts/diversity.py --no-watermark-text "$without" --watermarked-text "$with"
show cat "$RESULTS/diversity_$name/results.txt"

if [ "$SECOND_PAIR" = 1 ]; then
    for bias in "$BIAS" 0; do
        matched_run "$DIVERSITY_MODEL" "$DIVERSITY_DATASET" "$BITS" "$TOKENS" "$DIVERSITY_WORDS" "$bias" "$DIVERSITY_PROMPTS"
    done
    name="$(short "$DIVERSITY_DATASET")"; run="$OUT/$name/u${TOKENS}_bias"
    step "$RESULTS/diversity_$name" python scripts/diversity.py --no-watermark-text "${run}0" --watermarked-text "$run$BIAS"
    show cat "$RESULTS/diversity_$name/results.txt"
fi
