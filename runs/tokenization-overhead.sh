#!/usr/bin/env bash
# Time of the tokenization-inconsistency check (appendix): 500 texts of 200 tokens, Llama 2 7B, Essays.
#
#   bash docker/run.sh --gpu 0 --name tokenization -- bash runs/tokenization-overhead.sh

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/tokenization-overhead.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}    # results folder; the tables and figures are in its results/
MODEL=${MODEL:-meta-llama/Llama-2-7b-hf}
DATASET=${DATASET:-essays}  # opengen, essays, hc3, sar, or in full: "PATH CONFIG SPLIT COLUMN"
PROMPTS=${PROMPTS:-500}     # texts
TOKENS=${TOKENS:-200}       # length of a text

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

dataset "$DATASET"
step "$RESULTS" python scripts/benchmark_tokenizer.py --model "$MODEL" --dataset "${dataset_args[@]}" \
    --n-prompts "$PROMPTS" --max-tokens "$TOKENS"
show cat "$RESULTS/results.txt"
