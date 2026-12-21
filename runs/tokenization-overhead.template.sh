#!/usr/bin/env bash
# Time of the tokenization-inconsistency check (appendix): 500 texts of 200 tokens, Llama 2 7B.
#
#   bash docker/run.sh --gpu 0 --name tokenization -- bash runs/tokenization-overhead.template.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

PROMPTS=${PROMPTS:-500}

step "$OUT/results/tokenization-overhead" python scripts/benchmark_tokenizer.py --model "$OPENGEN_MODEL" \
    --n-prompts "$PROMPTS" --max-tokens 200
draw cat "$OUT/results/tokenization-overhead/results.txt"
