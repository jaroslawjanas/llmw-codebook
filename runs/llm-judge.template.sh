#!/usr/bin/env bash
# LLM judge: compares texts with and without a watermark that differ in nothing else. Mistral 7B
# Instruct, SAR Prompts, 20 bits, 127 and 200 tokens; judge Gemma 4 31B IT, the two texts of a pair
# in random order.
#
#   bash docker/run.sh --gpu 0,1 --name judge -- bash runs/llm-judge.template.sh
#
# The judge is an outside service (OPENROUTER_API_KEY in .env), one call per pair: about 200 per
# length and decoding. DECODINGS="greedy nucleus" adds a second matched pair, both sampled with
# temperature 0.6 and top-p 0.9.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

TOKENS=${TOKENS:-"127 200"}
DECODINGS=${DECODINGS:-greedy}

need_key "the judge"
for u in $TOKENS; do
    for decoding in $DECODINGS; do
        case "$decoding" in
            greedy)  suffix=""; options=() ;;
            nucleus) suffix="_nucleus"; options=(--temperature 0.6 --top-p 0.9) ;;
            *)       echo "unknown decoding '$decoding' (greedy or nucleus)" >&2; exit 2 ;;
        esac
        for bias in 6 0; do sar_run "$u" "$bias" "$suffix" "${options[@]}"; done
        pair=(--no-watermark-text "$OUT/sar/u${u}_bias0$suffix" --watermarked-text "$OUT/sar/u${u}_bias6$suffix")
        step "$OUT/results/llm-judge/u$u$suffix" python scripts/llm_judge.py "${pair[@]}" \
            --judge-backend openai --judge-model "$JUDGE_MODEL" --api-base-url "$API_URL"
        step "$OUT/results/llm-judge/diversity_u$u$suffix" python scripts/diversity.py "${pair[@]}"
        step "$OUT/results/llm-judge/perplexity_u$u$suffix" python scripts/perplexity.py "${pair[@]}" --model "$EVALUATOR"
        draw cat "$OUT/results/llm-judge/u$u$suffix/results.txt"
    done
done
