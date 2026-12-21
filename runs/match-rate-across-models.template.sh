#!/usr/bin/env bash
# Match rate across models, at FPR at most 1%, of the BCH variant: 24 bits in 127 and in 200
# tokens. Six models, Essays and HC3 pooled per model.
#
#   bash docker/run.sh --gpu 0,1 --name across-models -- bash runs/match-rate-across-models.template.sh
#
# Most of the time goes into the texts without a watermark (NEGATIVE_PROMPTS per model and
# dataset), which set each model's threshold. Settings and shared runs: common.sh.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

MODELS=${MODELS:-"meta-llama/Llama-2-7b-hf meta-llama/Llama-3.1-8B meta-llama/Llama-3.2-3B
    meta-llama/Llama-3.2-3B-Instruct mistralai/Mistral-7B-v0.1 mistralai/Mistral-7B-Instruct-v0.1"}
DATASETS=${DATASETS:-"essays hc3"}
TOKENS=${TOKENS:-"127 200"}

for model in $MODELS; do
    for data in $DATASETS; do
        for u in $TOKENS; do cross_model_run "$model" "$data" "$u"; done
        cross_model_unwatermarked "$model" "$data"
    done
done
for u in $TOKENS; do
    match_rate "$OUT/results/match-rate-across-models/u$u" "$OUT/cross_model/u$u" "$OUT/cross_model_unwatermarked" "$CROSS_MODEL_BITS" "$u"
done
for u in $TOKENS; do draw cat "$OUT/results/match-rate-across-models/u$u/results.txt"; done
