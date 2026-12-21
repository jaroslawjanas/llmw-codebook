#!/usr/bin/env bash
# Text quality (appendix): perplexity of Llama 2 7B on OpenGen, and lexical diversity of the same
# texts and of Mistral 7B Instruct on SAR Prompts. 20 bits, 200 tokens.
#
#   bash docker/run.sh --gpu 0,1 --name quality -- bash runs/text-quality.template.sh
#
# The baseline differs from the watermarked run only in the watermark: same prompts, greedy
# decoding, bias 0. (The paper's baseline was sampled, temperature 0.6 and top-p 0.9.) It has all
# prompts, unlike the shorter run that sets the thresholds. The evaluator needs about 65 GB of
# card memory. The judge study is llm-judge.template.sh.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

opengen_run 20
generate "$OUT/opengen_baseline/u200" "$OPENGEN_MODEL" opengen 16 200 0 "$OPENGEN_PROMPTS"
sar_run 200 6
sar_run 200 0

opengen=(--no-watermark-text "$OUT/opengen_baseline/u200" --watermarked-text "$OUT/opengen/n20_u200_hamming")
step "$OUT/results/text-quality/perplexity_opengen" python scripts/perplexity.py "${opengen[@]}" --model "$EVALUATOR" --max-length 200
draw python scripts/perplexity_boxplot.py --input "$OUT/results/text-quality/perplexity_opengen" --output "$OUT/results/text-quality/perplexity_opengen.png"
step "$OUT/results/text-quality/diversity_opengen" python scripts/diversity.py "${opengen[@]}"
step "$OUT/results/text-quality/diversity_sar" python scripts/diversity.py \
    --no-watermark-text "$OUT/sar/u200_bias0" --watermarked-text "$OUT/sar/u200_bias6"
draw cat "$OUT/results/text-quality/perplexity_opengen/results.txt" "$OUT/results/text-quality/diversity_opengen/results.txt" "$OUT/results/text-quality/diversity_sar/results.txt"
