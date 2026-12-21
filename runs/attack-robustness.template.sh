#!/usr/bin/env bash
# Attack robustness: match rate after word deletion, word insertion, synonym replacement and paraphrasing,
# 10% of the tokens. Llama 2 7B, OpenGen, 20 bits, 200 tokens, Levenshtein distance.
#
#   bash docker/run.sh --gpu 0,1 --name attacks -- bash runs/attack-robustness.template.sh
#
# The paraphrases come from an outside service (OPENROUTER_API_KEY in .env), one call per text;
# PARAPHRASE=0 leaves them out. The figure shows the match rate before any threshold, as in the
# paper; results/attack-robustness adds the three outcomes at FPR at most 1%, with a threshold per
# attack from texts without a watermark that were attacked the same way.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

opengen_attacks
step "$OUT/results/attack-robustness" python scripts/attack_robustness.py \
    --from-attacks "$OUT/attacks/watermarked" --negatives "$OUT/attacks/unwatermarked" --distance "$LEVENSHTEIN"
draw python scripts/compare_robustness.py --input-dir "$OUT/attacks/watermarked" --output "$OUT/results/attack-robustness.png"
draw cat "$OUT/results/attack-robustness/results.txt"
