#!/usr/bin/env bash
# Attack robustness: match rate after word deletion, word insertion, synonym replacement and paraphrasing,
# 10% of the tokens. Llama 2 7B, OpenGen, 20 bits, 200 tokens, Levenshtein distance.
#
#   bash docker/run.sh --gpu 0,1 --name attacks -- bash runs/attack-robustness.sh
#
# The figure shows the match rate before any threshold, as in the paper; results/attack-robustness
# adds the three outcomes at FPR at most 1%, with a threshold per attack from texts without a
# watermark that were attacked the same way.

# ---- Settings, with the paper's values. For one start: env NAME=value bash runs/attack-robustness.sh
# ---- To keep a version of your own: copy this file to runs/my-<name>.sh, which git ignores, and edit the
# ---- values there (what follows the :-). Its tables and figures get the name of the copy.
OUT=${OUT:-output/paper}                                     # results folder; the tables and figures are in its results/
MODEL=${MODEL:-meta-llama/Llama-2-7b-hf}
DATASET=${DATASET:-opengen}                                  # opengen, essays, hc3, sar, or in full: "PATH CONFIG SPLIT COLUMN"
PROMPTS=${PROMPTS:-all}                                      # watermarked texts; all: 7,711
BITS=${BITS:-20}
TOKENS=${TOKENS:-200}                                        # length of a text
BIAS=${BIAS:-6}                                              # strength of the watermark (delta)
DISTANCE=${DISTANCE:-levenshtein-triton}                     # also hamming, levenshtein (CPU) and wlev-<lambda>-triton
ATTACKS=${ATTACKS:-"deletion insertion synonym paraphrase"}  # paraphrase calls a paid outside service
ATTACK_BUDGET=${ATTACK_BUDGET:-0.1}                          # share of the tokens that is changed
PARAPHRASE_MODEL=${PARAPHRASE_MODEL:-z-ai/glm-5.3-flash}     # name at the service; the paper's was openai/gpt-oss-120b
PARAPHRASE_HOST=${PARAPHRASE_HOST:-siliconflow/fp8}          # the one company that answers, and the precision of its weights
PARAPHRASE_THINKING=${PARAPHRASE_THINKING:-low}              # how much the model thinks first: low, high or max
API_URL=${API_URL:-https://openrouter.ai/api/v1}             # the service; its key is OPENROUTER_API_KEY in .env
NEGATIVE_PROMPTS=${NEGATIVE_PROMPTS:-2000}                   # texts without a watermark: half set the threshold, half measure the FPR
FPR=${FPR:-0.01}                                             # highest allowed false-positive rate
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
MAIN_OPTIONS=${MAIN_OPTIONS:-}                               # more options of main.py, such as --seed 7

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

attacked_texts
step "$RESULTS" python scripts/attack_robustness.py --from-attacks "$OUT/attacks/watermarked" \
    --negatives "$OUT/attacks/unwatermarked" --distance "$DISTANCE" --fpr-target "$FPR"
draw "$RESULTS.png" python scripts/compare_robustness.py --input-dir "$OUT/attacks/watermarked"
show cat "$RESULTS/results.txt"
