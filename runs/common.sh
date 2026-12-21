# Shared by the experiment templates of this folder. Source it; do not run it.
#
# It holds the paper's settings and the runs that more than one experiment uses, so that
# such a run is made once and always the same way. A setting written NAME=${NAME:-value}
# has the paper's value and can be changed for one start:
#
#   bash docker/run.sh --gpu 0,1 --name payload-sizes -- bash runs/match-rate-payload-sizes.template.sh
#   bash docker/run.sh --gpu 0,1 --name trial  -- env OUT=output/trial OPENGEN_PROMPTS=20 bash runs/match-rate-payload-sizes.template.sh
#   DRY_RUN=1 bash runs/match-rate-payload-sizes.template.sh        # print the commands, run nothing
#
# A run with other settings needs another OUT: a finished folder is never used for a
# command it was not made by (see step.sh).
#
# This branch makes the paper's BCH results. The templates of the same name on master make
# the Hamming and Levenshtein ones, and every other experiment is there as well.
# shellcheck shell=bash disable=SC2034

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source runs/step.sh

OUT=${OUT:-output/paper}                            # everything below goes here; results/ has the numbers
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
NEGATIVE_PROMPTS=${NEGATIVE_PROMPTS:-2000}          # texts without a watermark per model and dataset: half set
                                                    # the threshold (FPR at most 1%), half measure the FPR
RANDOM_NEGATIVES=${RANDOM_NEGATIVES:-50000}         # random bit strings, reported beside them

OPENGEN_MODEL=${OPENGEN_MODEL:-meta-llama/Llama-2-7b-hf}
OPENGEN_PROMPTS=${OPENGEN_PROMPTS:-all}             # all: 7,711
CROSS_MODEL_BITS=${CROSS_MODEL_BITS:-24}
CROSS_MODEL_PROMPTS=${CROSS_MODEL_PROMPTS:-200}               # per model and dataset

# dataset NAME: the --dataset arguments of the paper's runs, in DATASET
dataset() {
    case "$1" in
        opengen) DATASET=(jaroslawjanas/open-generation-data default train prefix) ;;
        essays)  DATASET=(ChristophSchuhmann/essays-with-instructions default train instructions) ;;
        # by data file and commit: the datasets library no longer runs this one's loading script
        hc3)     DATASET=(hf://datasets/Hello-SimpleAI/HC3@4d0ff18143b5a7e1b1e79beb540c04549d1e59d3/all.jsonl
                          default train question) ;;
        *)       echo "unknown dataset '$1'" >&2; exit 2 ;;
    esac
}

# generate DIR MODEL DATASET BITS TOKENS BIAS PROMPTS: one run of main.py, greedy decoding
generate() {
    dataset "$3"
    step "$1" python main.py --model "$2" --dataset "${DATASET[@]}" --n "$4" --u "$5" --bias "$6" \
        --n-prompts "$7" --context-window "$CONTEXT_WINDOW"
}

# match_rate DIR RUNS NEGATIVES BITS TOKENS: the three outcomes at FPR at most 1%
match_rate() {
    step "$1" python scripts/matchrate_at_fpr.py --output-root "$2" --negatives-root "$3" --n "$4" --u "$5" \
        --negatives both --z "$RANDOM_NEGATIVES" --fpr-target 0.01
}

# ---- Llama 2 7B on OpenGen: payload sizes and the ROC curve

opengen_run() {             # opengen_run BITS TOKENS
    generate "$OUT/opengen/n$1_u$2" "$OPENGEN_MODEL" opengen "$1" "$2" 6 "$OPENGEN_PROMPTS"
}
opengen_unwatermarked() {   # its texts do not depend on the bits; its 200 tokens serve 127 as well
    generate "$OUT/opengen_unwatermarked/u200" "$OPENGEN_MODEL" opengen 16 200 0 "$NEGATIVE_PROMPTS"
}

# ---- six models on Essays and HC3, 24 bits: match rate across models

cross_model_run() {              # cross_model_run MODEL DATASET TOKENS
    generate "$OUT/cross_model/u$3/${1##*/}_$2" "$1" "$2" "$CROSS_MODEL_BITS" "$3" 6 "$CROSS_MODEL_PROMPTS"
}
cross_model_unwatermarked() {    # cross_model_unwatermarked MODEL DATASET
    generate "$OUT/cross_model_unwatermarked/${1##*/}_$2" "$1" "$2" 16 200 0 "$NEGATIVE_PROMPTS"
}
