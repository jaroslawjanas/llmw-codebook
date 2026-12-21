# The steps that the experiments of this folder share. An experiment sources this file after its
# settings. There is nothing to set here: every setting is at the top of the experiment.
#
# This branch makes the paper's BCH results. The scripts of the same names on master make the
# Hamming and Levenshtein ones, and every other experiment is there as well.
# shellcheck shell=bash disable=SC2034,SC2154

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
RESULTS="$OUT/results/$(basename "$0" .sh)"     # tables and figures, by the name of the script: a copy has its own
source runs/step.sh

# short NAME: the last part of a model or dataset name, for folder names
short() { local first="${1%% *}"; printf '%s' "${first##*/}"; }

# dataset NAME: the --dataset arguments of the paper's datasets, in dataset_args. Any other Hub
# dataset is given in full: "PATH CONFIG SPLIT COLUMN".
dataset() {
    case "$1" in
        opengen) dataset_args=(jaroslawjanas/open-generation-data default train prefix) ;;
        essays)  dataset_args=(ChristophSchuhmann/essays-with-instructions default train instructions) ;;
        # by data file and commit: the datasets library no longer runs this one's loading script
        hc3)     dataset_args=(hf://datasets/Hello-SimpleAI/HC3@4d0ff18143b5a7e1b1e79beb540c04549d1e59d3/all.jsonl
                               default train question) ;;
        *\ *\ *\ *) read -r -a dataset_args <<< "$1" ;;
        *)       echo "STOPPED: unknown dataset '$1': opengen, essays, hc3, or 'PATH CONFIG SPLIT COLUMN'" >&2; exit 2 ;;
    esac
}

# generate DIR MODEL DATASET BITS TOKENS BIAS PROMPTS: one run of main.py, greedy decoding
generate() {
    # a text without a watermark serves every shorter length, never a longer one
    if [ "$5" -gt "$NEGATIVE_TOKENS" ]; then
        echo "STOPPED: NEGATIVE_TOKENS=$NEGATIVE_TOKENS has to be at least $5, the length of the watermarked texts" >&2
        exit 2
    fi
    dataset "$3"
    # shellcheck disable=SC2086
    step "$1" python main.py --model "$2" --dataset "${dataset_args[@]}" --n "$4" --u "$5" --bias "$6" \
        --n-prompts "$7" --context-window "$CONTEXT_WINDOW" $MAIN_OPTIONS
}

# match_rate DIR NEGATIVES BITS TOKENS RUN...: correct ID, wrong ID and rejected, at the wanted FPR
match_rate() {
    step "$1" python scripts/matchrate_at_fpr.py --runs "${@:5}" --negatives-root "$2" --n "$3" --u "$4" \
        --negatives both --z "$RANDOM_NEGATIVES" --fpr-target "$FPR"
}

# ---- Runs that several experiments use. Each has one place under OUT, so it is made once.
# A run without a watermark has 16 bits everywhere: its texts do not depend on them.

# one model on one dataset; settings MODEL, DATASET, PROMPTS, BIAS, NEGATIVE_PROMPTS, NEGATIVE_TOKENS
watermarked_run() {              # watermarked_run BITS TOKENS
    generate "$OUT/$(short "$DATASET")/n$1_u$2" "$MODEL" "$DATASET" "$1" "$2" "$BIAS" "$PROMPTS"
}
unwatermarked_run() {
    generate "$OUT/$(short "$DATASET")_unwatermarked/u$NEGATIVE_TOKENS" "$MODEL" "$DATASET" 16 "$NEGATIVE_TOKENS" 0 "$NEGATIVE_PROMPTS"
}

# many models on many datasets; settings BITS, PROMPTS, BIAS, NEGATIVE_PROMPTS, NEGATIVE_TOKENS
cross_model_run() {              # cross_model_run MODEL DATASET TOKENS
    generate "$OUT/cross_model/u$3/$(short "$1")_$(short "$2")" "$1" "$2" "$BITS" "$3" "$BIAS" "$PROMPTS"
}
cross_model_unwatermarked() {    # cross_model_unwatermarked MODEL DATASET
    generate "$OUT/cross_model_unwatermarked/$(short "$1")_$(short "$2")" "$1" "$2" 16 "$NEGATIVE_TOKENS" 0 "$NEGATIVE_PROMPTS"
}
