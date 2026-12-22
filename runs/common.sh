# The steps that the experiments of this folder share. An experiment sources this file after its
# settings. There is nothing to set here: every setting is at the top of the experiment.
# shellcheck shell=bash disable=SC2034,SC2154

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
RESULTS="$OUT/results/$(basename "$0" .sh)"     # tables and figures, by the name of the script: a copy has its own
source runs/step.sh

# short NAME: the last part of a model or dataset name, for folder names
short() { local first="${1%% *}"; printf '%s' "${first##*/}"; }

# dataset NAME: the --dataset arguments of the paper's datasets, in dataset_args. Anything else is
# given in full: "PATH CONFIG SPLIT COLUMN" of a Hub dataset, or a local .json or .txt file.
dataset() {
    case "$1" in
        opengen) dataset_args=(jaroslawjanas/open-generation-data default train prefix) ;;
        essays)  dataset_args=(ChristophSchuhmann/essays-with-instructions default train instructions) ;;
        # by data file and commit: the datasets library no longer runs this one's loading script
        hc3)     dataset_args=(hf://datasets/Hello-SimpleAI/HC3@4d0ff18143b5a7e1b1e79beb540c04549d1e59d3/all.jsonl
                               default train question) ;;
        sar)     dataset_args=(jaroslawjanas/sar-prompts default train prompt) ;;
        *\ *\ *\ *|*.json|*.txt) read -r -a dataset_args <<< "$1" ;;
        *)       echo "STOPPED: unknown dataset '$1': opengen, essays, hc3, sar, a .json or .txt file, or 'PATH CONFIG SPLIT COLUMN'" >&2
                 exit 2 ;;
    esac
}

# decoding NAME: the main.py options of greedy or nucleus sampling, in options
decoding() {
    case "$1" in
        greedy)  options=() ;;
        # shellcheck disable=SC2206
        nucleus) options=($NUCLEUS) ;;
        *)       echo "STOPPED: unknown decoding '$1': greedy or nucleus" >&2; exit 2 ;;
    esac
}

# generate DIR MODEL DATASET BITS TOKENS BIAS PROMPTS [main.py options]: one run of main.py.
# Greedy decoding unless the options say otherwise. The texts do not depend on the
# distance; Hamming is the fast search, the others follow with search_again.
generate() {
    local dir="$1" model="$2" data="$3" n="$4" u="$5" bias="$6" prompts="$7"
    shift 7
    dataset "$data"
    # shellcheck disable=SC2086
    step "$dir" python main.py --model "$model" --dataset "${dataset_args[@]}" --n "$n" --u "$u" --bias "$bias" \
        --n-prompts "$prompts" --context-window "$CONTEXT_WINDOW" --distance hamming "$@" $MAIN_OPTIONS
}

# search_again RUN DISTANCE: the texts of RUN (..._hamming) under another distance, in a folder with its name
search_again() {
    if [ "$2" = hamming ]; then return 0; fi
    step "${1%_hamming}_$2" python scripts/re_search.py "$1" --distance "$2"
}

# match_rate DIR NEGATIVES BITS TOKENS DISTANCE RUN...: correct ID, wrong ID and rejected, at the wanted FPR
match_rate() {
    step "$1" python scripts/matchrate_at_fpr.py --runs "${@:6}" --negatives-root "$2" --n "$3" --u "$4" \
        --distance "$5" --negatives both --z "$RANDOM_NEGATIVES" --fpr-target "$FPR"
}

# ---- Runs that several experiments use. Each has one place under OUT, so it is made once.
# A run without a watermark has 16 bits everywhere: its texts do not depend on them, and the search is fast.

# one model on one dataset; settings MODEL, DATASET, PROMPTS, BIAS, NEGATIVE_PROMPTS
watermarked_run() {              # watermarked_run BITS TOKENS
    generate "$OUT/$(short "$DATASET")/n$1_u$2_hamming" "$MODEL" "$DATASET" "$1" "$2" "$BIAS" "$PROMPTS"
}
unwatermarked_run() {            # unwatermarked_run TOKENS
    generate "$OUT/$(short "$DATASET")_unwatermarked/u$1" "$MODEL" "$DATASET" 16 "$1" 0 "$NEGATIVE_PROMPTS"
}

# many models on many datasets; settings BITS, PROMPTS, BIAS, NEGATIVE_PROMPTS, NEGATIVE_TOKENS
cross_model_run() {              # cross_model_run MODEL DATASET TOKENS
    if [ "$3" -gt "$NEGATIVE_TOKENS" ]; then
        echo "STOPPED: NEGATIVE_TOKENS=$NEGATIVE_TOKENS has to be at least $3, the length of the watermarked texts" >&2
        exit 2
    fi
    generate "$OUT/cross_model/u$3/$(short "$1")_$(short "$2")_hamming" "$1" "$2" "$BITS" "$3" "$BIAS" "$PROMPTS"
}
cross_model_unwatermarked() {    # cross_model_unwatermarked MODEL DATASET
    generate "$OUT/cross_model_unwatermarked/$(short "$1")_$(short "$2")" "$1" "$2" 16 "$NEGATIVE_TOKENS" 0 "$NEGATIVE_PROMPTS"
}

# texts for a comparison with and without the watermark (bias 0), all else equal. Each goes on after
# TOKENS tokens to its first sentence end, the codeword starting over, at most to MAX_TOKENS. The model
# is asked for WORDS words, more than it needs; the prompt is saved without that sentence.
matched_run() {                  # matched_run MODEL DATASET BITS TOKENS WORDS BIAS PROMPTS [SUFFIX main.py options]
    generate "$OUT/$(short "$2")/u$4_bias$6${8:-}" "$1" "$2" "$3" "$4" "$6" "$7" \
        --max-tokens "$MAX_TOKENS" --prompt-suffix "The text must be at least $5 words long." "${@:9}"
}

# check_lengths: LENGTHS may hold cut and full; stop at anything else before the long part
check_lengths() {
    local length
    for length in $LENGTHS; do
        case "$length" in cut|full) ;; *) echo "STOPPED: unknown length '$length' in LENGTHS: cut, full or both" >&2; exit 2 ;; esac
    done
}

# the attacked texts of a watermarked run and, attacked the same way, of the texts without a watermark;
# settings of watermarked_run and BITS, TOKENS, ATTACKS, ATTACK_BUDGET, DISTANCE, PARAPHRASE_MODEL, _HOST, _THINKING, API_URL
attacked_texts() {
    # shellcheck disable=SC2206
    local attacks=(--attack-budget "$ATTACK_BUDGET" --attacks $ATTACKS)
    if [[ " $ATTACKS " = *" paraphrase "* ]]; then      # an outside service, called once per text
        need_key "the paraphrase attack" "take paraphrase out of ATTACKS"
        attacks+=(--api-base-url "$API_URL" --paraphrase-model "$PARAPHRASE_MODEL"
                  --paraphrase-provider "$PARAPHRASE_HOST" --paraphrase-thinking "$PARAPHRASE_THINKING" --paraphrase-workers 16)
    fi
    watermarked_run "$BITS" "$TOKENS"
    unwatermarked_run "$TOKENS"
    step "$OUT/attacks/watermarked" python scripts/attack_robustness.py \
        --input-dir "$OUT/$(short "$DATASET")/n${BITS}_u${TOKENS}_hamming" "${attacks[@]}" --distance "$DISTANCE"
    step "$OUT/attacks/unwatermarked" python scripts/attack_robustness.py \
        --input-dir "$OUT/$(short "$DATASET")_unwatermarked/u$TOKENS" "${attacks[@]}"
}
