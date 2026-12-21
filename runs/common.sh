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
# shellcheck shell=bash disable=SC2034

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source runs/step.sh

OUT=${OUT:-output/paper}                            # everything below goes here; results/ has the numbers
CONTEXT_WINDOW=${CONTEXT_WINDOW:-5000}
NEGATIVE_PROMPTS=${NEGATIVE_PROMPTS:-2000}          # texts without a watermark per model and dataset: half set
                                                    # the threshold (FPR at most 1%), half measure the FPR
RANDOM_NEGATIVES=${RANDOM_NEGATIVES:-10000}         # random bit strings, reported beside them
LEVENSHTEIN=${LEVENSHTEIN:-levenshtein-triton}

OPENGEN_MODEL=${OPENGEN_MODEL:-meta-llama/Llama-2-7b-hf}
OPENGEN_PROMPTS=${OPENGEN_PROMPTS:-all}             # all: 7,711
CROSS_MODEL_BITS=${CROSS_MODEL_BITS:-24}
CROSS_MODEL_PROMPTS=${CROSS_MODEL_PROMPTS:-200}               # per model and dataset
SAR_MODEL=${SAR_MODEL:-mistralai/Mistral-7B-Instruct-v0.1}
SAR_PROMPTS=${SAR_PROMPTS:-all}                     # all: 204
EVALUATOR=${EVALUATOR:-google/gemma-4-31B}          # perplexity
JUDGE_MODEL=${JUDGE_MODEL:-google/gemma-4-31b-it}   # name at the service below
PARAPHRASE_MODEL=${PARAPHRASE_MODEL:-openai/gpt-oss-120b}
API_URL=${API_URL:-https://openrouter.ai/api/v1}
PARAPHRASE=${PARAPHRASE:-1}                         # 0: leave out the paraphrase attack, which calls that service

# dataset NAME: the --dataset arguments of the paper's runs, in DATASET
dataset() {
    case "$1" in
        opengen) DATASET=(jaroslawjanas/open-generation-data default train prefix) ;;
        essays)  DATASET=(ChristophSchuhmann/essays-with-instructions default train instructions) ;;
        # by data file and commit: the datasets library no longer runs this one's loading script
        hc3)     DATASET=(hf://datasets/Hello-SimpleAI/HC3@4d0ff18143b5a7e1b1e79beb540c04549d1e59d3/all.jsonl
                          default train question) ;;
        sar)     DATASET=(jaroslawjanas/sar-prompts default train prompt) ;;
        *)       echo "unknown dataset '$1'" >&2; exit 2 ;;
    esac
}

# generate DIR MODEL DATASET BITS TOKENS BIAS PROMPTS [main.py options]: one run of main.py.
# Greedy decoding unless the options say otherwise. The texts do not depend on the
# distance; Hamming is the fast search, the others follow with search_again.
generate() {
    local dir="$1" model="$2" data="$3" n="$4" u="$5" bias="$6" prompts="$7"
    shift 7
    dataset "$data"
    step "$dir" python main.py --model "$model" --dataset "${DATASET[@]}" --n "$n" --u "$u" --bias "$bias" \
        --n-prompts "$prompts" --context-window "$CONTEXT_WINDOW" --distance hamming "$@"
}

# search_again RUN DISTANCE: the same texts under another distance, in RUN with the name of the distance
search_again() {
    step "${1%_hamming}_$2" python scripts/re_search.py "$1" --distance "$2"
}

# match_rate DIR RUNS NEGATIVES BITS TOKENS DISTANCE: the three outcomes at FPR at most 1%
match_rate() {
    step "$1" python scripts/matchrate_at_fpr.py --output-root "$2" --negatives-root "$3" --n "$4" --u "$5" \
        --distance "$6" --negatives both --z "$RANDOM_NEGATIVES" --fpr-target 0.01
}

# ---- Llama 2 7B on OpenGen, 200 tokens: payload sizes, attacks, ROC curves, perplexity and diversity

opengen_run() {             # opengen_run BITS
    generate "$OUT/opengen/n$1_u200_hamming" "$OPENGEN_MODEL" opengen "$1" 200 6 "$OPENGEN_PROMPTS"
}
opengen_unwatermarked() {   # its texts do not depend on the bits, so one run serves every size (16: a fast search)
    generate "$OUT/opengen_unwatermarked/u200" "$OPENGEN_MODEL" opengen 16 200 0 "$NEGATIVE_PROMPTS"
}

# opengen_attacks: the attacked texts of the 20-bit run and, attacked the same way, of the
# texts without a watermark. 10% of the tokens. PARAPHRASE=0 leaves out the paraphrases,
# which call an outside service once per text.
opengen_attacks() {
    local attacks=(--attack-budget 0.1 --attacks deletion insertion synonym)
    if [ "$PARAPHRASE" = 1 ]; then
        need_key "the paraphrase attack" "leave it out with PARAPHRASE=0"
        attacks+=(paraphrase --api-base-url "$API_URL" --paraphrase-model "$PARAPHRASE_MODEL" --paraphrase-workers 16)
    fi
    opengen_run 20
    opengen_unwatermarked
    step "$OUT/attacks/watermarked" python scripts/attack_robustness.py \
        --input-dir "$OUT/opengen/n20_u200_hamming" "${attacks[@]}" --distance "$LEVENSHTEIN"
    step "$OUT/attacks/unwatermarked" python scripts/attack_robustness.py \
        --input-dir "$OUT/opengen_unwatermarked/u200" "${attacks[@]}"
}

# ---- six models on Essays and HC3, 24 bits: match rate across models, and the decoders on unedited texts

cross_model_run() {              # cross_model_run MODEL DATASET TOKENS
    generate "$OUT/cross_model/u$3/${1##*/}_$2_hamming" "$1" "$2" "$CROSS_MODEL_BITS" "$3" 6 "$CROSS_MODEL_PROMPTS"
}
cross_model_unwatermarked() {    # cross_model_unwatermarked MODEL DATASET; 200 tokens, which serve 127 as well
    generate "$OUT/cross_model_unwatermarked/${1##*/}_$2" "$1" "$2" 16 200 0 "$NEGATIVE_PROMPTS"
}

# ---- Mistral 7B Instruct on SAR Prompts, 20 bits: the judge and the diversity figure

sar_run() {                 # sar_run TOKENS BIAS [SUFFIX main.py options]
    generate "$OUT/sar/u$1_bias$2${3:-}" "$SAR_MODEL" sar 20 "$1" "$2" "$SAR_PROMPTS" "${@:4}"
}
