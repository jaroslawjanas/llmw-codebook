#!/usr/bin/env bash
# Check that the environment image works on this machine and gives the paper's
# values. It runs inside a container, started through docker/run.sh:
#
#   docker/run.sh --gpu 0 --fg -- bash docker/check.sh
#   docker/run.sh --gpu none --fg -- bash docker/check.sh cpu     # a machine without a usable card
#
# It ends with "ALL CHECKS PASSED" or with the list of what failed (exit code 1).
# Every step has a time limit, generous for a slow machine that has downloaded
# nothing yet; a step that runs into its limit counts as failed.
#
# What it covers
#   - the card is visible and usable; the packages load and
#     have the versions of docker/pip-lock.txt;
#   - small codebooks and the prompt order equal the stored reference values, and
#     the generator matrices of the paper's linear codebooks have full rank;
#   - a text of a paper run is read back to the bits stored with it (card only:
#     the green lists drawn on a card differ from the ones drawn on the CPU);
#   - the generation workers' results are handed on in the order of their prompts,
#     whatever order they arrive in;
#   - the search backends (Faiss, Numba, and Triton on the card) agree with a
#     plain computation and with each other, also for reads longer than the
#     codeword, and a single Hamming search runs in one Faiss thread;
#   - main.py watermarks four prompts with a small public model and finds the
#     payloads again, scripts/re_search.py searches the same texts with the
#     Levenshtein distance, and a second run has a context window so small that
#     the model's cache must be trimmed while it writes; the decoder reads the
#     tokens that were generated, and no prompt is missing from the files;
#   - scripts/attack_robustness.py deletes and inserts words, and its saved
#     attacked texts score the same when they are scored a second time.
#
# The model (facebook/opt-125m, 250 MB) is downloaded once into cache/models. It
# needs no access token. The runs are written to output/_check/ and replaced by
# the next check.

set -uo pipefail
device="${1:-cuda}"
case "$device" in cuda|cpu) ;; *) echo "usage: bash docker/check.sh [cpu]" >&2; exit 2 ;; esac
cd "$(dirname "${BASH_SOURCE[0]}")/.."

failed=()
step() {    # step MINUTES "title" command ...: the command must end well, and within MINUTES
    local limit="$1" title="$2" code
    shift 2
    echo
    echo "== $title"
    timeout --kill-after=20 "${limit}m" "$@"
    code=$?
    if [ "$code" -eq 0 ]; then
        echo "   ok"
    elif [ "$code" -eq 124 ] || [ "$code" -eq 137 ]; then
        echo "   FAILED: $title (not finished after $limit minutes)"
        failed+=("$title (stopped at its limit of $limit minutes)")
    else
        echo "   FAILED: $title"
        failed+=("$title")
    fi
}

echo "image: ${LLMWC_IMAGE:-(LLMWC_IMAGE not set: not started through docker/run.sh)}"

if [ "$device" = cuda ]; then
    step 2 "the card is visible" nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
    step 5 "python, torch and the card" python docker/check_env.py card
fi
step 5 "the packages" python docker/check_env.py packages
step 15 "small codebooks and the prompt order are the stored ones" python docker/check_env.py reference
step 2 "results are handed on in the order of the prompts" python docker/check_env.py order
if [ "$device" = cuda ]; then
    step 5 "a text of a paper run reads back to its stored bits" python docker/check_env.py paper-row
fi
step 15 "the search backends agree ($device)" python docker/check_env.py search "$device"

# End to end, on a small public model. The runs of an earlier check are removed
# first, so that a step that fails cannot pass on files an earlier check left.
out=output/_check
rm -rf "$out"
model=(--model facebook/opt-125m --n 10 --u 100 --dataset docker/fixtures/prompts.json --n-prompts 4)
if [ "$device" = cuda ]; then
    cuda=()
    second_distance=levenshtein-triton
else
    cuda=(--no-cuda)
    second_distance=levenshtein
fi
step 20 "main.py: watermark four prompts and find the payloads (Hamming)" \
    python main.py "${model[@]}" "${cuda[@]}" --distance hamming --output-dir "$out/hamming"
step 10 "re_search.py: the same texts, searched with $second_distance" \
    python scripts/re_search.py "$out/hamming" --distance "$second_distance" --output-dir "$out/levenshtein"
step 20 "main.py with a context window of 40 tokens (the model's cache is trimmed)" \
    python main.py "${model[@]}" "${cuda[@]}" --distance hamming --context-window 40 --output-dir "$out/trimmed"
step 5 "the first two runs are complete and found every payload" \
    python docker/check_env.py outputs "$out/hamming" "$out/levenshtein"
# With so small a window the text is poor and a payload may be lost; that run only
# has to finish and write its files.
step 5 "the run with the small context window is complete" \
    python docker/check_env.py outputs --files-only "$out/trimmed"

# The attack script attacks once and saves what the decoder reads. Scored again, the same
# decoder must give the same answers, and another decoder must find the same texts and bits.
step 10 "attack_robustness.py: delete and insert words, then read and score the attacked texts" \
    python scripts/attack_robustness.py --input-dir "$out/hamming" --attack-budget 0.1 \
        --attacks deletion insertion --output-dir "$out/attack"
step 5 "attack_robustness.py: the saved attacks, scored again with the same decoder" \
    python scripts/attack_robustness.py --from-attacks "$out/attack" --output-dir "$out/attack_again"
step 10 "attack_robustness.py: the saved attacks, scored with $second_distance on the full read" \
    python scripts/attack_robustness.py --from-attacks "$out/attack" --distance "$second_distance" \
        --length-policy full --output-dir "$out/attack_other"
step 5 "the attack folders are complete and agree" \
    python docker/check_env.py attacks "$out/attack" "$out/attack_again" "$out/attack_other"

echo
if [ "${#failed[@]}" -eq 0 ]; then
    echo "ALL CHECKS PASSED"
else
    echo "${#failed[@]} CHECK(S) FAILED:"
    printf '  - %s\n' "${failed[@]}"
    exit 1
fi
