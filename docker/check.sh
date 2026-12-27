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
#     attacked texts score the same when they are scored a second time;
#   - the evaluation rules: Wilson intervals, a threshold never above the target
#     FPR and the largest such, the three outcomes, and the runner-up distance
#     (a tie for nearest) of every search back end against a plain computation;
#   - texts generated without a watermark (bias 0) do not depend on n or u: a
#     run with other n and a shorter u writes the start of the same texts and
#     reads the same first bits, so one such run serves every payload size;
#   - matchrate_at_fpr.py, auroc.py and attack_robustness.py --negatives set
#     their thresholds from those texts and from random bits, and their numbers
#     agree with each other;
#   - the weighted Levenshtein decoder (insertions and deletions cost lambda): the
#     revision plan's example, lambda = 1 equal to today's decoder for every
#     codeword, and its banded search equal to a full table at u = 127; it finds
#     the payloads of the first run, and choose_indel_cost.py picks lambda from the
#     unedited and attacked texts with consistent numbers.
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
    weighted_distance=wlev-2-triton
    choose_backend=()
else
    cuda=(--no-cuda)
    second_distance=levenshtein
    weighted_distance=wlev-2
    choose_backend=(--cpu)
fi
step 20 "main.py: watermark four prompts and find the payloads (Hamming)" \
    python main.py "${model[@]}" "${cuda[@]}" --distance hamming --output-dir "$out/hamming"
step 10 "re_search.py: the same texts, searched with $second_distance" \
    python scripts/re_search.py "$out/hamming" --distance "$second_distance" --output-dir "$out/levenshtein"
step 20 "main.py with a context window of 40 tokens (the model's cache is trimmed)" \
    python main.py "${model[@]}" "${cuda[@]}" --distance hamming --context-window 40 --output-dir "$out/trimmed"
step 2 "a text that goes on after its codeword ends at a sentence end" python docker/check_env.py sentences
step 20 "main.py --max-tokens: the texts go on to a sentence end, the codeword starting over" \
    python main.py "${model[@]}" "${cuda[@]}" --distance hamming --max-tokens 300 --prompt-suffix "Tell me all of it." --output-dir "$out/longer"
step 5 "these texts end where they should and carry the repeated codeword" \
    python docker/check_env.py longer "$out/longer" "$device"
step 20 "main.py: a text that reads back as fewer than u tokens is kept, not scored, and the run goes on" \
    python docker/check_env.py broken-text "$out/broken" "${model[@]}" "${cuda[@]}" --distance hamming
step 2 "the judge's answers are counted per pair" python docker/check_env.py judge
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

# The evaluation: texts generated without a watermark are the negatives that set the
# thresholds. Such a text depends on the model, the prompts and the decoding only, so a
# run with other n and u must write the start of the same texts.
step 5 "the evaluation rules, and the runner-up distance of every search back end ($device)" \
    python docker/check_env.py rules "$device"
unwatermarked=(--model facebook/opt-125m --dataset docker/fixtures/prompts.json --n-prompts 4 --bias 0 --distance hamming)
step 20 "main.py without a watermark (bias 0), on the same four prompts" \
    python main.py "${unwatermarked[@]}" "${cuda[@]}" --n 10 --u 100 --output-dir "$out/unwatermarked"
step 20 "main.py without a watermark, with n=8 and u=50" \
    python main.py "${unwatermarked[@]}" "${cuda[@]}" --n 8 --u 50 --output-dir "$out/unwatermarked_u50"
step 5 "without a watermark, the shorter run's texts and reads are the start of the longer run's" \
    python docker/check_env.py unwatermarked "$out/unwatermarked" "$out/unwatermarked_u50"
step 10 "matchrate_at_fpr.py: thresholds from generated and from random negatives" \
    python scripts/matchrate_at_fpr.py --n 10 --u 100 --distance hamming --negatives both --z 1000 \
        --output-root "$out" --output-dir "$out/matchrate"
step 5 "the match-rate output agrees with itself" \
    python docker/check_env.py matchrate "$out/matchrate"
step 10 "auroc.py: generated and random negatives" \
    python scripts/auroc.py --input-dir "$out/hamming" --negatives both --z 1000 --output-dir "$out/auroc"
step 10 "attack_robustness.py: the texts without a watermark, attacked the same way" \
    python scripts/attack_robustness.py --input-dir "$out/unwatermarked" --attack-budget 0.1 \
        --attacks deletion insertion --output-dir "$out/attack_negatives"
step 5 "attack_robustness.py: the saved attacks, with thresholds from the attacked negatives" \
    python scripts/attack_robustness.py --from-attacks "$out/attack" --negatives "$out/attack_negatives" \
        --output-dir "$out/attack_outcomes"
step 5 "the attack outcomes agree with themselves" \
    python docker/check_env.py attack-outcomes "$out/attack_outcomes"

# The weighted Levenshtein decoder (revision plan, items 13 to 17): checked against a full
# table, then used on the texts above, and lambda chosen from the unedited and attacked ones.
step 10 "the weighted Levenshtein decoder: the plan's example, lambda = 1 = today's decoder, the band is exact ($device)" \
    python docker/check_env.py weighted "$device"
step 10 "re_search.py: the same texts, searched with $weighted_distance" \
    python scripts/re_search.py "$out/hamming" --distance "$weighted_distance" --output-dir "$out/weighted"
step 5 "the weighted search found every payload" \
    python docker/check_env.py outputs "$out/weighted"
step 15 "choose_indel_cost.py: lambda from the unedited and the attacked texts" \
    python scripts/choose_indel_cost.py --unedited "$out/hamming" --unedited-negatives "$out/unwatermarked" \
        --attacked "$out/attack" --attacked-negatives "$out/attack_negatives" --indel-costs 1 2 \
        "${choose_backend[@]}" --output-dir "$out/choose"
step 5 "the choice of lambda agrees with itself" \
    python docker/check_env.py choose "$out/choose"

# The experiments of runs/ (the scripts that source common.sh, without your own my-*.sh) would take
# days at full size; here each only prints its commands. Experiments share runs, so a folder must
# have the same command everywhere, and a run of main.py must have one folder.
print_experiments() {
    local names commands clash
    names="$(grep -lE '^source .*common\.sh' runs/*.sh | grep -v '/my-')"
    commands="$(for e in $names; do OPENROUTER_API_KEY=unused DRY_RUN=1 bash "$e" || echo "FAILED $e"; done)"
    if grep '^FAILED' <<< "$commands"; then return 1; fi
    commands="$(grep -E -- ' --output(-dir)? [^ ]+$' <<< "$commands" | sort -u)"
    clash="$(sed -E 's/.* --output(-dir)? //' <<< "$commands" | sort | uniq -d)"
    if [ -n "$clash" ]; then echo "made by two different commands: $clash"; return 1; fi
    clash="$(grep '^python main.py' <<< "$commands" | sed 's/ --output-dir .*//' | sort | uniq -d)"
    if [ -n "$clash" ]; then echo "the same run in two folders: $clash"; return 1; fi
    echo "  $(wc -w <<< "$names") experiments, $(wc -l <<< "$commands") steps"
}
export -f print_experiments
step 2 "the experiments print their commands and agree on the runs they share" bash -c print_experiments

echo
if [ "${#failed[@]}" -eq 0 ]; then
    echo "ALL CHECKS PASSED"
else
    echo "${#failed[@]} CHECK(S) FAILED:"
    printf '  - %s\n' "${failed[@]}"
    exit 1
fi
