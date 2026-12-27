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
#   - BCH codewords equal the stored ones, wrong bits are corrected, the bits of a
#     text of a paper run decode to the payload stored with it, and a decode takes
#     milliseconds in one Numba thread;
#   - the generation workers' results are handed on in the order of their prompts,
#     whatever order they arrive in;
#   - that text is read back to its stored bits (card only: the green lists drawn
#     on a card differ from the ones drawn on the CPU);
#   - the evaluation rules: 95% Wilson intervals, the threshold whose false-positive
#     rate is at most the target, and the three outcomes of a text, in which a
#     failed BCH decode is a rejection;
#   - main.py watermarks four prompts with a small public model and recovers the
#     payloads, a second run has a context window so small that the model's
#     cache must be trimmed while it writes, and a third writes texts without a
#     watermark (bias 0) for the same prompts and a few more, 200 tokens long;
#   - the analysis scripts read those runs, with the texts without a watermark and
#     random words as negatives: scripts/auroc_bch.py the first run,
#     scripts/matchrate_at_fpr.py and scripts/attack_robustness.py both watermarked
#     runs (the reads of 200 bits cut to 127), and their numbers add up.
#
# The model (facebook/opt-125m, 250 MB) and the default prompt dataset are
# downloaded once into cache/. Neither needs an access token. The runs are written
# to output/_check/ and replaced by the next check.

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
step 15 "BCH codewords and decoding give the stored values" python docker/check_env.py reference
step 2 "results are handed on in the order of the prompts" python docker/check_env.py order
step 5 "the evaluation rules: intervals, thresholds, outcomes" python docker/check_env.py evaluation
if [ "$device" = cuda ]; then
    step 5 "a text of a paper run reads back to its stored bits" python docker/check_env.py paper-row
fi

# End to end, on a small public model. The runs of an earlier check are removed
# first, so that a step that fails cannot pass on files an earlier check left.
out=output/_check
rm -rf "$out"
model=(--model facebook/opt-125m --n 16 --u 127 --n-prompts 4)
if [ "$device" = cuda ]; then cuda=(); else cuda=(--no-cuda); fi
step 20 "main.py: watermark four prompts and recover the payloads" \
    python main.py "${model[@]}" "${cuda[@]}" --output-dir "$out/bch"
step 20 "main.py with a context window of 40 tokens (the model's cache is trimmed)" \
    python main.py "${model[@]}" "${cuda[@]}" --context-window 40 --output-dir "$out/trimmed"
step 5 "the first run is complete and recovered every payload" \
    python docker/check_env.py outputs "$out/bch"
step 20 "main.py: a text that reads back as fewer than u tokens is kept, not scored, and the run goes on" \
    python docker/check_env.py broken-text "$out/broken" "${model[@]}" "${cuda[@]}"
# Negatives: the same prompts and four more, without a watermark, 200 tokens each. The
# scripts cut each read to its first 127 bits; eight prompts leave texts in both halves
# (odd prompts calibrate, even ones test) even when a text ends early.
step 20 "main.py without a watermark (bias 0): negatives for the analyses" \
    python main.py --model facebook/opt-125m --n 16 --u 200 --n-prompts 8 --bias 0 "${cuda[@]}" --output-dir "$out/bias0"
step 5 "the run without a watermark is complete" \
    python docker/check_env.py outputs --files-only "$out/bias0"
step 10 "auroc_bch.py: an analysis script reads the first run, with two worker processes" \
    python scripts/auroc_bch.py --input-dir "$out/bch" --negatives both --z 1000 --workers 2 --output-dir "$out/auroc"
step 2 "the AUROC analysis wrote a curve per source of negatives" \
    python docker/check_env.py auroc "$out/auroc"
step 10 "matchrate_at_fpr.py: the watermarked runs against both sources of negatives" \
    python scripts/matchrate_at_fpr.py --n 16 --u 127 --negatives both --z 1000 --workers 2 \
        --output-root "$out" --output-dir "$out/matchrate"
step 2 "the match-rate analysis adds up" python docker/check_env.py matchrate "$out/matchrate"
step 10 "attack_robustness.py: two budgets, thresholds set on attacked negatives" \
    python scripts/attack_robustness.py --n 16 --u 127 --attack-budget 2 --negatives both --z 1000 --workers 2 \
        --calibrate-on-attacked --output-root "$out" --output-dir "$out/attack"
step 2 "the attack analysis adds up and its budget 0 equals the match-rate analysis" \
    python docker/check_env.py attack "$out/attack" "$out/matchrate"
# With so small a window the text is poor and a payload may be lost; that run only
# has to finish and write its files.
step 5 "the run with the small context window is complete" \
    python docker/check_env.py outputs --files-only "$out/trimmed"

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
