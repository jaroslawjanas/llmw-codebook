#!/usr/bin/env bash
# Run the experiments of runs/ at a tiny size, on a 125M model, to see that every step still works.
# The numbers mean nothing. Start it after a change to a script:
#
#   bash docker/run.sh --gpu 0 --fg --name check-experiments -- bash docker/check_experiments.sh
#   bash docker/run.sh --gpu 0 --fg --name check-roc -- bash docker/check_experiments.sh roc-curves
#
# Without a name it runs all of them, about 6 minutes, in a fresh folder. With names it runs only
# those; several such containers can work side by side and share the runs they have in common.
# Names do not clear the folder, and a step that finished there before is skipped: after a change to
# a Python script delete output/_check_experiments first.
# It ends with "ALL EXPERIMENTS WORK" or with the list of what failed (exit code 1).
# The environment itself is checked by docker/check.sh.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
small=facebook/opt-125m
export OUT=output/_check_experiments

# tiny EXPERIMENT: its settings at a tiny size, in settings; of two values for one name the last counts
tiny() {
    settings=(MODEL=$small MODELS=$small PROMPTS=16 NEGATIVE_PROMPTS=16 RANDOM_NEGATIVES=1000)
    case "$1" in
        match-rate-payload-sizes) settings+=(SIZES="16:127 32:200") ;;
        match-rate-across-models) settings+=(BITS=10 PROMPTS=8) ;;
        extraction-time)          settings+=(BITS=16 QUERIES=50) ;;
        roc-curves)               settings+=(BITS=16) ;;
        *) echo "no tiny settings for '$1'; add them to docker/check_experiments.sh" >&2; return 1 ;;
    esac
}

# full_size EXPERIMENT: what is left of the full size with these settings. A setting that was renamed in
# one place only would otherwise start a large model here.
full_size() {
    env "${settings[@]}" DRY_RUN=1 bash "runs/$1.sh" | grep -oE -- ' --(model [^ ]+|n-prompts all)' | sort -u | grep -vF -- " --model $small"
}

[ $# -gt 0 ] || { rm -rf "$OUT"; set -- $(grep -lE '^source .*common\.sh' runs/*.sh | grep -v '/my-' | sed -E 's#runs/(.*)\.sh#\1#'); }
failed=()
for name in "$@"; do
    echo "######## $name ($(date +%T))"
    if tiny "$name" && ! full_size "$name" && env "${settings[@]}" bash "runs/$name.sh"; then
        printf '\n######## %s: ok (%s)\n' "$name" "$(date +%T)"
    else
        printf '\n######## %s: FAILED\n' "$name"
        failed+=("$name")
    fi
done

echo
if [ "${#failed[@]}" -eq 0 ]; then
    echo "ALL EXPERIMENTS WORK ($#)"
else
    echo "FAILED: ${failed[*]}"
    exit 1
fi
