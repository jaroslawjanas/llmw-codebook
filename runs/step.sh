# How the experiments of this folder run their steps. common.sh sources this file; do not run it.
# The file is the same on both branches (master and bch).
# shellcheck shell=bash

DRY_RUN=${DRY_RUN:-0}       # 1: print the commands and run nothing
PREFLIGHT=${PREFLIGHT:-0}   # set at the end of this file, not by you

# stop_if_other WHAT RECORD LINE: stop if WHAT exists and was made by another command than LINE.
# RECORD is the file that holds the command WHAT was made by.
stop_if_other() {
    if [ ! -e "$1" ] || [ ! -f "$2" ] || [ "$(cat "$2")" = "$3" ]; then return 0; fi
    {
        echo "STOPPED: $1 was made with other settings, and nothing is overwritten."
        echo "  there: $(cat "$2")"
        echo "  now:   $3"
        echo "Choose another results folder (OUT=output/<name>), or remove that one first."
    } >&2
    exit 1
}

# step DIR COMMAND ...: run "COMMAND ... --output-dir DIR", once.
#
# When the command has ended well, DIR/.step holds it. A later call with the same
# command finds that file and skips the step, so an experiment that was stopped goes on
# where it was, and a run that several experiments use is made by whichever needs it
# first. If DIR holds the result of another command (other settings, a smaller trial),
# the experiment stops instead of using it. A step that failed or was stopped halfway
# has no such file and runs again.
#
# Two experiments may run at the same time: the second one waits for a step the first
# one is busy with. The lock is on the project's disk, not in DIR, which can be on a
# network disk; it ends with its process, so a stopped job leaves nothing behind.
step() {
    local dir="$1" line lock=0
    shift
    line="$(printf '%q ' "$@")"
    if [ "$DRY_RUN" = 1 ]; then
        echo "${line}--output-dir $dir"
        return 0
    fi
    if [ "$PREFLIGHT" = 1 ]; then
        stop_if_other "$dir" "$dir/.step" "$line"
        return 0
    fi
    if command -v flock > /dev/null; then
        lock=1
        mkdir -p .home/locks
        exec 9> ".home/locks/$(printf '%s' "$dir" | tr -c 'A-Za-z0-9._-' '_')"
        if ! flock -n 9; then
            echo "-- $dir: another job is making it, waiting"
            flock 9
        fi
    fi
    stop_if_other "$dir" "$dir/.step" "$line"
    if [ -f "$dir/.step" ]; then
        echo "== $dir: done before"
    else
        echo "== $dir  ($(date '+%F %T'))"
        echo "   $line"
        mkdir -p "$dir"
        # 9>&-: the command does not inherit the lock, or a process it leaves behind would keep it
        "$@" --output-dir "$dir" 9>&- || { echo "FAILED: $dir" >&2; exit 1; }
        printf '%s\n' "$line" > "$dir/.step"
    fi
    if [ "$lock" = 1 ]; then exec 9>&-; fi
}

# draw FILE COMMAND ...: a table or a figure from finished steps, "COMMAND ... --output FILE".
# It takes seconds and is made anew every time, but never over one that other settings made.
draw() {
    local file="$1" record line
    shift
    record="$(dirname "$file")/.$(basename "$file").step"
    line="$(printf '%q ' "$@")"
    if [ "$DRY_RUN" = 1 ]; then echo "${line}--output $file"; return 0; fi
    stop_if_other "$file" "$record" "$line"
    if [ "$PREFLIGHT" = 1 ]; then return 0; fi
    mkdir -p "$(dirname "$file")"
    "$@" --output "$file" || { echo "FAILED: $file" >&2; exit 1; }
    printf '%s\n' "$line" > "$record"
}

# show COMMAND ...: print something from finished steps
show() {
    if [ "$DRY_RUN" = 1 ]; then printf '%q ' "$@"; echo; return 0; fi
    if [ "$PREFLIGHT" = 1 ]; then return 0; fi
    "$@" || { echo "FAILED: $*" >&2; exit 1; }
}

# need_key WHAT ALTERNATIVE: stop when the key of the outside service is missing
need_key() {
    if [ "$DRY_RUN" = 1 ] || [ -n "${OPENROUTER_API_KEY:-}" ]; then return 0; fi
    echo "STOPPED: $1 needs OPENROUTER_API_KEY; put it into .env (see .env.template)${2:+, or $2}" >&2
    exit 1
}

# Before anything runs, the experiment is gone through once in a mode in which its steps only
# compare: a folder or a table made with other settings, an unknown name or a missing key stops
# it now and not after hours of generation.
if [ "$DRY_RUN" != 1 ] && [ "$PREFLIGHT" != 1 ]; then
    PREFLIGHT=1 bash "runs/$(basename "$0")" || exit 1
fi
