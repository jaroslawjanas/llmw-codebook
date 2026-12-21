# How the experiment templates run their steps. common.sh sources this file; do not run it.
# The file is the same on both branches (master and bch).
# shellcheck shell=bash

DRY_RUN=${DRY_RUN:-0}     # 1: print the commands and run nothing

# step DIR COMMAND ...: run "COMMAND ... --output-dir DIR", once.
#
# When the command has ended well, DIR/.step holds it. A later call with the same
# command finds that file and skips the step, so a template that was stopped goes on
# where it was, and a run that several experiments use is made by whichever needs it
# first. If DIR holds the result of another command (other settings, a smaller trial),
# the template stops instead of using it. A step that failed or was stopped halfway
# has no such file and runs again.
#
# Two templates may run at the same time: the second one waits for a step the first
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
    if command -v flock > /dev/null; then
        lock=1
        mkdir -p .home/locks
        exec 9> ".home/locks/$(printf '%s' "$dir" | tr -c 'A-Za-z0-9._-' '_')"
        if ! flock -n 9; then
            echo "-- $dir: another job is making it, waiting"
            flock 9
        fi
    fi
    if [ -f "$dir/.step" ]; then
        if [ "$(cat "$dir/.step")" != "$line" ]; then
            {
                echo "STOPPED: $dir was made by another command."
                echo "  there: $(cat "$dir/.step")"
                echo "  now:   $line"
                echo "Name another folder (OUT=...) or remove that one."
            } >&2
            exit 1
        fi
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

# draw COMMAND ...: a table or a figure from finished steps. Made anew every time (seconds).
draw() {
    if [ "$DRY_RUN" = 1 ]; then printf '%q ' "$@"; echo; return 0; fi
    "$@" || { echo "FAILED: $*" >&2; exit 1; }
}

# need_key WHAT [ALTERNATIVE]: stop at once, not after hours of generation, when the key of
# the outside service is missing.
need_key() {
    if [ "$DRY_RUN" = 1 ] || [ -n "${OPENROUTER_API_KEY:-}" ]; then return 0; fi
    echo "STOPPED: $1 needs OPENROUTER_API_KEY; put it into .env (see .env.template)${2:+, or $2}" >&2
    exit 1
}
