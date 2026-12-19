#!/usr/bin/env bash
# Build the environment image.
#
#   docker/build.sh [--dry-run] [--skip-driver-check] [--relock]
#
# The image gets two names: llmw-codebook:<today's date> and llmw-codebook:latest.
# It holds a Python environment and nothing else, so rebuild only when
# environment.yml changes. A code change never needs a rebuild.
#
# Every Python package of the image has the version docker/pip-lock.txt gives it,
# so a rebuild on another day or machine gives the same environment. The build
# stops if what was installed is not that list.
#
# --dry-run            print the commands and run nothing
# --skip-driver-check  build even if this machine's NVIDIA driver looks too old
# --relock             after a change to environment.yml: let pip choose the
#                      versions that file leaves open, then write every installed
#                      version to docker/pip-lock.txt. Check the new image
#                      (docker/check.sh) and commit the lock.
#
# A real build also writes everything it prints to logs/build-<date>-<time>.log.
# Works on the Linux server and, on Windows, from Git Bash or WSL with Docker
# Desktop running.

set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

IMAGE="llmw-codebook"
# the oldest NVIDIA driver that runs CUDA 12.6, which the image is built for
DRIVER_MAJOR=560
DRIVER_MINOR=28

LOCK=docker/pip-lock.txt

# the comment block at the top of this file
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; }

dry=0
skip_driver=0
relock=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry=1 ;;
        --skip-driver-check) skip_driver=1 ;;
        --relock) relock=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; usage >&2; exit 2 ;;
    esac
done

# Everything a real build prints also goes to logs/build-<date>-<time>.log: the script
# starts itself once more with its output piped through tee, and returns that run's
# exit code.
if [ "$dry" -eq 0 ] && [ -z "${LLMWC_BUILD_LOGGING:-}" ]; then
    mkdir -p logs
    log="logs/build-$(date +%Y%m%d-%H%M%S).log"
    echo "log: $REPO/$log"
    LLMWC_BUILD_LOGGING=1 bash "${BASH_SOURCE[0]}" "$@" 2>&1 | tee "$log"
    exit "${PIPESTATUS[0]}"
fi

run() {
    printf '+'; printf ' %q' "$@"; echo
    [ "$dry" -eq 1 ] || "$@"
}

# driver_ok MAJOR MINOR: is this machine's NVIDIA driver at least MAJOR.MINOR?
driver_ok() {
    local want_major="$1" want_minor="$2" drv major minor
    command -v nvidia-smi >/dev/null 2>&1 || { echo "  (nvidia-smi not found here; driver not checked)"; return 0; }
    drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' \r')"
    major="${drv%%.*}"
    minor="${drv#*.}"; minor="${minor%%.*}"
    case "$major$minor" in ''|*[!0-9]*) echo "  (could not read the driver version '$drv'; not checked)"; return 0 ;; esac
    echo "  NVIDIA driver on this machine: $drv (the image needs $want_major.$want_minor or newer)"
    [ "$major" -gt "$want_major" ] || { [ "$major" -eq "$want_major" ] && [ "$minor" -ge "$want_minor" ]; }
}

echo "=== $IMAGE"
if [ "$skip_driver" -eq 0 ] && ! driver_ok "$DRIVER_MAJOR" "$DRIVER_MINOR"; then
    echo "The driver is older than the image needs, so the image would not reach the card." >&2
    echo "Stop here and settle which versions to use; --skip-driver-check builds anyway." >&2
    exit 1
fi

# the build that "latest" names now, to tidy it up if this build replaces it
previous=""
if [ "$dry" -eq 0 ]; then
    previous="$(docker image inspect --format '{{.Id}}' "$IMAGE:latest" 2>/dev/null || true)"
fi

tag="$(date +%Y-%m-%d)"
if [ "$relock" -eq 1 ]; then
    echo "Relock: pip chooses the versions environment.yml leaves open; $LOCK is then rewritten."
    if [ "$dry" -eq 0 ]; then
        # The lock's comment lines alone are an empty lock, which constrains nothing.
        # The old lock is kept aside and put back if the build fails.
        cp "$LOCK" "$LOCK.before-relock"
        grep '^#' "$LOCK.before-relock" > "$LOCK" || true
    fi
fi
if ! run docker build --file docker/Dockerfile --tag "$IMAGE:$tag" --tag "$IMAGE:latest" .; then
    if [ "$relock" -eq 1 ] && [ "$dry" -eq 0 ]; then
        mv -f "$LOCK.before-relock" "$LOCK"
        echo "The build failed; $LOCK is as it was." >&2
    fi
    exit 1
fi
if [ "$relock" -eq 1 ]; then
    echo "+ docker run --rm $IMAGE:$tag cat /opt/mamba/envs/llmw-codebook/pip-freeze.txt >> $LOCK"
    if [ "$dry" -eq 0 ]; then
        # (the two variables keep Git Bash on Windows from rewriting the path inside the image)
        MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' \
            docker run --rm "$IMAGE:$tag" cat /opt/mamba/envs/llmw-codebook/pip-freeze.txt >> "$LOCK"
        rm -f "$LOCK.before-relock"
        echo "$LOCK now lists $(grep -cvE '^(#|$)' "$LOCK") packages: the ones in this image."
        echo "  Check the image, then commit the lock. A later build installs exactly these versions."
    fi
fi

# A rebuild with nothing changed gives the same image and adds nothing. A changed
# build makes a new image; the old one stays on disk until someone removes it.
if [ "$dry" -eq 0 ] && [ -n "$previous" ]; then
    current="$(docker image inspect --format '{{.Id}}' "$IMAGE:latest" 2>/dev/null || true)"
    if [ "$current" != "$previous" ]; then
        names="$(docker image inspect --format '{{join .RepoTags " "}}' "$previous" 2>/dev/null || true)"
        if ! docker image inspect "$previous" >/dev/null 2>&1; then
            # Docker dropped the old build itself when its last name moved to the new one
            echo "The previous build of $IMAGE was replaced and is gone; nothing to tidy up."
        elif [ -z "$names" ]; then
            # no name points to the old build any more: nothing can refer to it, remove it
            echo "Removing the previous build of $IMAGE, which this build replaced."
            docker image rm "$previous" >/dev/null \
                || echo "  (could not remove it; a container may still be using it: docker image rm $previous)"
        else
            echo "The previous build of $IMAGE is still on disk as: $names"
            echo "  Runs made with it recorded that name. When they no longer matter: docker image rm $names"
        fi
    fi
fi

echo
if [ "$dry" -eq 0 ]; then
    docker image ls --filter "reference=$IMAGE"
    echo
    echo "Next: check the image on a card"
    echo "  docker/run.sh --gpu 0 --fg -- bash docker/check.sh"
fi
