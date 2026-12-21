#!/usr/bin/env bash
# Run a command in the environment image, with the repository mounted at /work.
#
#   docker/run.sh --gpu N [options] -- <command ...>
#   docker/run.sh --gpu N --shell
#
# One job is one container: it starts, runs the command and is removed, which also
# frees the card. By default the job runs in the background and everything it
# prints goes to logs/<NAME>.log in the repository.
#
#   --gpu N      the card to use: 0, 1, ... Several cards: 0,1. "none" for work
#                that needs no card. Inside the container the chosen cards are the
#                only ones and are numbered from 0, so main.py's default
#                (--num-gpus 0: all of them) uses exactly the cards named here.
#   --name NAME  name of the job (default: job-<date and time>).
#                The container is called codebook-NAME.
#   --fg         stay attached and return the command's exit code (for checks, and
#                for running several jobs one after another from a script)
#   --shell      open an interactive shell instead of running a command
#   --tag TAG    which build of the image to use (default: latest)
#   --cache DIR  folder on this machine that holds downloaded models, datasets and
#                the codebooks (default: $LLMWC_CACHE if it is set, otherwise the
#                "cache" line of docker/local.conf, otherwise cache/ in the
#                repository). Inside the container it is always /work/cache.
#   --output DIR folder on this machine that receives the results (default:
#                $LLMWC_OUTPUT if it is set, otherwise the "output" line of
#                docker/local.conf, otherwise output/ in the repository).
#                Inside the container it is always /work/output.
#   --dry-run    print the docker command and run nothing
#
# Keys for the services some scripts call are read from .env in the repository, if
# that file exists (see .env.template).
#
# Examples
#   docker/run.sh --gpu 0 --shell
#   docker/run.sh --gpu 0 --fg -- bash docker/check.sh
#   docker/run.sh --gpu 0,1 --name demo --cache /mnt/big/cache -- python main.py --n-prompts 10
#   docker logs -f codebook-demo        # watch it
#   docker stop codebook-demo           # abort it; the cards are free again
#
# Works on the Linux server and, on Windows, from Git Bash or WSL with Docker
# Desktop running.

set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# The image is the same on both branches of this repository (master and bch hold
# the same environment.yml). What differs, because each branch is its own folder
# with its own results: the prefix of container names, and the variables that give
# --cache and --output their defaults.
IMAGE="llmw-codebook"
PREFIX="codebook"
CACHE_VAR="LLMWC_CACHE"
OUTPUT_VAR="LLMWC_OUTPUT"

usage() { sed -n '2,42p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
die() { echo "$*" >&2; exit 2; }

[ $# -ge 1 ] || { usage >&2; exit 2; }

gpu=""; name=""; mode="bg"; tag="latest"; dry=0; cache="${!CACHE_VAR:-}"; output="${!OUTPUT_VAR:-}"
while [ $# -gt 0 ]; do
    case "$1" in
        --gpu)     [ $# -ge 2 ] || die "--gpu needs a value"; gpu="$2"; shift 2 ;;
        --name)    [ $# -ge 2 ] || die "--name needs a value"; name="$2"; shift 2 ;;
        --tag)     [ $# -ge 2 ] || die "--tag needs a value"; tag="$2"; shift 2 ;;
        --cache)   [ $# -ge 2 ] || die "--cache needs a value"; cache="$2"; shift 2 ;;
        --output)  [ $# -ge 2 ] || die "--output needs a value"; output="$2"; shift 2 ;;
        --fg)      mode="fg"; shift ;;
        --shell)   mode="shell"; shift ;;
        --dry-run) dry=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --)        shift; break ;;
        *)         die "unknown option '$1' (the command goes after --)" ;;
    esac
done

# This machine's own settings (docker/local.conf, not tracked; see
# docker/local.conf.template): where the cache and the results are when neither
# the option nor the variable says so.
LOCAL_CONF="$REPO/docker/local.conf"
conf_value() {    # conf_value KEY: the value of the line "KEY = value", or nothing
    [ -f "$LOCAL_CONF" ] || return 0
    sed -n "s/^[[:space:]]*$1[[:space:]]*=[[:space:]]*//p" "$LOCAL_CONF" | tail -n 1 | tr -d '\r' | sed 's/[[:space:]]*$//'
}
[ -n "$cache" ] || cache="$(conf_value cache)"
[ -n "$output" ] || output="$(conf_value output)"

if [ -z "$gpu" ]; then
    die "say which card: --gpu 0, --gpu 1, --gpu 0,1 or --gpu none"
fi
if [ "$gpu" != "none" ] && ! [[ "$gpu" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    die "--gpu takes card numbers separated by commas (0, 1 or 0,1), or none (got '$gpu')"
fi
if [ "$mode" != "shell" ] && [ $# -eq 0 ]; then
    die "no command given (put it after --, or use --shell)"
fi
[ -n "$name" ] || name="job-$(date +%m%d-%H%M%S)"
case "$name" in *[!A-Za-z0-9_.-]*) die "--name may contain letters, digits, '_', '.' and '-' only" ;; esac

container="$PREFIX-$name"
image="$IMAGE:$tag"

# Windows (Git Bash): Docker wants the folder as D:/..., and Git Bash must be told
# not to rewrite the paths meant for the inside of the container (/work) into
# Windows paths. On Linux and in WSL a path is passed on as it is.
host_path() { printf '%s' "$1"; }
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
        export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
        host_path() { cygpath -m "$1"; }
        ;;
esac

# The image's names and id go into the container as LLMWC_IMAGE, so that a run can
# record which environment made its results.
if [ "$dry" -eq 1 ]; then
    image_desc="$image"
else
    docker image inspect "$image" >/dev/null 2>&1 \
        || { echo "image $image not found; build it with: docker/build.sh" >&2; exit 1; }
    image_desc="$(docker image inspect --format '{{join .RepoTags " "}} {{.Id}}' "$image")"
    mkdir -p "$REPO/.home" "$REPO/logs"
fi

# --user: files are created as us, not as root.
# HOME:   our user has no home inside the image; whatever a library writes to the
#         home folder (Triton's compiled kernels, for one) lands in .home/ in the
#         repository and stays.
# PYTHONPATH: "import src" works from any folder inside the container.
# PYTHONHASHSEED: Python orders a set of strings by hashes that it draws anew in
#         every process. Fixed, so that nothing can depend on that order from one
#         run to the next.
# HF_HOME: what a Hugging Face library downloads without being told where (a judge
#         model, a processor's files) goes into the cache folder as well, not into
#         the home folder.
# --shm-size: Docker's default shared memory is too small for PyTorch's worker processes.
# --init: the container stops cleanly and leaves no dead worker processes.
args=(--rm --init --name "$container"
      --user "$(id -u):$(id -g)"
      -e HOME=/work/.home -e USER="$(id -un)"
      -e PYTHONPATH=/work
      -e PYTHONHASHSEED=0
      -e HF_HOME=/work/cache/huggingface
      -e LLMWC_IMAGE="$image_desc"
      --shm-size 8g
      -v "$(host_path "$REPO")":/work -w /work)

# Keys (.env, see .env.template): Docker reads the file and sets the variables in
# the container, so a key never appears on a command line.
if [ -f "$REPO/.env" ]; then
    args+=(--env-file "$(host_path "$REPO/.env")")
fi

# A cache folder outside the repository (a larger disk, for instance) is mounted
# over /work/cache, so the code finds its downloads in the same place either way.
if [ -n "$cache" ]; then
    if [ "$dry" -eq 0 ]; then
        mkdir -p "$cache"
        cache="$(cd "$cache" && pwd)"
    fi
    if [ "$cache" != "$REPO/cache" ]; then
        args+=(-v "$(host_path "$cache")":/work/cache)
    fi
fi

# The same for the results: a folder outside the repository is mounted over /work/output.
if [ -n "$output" ]; then
    if [ "$dry" -eq 0 ]; then
        mkdir -p "$output"
        output="$(cd "$output" && pwd)"
    fi
    if [ "$output" != "$REPO/output" ]; then
        args+=(-v "$(host_path "$output")":/work/output)
    fi
fi

if [ "$gpu" != "none" ]; then
    args+=(--gpus "\"device=$gpu\"")
fi

case "$mode" in
    shell) cmd=(docker run -it "${args[@]}" "$image" bash) ;;
    fg)    cmd=(docker run "${args[@]}" "$image" "$@") ;;
    bg)    log="logs/$name.log"
           # the command's output goes to the log file and to "docker logs";
           # the container ends with the command's own exit code
           cmd=(docker run -d "${args[@]}" "$image"
                bash -c '"$@" 2>&1 | tee -a "$0"; exit "${PIPESTATUS[0]}"' "/work/$log" "$@") ;;
esac

if [ "$dry" -eq 1 ]; then
    printf '%q ' "${cmd[@]}"; echo
    exit 0
fi

if [ "$mode" = "bg" ]; then
    "${cmd[@]}" >/dev/null
    echo "started $container (card $gpu)"
    echo "  log:    $REPO/$log"
    echo "  watch:  docker logs -f $container"
    echo "  stop:   docker stop $container"
else
    exec "${cmd[@]}"
fi
