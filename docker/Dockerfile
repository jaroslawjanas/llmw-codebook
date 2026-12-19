# syntax=docker/dockerfile:1
#
# The environment of this project.
#
# The image holds the environment only: environment.yml, installed under the
# versions of docker/pip-lock.txt (Python 3.14, torch 2.14.1 built for CUDA 12.6,
# transformers, the search backends), and the NLTK data of the word attacks. Code,
# model weights, datasets, codebooks and results are not in the image;
# docker/run.sh mounts the repository at /work.
#
# Fixed, so that a rebuild gives the same environment: the base image (by its
# digest), micromamba, Python, every Python package (docker/pip-lock.txt) and the
# NLTK data (by checksum). Not fixed: the Ubuntu packages installed below and the
# libraries conda installs beside Python.
#
# The machine needs an NVIDIA driver of version 560.28 or newer (CUDA 12.6).
# Build with:  docker/build.sh

# The tag 12.6.3-base-ubuntu22.04 as it was on 2026-12-16. To take a newer build of
# that tag, put in the digest that "docker buildx imagetools inspect <tag>" prints.
FROM nvidia/cuda:12.6.3-base-ubuntu22.04@sha256:a10f328daee4e6797838a34d5eab69618b907f6313f5e6370dc6ea0105ae9628

ENV DEBIAN_FRONTEND=noninteractive
# bzip2: to unpack micromamba.
# gcc, libc6-dev: needed at run time, not only to install. Triton (the Levenshtein
# search on the card) compiles a small helper the first time it is used.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl bzip2 gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

# micromamba: a single-file conda. It reads environment.yml the way conda does,
# so the file used outside Docker is the file this image uses.
RUN curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/2.10.0 \
    | tar -xj -C /usr/local/bin --strip-components=1 bin/micromamba
ENV MAMBA_ROOT_PREFIX=/opt/mamba \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# The file names the environment "llmw-codebook", so it lands in /opt/mamba/envs/llmw-codebook.
#
# environment.yml gives exact versions for the packages it names. The packages those
# pull in are fixed by docker/pip-lock.txt: pip installs under it (PIP_CONSTRAINT),
# and the build stops unless what got installed is that list and nothing else. With
# an empty lock (docker/build.sh --relock) pip chooses freely and nothing is compared.
# pip-freeze.txt records every installed version.
COPY environment.yml /tmp/environment.yml
COPY docker/pip-lock.txt /tmp/pip-lock.txt
RUN PIP_CONSTRAINT=/tmp/pip-lock.txt micromamba create --yes --file /tmp/environment.yml \
 && micromamba clean --all --yes \
 && /opt/mamba/envs/llmw-codebook/bin/pip freeze > /opt/mamba/envs/llmw-codebook/pip-freeze.txt \
 && grep -vE '^(#|$)' /tmp/pip-lock.txt | LC_ALL=C sort > /tmp/lock.sorted \
 && LC_ALL=C sort /opt/mamba/envs/llmw-codebook/pip-freeze.txt > /tmp/freeze.sorted \
 && if [ -s /tmp/lock.sorted ] && ! diff /tmp/lock.sorted /tmp/freeze.sorted; then \
        echo "The installed packages are not the ones of docker/pip-lock.txt (lines with < are in the lock, lines with > were installed)." >&2; \
        exit 1; \
    fi \
 && rm -f /tmp/lock.sorted /tmp/freeze.sorted
ENV PATH=/opt/mamba/envs/llmw-codebook/bin:$PATH

# NLTK data for the word attacks of scripts/attack_robustness.py: the tagger and
# WordNet for synonyms, the word list for insertions. They are fixed files: each is
# taken from one commit of the NLTK data repository and must have the checksum given
# here, so an attack does not depend on what a download returns on the day it runs.
# NLTK finds them through NLTK_DATA. WordNet stays zipped, as NLTK's own downloader
# leaves it.
ENV NLTK_DATA=/opt/nltk_data
RUN base=https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages \
 && mkdir -p /opt/nltk_data/corpora /opt/nltk_data/taggers && cd /opt/nltk_data \
 && curl -fsSL -o corpora/wordnet.zip "$base/corpora/wordnet.zip" \
 && curl -fsSL -o corpora/words.zip "$base/corpora/words.zip" \
 && curl -fsSL -o taggers/averaged_perceptron_tagger_eng.zip "$base/taggers/averaged_perceptron_tagger_eng.zip" \
 && printf '%s  %s\n' \
        cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59 corpora/wordnet.zip \
        54ed02917d6771dcc3e8141218960d020947f7f2ccfd9ac9b320979349746015 corpora/words.zip \
        6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b taggers/averaged_perceptron_tagger_eng.zip \
    | sha256sum -c - \
 && python -c "import zipfile; zipfile.ZipFile('corpora/words.zip').extractall('corpora'); zipfile.ZipFile('taggers/averaged_perceptron_tagger_eng.zip').extractall('taggers')" \
 && python -c "import nltk; from nltk.corpus import wordnet, words; print('NLTK data:', len(words.words()), 'words |', len(wordnet.synsets('test')), 'synsets of test |', nltk.pos_tag(['a', 'test']))"

# Every package the code imports must load. The card itself is exercised by
# docker/check.sh, because a build cannot see a card.
RUN python -c "import torch, transformers, tokenizers, accelerate, datasets, numpy, scipy, pandas; \
import numba, faiss, galois, triton, rapidfuzz, nltk, openai, matplotlib, seaborn, sentencepiece; \
print('torch', torch.__version__, '| transformers', transformers.__version__, '| triton', triton.__version__, \
'| numba', numba.__version__, '| galois', galois.__version__, '| faiss', faiss.__version__)"

WORKDIR /work
