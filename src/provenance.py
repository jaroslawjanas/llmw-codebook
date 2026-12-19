"""
What made a result: the code, the environment, the command, the model and dataset revisions.

A results folder records these so that a result can later be tied to what produced
it. Nothing in this module may stop a run: every function returns None, or leaves a
field out, when it cannot find what it looks for.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# What the code fingerprint covers: everything that computes a result.
CODE = ("main.py", "src", "scripts")

_REVISION = re.compile(r"[\\/]snapshots[\\/]([0-9a-f]{40})(?:[\\/]|$)")
_CREDENTIAL = re.compile(r"^(--?[A-Za-z0-9_-]*(?:api[-_]?key|token|password)[A-Za-z0-9_-]*)(=.*)?$", re.IGNORECASE)


def code_fingerprint() -> str | None:
    """One sha256 over every .py file of main.py, src/ and scripts/: its path and its contents.

    The same source tree gives the same value on any machine: paths are written with
    "/", and line endings are read as LF whatever the checkout uses.
    """
    try:
        files = []
        for entry in CODE:
            path = os.path.join(REPO, entry)
            if os.path.isfile(path):
                files.append(entry)
                continue
            for root, dirs, names in os.walk(path):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                for name in names:
                    if name.endswith(".py"):
                        files.append(os.path.relpath(os.path.join(root, name), REPO).replace(os.sep, "/"))
        digest = hashlib.sha256()
        for rel in sorted(files):
            with open(os.path.join(REPO, rel), "rb") as f:
                data = f.read().replace(b"\r\n", b"\n")
            digest.update(f"{rel}\0{len(data)}\0".encode("utf-8"))
            digest.update(data)
        return digest.hexdigest()
    except Exception:
        return None


def file_sha256(path) -> str | None:
    """sha256 of a file's contents (for a prompt file given on the command line)."""
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    except Exception:
        return None


def package_versions() -> dict:
    """Python and the packages a result depends on most, as installed."""
    from importlib.metadata import PackageNotFoundError, version
    versions = {"python": platform.python_version()}
    for name in ("torch", "transformers", "tokenizers", "datasets", "numpy", "pandas"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass
    return versions


def model_revision(tokenizer, model_name: str, cache_dir: str) -> str | None:
    """The Hub commit of the model that was loaded, or None (a local folder, or not found).

    It is read from the path of the tokenizer's own files (.../snapshots/<commit>/...),
    and failing that from the cache's record of what "main" pointed to.
    """
    try:
        candidates = [str(getattr(tokenizer, "vocab_file", "") or "")]
        candidates += [str(value) for value in getattr(tokenizer, "init_kwargs", {}).values() if isinstance(value, str)]
        for text in candidates:
            match = _REVISION.search(text)
            if match:
                return match.group(1)
        ref = os.path.join(cache_dir, "models--" + model_name.replace("/", "--"), "refs", "main")
        with open(ref, encoding="utf-8") as f:
            value = f.read().strip()
        return value if re.fullmatch(r"[0-9a-f]{40}", value) else None
    except Exception:
        return None


def dataset_revision(split) -> str | None:
    """The Hub commit of a loaded dataset split, or None.

    The datasets library keeps a prepared Hub dataset under .../<version>/<commit>/, so
    the commit is the name of the folder that holds the split's files.
    """
    try:
        folder = os.path.basename(os.path.dirname(split.cache_files[0]["filename"]))
        return folder if re.fullmatch(r"[0-9a-f]{40}", folder) else None
    except Exception:
        return None


def command() -> list[str]:
    """The command line, with the value of an API key, token or password option left out."""
    shown, hide_next = [], False
    for arg in sys.argv:
        if hide_next:
            shown.append("***")
            hide_next = False
            continue
        match = _CREDENTIAL.match(arg)
        if match:
            shown.append(match.group(1) + ("=***" if match.group(2) else ""))
            hide_next = match.group(2) is None
        else:
            shown.append(arg)
    return shown


def record() -> dict:
    """The environment and the code, as they are now."""
    return {
        # the image's names and id when started through docker/run.sh, None otherwise
        "image": os.environ.get("LLMWC_IMAGE"),
        "versions": package_versions(),
        "code": code_fingerprint(),
    }


def write(folder) -> None:
    """Write provenance.json into a results folder: the command, the time, the environment, the code."""
    try:
        data = {"command": command(), "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        data.update(record())
        with open(os.path.join(str(folder), "provenance.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    except Exception:
        pass
