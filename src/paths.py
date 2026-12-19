# ALWAYS IMPORT with "import paths" !
# and access with "paths.CACHE_DIR" etc
# This is to make sure that set_cache_dir() is effective

import os

# Default values
CACHE_DIR = "./cache"
MODELS_CACHE_DIR = os.path.join(CACHE_DIR, "models")
DATASETS_CACHE_DIR = os.path.join(CACHE_DIR, "datasets")
CODEBOOKS_CACHE_DIR = os.path.join(CACHE_DIR, "codebooks")
SCRIPTS_CACHE_DIR = os.path.join(CACHE_DIR, "scripts")
NLTK_CACHE_DIR = os.path.join(CACHE_DIR, "nltk")
OUTPUT_DIR = "./output"

def set_cache_dir(base_dir):
    global CACHE_DIR, MODELS_CACHE_DIR, DATASETS_CACHE_DIR, CODEBOOKS_CACHE_DIR, SCRIPTS_CACHE_DIR, NLTK_CACHE_DIR
    CACHE_DIR = base_dir
    MODELS_CACHE_DIR = os.path.join(CACHE_DIR, "models")
    DATASETS_CACHE_DIR = os.path.join(CACHE_DIR, "datasets")
    CODEBOOKS_CACHE_DIR = os.path.join(CACHE_DIR, "codebooks")
    SCRIPTS_CACHE_DIR = os.path.join(CACHE_DIR, "scripts")
    NLTK_CACHE_DIR = os.path.join(CACHE_DIR, "nltk")

def run_dir(explicit, default_name, parent=None):
    """The folder a run writes its results to. It is created if it is missing.

    explicit:     the value of --output-dir, or None. When given, it is the folder
                  itself, so a later step can be told where the results are.
    default_name: the folder's name otherwise. It carries a timestamp, so every
                  run gets a folder of its own.
    parent:       where default_name is created (default: OUTPUT_DIR).
    """
    if explicit:
        folder = str(explicit)
    else:
        folder = os.path.join(OUTPUT_DIR if parent is None else str(parent), default_name)
    os.makedirs(folder, exist_ok=True)
    # Every results folder gets a provenance.json: the command, the environment and a
    # fingerprint of the code. It must never stop a run.
    try:
        from src import provenance
        provenance.write(folder)
    except Exception:
        pass
    return folder

def ensure_directories():
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
    os.makedirs(DATASETS_CACHE_DIR, exist_ok=True)
    os.makedirs(CODEBOOKS_CACHE_DIR, exist_ok=True)
    os.makedirs(SCRIPTS_CACHE_DIR, exist_ok=True)
    os.makedirs(NLTK_CACHE_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
