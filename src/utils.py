import json
import os
import sys
import random
from typing import Dict, List, Optional, Tuple
from datasets import load_dataset
import src.paths as paths


# A dataset given as one data file is read with the builder of its format.
DATA_FILE_BUILDERS = {".jsonl": "json", ".json": "json", ".parquet": "parquet", ".csv": "csv"}

# The token file sits in the repository root, wherever a script is started from.
HF_TOKEN_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".hftoken")


def load_hf_token():
    """The Hugging Face access token from .hftoken in the repository root, or None.

    The token is the first word of the first line that is neither empty nor starts
    with "#". The untouched template (hf_xxx...) counts as no token. Public models
    need no token; gated ones (the Llama models) need the token of an account that
    accepted their licence.
    """
    if not os.path.exists(HF_TOKEN_FILE):
        return None
    with open(HF_TOKEN_FILE, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                token = line.split()[0]
                return None if set(token.removeprefix("hf_")) <= {"x"} else token
    return None

def distinct_texts(texts: List[str]) -> List[str]:
    """
    The texts without repeats, each at its first place. HC3 has some questions several times. A repeat
    would count one prompt twice, and with greedy decoding and no watermark it gives the very same text.
    A dataset without repeats keeps its order, and so its shuffled order.
    """
    distinct = list(dict.fromkeys(texts))
    if len(distinct) < len(texts):
        print(f"Left out {len(texts) - len(distinct)} repeated prompts: {len(distinct)} different ones remain")
    return distinct


def get_shuffled_essays(
    dataset_name: str,
    dataset_subset: str,
    dataset_split: str,
    dataset_column: str,
    seed: int,
    n_prompts: Optional[int] = None,
    info: Optional[dict] = None,
) -> List[str]:
    """
    Get a shuffled list of prompts from a specified Hugging Face dataset, subset, split, and column.

    The dataset can also be one data file (.jsonl, .json, .parquet or .csv), on the Hub
    or on disk, for datasets that are published as plain files beside a loading script
    (the datasets library no longer runs such scripts). A Hub file is named as
    hf://datasets/<repository>@<commit>/<file>; with the commit in the name, the same
    rows are read every time. The subset is not used then ("default" by convention).

    Args:
        dataset_name: The name of the Hugging Face dataset (e.g., "ChristophSchuhmann/essays-with-instructions"),
                      or a data file.
        dataset_subset: The name of the dataset subset (e.g., "default").
        dataset_split: The name of the dataset split (e.g., "train", "validation", "test").
        dataset_column: The name of the column in the dataset to extract prompts from (e.g., "text" or "instructions").
        seed: Random seed for reproducibility.
        n_prompts: Number of prompts to return. Repeated prompts are left out first.
        info: If given, a dict that receives "revision": the Hub commit of the dataset
              that was loaded, or None when it cannot be told (a data file, for one).

    Returns:
        List of prompt texts (shuffled deterministically based on seed).
    """
    # Set random seed for reproducible shuffling
    random.seed(seed)
    
    # Get HuggingFace token if available
    token = load_hf_token()
    
    # Configure dataset loading options
    dataset_kwargs = {
        "cache_dir": paths.DATASETS_CACHE_DIR  # Use datasets subdirectory
    }
    if token:
        dataset_kwargs["token"] = token
    
    # Load the dataset
    builder = DATA_FILE_BUILDERS.get(os.path.splitext(dataset_name)[1].lower())
    try:
        if builder:
            dataset = load_dataset(builder, data_files={dataset_split: dataset_name}, **dataset_kwargs)
        else:
            dataset = load_dataset(dataset_name, dataset_subset, **dataset_kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load dataset '{dataset_name}' with subset '{dataset_subset}': {e}")
    
    if dataset_split not in dataset:
        raise ValueError(f"Dataset '{dataset_name}' with subset '{dataset_subset}' does not have a '{dataset_split}' split. "
                         f"Available splits: {list(dataset.keys())}")
        
    total_prompts_in_dataset = len(dataset[dataset_split])
    if info is not None:
        from src import provenance
        info["revision"] = None if builder else provenance.dataset_revision(dataset[dataset_split])

    all_texts = []
    for idx in range(total_prompts_in_dataset):
        prompt_data = dataset[dataset_split][idx]
        try:
            prompt_text = prompt_data[dataset_column]
        except KeyError:
            raise ValueError(f"Column '{dataset_column}' not found in dataset entry at index {idx} of split '{dataset_split}'. "
                             f"Available columns: {list(prompt_data.keys())}")
        if not prompt_text:
            raise ValueError(f"No text found in dataset entry at index {idx} for column '{dataset_column}' in split '{dataset_split}'.")
        all_texts.append(prompt_text)

    return get_shuffled_texts(distinct_texts(all_texts), seed, n_prompts)


class ResultsInPromptOrder:
    """
    The generation workers' results, handed on in the order of their prompts.

    A worker sends one result per prompt as it finishes it, and None when it is done.
    With several workers the order of arrival changes from run to run. The analysis
    scripts use a text's position in generations.csv (their seeded choices are drawn
    row by row), so a run must write its texts in the same order every time. Iterating
    over this object gives (result, seconds waited) by rising prompt index: a result
    that arrives before its turn is held until the ones before it have arrived.

    If a worker ends without a result for some prompt, the results held back are still
    handed on, in order, once every worker is done.

    get:          a function that returns the next result or None (queue.get)
    num_workers:  how many None values end the stream
    first_index:  the prompt index to start from
    """

    def __init__(self, get, num_workers: int, first_index: int = 0):
        self._get = get
        self._num_workers = num_workers
        self._next = first_index
        self.arrived_early = 0      # results that had to wait for an earlier prompt

    def __iter__(self):
        import time

        held = {}
        finished = 0
        waited = 0.0
        while finished < self._num_workers:
            start = time.time()
            item = self._get()
            waited += time.time() - start
            if item is None:
                finished += 1
                continue
            if item["prompt_idx"] != self._next:
                self.arrived_early += 1
            held[item["prompt_idx"]] = item
            while self._next in held:
                yield held.pop(self._next), waited
                waited = 0.0
                self._next += 1
        for index in sorted(held):
            yield held.pop(index), waited
            waited = 0.0


def get_shuffled_texts(
    texts: List[str],
    seed: int,
    n_texts: Optional[int] = None
) -> List[str]:
    """
    Deterministically shuffle a list of texts and return a subset.

    Args:
        texts: Pre-loaded list of text strings.
        seed: Random seed for reproducible shuffling.
        n_texts: Number of texts to return. If None, returns all.

    Returns:
        Shuffled subset of texts.

    Raises:
        ValueError: If n_texts exceeds len(texts).
    """
    random.seed(seed)

    total = len(texts)
    if n_texts is None:
        n_texts = total
    elif n_texts > total:
        raise ValueError(f"Requested {n_texts} texts but only {total} are available.")

    indices = list(range(total))
    random.shuffle(indices)
    selected = indices[:n_texts]

    return [texts[i] for i in selected]


def load_local_texts(path: str) -> List[str]:
    """
    Load prompts from a local JSON or TXT file.

    Args:
        path: File path. Must end in .json or .txt.

    Returns:
        List of prompt strings.

    Raises:
        ValueError: If file extension is unsupported, JSON is not a list, or file is empty.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError(
                f"JSON file '{path}' must contain a top-level array (list of strings). "
                f"Got {type(data).__name__}."
            )

        texts = [str(item) for item in data]

        if not texts:
            raise ValueError(f"JSON file '{path}' is an empty array.")

        return texts

    elif ext == ".txt":
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        texts = []
        for line in lines:
            stripped = line.rstrip("\n")
            if stripped.strip():
                texts.append(stripped)

        if not texts:
            raise ValueError(f"TXT file '{path}' contains no non-empty lines.")

        return texts

    else:
        raise ValueError(
            f"Unsupported file extension '{ext}' for '{path}'. "
            f"Only .json and .txt are supported."
        )