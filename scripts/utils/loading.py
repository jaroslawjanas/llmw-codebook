"""Data loading utilities for experiment results."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


# The bit strings in generations.csv are read as text on purpose. Left to guess, pandas 3
# takes a column of long digit strings for integers and drops their leading zeros, which
# shortens every codeword that starts with a 0. (pandas 2 keeps them as text either way.)
BIT_STRING_COLUMNS = {"codeword": str, "decoded_codeword": str}


def _get_default_output_dir() -> Path:
    """Get the default output directory relative to project root."""
    return Path(__file__).parent.parent.parent / "output"


def discover_experiments(output_dir: Path | str = None, runs: list[Path | str] | None = None) -> pd.DataFrame:
    """
    Scan output directory and return metadata about all experiments.

    Reads config.json from each experiment to get authoritative metadata.

    Args:
        output_dir: Path to output directory. Defaults to project output/.
        runs: Read exactly these run folders instead of scanning output_dir. A folder
            that is not a run is then an error, not skipped.

    Returns:
        DataFrame with columns:
          - model: str (e.g., 'meta-llama/Llama-3.2-3B')
          - dataset: str (e.g., 'Hello-SimpleAI/HC3')
          - n: int (watermark bits)
          - u: int (codeword length)
          - distance: str ('hamming' or 'levenshtein')
          - codeword_generation: str ('rng', 'bch', or 'linear')
          - timestamp: str (e.g., '20260201_002241')
          - bias: float (0 for a run without a watermark, whose texts are negatives)
          - secret_key: str
          - device: str ('cuda' or 'cpu': green lists differ between the two)
          - temperature, top_p: float (decoding settings)
          - path: Path (full path to experiment directory)
    """
    if output_dir is None:
        output_dir = _get_default_output_dir()
    else:
        output_dir = Path(output_dir)

    experiments = []

    for exp_dir in [Path(run) for run in runs] if runs else output_dir.iterdir():
        if not exp_dir.is_dir() and not runs:
            continue

        config_path = exp_dir / "config.json"
        generations_path = exp_dir / "generations.csv"

        # Skip directories missing required files
        if not config_path.exists() or not generations_path.exists():
            if runs:
                raise FileNotFoundError(f"{exp_dir} is not a finished run: config.json or generations.csv is missing")
            continue

        try:
            with open(config_path, "r") as f:
                config = json.load(f)

            experiments.append({
                "model": config["model"]["name"],
                "dataset": config["dataset"]["name"],
                "n": config["watermark"]["n"],
                "u": config["watermark"]["u"],
                "distance": config["watermark"].get("distance", "hamming").replace("-triton", ""),
                "codeword_generation": config["watermark"].get("codeword_generation", "rng"),
                "timestamp": config["experiment"]["timestamp"],
                "bias": float(config["watermark"].get("bias", 6.0)),
                "secret_key": str(config["watermark"].get("secret_key", "")),
                "device": str(config["experiment"].get("device", "cuda")).split(":")[0],
                "temperature": float(config.get("generation", {}).get("temperature", 0.0) or 0.0),
                "top_p": float(config.get("generation", {}).get("top_p", 1.0) or 1.0),
                "path": exp_dir,
            })
        except (json.JSONDecodeError, KeyError):
            if runs:
                raise
            # Skip malformed config files
            continue

    df = pd.DataFrame(experiments)

    # Sort by model, dataset, timestamp for consistent ordering
    if not df.empty:
        df = df.sort_values(["model", "dataset", "timestamp"]).reset_index(drop=True)

    return df


def load_experiment(experiment_dir: Path | str) -> dict:
    """
    Load a single experiment's data.

    Args:
        experiment_dir: Path to experiment directory

    Returns:
        dict with:
          - 'config': dict (from config.json)
          - 'generations': pd.DataFrame (from generations.csv)
          - 'path': Path (experiment directory)

    Raises:
        FileNotFoundError: If config.json or generations.csv not found
        ValueError: If config.json is malformed
    """
    experiment_dir = Path(experiment_dir)

    config_path = experiment_dir / "config.json"
    generations_path = experiment_dir / "generations.csv"

    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {experiment_dir}")
    if not generations_path.exists():
        raise FileNotFoundError(f"generations.csv not found in {experiment_dir}")

    try:
        with open(config_path, "r") as f:
            config = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Malformed config.json in {experiment_dir}: {e}")

    generations = pd.read_csv(generations_path, dtype=BIT_STRING_COLUMNS)

    return {
        "config": config,
        "generations": generations,
        "path": experiment_dir,
    }


def load_and_merge(experiment_paths: list[Path]) -> pd.DataFrame:
    """
    Load multiple experiments by path and merge into one DataFrame.

    Args:
        experiment_paths: List of paths to experiment directories

    Returns:
        DataFrame with columns from generations.csv plus:
          - dataset: str (short dataset name, e.g., 'HC3')

    Raises:
        ValueError: If experiment_paths is empty
    """
    if not experiment_paths:
        raise ValueError("No experiment paths provided")

    dfs = []
    for path in experiment_paths:
        exp = load_experiment(path)
        df = exp["generations"].copy()

        # Extract dataset name (last part after /)
        dataset_name = exp["config"]["dataset"]["name"].split("/")[-1]
        df["dataset"] = dataset_name

        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def parse_text_source(args_list: list[str]) -> dict:
    """Parse a text source argument list into a structured descriptor.

    Returns dict with either:
      {"type": "directory", "path": str}
      {"type": "dataset", "name": str, "subset": str, "split": str,
       "column": str, "index": int | None}
    """
    if len(args_list) == 1 and os.path.isdir(args_list[0]):
        return {"type": "directory", "path": args_list[0]}

    if len(args_list) == 1 and os.path.isfile(args_list[0]):
        ext = os.path.splitext(args_list[0])[1].lower()
        if ext in (".json", ".txt"):
            return {"type": "file", "path": os.path.abspath(args_list[0]), "format": ext[1:]}
        raise ValueError(
            f"File '{args_list[0]}' has unsupported extension '{ext}'. "
            f"Only .json and .txt are supported for local text files."
        )

    if len(args_list) == 4:
        name, subset, split, column = args_list
        col_index = None
        if "[" in column and column.endswith("]"):
            bracket_pos = column.index("[")
            col_index = int(column[bracket_pos + 1 : -1])
            column = column[:bracket_pos]
        return {
            "type": "dataset",
            "name": name,
            "subset": subset,
            "split": split,
            "column": column,
            "index": col_index,
        }

    if len(args_list) == 1:
        raise ValueError(
            f"'{args_list[0]}' is not a supported source. Expected: a directory, "
            f"a .json/.txt file, or a HuggingFace dataset (4 args: name subset split column)."
        )
    raise ValueError(
        f"Expected 1 arg (file/directory) or 4 args (dataset name subset split column), "
        f"got {len(args_list)}: {args_list}"
    )


def source_description(source: dict) -> str:
    """Human-readable description of a text source."""
    if source["type"] == "directory":
        return f"dir: {source['path']}"
    if source["type"] == "file":
        return f"file: {source['path']} ({source['format']})"
    col_desc = source["column"]
    if source.get("index") is not None:
        col_desc += f"[{source['index']}]"
    return f"dataset: {source['name']}/{source['subset']} ({source['split']} split, {col_desc} column)"


def load_texts(source: dict, seed: int, n_texts: int | None = None) -> list[str]:
    """Load texts from an experiment directory, HuggingFace dataset, or local file."""
    from src.utils import get_shuffled_essays, get_shuffled_texts, load_local_texts

    if source["type"] == "directory":
        experiment = load_experiment(source["path"])
        df = experiment["generations"]
        mask = df["generated_text"].notna() & (df["generated_text"].astype(str) != "")
        texts = df.loc[mask, "generated_text"].astype(str).tolist()
        if n_texts is not None:
            texts = texts[:n_texts]
        return texts

    if source["type"] == "file":
        texts = load_local_texts(source["path"])
        return get_shuffled_texts(texts, seed, n_texts)

    raw_items = get_shuffled_essays(
        dataset_name=source["name"],
        dataset_subset=source["subset"],
        dataset_split=source["split"],
        dataset_column=source["column"],
        seed=seed,
        n_prompts=n_texts,
    )

    if source.get("index") is not None:
        idx = source["index"]
        texts = []
        for item in raw_items:
            if isinstance(item, (list, tuple)):
                if idx < len(item):
                    texts.append(str(item[idx]))
                else:
                    raise ValueError(
                        f"Column '{source['column']}' item has {len(item)} elements, "
                        f"requested index {idx}"
                    )
            else:
                texts.append(str(item))
        return texts

    return [str(item) for item in raw_items]


# Settings that must agree between two runs whose texts are compared (a watermarked run and
# its baseline), so that only the watermark differs. The bias is the watermark itself.
MATCHED_SETTINGS = ("model", "dataset", "n_prompts", "seed", "temperature", "top_p", "u", "max_tokens", "prompt_suffix")


def source_generation_settings(source: dict) -> dict | None:
    """How the texts of a run folder were generated, from its config.json; None for other sources."""
    if source["type"] != "directory":
        return None
    config_path = Path(source["path"]) / "config.json"
    if not config_path.is_file():
        return None
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    generation = config.get("generation", {})
    watermark = config.get("watermark", {})
    return {
        "model": config.get("model", {}).get("name"),
        "dataset": config.get("dataset", {}).get("name"),
        "n_prompts": generation.get("n_prompts"),
        "seed": generation.get("seed"),
        "temperature": generation.get("temperature"),
        "top_p": generation.get("top_p"),
        "bias": watermark.get("bias"),
        "n": watermark.get("n"),
        "u": watermark.get("u"),
        # runs of before 2026-12-22 do not name these two: exactly u tokens, the prompt as it is
        "max_tokens": generation.get("max_tokens") or watermark.get("u"),
        "prompt_suffix": generation.get("prompt_suffix") or "",
    }


def generation_settings_lines(settings: dict[str, dict | None]) -> list[str]:
    """Each run source's generation settings, and a warning when two of them differ in more than the bias."""
    lines = ["How the texts were generated (from each run's config.json):"]
    runs = {name: s for name, s in settings.items() if s is not None}
    for name, s in settings.items():
        if s is None:
            lines.append(f"  {name}: not a run folder (no generation settings)")
        else:
            lines.append(f"  {name}: bias={s['bias']}, temperature={s['temperature']}, top_p={s['top_p']}, "
                         f"seed={s['seed']}, prompts={s['n_prompts']}, u={s['u']}, model={s['model']}, "
                         f"dataset={s['dataset']}")
    if len(runs) > 1:
        differing = [key for key in MATCHED_SETTINGS if len({str(s[key]) for s in runs.values()}) > 1]
        if differing:
            lines.append(f"  WARNING: the run sources differ in {', '.join(differing)}, not only in the watermark: "
                         f"the comparison is not matched")
        else:
            lines.append("  The run sources differ in nothing but the watermark.")
    return lines
