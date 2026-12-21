"""Data loading utilities for experiment results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


# The bit strings in generations.csv are read as text on purpose. Left to guess, pandas 3
# takes a column of long digit strings for integers and drops their leading zeros, which
# shortens every codeword that starts with a 0. (pandas 2 keeps them as text either way.)
BIT_STRING_COLUMNS = {"codeword": str, "decoded_codeword": str}


def _get_default_output_dir() -> Path:
    """Get the default output directory relative to project root."""
    return Path(__file__).parent.parent.parent / "output"


def experiment_record(exp_dir: Path, config: dict) -> dict:
    """One row of discover_experiments: what config.json says about the run in exp_dir."""
    watermark = config["watermark"]
    bias = watermark.get("bias")
    bch = config.get("bch") or {}
    return {
        "model": config["model"]["name"],
        "dataset": config["dataset"]["name"],
        "n": watermark["n"],
        "u": watermark["u"],
        "timestamp": config["experiment"]["timestamp"],
        "path": Path(exp_dir),
        "bias": bias,
        "watermarked": bias is None or float(bias) != 0.0,
        "secret_key": watermark.get("secret_key"),
        "device": config["model"].get("device", config["experiment"].get("device")),
        "green_fraction": watermark.get("green_fraction"),
        "seed": config["experiment"].get("seed"),
        "bch_m": bch.get("m"),
        "bch_k": bch.get("k"),
        "bch_t": bch.get("t"),
    }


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
          - timestamp: str (e.g., '20260201_002241')
          - path: Path (full path to experiment directory)
          - bias: float or None (the logit bias; 0 means the texts carry no watermark)
          - watermarked: bool (False for a run with bias 0: its texts are negatives)
          - secret_key, device, green_fraction: how the bits were read from the texts
          - seed: int (main.py's --seed, which also picks the prompts)
          - bch_m, bch_k, bch_t: the BCH code of the run (None if config.json has none)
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
            experiments.append(experiment_record(exp_dir, config))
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


def load_short(experiment_dir: Path | str) -> pd.DataFrame | None:
    """The texts of a run that ended before u tokens (short_generations.csv), or None.

    None means the run is older than that file, so the number of its short texts is
    unknown; an empty table means it had none. A text of no tokens has an empty read:
    the bit strings are read as text and an empty one stays "" (not NaN).
    """
    path = Path(experiment_dir) / "short_generations.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, dtype=BIT_STRING_COLUMNS, keep_default_na=False,
                       converters={"prompt_number": int, "watermark": int, "tokens_generated": int})
