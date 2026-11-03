"""Grid or random hyperparameter search shared by the ConvNeXt and scratch
searches (src/training/convnext/search.py, src/training/scratch/search.py).

Every trial is a full training run. The summary CSV is rewritten after each
trial, so an interrupted search keeps the trials it finished.
"""

import csv
import gc
import itertools
import random
import shutil
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
TRIAL_DIR = REPO_ROOT / "checkpoints" / "search"
RESULTS_DIR = REPO_ROOT / "outputs" / "experiments"


def candidates(space, method, max_trials=None, seed=42):
    """Parameter dicts to try: the full grid, or the grid shuffled for "random"."""
    if method not in {"grid", "random"}:
        raise ValueError("method must be 'grid' or 'random'")
    combos = [dict(zip(space, values)) for values in itertools.product(*space.values())]
    if method == "random":
        random.Random(seed).shuffle(combos)
    if max_trials is not None:
        if max_trials < 1:
            raise ValueError("max_trials must be at least 1")
        combos = combos[:max_trials]
    return combos


def save_summary(results, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_search(run_trial, space, method, summary_path, max_trials=None, seed=42):
    """Run `run_trial(params, trial_name) -> (val_accuracy, checkpoint_path)`
    for each candidate and return one summary row per trial."""
    trials = candidates(space, method, max_trials, seed)
    print(f"Search method: {method}")
    print(f"Number of trials: {len(trials)}")

    results = []
    for number, params in enumerate(trials, start=1):
        name = f"{method}_trial_{number}"
        print(f"\n--- Trial {number}/{len(trials)} ---")
        print(f"Parameters: {params}")

        start = time.perf_counter()
        val_accuracy, checkpoint = run_trial(params, name)
        results.append({
            "method": method,
            "trial": number,
            **params,
            "best_val_accuracy": val_accuracy,
            "checkpoint": str(checkpoint),
            "trial_seconds": round(time.perf_counter() - start, 2),
        })
        save_summary(results, summary_path)
        print(f"Saved summary: {summary_path}")
        free_memory()

    return results


def best_trial(results):
    return max(results, key=lambda row: row["best_val_accuracy"])


def promote(checkpoint, default_path):
    """Copy the winning checkpoint to the model's default path, so the
    inference commands use it. An existing file there is renamed first, with
    a timestamp, not overwritten. Returns the backup path, or None."""
    default_path = Path(default_path)
    backup = None
    if default_path.exists():
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = default_path.with_name(f"{default_path.stem}.{stamp}{default_path.suffix}")
        default_path.rename(backup)
    default_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, default_path)
    return backup
