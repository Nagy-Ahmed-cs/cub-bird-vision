
import csv
import gc
import itertools
import json
import random
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.training.resnet18.experiment import load_config
from src.training.resnet18.runner import run_experiment


# Initial search space: 3 learning rates x 2 weight decay values.
SEARCH_SPACE = {
    "learning_rate": [0.001, 0.0003, 0.0001],
    "weight_decay": [0.0, 0.0001],
}


def save_search_summary(results: list[dict], output_path: Path) -> None:
    """Save completed trials immediately."""
    if not results:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(results[0].keys())

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


def run_search(
    config_path: str,
    train_loader,
    val_loader,
    method: str,
    max_trials: int | None = None,
    seed: int = 42,
) -> list[dict]:
    """Run grid or random search and save each completed trial."""

    if method not in {"grid", "random"}:
        raise ValueError("method must be 'grid' or 'random'")

    base_config = load_config(config_path)

    combinations = list(
        itertools.product(
            SEARCH_SPACE["learning_rate"],
            SEARCH_SPACE["weight_decay"],
        )
    )

    candidates = [
        {
            "learning_rate": lr,
            "weight_decay": wd,
        }
        for lr, wd in combinations
    ]

    if method == "random":
        random.Random(seed).shuffle(candidates)

    if max_trials is not None:
        if max_trials < 1:
            raise ValueError("max_trials must be at least 1")
        candidates = candidates[:max_trials]

    output_dir = Path(base_config["results_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / f"{method}_search_summary.csv"
    results = []
    search_start = time.perf_counter()

    print(f"Search method: {method}")
    print(f"Number of trials: {len(candidates)}")

    with TemporaryDirectory() as temp_dir:
        for trial_number, parameters in enumerate(candidates, start=1):
            trial_name = f"{method}_trial_{trial_number}"

            trial_config = base_config.copy()
            trial_config.update(parameters)

            temp_config_path = Path(temp_dir) / f"{trial_name}.json"
            temp_config_path.write_text(
                json.dumps(trial_config, indent=2),
                encoding="utf-8",
            )

            print(f"\n--- Trial {trial_number}/{len(candidates)} ---")
            print(f"Parameters: {parameters}")

            trial_start = time.perf_counter()

            history = run_experiment(
                config_path=str(temp_config_path),
                train_loader=train_loader,
                val_loader=val_loader,
                experiment_name=trial_name,
            )

            if not history:
                raise RuntimeError(
                    f"Experiment {trial_name} returned no history."
                )

            best_epoch = max(
                history,
                key=lambda record: record["val_accuracy"],
            )

            elapsed = time.perf_counter() - trial_start

            results.append({
                "method": method,
                "trial": trial_number,
                "experiment_name": trial_name,
                "learning_rate": parameters["learning_rate"],
                "weight_decay": parameters["weight_decay"],
                "best_epoch": best_epoch["epoch"],
                "best_val_accuracy": best_epoch["val_accuracy"],
                "best_val_loss": best_epoch["val_loss"],
                "trial_seconds": round(elapsed, 2),
            })

            # Save after every successful trial.
            save_search_summary(results, summary_path)

            print(f"Saved summary: {summary_path}")

            del history
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    total_seconds = time.perf_counter() - search_start

    if results:
        best = max(results, key=lambda row: row["best_val_accuracy"])

        print("\nSearch completed.")
        print(f"Best trial: {best['experiment_name']}")
        print(
            f"Best validation accuracy: "
            f"{best['best_val_accuracy']:.2f}%"
        )
        print(f"Completed trials: {len(results)}")
        print(f"Total search time: {total_seconds:.1f}s")
        print(f"Summary saved to: {summary_path}")

    return results
