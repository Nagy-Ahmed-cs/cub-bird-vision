"""Grid or random search over the scratch CNN's learning rate and weight decay.

Each trial trains from random init with one combination from SEARCH_SPACE;
everything else stays as in scratch_train.py. Trial checkpoints go to
checkpoints/search/, the summary to outputs/experiments/.
"""

from src.training.hparam_search import RESULTS_DIR, TRIAL_DIR, run_search
from src.training.scratch import scratch_train as s

# 3 peak learning rates x 2 weight decay values. The default peak lr at
# batch 32 is 0.025 (PEAK_LR_AT_64 scaled by batch size).
SEARCH_SPACE = {
    "peak_lr": [0.05, 0.025, 0.0125],
    "weight_decay": [5e-4, 1e-3],
}
SEARCH_EPOCHS = 30    # per trial; the full run uses s.EPOCHS (300)


def search(method="grid", max_trials=None, seed=42, epochs=SEARCH_EPOCHS,
           batch_size=s.BATCH_SIZE, num_workers=s.NUM_WORKERS, device=None):
    """Run the search; returns one summary row per trial."""
    from src.classifiers.scratch import ScratchCUBClassifier

    def run_trial(params, name):
        out_path = TRIAL_DIR / f"scratch_{name}.pth"
        clf = ScratchCUBClassifier(device=device)
        history = clf.train(
            epochs=epochs, batch_size=batch_size, num_workers=num_workers,
            out_path=out_path, out_path_raw=TRIAL_DIR / f"scratch_{name}_raw.pth",
            **params,
        )
        # The saved EMA weights are the final ones, so score the last evaluation.
        last = [row["ema_val_acc"] for row in history if "ema_val_acc" in row][-1]
        return last, out_path

    summary = RESULTS_DIR / f"scratch_{method}_search_summary.csv"
    return run_search(run_trial, SEARCH_SPACE, method, summary, max_trials, seed)
