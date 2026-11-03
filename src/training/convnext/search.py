"""Grid or random search over the ConvNeXt learning rates.

Each trial fine-tunes from the ImageNet weights with one combination from
SEARCH_SPACE; everything else stays as in convnext_train.py. Trial
checkpoints go to checkpoints/search/, the summary to outputs/experiments/.
"""

from src.training.convnext import convnext_train as c
from src.training.hparam_search import RESULTS_DIR, TRIAL_DIR, run_search

# 3 head learning rates x 2 backbone learning rates.
SEARCH_SPACE = {
    "head_lr": [1e-3, 5e-4, 2.5e-4],
    "backbone_lr": [1e-4, 5e-5],
}
SEARCH_EPOCHS = 5     # per trial; the full run uses c.EPOCHS (30)


def search(method="grid", max_trials=None, seed=42, mode="fine_tune_all",
           epochs=SEARCH_EPOCHS, head_only_epochs=c.HEAD_ONLY_EPOCHS,
           batch_size=c.BATCH_SIZE, num_workers=c.NUM_WORKERS,
           img_size=c.IMG_SIZE, device=None):
    """Run the search; returns one summary row per trial."""
    from src.classifiers.convnext import ConvNeXtCUBClassifier

    c.phases_for(mode, epochs, head_only_epochs)   # fail fast on a bad mode
    space = dict(SEARCH_SPACE)
    if mode == "feature_extraction":
        # The backbone is frozen, so its learning rate changes nothing.
        space["backbone_lr"] = [c.BACKBONE_LR]

    def run_trial(params, name):
        out_path = TRIAL_DIR / f"convnext_{name}.pt"
        clf = ConvNeXtCUBClassifier(device=device, img_size=img_size)
        history = clf.train(
            mode=mode, epochs=epochs, head_only_epochs=head_only_epochs,
            batch_size=batch_size, num_workers=num_workers, out_path=out_path,
            **params,
        )
        # The checkpoint holds the best-on-val epoch.
        return max(row["val_acc"] for row in history), out_path

    summary = RESULTS_DIR / f"convnext_{method}_search_summary.csv"
    return run_search(run_trial, space, method, summary, max_trials, seed)
