
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.training.resnet18.search import run_search


class TestSearch(unittest.TestCase):

    def test_grid_search_runs_all_combinations(self):
        with TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            config_path.write_text(
                """
                {
                    "results_dir": "PLACEHOLDER",
                    "checkpoint_dir": "checkpoints",
                    "epochs": 1,
                    "num_classes": 200,
                    "pretrained": false,
                    "training_mode": "feature_extraction"
                }
                """,
                encoding="utf-8",
            )

            config_text = config_path.read_text(encoding="utf-8")
            config_path.write_text(
                config_text.replace(
                    "PLACEHOLDER",
                    str(Path(temp_dir) / "results"),
                ),
                encoding="utf-8",
            )

            fake_history = [
                {
                    "epoch": 1,
                    "train_loss": 1.0,
                    "train_accuracy": 50.0,
                    "val_loss": 0.9,
                    "val_accuracy": 60.0,
                }
            ]

            with patch(
                "src.training.resnet18.search.run_experiment",
                return_value=fake_history,
            ) as mock_run:
                results = run_search(
                    config_path=str(config_path),
                    train_loader=None,
                    val_loader=None,
                    method="grid",
                )

            self.assertEqual(len(results), 6)
            self.assertEqual(mock_run.call_count, 6)

            summary = (
                Path(temp_dir)
                / "results"
                / "grid_search_summary.csv"
            )
            self.assertTrue(summary.exists())

    def test_invalid_method_raises_error(self):
        with self.assertRaises(ValueError):
            run_search(
                config_path="unused.json",
                train_loader=None,
                val_loader=None,
                method="invalid",
            )


if __name__ == "__main__":
    unittest.main()
