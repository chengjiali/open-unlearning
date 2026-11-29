import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from rename_runs_with_lr import apply_one, bind_runs, main, prepare


class RenameRunsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.name = "tofu_model_forget01_OPD-gold-retrained"
        self.source = self.root / self.name
        (self.source / ".hydra").mkdir(parents=True)
        (self.source / ".hydra/config.yaml").write_text(
            f"task_name: {self.name}\ntrainer:\n  args:\n"
            "    learning_rate: 2.5e-6\n    run_name: ${task_name}\n"
        )
        (self.source / "evals").mkdir()
        (self.source / "evals/all_results.json").write_text(json.dumps({
            "best_checkpoint": str(self.source / "checkpoint-10"),
            "final_score": 0.75,
        }))
        self.api = MagicMock()
        self.run = MagicMock()
        self.run.name = self.name
        self.run.id = "saved-id"
        self.run.state = "finished"
        self.run.config = {"learning_rate": 2.5e-6}
        self.api.runs.side_effect = lambda path, filters: (
            [self.run] if filters["display_name"] == self.run.name else []
        )
        self.api.run.return_value = self.run

    def snapshot(self):
        return {str(p.relative_to(self.root)): p.read_bytes()
                for p in self.root.rglob("*") if p.is_file()}

    def bound(self):
        plans = prepare(self.root)
        bind_runs(plans, self.api, "team", "project")
        return plans[0]

    def test_preview_is_offline_and_uses_saved_rate(self):
        before = self.snapshot()
        with patch.dict("sys.modules", {"wandb": None}), patch(
            "sys.argv", ["rename", "--root", str(self.root)]
        ), redirect_stdout(io.StringIO()) as output:
            main()
        self.assertIn("-lr2.5e-6", output.getvalue())
        self.assertEqual(before, self.snapshot())

    def test_apply_preserves_id_scores_and_updates_paths(self):
        plan = self.bound()
        apply_one(plan)
        self.assertFalse(self.source.exists())
        self.assertEqual(self.run.name, self.name + "-lr2.5e-6")
        self.run.update.assert_called_once()
        metadata = json.loads((plan.target / "wandb_config.json").read_text())
        self.assertEqual(metadata["run_id"], "saved-id")
        self.assertEqual(metadata["run_name"], plan.target.name)
        result = json.loads((plan.target / "evals/all_results.json").read_text())
        self.assertEqual(result["best_checkpoint"], str(plan.target / "checkpoint-10"))
        self.assertEqual(result["final_score"], 0.75)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(prepare(self.root), [])

    def test_remote_failure_rolls_back_local_changes(self):
        plan = self.bound()
        before = self.snapshot()
        self.run.update.side_effect = [RuntimeError("API failed"), None]
        with self.assertRaisesRegex(RuntimeError, "rolled back"):
            apply_one(plan)
        self.assertEqual(before, self.snapshot())
        self.assertEqual(self.run.name, self.name)
        self.assertFalse(plan.target.exists())

    def test_destination_collision(self):
        (self.root / (self.name + "-lr2.5e-6")).mkdir()
        with self.assertRaisesRegex(ValueError, "Destination already exists"):
            prepare(self.root)

    def test_ambiguous_wandb_match(self):
        self.api.runs.side_effect = None
        self.api.runs.return_value = [self.run, self.run]
        with self.assertRaisesRegex(ValueError, "found 2"):
            self.bound()
        self.run.update.assert_not_called()

    def test_saved_identity_takes_precedence(self):
        (self.source / "wandb_config.json").write_text(json.dumps({
            "entity": "saved-team", "project": "saved-project", "run_id": "saved-id"
        }))
        self.bound()
        self.api.run.assert_called_once_with("saved-team/saved-project/saved-id")

    def test_remote_lr_disagreement(self):
        self.run.config["learning_rate"] = 1e-5
        with self.assertRaisesRegex(ValueError, "learning rates disagree"):
            self.bound()

    def test_missing_rate_is_not_guessed(self):
        (self.source / ".hydra/config.yaml").write_text(f"task_name: {self.name}\n")
        with self.assertRaisesRegex(ValueError, "Missing or invalid"):
            prepare(self.root)

    def test_active_run_is_rejected(self):
        self.run.state = "running"
        with self.assertRaisesRegex(ValueError, "still running"):
            self.bound()

    def test_changes_after_preflight_are_rejected(self):
        plan = self.bound()
        (self.source / ".hydra/config.yaml").write_text("changed: true\n")
        with self.assertRaisesRegex(ValueError, "Metadata changed"):
            apply_one(plan)
        self.run.update.assert_not_called()


if __name__ == "__main__":
    unittest.main()
