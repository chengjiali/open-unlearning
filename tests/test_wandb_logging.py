"""Replay tests with saved reports and a mocked W&B client."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from log_finished_runs import load_results, main


class ReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.wandb = MagicMock()
        self.api = self.wandb.Api.return_value
        self.api.default_entity = "test-team"
        self.api.runs.return_value = []
        self.run = self.wandb.init.return_value.__enter__.return_value
        self.run.summary = {}

    def report(self, task, complete=True):
        run_dir = self.root / task
        (run_dir / "evals").mkdir(parents=True)
        (run_dir / "status.txt").write_text(
            "TRAIN_COMPLETE\nEVAL_COMPLETE\n" if complete else "TRAIN_COMPLETE\n"
        )
        results = {
            "best_checkpoint": str(run_dir),
            "best_step": 10,
            "final_score": 0.9,
            "num_checkpoints_evaluated": 2,
            "all_checkpoint_summaries": {
                str(step): {
                    "checkpoint": str(run_dir / f"checkpoint-{step}"),
                    "step": step,
                    "evaluator_summaries": {
                        "tofu": {"utility": value, "flag": True, "label": "text"},
                    },
                    "final_score": value,
                }
                for step, value in [(20, 0.4), (10, 0.9)]
            },
        }
        path = run_dir / "evals" / "all_results.json"
        path.write_text(json.dumps(results))
        return path

    def invoke(self, *args):
        output = io.StringIO()
        with (
            patch.dict("sys.modules", {"wandb": self.wandb}),
            patch.dict("os.environ", {"WANDB_MODE": "offline"}),
            patch("sys.argv", ["log_finished_runs", "--root", str(self.root),
                               "--project", "Unlearn-OPD", *args]),
            redirect_stdout(output),
            redirect_stderr(output),
        ):
            main()
        return output.getvalue()

    def test_replay_resumes_actual_id_and_preserves_metrics(self):
        task = "tofu_model_forget01_OPD-original-reversed"
        self.report(task)
        self.api.runs.return_value = [SimpleNamespace(name=task, id="actual-id")]
        self.invoke()
        self.wandb.init.assert_called_once_with(
            project="Unlearn-OPD", entity="test-team", name=task,
            id="actual-id", resume="must", mode="online",
        )
        history = [call.args[0] for call in self.run.log.call_args_list[:-1]]
        self.assertEqual([row["eval/step"] for row in history], [10, 20])
        self.assertEqual([row["eval/utility"] for row in history], [0.9, 0.4])
        self.assertNotIn("eval/flag", history[0])
        self.assertNotIn("eval/label", history[0])
        self.assertEqual(self.run.summary["eval/best_step"], 10)
        self.assertEqual(self.run.summary["eval/final_score"], 0.9)
        self.wandb.plot.line_series.assert_called_once_with(
            xs=[[10, 20], [10, 20]], ys=[[0.9, 0.4], [0.9, 0.4]],
            keys=["eval/final_score", "eval/utility"],
            title="All evaluation metrics", xname="Checkpoint step",
        )

    def test_missing_match_creates_task_id(self):
        self.report("task")
        self.invoke()
        self.assertEqual(self.wandb.init.call_args.kwargs["id"], "task")
        self.assertEqual(self.wandb.init.call_args.kwargs["resume"], "never")

    def test_duplicate_names_are_skipped(self):
        self.report("task")
        self.api.runs.return_value = [
            SimpleNamespace(name="task", id="one"),
            SimpleNamespace(name="task", id="two"),
        ]
        self.assertIn("skipped 1", self.invoke())
        self.wandb.init.assert_not_called()

    def test_dry_run_queries_without_uploading(self):
        self.report("task")
        output = self.invoke("--dry-run")
        self.api.runs.assert_called_once()
        self.wandb.init.assert_not_called()
        self.assertIn("create new ID=task", output)

    def test_all_reports_validated_before_any_upload(self):
        self.report("a_valid")
        path = self.report("z_invalid")
        results = json.loads(path.read_text())
        results["num_checkpoints_evaluated"] = 3
        path.write_text(json.dumps(results))
        with self.assertRaises(SystemExit) as error:
            self.invoke()
        self.assertEqual(error.exception.code, 2)
        self.wandb.init.assert_not_called()
        self.wandb.Api.assert_not_called()

    def test_incomplete_runs_are_skipped_and_explicit_selection_errors(self):
        self.report("unfinished", complete=False)
        self.assertIn("No completed evaluations", self.invoke())
        with self.assertRaises(SystemExit):
            self.invoke("--task-name", "unfinished")
        self.wandb.Api.assert_not_called()

    def test_task_selection_and_entity(self):
        self.report("one")
        self.report("two")
        self.report("three")
        self.invoke("--task-name", "two", "--task-name", "one", "--entity", "chosen")
        calls = self.wandb.init.call_args_list
        self.assertEqual([call.kwargs["name"] for call in calls], ["one", "two"])
        self.assertTrue(all(call.kwargs["entity"] == "chosen" for call in calls))

    def test_single_model_report_uses_zero_step(self):
        path = self.report("task")
        results = json.loads(path.read_text())
        record = next(iter(results["all_checkpoint_summaries"].values()))
        record.update(step=None, final_score=None)
        results.update(all_checkpoint_summaries={"model": record},
                       num_checkpoints_evaluated=1, best_step=None, final_score=None)
        path.write_text(json.dumps(results))
        history, summary = load_results(path.parent.parent)
        self.assertEqual(history[0]["eval/step"], 0)
        self.assertNotIn("eval/final_score", history[0])
        self.assertIsNone(summary["eval/best_step"])


if __name__ == "__main__":
    unittest.main()
