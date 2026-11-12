"""Replay saved evaluation results to W&B without loading models.

Examples (from the repository root):
    bash scripts/log_finished_runs.sh --dry-run
    bash scripts/log_finished_runs.sh
    bash scripts/log_finished_runs.sh --task-name tofu_Llama-3.2-1B-Instruct_forget01_NPO

The shell launcher sources scripts/config.sh for WANDB_PROJECT and calls this
file. Direct invocation: python src/log_finished_runs.py [options].

Only runs with EVAL_COMPLETE in status.txt are included. Run directory names are
the task_name, as in scripts/config.sh. Look up existing W&B runs by that name
and resume only an exact, unique match using its actual ID and resume="must".
Missing matches create a new run with name and ID equal to task_name. Duplicate
matches are skipped and reported. Logging is online even
if WANDB_MODE is offline; --dry-run queries W&B but does not upload anything.
Rerunning this script appends evaluation history rather than replacing it.
"""

import argparse
import json
import os
from pathlib import Path

from wandb_logging import AmbiguousRunError, checkpoint_metrics, find_existing_run, log_all_metrics


def load_results(run_dir):
    """Prepare the same checkpoint metrics and final summary as src/eval.py."""
    result_path = run_dir / "evals" / "all_results.json"
    with result_path.open() as file:
        results = json.load(file)

    records = sorted(
        results["all_checkpoint_summaries"].values(),
        key=lambda record: record["step"] or 0,
    )
    if not records or len(records) != results["num_checkpoints_evaluated"]:
        raise ValueError(f"{result_path}: checkpoint count is empty or inconsistent")

    history = [
        checkpoint_metrics(
            record["checkpoint"], record["step"],
            record["evaluator_summaries"], record["final_score"],
        )
        for record in records
    ]

    summary = {
        f"eval/{key}": results[key]
        for key in (
            "best_checkpoint",
            "best_step",
            "final_score",
            "num_checkpoints_evaluated",
        )
    }
    return history, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("saves/unlearn"),
                        help="Directory containing task run directories")
    parser.add_argument("--task-name", action="append",
                        help="Log only this task; repeat to select multiple tasks")
    parser.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "Unlearning Benchmark"))
    parser.add_argument(
        "--entity", default=os.environ.get("WANDB_ENTITY"),
        help="W&B user or team (otherwise WANDB_ENTITY or W&B's default)",
    )
    parser.add_argument("--mode", choices=("online",), default="online")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate results and look up existing W&B IDs without uploading")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"Run root does not exist: {args.root}")

    run_dirs = {path.name: path for path in args.root.iterdir() if path.is_dir()}
    selected = sorted(set(args.task_name) if args.task_name else run_dirs)
    prepared = []
    for task_name in selected:
        if task_name not in run_dirs:
            parser.error(f"Task directory not found: {task_name}")
        run_dir = run_dirs[task_name]
        status_path = run_dir / "status.txt"
        if not status_path.is_file() or "EVAL_COMPLETE" not in status_path.read_text().splitlines():
            if args.task_name:
                parser.error(f"{task_name}: evaluation is not marked complete")
            continue
        try:
            history, summary = load_results(run_dir)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            parser.error(f"{task_name}: cannot read saved results: {exc}")
        prepared.append((task_name, history, summary))

    # Validate every selected report before starting any uploads.
    if not prepared:
        print("No completed evaluations found.")
        return
    import wandb

    api = wandb.Api()
    entity = args.entity or api.default_entity
    if not entity:
        parser.error("Cannot determine the W&B entity; pass --entity USER_OR_TEAM")

    targets = []
    for task_name, history, summary in prepared:
        try:
            existing_run = find_existing_run(
                api, entity, args.project, task_name, report_missing=False
            )
        except AmbiguousRunError:
            continue
        if existing_run is None:
            run_id, resume = task_name, "never"
        else:
            run_id, resume = existing_run.id, "must"
        targets.append((task_name, run_id, resume, history, summary))
    skipped = len(prepared) - len(targets)
    resumed = sum(resume == "must" for _, _, resume, _, _ in targets)
    created = len(targets) - resumed

    if args.dry_run:
        for task_name, run_id, resume, history, _ in targets:
            action = "resume existing" if resume == "must" else "create new"
            print(f"{task_name}: {len(history)} checkpoints; {action} ID={run_id}")
        print(
            f"Would resume {resumed} runs and create {created} runs in "
            f"{entity}/{args.project}; skipped {skipped}; no uploads."
        )
        return

    for task_name, run_id, resume, history, summary in targets:
        action = "existing" if resume == "must" else "new"
        print(
            f"Logging {task_name} to {action} ID={run_id}: "
            f"{len(history)} checkpoints",
            flush=True,
        )
        with wandb.init(
            project=args.project,
            entity=entity,
            name=task_name,
            id=run_id,
            resume=resume,
            mode=args.mode,
        ) as run:
            run.define_metric("eval/step")
            run.define_metric("eval/*", step_metric="eval/step")
            for metrics in history:
                run.log(metrics)
            run.summary.update(summary)
            log_all_metrics(wandb, run, history)
    print(f"Logged {resumed} existing runs and {created} new runs; skipped {skipped}.")


if __name__ == "__main__":
    main()
