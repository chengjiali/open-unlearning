"""Shared W&B run metadata, evaluation payloads, and combined metrics chart."""

import json
import numbers
from pathlib import Path


def save_wandb_config(run, output_dir):
    """Persist the actual training run identity for subsequent evaluation."""
    config_path = Path(output_dir) / "wandb_config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "project": run.project,
        "run_id": run.id,
        "run_name": run.name,
        "entity": run.entity,
    }
    with config_path.open("w") as file:
        json.dump(config, file, indent=2)
        file.write("\n")


def load_wandb_config(model_path):
    """Read metadata from the saved model directory or a checkpoint's parent."""
    model_dir = Path(model_path)
    if model_dir.name.startswith("checkpoint-") and model_dir.name[11:].isdigit():
        model_dir = model_dir.parent
    config_path = model_dir / "wandb_config.json"
    with config_path.open() as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} must contain a JSON object.")
    for key in ("project", "run_id", "run_name"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"{config_path} must contain a nonempty {key!r} string.")
    return config


def checkpoint_metrics(checkpoint_path, step, evaluator_summaries, final_score):
    metrics = {
        "eval/checkpoint": checkpoint_path,
        "eval/step": step or 0,
    }
    for summary in evaluator_summaries.values():
        for name, value in summary.items():
            if isinstance(value, numbers.Real) and not isinstance(value, bool):
                metrics[f"eval/{name}"] = float(value)
    if final_score is not None:
        metrics["eval/final_score"] = final_score
    return metrics


def log_all_metrics(wandb_module, run, history):
    """Log one line per numeric metric, preserving its original scale and steps."""
    series = {}
    for metrics in sorted(history, key=lambda item: item["eval/step"]):
        for name, value in metrics.items():
            if (
                name == "eval/step"
                or not isinstance(value, numbers.Real)
                or isinstance(value, bool)
            ):
                continue
            xs, ys = series.setdefault(name, ([], []))
            xs.append(metrics["eval/step"])
            ys.append(float(value))
    if not series:
        return

    names = sorted(series)
    chart = wandb_module.plot.line_series(
        xs=[series[name][0] for name in names],
        ys=[series[name][1] for name in names],
        keys=names,
        title="All evaluation metrics",
        xname="Checkpoint step",
    )
    run.log({"eval/all_metrics": chart})


class AmbiguousRunError(ValueError):
    """More than one W&B run has the requested display name."""


def find_existing_run(api, entity, project, task_name, *, report_missing=True):
    """Return a unique match or None if missing; raise for duplicate matches."""
    project_path = f"{entity}/{project}"
    matches = [
        run
        for run in api.runs(project_path, filters={"display_name": task_name})
        if run.name == task_name
    ]
    if not matches:
        if report_missing:
            print(f"SKIP {task_name}: no matching W&B run in {project_path}", flush=True)
        return None
    if len(matches) != 1:
        ids = ", ".join(run.id for run in matches)
        print(
            f"SKIP {task_name}: {len(matches)} matching W&B runs in "
            f"{project_path} (IDs: {ids})",
            flush=True,
        )
        raise AmbiguousRunError(f"{task_name}: multiple matching run IDs: {ids}")
    return matches[0]
