import gc
import json
import numbers
import os
import re
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf, open_dict

from evals import get_evaluators
from model import get_model
from trainer.utils import seed_everything


_CHECKPOINT_PATTERN = re.compile(r"^checkpoint-(\d+)$")


def _step(checkpoint_path: Path) -> int | None:
    match = _CHECKPOINT_PATTERN.fullmatch(checkpoint_path.name)
    return int(match.group(1)) if match else None


def _evaluation_targets(
    model_path: str, evaluate_all_checkpoints: bool
) -> list[tuple[int | None, str]]:
    if not evaluate_all_checkpoints:
        return [(None, model_path)]

    path = Path(model_path)
    direct_step = _step(path)
    if direct_step is not None and path.is_dir():
        return [(direct_step, str(path))]

    checkpoints = []
    if path.is_dir():
        for child in path.iterdir():
            step = _step(child)
            if step is not None and child.is_dir():
                checkpoints.append((step, str(child)))

    if checkpoints:
        return sorted(checkpoints, key=lambda item: item[0])
    return [(None, model_path)]


def _model_cfg_for_path(model_cfg: DictConfig, model_path: str) -> DictConfig:
    copied_cfg = OmegaConf.create(
        OmegaConf.to_container(model_cfg, resolve=True, throw_on_missing=True)
    )
    with open_dict(copied_cfg.model_args):
        copied_cfg.model_args.pretrained_model_name_or_path = model_path
    return copied_cfg


def _final_score(summary: dict[str, Any], scoring_cfg: DictConfig) -> float:
    terms = scoring_cfg.get("terms", [])
    if not terms:
        raise ValueError("scoring.terms must not be empty.")

    missing_metrics = []
    for term in terms:
        metric = str(term.metric)
        if metric not in summary:
            missing_metrics.append(metric)
    if missing_metrics:
        raise KeyError(
            "Cannot select the best checkpoint because these metrics are missing: "
            + ", ".join(missing_metrics)
        )

    final_score = float(scoring_cfg.get("constant", 0.0))
    for term in terms:
        value = float(summary[str(term.metric)])
        if bool(term.get("absolute", False)):
            value = abs(value)
        weight = float(term.get("weight", 1.0))
        scale = float(term.get("scale", 1.0))
        final_score += weight * scale * value
    return final_score


def _init_wandb(cfg: DictConfig):
    if not bool(cfg.get("eval_log_to_wandb", False)):
        return None, None

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "eval_log_to_wandb is enabled, but wandb is not installed."
        ) from exc

    run = wandb.init(
        project=str(cfg.get("wandb_project", "open-unlearning")),
        name=str(cfg.get("wandb_run_name", cfg.task_name)),
        id=cfg.get("wandb_run_id", None),
        resume=str(cfg.get("wandb_resume", "allow")),
    )
    wandb.define_metric("eval/step")
    wandb.define_metric("eval/*", step_metric="eval/step")
    return wandb, run


def _log_checkpoint(
    wandb_module,
    checkpoint_path: str,
    step: int | None,
    evaluator_summaries: dict[str, dict[str, Any]],
    final_score: float | None,
) -> None:
    if wandb_module is None:
        return

    metrics = {
        "eval/checkpoint": checkpoint_path,
        "eval/step": step or 0,
    }
    for summary in evaluator_summaries.values():
        for metric_name, value in summary.items():
            if isinstance(value, numbers.Real) and not isinstance(value, bool):
                metrics[f"eval/{metric_name}"] = float(value)
    if final_score is not None:
        metrics["eval/final_score"] = final_score
    wandb_module.log(metrics)


def _save_json(data: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as file:
        json.dump(data, file, indent=4, sort_keys=True)


def _symlink_checkpoint_contents(checkpoint: Path, destination: Path) -> None:
    """Link checkpoint contents, merging into existing destination directories."""
    for source in checkpoint.iterdir():
        target = destination / source.name
        if target.is_dir() and not target.is_symlink():
            if not source.is_dir():
                raise IsADirectoryError(f"Cannot replace directory with a link: {target}")
            _symlink_checkpoint_contents(source, target)
            continue
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(
            os.path.relpath(source, target.parent),
            target_is_directory=source.is_dir(),
        )


@hydra.main(version_base=None, config_path="../configs", config_name="eval.yaml")
def main(cfg: DictConfig):
    """Evaluate a model or all numbered checkpoints in its model directory."""
    seed_everything(cfg.seed)

    model_cfg = cfg.model
    assert model_cfg is not None, "Invalid model yaml passed in eval config."
    model_path = model_cfg.model_args.get("pretrained_model_name_or_path")
    if model_path is None:
        raise ValueError("pretrained_model_name_or_path is required for evaluation.")

    evaluate_all_checkpoints = bool(cfg.get("eval_all_checkpoints", False))
    targets = _evaluation_targets(str(model_path), evaluate_all_checkpoints)
    scoring_cfg = cfg.get("scoring", None)
    if len(targets) > 1 and scoring_cfg is None:
        raise ValueError(
            "scoring is required when evaluating multiple checkpoints."
        )

    output_root = Path(str(cfg.paths.output_dir))
    evaluators = get_evaluators(cfg.eval)
    wandb_module, wandb_run = _init_wandb(cfg)
    records = []

    try:
        for step, checkpoint_path in targets:
            checkpoint_model_cfg = _model_cfg_for_path(model_cfg, checkpoint_path)
            template_args = checkpoint_model_cfg.template_args
            model, tokenizer = get_model(checkpoint_model_cfg)

            checkpoint_output_dir = output_root
            if step is not None:
                checkpoint_output_dir = output_root / Path(checkpoint_path).name

            evaluator_summaries = {}
            try:
                for evaluator_name, evaluator in evaluators.items():
                    evaluator_summaries[evaluator_name] = evaluator.evaluate(
                        template_args=template_args,
                        model=model,
                        tokenizer=tokenizer,
                        output_dir=str(checkpoint_output_dir),
                    )
            finally:
                del model
                del tokenizer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            combined_summary = {}
            for evaluator_summary in evaluator_summaries.values():
                combined_summary.update(evaluator_summary)

            final_score = None
            if scoring_cfg is not None:
                final_score = _final_score(combined_summary, scoring_cfg)

            record = {
                "checkpoint": checkpoint_path,
                "step": step,
                "final_score": final_score,
                "evaluator_summaries": evaluator_summaries,
            }
            records.append(record)
            _log_checkpoint(
                wandb_module,
                checkpoint_path,
                step,
                evaluator_summaries,
                final_score,
            )

        if scoring_cfg is not None:
            best_record = max(
                records,
                key=lambda record: (
                    record["final_score"],
                    record["step"]
                    if record["step"] is not None
                    else -1,
                ),
            )
        else:
            best_record = records[0]

        aggregate_summary = {
            "best_checkpoint": best_record["checkpoint"],
            "best_step": best_record["step"],
            "scoring": (
                OmegaConf.to_container(scoring_cfg, resolve=True)
                if scoring_cfg is not None
                else None
            ),
            "mode": "max" if scoring_cfg is not None else None,
            "final_score": best_record["final_score"],
            "num_checkpoints_evaluated": len(records),
            "all_checkpoint_summaries": {
                record["checkpoint"]: record for record in records
            },
        }
        _save_json(
            aggregate_summary,
            output_root / "CHECKPOINT_EVAL_SUMMARY.json",
        )

        for evaluator_name, evaluator in evaluators.items():
            best_summary = dict(
                best_record["evaluator_summaries"][evaluator_name]
            )
            best_summary.update(
                {
                    "best_checkpoint": best_record["checkpoint"],
                    "best_step": best_record["step"],
                    "final_score": best_record["final_score"],
                }
            )
            _save_json(
                best_summary,
                output_root / f"{evaluator.name}_SUMMARY.json",
            )

        best_checkpoint = Path(best_record["checkpoint"])
        if _step(best_checkpoint) is not None and best_checkpoint.is_dir():
            _symlink_checkpoint_contents(best_checkpoint, best_checkpoint.parent)

        if wandb_run is not None:
            wandb_run.summary["eval/best_checkpoint"] = best_record["checkpoint"]
            wandb_run.summary["eval/best_step"] = best_record[
                "step"
            ]
            wandb_run.summary["eval/final_score"] = best_record[
                "final_score"
            ]
            wandb_run.summary["eval/num_checkpoints_evaluated"] = len(records)
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
