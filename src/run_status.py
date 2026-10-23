"""Completion markers shared by training, evaluation, and launch scripts."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def update_status(path: Path, stage: str, complete: bool) -> None:
    """Atomically update a stage marker; restarting training invalidates evaluation."""
    if stage not in ("train", "eval"):
        raise ValueError(f"Unknown stage: {stage}")
    lines = path.read_text().splitlines() if path.exists() else []
    marker = f"{stage.upper()}_COMPLETE"
    lines = [line for line in lines if line != marker]
    if stage == "train" and not complete:
        lines = [line for line in lines if line != "EVAL_COMPLETE"]
    if complete:
        lines.append(marker)

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        temporary_path = Path(file.name)
        try:
            file.write("".join(f"{line}\n" for line in lines))
            file.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
