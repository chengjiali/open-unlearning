#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"

# Append to a unique matching W&B run, or create one named after the task.
# Online mode is required for resume=must, despite the shared offline default.
# --dry-run looks up IDs without uploading; --task-name TASK_NAME selects a run.
python src/log_finished_runs.py \
    --project "${WANDB_PROJECT}" \
    --mode online \
    "$@"
