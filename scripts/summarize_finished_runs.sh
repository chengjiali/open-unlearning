#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"

# --dry-run writes local tables only. Otherwise create or update the same report.
python src/summarize_finished_runs.py --project "${WANDB_PROJECT}" "$@"
