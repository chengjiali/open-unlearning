#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"

LR="" # Empty uses the shared LR sweep; e.g. "1e-5" selects one rate.
DEVICE="" # Empty uses shared devices; e.g. "2" selects one GPU.

for data_split in "${muse_data_splits[@]}"; do
    for model in "${muse_models[@]}"; do
        for trainer in "${trainers[@]}"; do
            for lr in "${LR:-${learning_rates[@]}}"; do
                task_name="muse_${model}_${data_split}_${trainer}-lr${lr}"

                if should_eval "${task_name}"; then
                    echo "${task_name}: evaluating"
                    eval "${task_name}"
                fi
            done
        done
    done
done
