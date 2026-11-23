#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"

LR="" # Empty uses the shared LR sweep; e.g. "1e-5" selects one rate.
DEVICE="" # Empty uses shared devices; e.g. "0,2" selects two GPUs.

echo "Master Port: ${MASTER_PORT}"

for data_split in "${muse_data_splits[@]}"; do
    for model in "${muse_models[@]}"; do
        for trainer in "${trainers[@]}"; do
            for lr in "${LR:-${learning_rates[@]}}"; do
                task_name="muse_${model}_${data_split}_${trainer}-lr${lr}"

                if should_train "${task_name}"; then
                    echo "${task_name}: training ${model} with ${trainer}, LR=${lr}"
                    train "${task_name}"
                fi
            done
        done
    done
done
