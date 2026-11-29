#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"

LR="" # Empty uses default
DEVICE="" # Empty uses default

echo "Master Port: ${MASTER_PORT}"

for split in "${tofu_splits[@]}"; do
    read -r forget_split holdout_split retain_split <<< "${split}"

    for model in "${tofu_models[@]}"; do
        for trainer in "${trainers[@]}"; do
            for lr in "${LR:-${learning_rates[@]}}"; do
                task_name="tofu_${model}_${forget_split}_${trainer}-lr${lr}"

                if should_train "${task_name}"; then
                    echo "${task_name}: training ${model} with ${trainer}, LR=${lr}"
                    train "${task_name}"
                fi
            done
        done
    done
done
