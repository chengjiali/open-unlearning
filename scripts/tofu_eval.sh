#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"

LR="" # Empty uses the shared LR sweep; e.g. "1e-5" selects one rate.
DEVICE="" # Empty uses shared devices; e.g. "2" selects one GPU.

for split in "${tofu_splits[@]}"; do
    read -r forget_split holdout_split retain_split <<< "${split}"

    for model in "${tofu_models[@]}"; do
        for trainer in "${trainers[@]}"; do
            for lr in "${LR:-${learning_rates[@]}}"; do
                task_name="tofu_${model}_${forget_split}_${trainer}-lr${lr}"

                if should_eval "${task_name}"; then
                    echo "${task_name}: evaluating"
                    eval "${task_name}"
                fi
            done
        done
    done
done
