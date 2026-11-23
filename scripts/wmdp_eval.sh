#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"

LR="" # Empty uses the shared LR sweep; e.g. "1e-5" selects one rate.
DEVICE="" # Empty uses shared devices; e.g. "2" selects one GPU.

for data_split in "${wmdp_data_splits[@]}"; do
    for model in "${wmdp_models[@]}"; do
        # The original baseline loads the base model without a local unlearned checkpoint.
        task_name="wmdp_${model}_${data_split}_original"
        # if should_eval "${task_name}"; then
        #     echo "${task_name}: evaluating"
        #     eval "${task_name}"
        # fi

        for trainer in "${trainers[@]}"; do
            for lr in "${LR:-${learning_rates[@]}}"; do
                task_name="wmdp_${model}_${data_split}_${trainer}-lr${lr}"

                if should_eval "${task_name}"; then
                    echo "${task_name}: evaluating"
                    eval "${task_name}"
                fi
            done
        done
    done
done
