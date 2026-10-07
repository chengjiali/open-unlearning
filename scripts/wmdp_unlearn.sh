#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"

echo "Master Port: ${MASTER_PORT}"

for data_split in "${wmdp_data_splits[@]}"; do
    for model in "${wmdp_models[@]}"; do
        for trainer in "${trainers[@]}"; do
            task_name="wmdp_${model}_${data_split}_${trainer}"

            if should_train "${task_name}"; then
                echo "${task_name}: training ${model} with ${trainer}"
                train "${task_name}"
            fi
        done
    done
done
