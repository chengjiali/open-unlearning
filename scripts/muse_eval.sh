#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"

for data_split in "${muse_data_splits[@]}"; do
    for model in "${muse_models[@]}"; do
        for trainer in "${trainers[@]}"; do
            task_name="muse_${model}_${data_split}_${trainer}"

            if should_eval "${task_name}"; then
                echo "${task_name}: evaluating"
                eval "${task_name}"
            fi
        done
    done
done
