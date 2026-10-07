#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"

for split in "${tofu_splits[@]}"; do
    read -r forget_split holdout_split retain_split <<< "${split}"

    for model in "${tofu_models[@]}"; do
        for trainer in "${trainers[@]}"; do
            task_name="tofu_${model}_${forget_split}_${trainer}"

            if should_eval "${task_name}"; then
                echo "${task_name}: evaluating"
                eval "${task_name}"
            fi
        done
    done
done
