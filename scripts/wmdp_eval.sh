#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"

for data_split in "${wmdp_data_splits[@]}"; do
    for model in "${wmdp_models[@]}"; do
        # The original baseline loads the base model without a local unlearned checkpoint.
        task_name="wmdp_${model}_${data_split}_original"
        if [[ ! -f "$(eval_output_path "${task_name}")" ]]; then
            echo "${task_name}: evaluating"
            eval "${task_name}"
        fi

        for trainer in "${trainers[@]}"; do
            task_name="wmdp_${model}_${data_split}_${trainer}"

            if should_eval "${task_name}"; then
                echo "${task_name}: evaluating"
                eval "${task_name}"
            fi
        done
    done
done
