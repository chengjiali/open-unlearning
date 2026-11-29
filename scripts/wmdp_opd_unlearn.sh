#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"
opd_cuda_visible_devices="0,2,3,4" # Empty uses shared defaults; e.g. "0,2" selects two GPUs.

echo "Master Port: ${MASTER_PORT}"

opd_experiment_names=(
    "opd_original_reversed"
)
for data_split in "${wmdp_data_splits[@]}"; do
    for model in "${wmdp_models[@]}"; do
        for experiment in "${opd_experiment_names[@]}"; do
            teacher_name="${experiment#opd_}"
            teacher_slug="${teacher_name//_/-}"
            task_name="wmdp_${model}_${data_split}_OPD-${teacher_slug}"

            if ! opd_config_ready wmdp "${experiment}"; then
                echo "${task_name}: skipped; set forget_teacher_path in configs/experiment/unlearn/wmdp/${experiment}.yaml"
                continue
            fi
            if should_train "${task_name}"; then
                echo "${task_name}: training"
                opd_train "${task_name}" "${experiment}"
            fi
        done
    done
done
