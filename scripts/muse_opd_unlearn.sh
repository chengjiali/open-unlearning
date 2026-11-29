#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"
opd_cuda_visible_devices="0,2,3,4" # Empty uses shared defaults; e.g. "0,2" selects two GPUs.

echo "Master Port: ${MASTER_PORT}"

opd_experiment_names=(
    "opd_gold_retrained"
    "opd_original_reversed"
)
for data_split in "${muse_data_splits[@]}"; do
    for model in "${muse_models[@]}"; do
        for experiment in "${opd_experiment_names[@]}"; do
            teacher_name="${experiment#opd_}"
            teacher_slug="${teacher_name//_/-}"
            task_name="muse_${model}_${data_split}_OPD-${teacher_slug}"

            teacher_path=""
            if [[ "${experiment}" == "opd_gold_retrained" ]]; then
                teacher_path="muse-bench/MUSE-${data_split,,}_retrain"
            fi
            if ! opd_config_ready muse "${experiment}"; then
                echo "${task_name}: skipped; set forget_teacher_path in configs/experiment/unlearn/muse/${experiment}.yaml"
                continue
            fi
            if should_train "${task_name}"; then
                echo "${task_name}: training"
                opd_train "${task_name}" "${experiment}" "${teacher_path}"
            fi
        done
    done
done
