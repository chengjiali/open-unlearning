#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"
opd_cuda_visible_devices="4" # Empty uses the shared default; e.g. "2" selects GPU 2.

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

            if [[ "${experiment}" == "opd_external_scope_behavior" ]]; then
                echo "${task_name}: skipped; no external teacher checkpoint was supplied"
                continue
            fi
            if ! opd_config_ready muse "${experiment}"; then
                echo "${task_name}: skipped; set forget_teacher_path in configs/experiment/unlearn/muse/${experiment}.yaml"
                continue
            fi
            if should_eval "${task_name}"; then
                echo "${task_name}: evaluating"
                opd_eval "${task_name}"
            fi
            # postlog "${task_name}"
        done
    done
done
