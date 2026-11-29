#!/usr/bin/env bash

set -euo pipefail

source "scripts/config.sh"
opd_cuda_visible_devices="0,1,3,4" # Empty uses shared defaults; e.g. "0,2" selects two GPUs.

opd_experiment_names=(
    "opd_gold_retrained"
    "opd_original_reversed"
    # "opd_external_scope_behavior"
    # "opd_privileged_full_forget"
    # "opd_privileged_scope_behavior"
)
for split in "${tofu_splits[@]}"; do
    read -r forget_split holdout_split retain_split <<< "${split}"

    for model in "${tofu_models[@]}"; do
        for experiment in "${opd_experiment_names[@]}"; do
            teacher_name="${experiment#opd_}"
            teacher_slug="${teacher_name//_/-}"
            task_name="tofu_${model}_${forget_split}_OPD-${teacher_slug}"

            teacher_path=""
            case "${experiment}" in
                opd_gold_retrained)
                    teacher_path="open-unlearning/tofu_${model}_${retain_split}"
                    ;;
                opd_external_scope_behavior)
                    echo "${task_name}: skipped; no external teacher checkpoint was supplied"
                    continue
                    ;;
            esac
            if ! opd_config_ready tofu "${experiment}"; then
                echo "${task_name}: skipped; set forget_teacher_path in configs/experiment/unlearn/tofu/${experiment}.yaml"
                continue
            fi
            if should_train "${task_name}"; then
                echo "${task_name}: training"
                opd_train "${task_name}" "${experiment}" "${teacher_path}"
            fi
        done
    done
done
