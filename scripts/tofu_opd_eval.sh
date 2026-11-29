#!/usr/bin/env bash

set -uo pipefail

source "scripts/config.sh"
opd_cuda_visible_devices="4" # Empty uses the shared default; e.g. "2" selects GPU 2.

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

            if [[ "${experiment}" == "opd_external_scope_behavior" ]]; then
                echo "${task_name}: skipped; no external teacher checkpoint was supplied"
                continue
            fi
            if ! opd_config_ready tofu "${experiment}"; then
                echo "${task_name}: skipped; set forget_teacher_path in configs/experiment/unlearn/tofu/${experiment}.yaml"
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
