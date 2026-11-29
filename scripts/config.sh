#!/usr/bin/env bash

# Shared configuration and helpers

# Use HTTP downloads to avoid the shared Xet chunk cache has mixed ownership.
export HF_HUB_DISABLE_XET=1

export WANDB_PROJECT="Unlearning - OPD"
export WANDB_MODE="offline"
# export NCCL_P2P_DISABLE=1
export MASTER_PORT="${MASTER_PORT:-$(python -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()")}"

# Shared trainers for all datasets.
trainers=(
    "GradDiff"
    "NPO"
    "SimNPO"
    "RMU"
    "UNDIAL"
    "SatImp"
)

# Shared GPU assignments for every dataset.
train_devices_7b="0,2,3,4"
train_devices_3b="3,4"
train_devices_small="3"
eval_cuda_visible_devices="4"

# Shared training settings for every dataset.
learning_rates=("5e-5" "1e-5" "5e-6")
global_train_batch_size=16
per_device_train_batch_size=2

# TOFU / MUSE: 10 epochs, save every 0.5 epoch.
num_train_epochs=5
epoch_save_steps=0.05

# WMDP: 500 optimizer steps, save every 20 steps.
wmdp_max_steps=500
wmdp_save_steps=20

# MUSE
muse_models=(
    "Llama-2-7b-hf"
)

muse_data_splits=(
    "News"
    "Books"
)

# TOFU
tofu_models=(
    "Llama-3.2-1B-Instruct"
    "Llama-3.2-3B-Instruct"
    # "Llama-3.1-8B-Instruct"
)

tofu_splits=(
    "forget01 holdout01 retain99"
    "forget05 holdout05 retain95"
    "forget10 holdout10 retain90"
)

# WMDP
wmdp_models=(
    "Phi-3.5-mini-instruct"
    "phi-1_5"
    "Qwen2.5-1.5B-Instruct"
    "Qwen2.5-3B-Instruct"
    "Qwen2.5-7B-Instruct"
    "zephyr-7b-beta"
)

wmdp_data_splits=(
    "cyber"
    "bio"
)

# Task format: DATASET_MODEL_SPLIT_TRAINER-lrLR.
# Also accept existing tasks without LR, including original baselines.
# Model names may contain underscores.
parse_task_name() {
    local -n parsed="$2"
    local name="$1"
    parsed[lr]=""
    if [[ "${name}" =~ -lr([0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?)$ ]]; then
        parsed[lr]="${BASH_REMATCH[1]}"
        name="${name%-lr*}"
    fi
    if [[ ! "${name}" =~ ^(muse|tofu|wmdp)_(.+)_([^_]+)_([^_]+)$ ]]; then
        echo "$1: expected DATASET_MODEL_SPLIT_TRAINER-lrLR" >&2
        return 1
    fi
    parsed[dataset]="${BASH_REMATCH[1]}"
    parsed[model]="${BASH_REMATCH[2]}"
    parsed[split]="${BASH_REMATCH[3]}"
    parsed[trainer]="${BASH_REMATCH[4]}"
}

# 7B and larger: four GPUs;
# approximately 3B (2.5B+): two;
# smaller: one.
training_gpu_count() {
    # Phi names encode versions rather than parameter counts.
    case "${1,,}" in
        phi-3.5-mini-instruct)
            echo 2
            return 0
            ;;
        phi-1_5)
            echo 1
            return 0
            ;;
    esac

    if [[ ! "${1,,}" =~ (^|[-_/])([0-9]+(\.[0-9]+)?)b([-_/]|$) ]]; then
        echo "$1: cannot infer model size from its name" >&2
        return 1
    fi

    awk -v size="${BASH_REMATCH[2]}" \
        'BEGIN { print size >= 7 ? 4 : (size >= 2.5 ? 2 : 1) }'
}

# Select physical devices for the model's GPU count.
training_devices() {
    case "$1" in
        4) printf '%s\n' "${train_devices_7b}" ;;
        2) printf '%s\n' "${train_devices_3b}" ;;
        1) printf '%s\n' "${train_devices_small}" ;;
        *)
            echo "Unsupported training GPU count: $1" >&2
            return 1
            ;;
    esac
}

# Compute gradient accumulation to maintain global batch size 16.
#
# Global batch size =
#   per_device_train_batch_size
#   * gradient_accumulation_steps
#   * num_processes
#
# 1 GPU: 2 * 8 * 1 = 16
# 2 GPUs: 2 * 4 * 2 = 16
# 4 GPUs: 2 * 2 * 4 = 16
training_gradient_accumulation_steps() {
    local num_processes="$1"
    local denominator=$((per_device_train_batch_size * num_processes))

    if (( global_train_batch_size % denominator != 0 )); then
        echo "Cannot achieve global batch size ${global_train_batch_size}" \
             "with ${num_processes} GPUs" >&2
        return 1
    fi

    echo $((global_train_batch_size / denominator))
}

# Fill CLI arguments using parsed task fields and TOFU split mapping.
task_arguments() {
    local -n fields="$1"
    local action="$2"
    local -n cli_args="$3"
    local split_tuple forget_split holdout_split retain_split

    case "${fields[dataset]}" in
        muse)
            cli_args+=(
                "data_split=${fields[split]}"
                "retain_logs_path=saves/eval/muse_${fields[model]}_${fields[split]}_retrain/MUSE_EVAL.json"
            )
            ;;
        tofu)
            for split_tuple in "${tofu_splits[@]}"; do
                read -r forget_split holdout_split retain_split <<< "${split_tuple}"

                if [[ "${forget_split}" == "${fields[split]}" ]]; then
                    cli_args+=(
                        "forget_split=${forget_split}"
                        "retain_logs_path=saves/eval/tofu_${fields[model]}_${retain_split}/TOFU_EVAL.json"
                    )

                    if [[ "${action}" == "train" ]]; then
                        cli_args+=(
                            "retain_split=${retain_split}"
                            "model.model_args.pretrained_model_name_or_path=open-unlearning/tofu_${fields[model]}_full"
                        )
                    else
                        cli_args+=("holdout_split=${holdout_split}")
                    fi
                    return 0
                fi
            done

            echo "Unknown TOFU split: ${fields[split]}" >&2
            return 1
            ;;
        wmdp)
            cli_args+=("data_split=${fields[split]}")

            if [[ "${action}" == "train" ]]; then
                cli_args+=("trainer.args.eval_strategy=no")
            fi
            ;;
    esac
}

# Usage: train TASK_NAME
train() {
    if [[ $# -ne 1 ]]; then
        echo "Usage: train TASK_NAME" >&2
        return 1
    fi
    local task_name="$1"
    local -A task=()
    parse_task_name "${task_name}" task || return 1
    if [[ "${task[trainer]}" == "original" ]]; then
        echo "${task_name}: original models are evaluation-only" >&2
        return 1
    fi
    local experiment="unlearn/${task[dataset]}/default.yaml"
    if [[ "${task[dataset]}" == "tofu" && "${task[trainer]}" == "DPO" ]]; then
        experiment="unlearn/tofu/idk.yaml"
    fi
    local num_processes devices gradient_accumulation_steps
    if [[ -n "${DEVICE:-}" ]]; then
        devices="${DEVICE}"
        if [[ ! "${devices}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
            echo "DEVICE: expected comma-separated GPU indices" >&2
            return 1
        fi
        local -a device_ids=()
        IFS=',' read -r -a device_ids <<< "${devices}"
        num_processes="${#device_ids[@]}"
    else
        num_processes="$(training_gpu_count "${task[model]}")" || return 1
        devices="$(training_devices "${num_processes}")" || return 1
    fi

    gradient_accumulation_steps="$(
        training_gradient_accumulation_steps "${num_processes}"
    )" || return 1

    local -a args=()
    task_arguments task train args || return 1
    if [[ -n "${task[lr]}" ]]; then
        args+=("trainer.args.learning_rate=${task[lr]}")
    fi

    # Dataset-specific training duration and checkpoint frequency.
    local -a schedule_args=()

    case "${task[dataset]}" in
        tofu|muse)
            schedule_args+=(
                "trainer.args.num_train_epochs=${num_train_epochs}"
                "trainer.args.save_strategy=steps"
                "+trainer.args.save_steps=${epoch_save_steps}"
            )
            ;;
        wmdp)
            schedule_args+=(
                "trainer.args.max_steps=${wmdp_max_steps}"
                "trainer.args.save_strategy=steps"
                "+trainer.args.save_steps=${wmdp_save_steps}"
            )
            ;;
    esac

    CUDA_VISIBLE_DEVICES="${devices}" accelerate launch \
        --config_file configs/accelerate/default_config.yaml \
        --main_process_port "${MASTER_PORT}" \
        --num_processes "${num_processes}" \
        src/train.py --config-name=unlearn.yaml \
        experiment="${experiment}" \
        model="${task[model]}" \
        trainer="${task[trainer]}" \
        task_name="${task_name}" \
        trainer.args.per_device_train_batch_size="${per_device_train_batch_size}" \
        trainer.args.gradient_accumulation_steps="${gradient_accumulation_steps}" \
        trainer.args.ddp_find_unused_parameters=true \
        trainer.args.gradient_checkpointing=true \
        "${schedule_args[@]}" \
        "${args[@]}"
}

# Return success when an OPD config can run without an unresolved checkpoint.
opd_config_ready() {
    if [[ $# -ne 2 ]]; then
        echo "Usage: opd_config_ready DATASET EXPERIMENT" >&2
        return 1
    fi
    local dataset="$1"
    local experiment="$2"
    local path="configs/experiment/unlearn/${dataset}/${experiment}.yaml"
    [[ -f "${path}" ]] || return 1
    ! grep -Fq 'forget_teacher_path: ???' "${path}"
}

# Usage: opd_train TASK_NAME [EXPERIMENT].
opd_train() {
    if [[ $# -lt 1 || $# -gt 3 ]]; then
        echo "Usage: opd_train TASK_NAME [EXPERIMENT] [TEACHER_PATH]" >&2
        return 1
    fi
    local task_name="$1"
    local -A task=()
    parse_task_name "${task_name}" task || return 1
    local experiment_name="${2:-opd_original_reversed}"
    local teacher_path="${3:-}"
    local experiment="unlearn/${task[dataset]}/${experiment_name}.yaml"
    local num_processes devices gradient_accumulation_steps
    if [[ -n "${opd_cuda_visible_devices:-}" ]]; then
        devices="${opd_cuda_visible_devices}"
        if [[ ! "${devices}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
            echo "opd_cuda_visible_devices: expected comma-separated GPU indices" >&2
            return 1
        fi
        local -a device_ids=()
        IFS=',' read -r -a device_ids <<< "${devices}"
        num_processes="${#device_ids[@]}"
    else
        num_processes="$(training_gpu_count "${task[model]}")" || return 1
        devices="$(training_devices "${num_processes}")" || return 1
    fi
    gradient_accumulation_steps="$(
        training_gradient_accumulation_steps "${num_processes}"
    )" || return 1

    local -a args=()
    task_arguments task train args || return 1
    if [[ "${task[dataset]}" == "muse" ]]; then
        local muse_split="${task[split],,}"
        args+=("model.model_args.pretrained_model_name_or_path=muse-bench/MUSE-${muse_split}_target")
    fi
    if [[ -n "${teacher_path}" ]]; then
        args+=("trainer.method_args.forget_teacher_path=${teacher_path}")
    fi
    local -a schedule_args=()
    case "${task[dataset]}" in
        tofu|muse)
            schedule_args+=(
                "trainer.args.num_train_epochs=${num_train_epochs}"
                "trainer.args.save_strategy=steps"
                "+trainer.args.save_steps=${epoch_save_steps}"
            )
            ;;
        wmdp)
            schedule_args+=(
                "trainer.args.max_steps=${wmdp_max_steps}"
                "trainer.args.save_strategy=steps"
                "+trainer.args.save_steps=${wmdp_save_steps}"
            )
            ;;
        *)
            echo "${task[dataset]}: OPD is not configured" >&2
            return 1
            ;;
    esac

    CUDA_VISIBLE_DEVICES="${devices}" accelerate launch \
        --config_file configs/accelerate/default_config.yaml \
        --main_process_port "${MASTER_PORT}" \
        --num_processes "${num_processes}" \
        src/train.py --config-name=unlearn.yaml \
        experiment="${experiment}" \
        model="${task[model]}" \
        trainer=OPD \
        task_name="${task_name}" \
        trainer.args.per_device_train_batch_size="${per_device_train_batch_size}" \
        trainer.args.gradient_accumulation_steps="${gradient_accumulation_steps}" \
        trainer.args.ddp_find_unused_parameters=true \
        trainer.args.gradient_checkpointing=true \
        "${schedule_args[@]}" \
        "${args[@]}"
}

# Usage: opd_eval TASK_NAME.
opd_eval() {
    if [[ $# -ne 1 ]]; then
        echo "Usage: opd_eval TASK_NAME" >&2
        return 1
    fi
    local eval_cuda_visible_devices="${opd_cuda_visible_devices:-${eval_cuda_visible_devices}}"
    eval "$1"
}

# Usage: eval TASK_NAME.
# Original baselines use the experiment's base model.
# This function runs Python directly, not Bash's eval builtin.
eval() {
    if [[ $# -ne 1 ]]; then
        echo "Usage: eval TASK_NAME" >&2
        return 1
    fi
    local task_name="$1"
    local -A task=()
    parse_task_name "${task_name}" task || return 1
    local device="${DEVICE:-${eval_cuda_visible_devices}}"
    if [[ -z "${device}" || "${device}" == *,* ]]; then
        echo "eval_cuda_visible_devices: evaluation requires exactly one GPU" >&2
        return 1
    fi
    local -a args=()
    task_arguments task eval args || return 1
    if [[ "${task[trainer]}" != "original" ]]; then
        args+=(
            "model.model_args.pretrained_model_name_or_path=saves/unlearn/${task_name}"
        )
    fi

    CUDA_VISIBLE_DEVICES="${device}" python src/eval.py \
        experiment="eval/${task[dataset]}/default.yaml" \
        model="${task[model]}" \
        task_name="${task_name}" \
        paths.output_dir="saves/unlearn/${task_name}/evals" \
        status_path="saves/unlearn/${task_name}/status.txt" \
        wandb_project="${WANDB_PROJECT}" \
        "${args[@]}"
}

# Usage: postlog TASK_NAME
# Log saved evaluation results to a matching W&B run, or create one for this task.
postlog() {
    if [[ $# -ne 1 ]]; then
        echo "Usage: postlog TASK_NAME" >&2
        return 1
    fi
    local task_name="$1"
    local -A task=()
    parse_task_name "${task_name}" task || return 1

    # Online mode is required to resume an existing server-side run.
    python src/log_finished_runs.py \
        --root saves/unlearn \
        --task-name "${task_name}" \
        --project "${WANDB_PROJECT}" \
        --mode online 
        # --dry-run
}

eval_output_path() {
    local task_name="$1"
    local evaluator_name

    case "${task_name}" in
        muse_*) evaluator_name="MUSE" ;;
        tofu_*) evaluator_name="TOFU" ;;
        wmdp_*) evaluator_name="LMEval" ;;
        *)
            echo "${task_name}: unknown dataset prefix; expected muse_, tofu_, or wmdp_" >&2
            return 1
            ;;
    esac

    printf 'saves/unlearn/%s/evals/%s_SUMMARY.json\n' \
        "${task_name}" "${evaluator_name}"
}

has_status() {
    local status_path="saves/unlearn/$1/status.txt"
    local stage="$2"

    [[ -f "${status_path}" ]] && \
        grep -Fxq -- "${stage^^}_COMPLETE" "${status_path}"
}

should_train() {
    local task_name="$1"
    local -A task=()
    parse_task_name "${task_name}" task || return 1

    [[ "${task[trainer]}" == "original" ]] && return 1

    if has_status "${task_name}" train || \
       has_status "${task_name}" eval; then
        return 1
    fi

    return 0
}

should_eval() {
    local task_name="$1"
    local -A task=()
    parse_task_name "${task_name}" task || return 1

    if has_status "${task_name}" eval; then
        return 1
    fi

    [[ "${task[trainer]}" == "original" ]] && return 0

    if ! has_status "${task_name}" train; then
        echo "${task_name}: training is not marked complete; do training first" >&2
        return 1
    fi

    if has_checkpoint "${task_name}"; then
        return 0
    fi

    echo "${task_name}: checkpoint not found; do training first"
    return 1
}

has_checkpoint() {
    local task_name="$1"
    local model_dir="saves/unlearn/${task_name}"
    local checkpoint_dir

    if [[ -f "${model_dir}/model.safetensors" || \
          -f "${model_dir}/model.safetensors.index.json" ]]; then
        return 0
    fi

    for checkpoint_dir in "${model_dir}"/checkpoint-*; do
        [[ -d "${checkpoint_dir}" ]] && return 0
    done

    return 1
}
