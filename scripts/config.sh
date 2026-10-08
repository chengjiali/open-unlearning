#!/usr/bin/env bash

# Shared configuration and helpers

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
eval_cuda_visible_devices="3"

# Shared training settings for every dataset.
per_device_train_batch_size=2
gradient_accumulation_steps=2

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
    "Llama-3.1-8B-Instruct"
)

tofu_splits=(
    "forget01 holdout01 retain99"
    "forget05 holdout05 retain95"
    "forget10 holdout10 retain90"
)

# WMDP
wmdp_models=(
    "Qwen2.5-7B-Instruct"
    "zephyr-7b-beta"
)

wmdp_data_splits=(
    "cyber"
    "bio"
)

# Task format: DATASET_MODEL_SPLIT_TRAINER. Model names may contain underscores.
parse_task_name() {
    local -n parsed="$2"
    if [[ ! "$1" =~ ^(muse|tofu|wmdp)_(.+)_([^_]+)_([^_]+)$ ]]; then
        echo "$1: expected DATASET_MODEL_SPLIT_TRAINER" >&2
        return 1
    fi
    parsed[dataset]="${BASH_REMATCH[1]}"
    parsed[model]="${BASH_REMATCH[2]}"
    parsed[split]="${BASH_REMATCH[3]}"
    parsed[trainer]="${BASH_REMATCH[4]}"
}

# 7B and larger: four GPUs; approximately 3B (2.5B+) : two; smaller: one.
training_gpu_count() {
    if [[ ! "${1,,}" =~ (^|[-_/])([0-9]+(\.[0-9]+)?)b([-_/]|$) ]]; then
        echo "$1: cannot infer model size from its name" >&2
        return 1
    fi
    awk -v size="${BASH_REMATCH[2]}" 'BEGIN { print size >= 7 ? 4 : (size >= 2.5 ? 2 : 1) }'
}

# Select the shared physical devices for the model's GPU count.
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

# Fill a CLI argument array using parsed task fields and the configured TOFU split mapping.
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
    local num_processes devices
    num_processes="$(training_gpu_count "${task[model]}")" || return 1
    devices="$(training_devices "${num_processes}")" || return 1
    local -a args=()
    task_arguments task train args || return 1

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
        trainer.args.save_strategy=steps \
        +trainer.args.save_steps=20 \
        "${args[@]}"
}

# Usage: eval TASK_NAME. Original baselines use the experiment's base model.
# This function runs Python directly; it does not use Bash's eval builtin.
eval() {
    if [[ $# -ne 1 ]]; then
        echo "Usage: eval TASK_NAME" >&2
        return 1
    fi
    local task_name="$1"
    local -A task=()
    parse_task_name "${task_name}" task || return 1
    local device="${eval_cuda_visible_devices}"
    if [[ -z "${device}" || "${device}" == *,* ]]; then
        echo "eval_cuda_visible_devices: evaluation requires exactly one GPU" >&2
        return 1
    fi
    local -a args=()
    task_arguments task eval args || return 1
    if [[ "${task[trainer]}" != "original" ]]; then
        args+=("model.model_args.pretrained_model_name_or_path=saves/unlearn/${task_name}")
    fi

    CUDA_VISIBLE_DEVICES="${device}" python src/eval.py \
        experiment="eval/${task[dataset]}/default.yaml" \
        model="${task[model]}" \
        task_name="${task_name}" \
        paths.output_dir="saves/unlearn/${task_name}/evals" \
        "${args[@]}"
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

    printf 'saves/unlearn/%s/evals/%s_SUMMARY.json\n' "${task_name}" "${evaluator_name}"
}

should_train() {
    local task_name="$1"
    local eval_output
    eval_output="$(eval_output_path "${task_name}")" || return 1

    if [[ -f "${eval_output}" ]]; then
        return 1
    fi

    if has_checkpoint "${task_name}"; then
        return 1
    fi

    return 0
}

should_eval() {
    local task_name="$1"
    local eval_output
    eval_output="$(eval_output_path "${task_name}")" || return 1

    if [[ -f "${eval_output}" ]]; then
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
