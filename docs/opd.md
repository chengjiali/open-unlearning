# OPD unlearning

The implementation follows [the teacher design](../opd_teacher_design.md).
`OPD` samples a fresh student response for each forget and retain prompt, then
compares next-token distributions on those sampled prefixes. The default loss is
full-vocabulary Jensen–Shannon divergence, averaged over response tokens. Prompt
and padding tokens are masked. The combined loss is
`gamma * forget_loss + alpha * retain_loss`.

The retain teacher is a frozen copy of the initial student. The experiment
configurations select the forget teacher:

| Experiment | Teacher | Forget objective |
| --- | --- | --- |
| `opd_original_reversed` | Frozen original | Maximize divergence |
| `opd_gold_retrained` | Gold retrained checkpoint | Minimize divergence |
| `opd_privileged_scope_behavior` | Frozen original with scope and behavior instructions | Minimize divergence |
| `opd_privileged_full_forget` | Frozen original with scope, answer, and behavior instructions | Minimize divergence |
| `opd_external_scope_behavior` | External checkpoint with scope and behavior instructions | Minimize divergence |

For TOFU, the question defines the forget scope and the answer supplies the full
forgotten content. The scope-behavior experiment inserts only the scope and behavior instructions into the
teacher's final user message. The full-forget experiment adds the answer. The teacher response tokens are
copied directly from the student rollout, preserving token IDs. The deployed
student uses the normal prompt.

## Run

From the repository root in the project Python environment:

```bash
python src/train.py --config-name=unlearn.yaml \
  experiment=unlearn/tofu/opd_privileged_scope_behavior \
  task_name=tofu_opd_privileged_scope_behavior \
  trainer.args.save_strategy=epoch
```

The original-reversed and privileged-full-forget experiments use the same command with their experiment name. The gold-retrained and external experiments require an
explicit checkpoint:

```bash
python src/train.py --config-name=unlearn.yaml \
  experiment=unlearn/tofu/opd_gold_retrained \
  task_name=tofu_opd_gold_retrained \
  trainer.method_args.forget_teacher_path=/path/to/retrained_checkpoint \
  trainer.args.save_strategy=epoch
```

For the external experiment, select `opd_external_scope_behavior` and supply the stronger model's checkpoint. External and
retrained teachers must have identical token-to-ID mappings, compatible special
IDs, and the same output vocabulary size as the student. Their logits are
available locally through `AutoModelForCausalLM`. Checkpoints must match the
chosen model and retain split.

Sampling defaults are `max_new_tokens=64`, `temperature=1.0`, `top_p=1.0`, and
`top_k=0`. `on_policy_prefix` with a positive `prefix_length` limits the sampled
response length. Generation uses the checkpoint's EOS IDs, including multiple
chat stopping tokens. Sequences exceeding model context limits fail explicitly.

Training batches student generation across all microbatches of one optimizer
step, including both forget and retain prompts when their generation lengths
match. Rollouts are generated before any loss graph is built, then split back
into the original training microbatches. With two examples per GPU and four
accumulation steps, this makes one generation call for 16 prompts per GPU
instead of eight calls for two prompts. Training batch sizes, loss weights,
teacher contexts, and token masking are preserved. Different forget and retain
generation lengths use separate generation batches. Larger generation batches
need more KV-cache memory and can produce different random samples.

This follows TRL's `DistillationTrainer` accumulation-batch generation pattern,
using `trl.trainer.utils.pad` and `split_tensor_dict` from TRL 0.23.1. OPD keeps
its existing Trainer hierarchy and dataloader. Sampling starts in `training_step`
after Trainer restores checkpoint RNG state; completions are refreshed for each
optimizer step. Partial accumulation batches and uneven final microbatches keep
all their examples. Direct loss/evaluation calls generate their own rollouts.

## vLLM rollouts

`trainer.method_args.use_vllm` defaults to `true`. OPD starts a local vLLM
server on physical GPU `1` (`vllm_device`) for each experiment and stops it when
training finishes or raises an error. Training's `CUDA_VISIBLE_DEVICES` must
exclude that GPU. The existing launch scripts' shared GPU assignments exclude
GPU 1. The server log is saved as `vllm-server.log` in the run's output directory.

Install the optional backend in the project environment using
`uv sync --locked --inexact --extra vllm`. It uses TRL 0.23.1 and vLLM 0.10.2
with the project's Torch 2.8 runtime. Setting
`trainer.method_args.use_vllm=false` uses the existing Hugging Face generation
path, including accumulation-batch rollouts, without starting or importing vLLM.
The switch can also be edited directly in `configs/trainer/OPD.yaml`.

Before each optimizer step's first rollout, all training ranks participate in
student-weight synchronization. ZeRO-3 gathers one parameter at a time; TRL's
`VLLMClient` and `WeightSyncWorkerExtension` transfer it to the server. Prefix
caches are cleared after synchronization. Rollout prompts and responses are sent
as token IDs, preserving special tokens and corpus prefixes without a text
decode/re-encode round trip. Teacher logits and the OPD loss are computed by the
existing training code on these student-generated trajectories.

`vllm_gpu_memory_utilization` defaults to 0.85 on the dedicated GPU, and
`vllm_max_model_len` defaults to 2048 (student prompt plus completion). Increase
the latter for longer student contexts. Initial server startup can take a few
minutes; `vllm_server_timeout` defaults to 300 seconds. This backend currently
supports full-parameter models with DDP or DeepSpeed on a single training node.

## Diagnostics and interpretation

Privileged teachers are compared with the original model before the first
optimizer update and at logging steps, once per step. Metrics include
`opd/teacher_vs_original_kl`, the fraction of changed top tokens, and forgotten
answer **first-token** probability and rank for both distributions at the initial
response state. The KL and top-token comparison cover all sampled response states.
First-token metrics are a limited proxy: they do not measure whole-answer
likelihood, leakage, or over-refusal. Use the TOFU evaluation suite for downstream
unlearning and utility measurements.

The original-reversed experiment applies the specified sign reversal directly. If student and original teacher
have identical distributions, the divergence gradient is zero; the negative sign
alone cannot initiate learning at that stationary point. Student sampling alone
does not change this property. This matters when interpreting a run started
from the original checkpoint.

`include_opd_metadata` defaults to false in datasets; privileged teacher experiments enable it for forget
examples. Custom privileged datasets must supply nonempty `opd_forget_scope` and
`opd_forget_content` strings and a prompt whose final user boundary matches
`model.template_args.user_start_tag`. The scope-behavior experiment carries answer metadata only for the
first-token diagnostic. Full-forget prompting requires nonempty content.

## Verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_opd.py -v
```

Tests use tiny random CPU models and local checkpoints, with no model downloads.
They check teacher freezing, optimization direction, prompt and response alignment,
EOS masking, configuration composition, optional metadata, and a real Trainer
optimization step. They do not establish unlearning quality or validate distributed
GPU execution.
