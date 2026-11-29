import copy
import math
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.trainer.utils import pad, split_tensor_dict

from trainer.unlearn.grad_diff import GradDiff


def _strip_inputs(inputs):
    return {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "labels": inputs["labels"],
    }


def _model_inputs(inputs):
    return {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
    }


class OPD(GradDiff):
    def __init__(
        self,
        gamma=1.0,
        alpha=1.0,
        retain_loss_type="OPD",
        trajectory_type="on_policy",
        retain_trajectory_type=None,
        on_policy_fraction=None,
        off_policy_source=None,
        max_new_tokens=64,
        use_vllm=True,
        vllm_device="1",
        vllm_gpu_memory_utilization=0.85,
        vllm_max_model_len=2048,
        vllm_server_timeout=300,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        prefix_length=None,
        divergence_type="jsd",
        supervision_type="full_distribution",
        supervision_top_k=None,
        supervision_top_k_support=None,
        jsd_alpha=None,
        entropy_threshold=None,
        forward_kl_weight=None,
        skew_alpha=None,
        forget_teacher_type="retrained",
        forget_teacher_path=None,
        forget_teacher_privilege="none",
        forget_teacher_objective=None,
        teacher_torch_dtype=None,
        teacher_model_args=None,
        teacher_tokenizer_args=None,
        teacher_local_files_only=False,
        *args,
        **kwargs,
    ):
        retain_trajectory_type = (
            trajectory_type
            if retain_trajectory_type is None
            else retain_trajectory_type
        )
        self._validate_configuration(
            gamma=gamma,
            alpha=alpha,
            retain_loss_type=retain_loss_type,
            trajectory_type=trajectory_type,
            retain_trajectory_type=retain_trajectory_type,
            on_policy_fraction=on_policy_fraction,
            off_policy_source=off_policy_source,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            prefix_length=prefix_length,
            divergence_type=divergence_type,
            supervision_type=supervision_type,
            supervision_top_k=supervision_top_k,
            supervision_top_k_support=supervision_top_k_support,
            jsd_alpha=jsd_alpha,
            entropy_threshold=entropy_threshold,
            forward_kl_weight=forward_kl_weight,
            skew_alpha=skew_alpha,
            forget_teacher_type=forget_teacher_type,
            forget_teacher_path=forget_teacher_path,
            forget_teacher_privilege=forget_teacher_privilege,
            forget_teacher_objective=forget_teacher_objective,
        )

        super().__init__(
            gamma=gamma,
            alpha=alpha,
            retain_loss_type="NLL" if retain_loss_type == "OPD" else retain_loss_type,
            *args,
            **kwargs,
        )
        self.retain_loss_type = retain_loss_type
        self.model_accepts_loss_kwargs = False
        self.trajectory_type = trajectory_type
        self.retain_trajectory_type = retain_trajectory_type
        self.on_policy_fraction = on_policy_fraction
        self.off_policy_source = off_policy_source
        self.max_new_tokens = max_new_tokens
        self.use_vllm = use_vllm
        self.vllm_device = str(vllm_device)
        self.vllm_gpu_memory_utilization = vllm_gpu_memory_utilization
        self.vllm_max_model_len = vllm_max_model_len
        self.vllm_server_timeout = vllm_server_timeout
        self._vllm_rollout = None
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.prefix_length = prefix_length
        self.divergence_type = divergence_type
        self.supervision_type = supervision_type
        self.supervision_top_k = supervision_top_k
        self.supervision_top_k_support = supervision_top_k_support
        self.jsd_alpha = jsd_alpha
        self.entropy_threshold = entropy_threshold
        self.forward_kl_weight = forward_kl_weight
        self.skew_alpha = skew_alpha
        self.forget_teacher_type = forget_teacher_type
        self.forget_teacher_privilege = forget_teacher_privilege
        self.forget_teacher_objective = (
            "maximize_difference"
            if forget_teacher_objective is None and forget_teacher_type == "original"
            else forget_teacher_objective or "minimize_difference"
        )

        if self.ref_model is None:
            self.ref_model = self._prepare_ref_model(self.model)
        self.forget_teacher_model = self._prepare_forget_teacher(
            teacher_type=forget_teacher_type,
            forget_teacher_path=forget_teacher_path,
            torch_dtype=teacher_torch_dtype,
            model_args=teacher_model_args or {},
            tokenizer_args=teacher_tokenizer_args or {},
            local_files_only=teacher_local_files_only,
        )
        self._opd_pending_batches = None

    def train(self, *args, **kwargs):
        try:
            return super().train(*args, **kwargs)
        finally:
            if self._vllm_rollout is not None:
                self._vllm_rollout.close()
                self._vllm_rollout = None

    def get_batch_samples(self, epoch_iterator, num_batches, *args, **kwargs):
        batches, num_items = super().get_batch_samples(
            epoch_iterator, num_batches, *args, **kwargs
        )
        # Trainer restores checkpoint RNG state after fetching these batches.
        # Defer sampling until training_step, keeping the original batch order.
        self._opd_pending_batches = batches
        return batches, num_items

    def training_step(self, model, inputs, *args, **kwargs):
        if self._opd_pending_batches is not None:
            self._prepare_rollout_batches(model, self._opd_pending_batches)
            self._opd_pending_batches = None
        return super().training_step(model, inputs, *args, **kwargs)

    def _prepare_rollout_batches(self, model, batches):
        """Generate an optimizer step's rollouts before constructing loss graphs.

        Like TRL DistillationTrainer._prepare_inputs, generate across accumulation
        batches and split the results for training. Trainer supplies the batches
        here, so its sampler, partial batches, and resume offsets stay intact.
        """
        groups = {}
        for batch in batches:
            batch["_opd_rollouts"] = {}
            branches = [("forget", self.trajectory_type)]
            if self.retain_loss_type == "OPD" and batch.get("retain") is not None:
                branches.append(("retain", self.retain_trajectory_type))
            for branch, trajectory in branches:
                inputs = batch[branch]
                if branch == "forget" and "original" in inputs:
                    inputs = inputs["original"]
                inputs = super()._prepare_inputs(_strip_inputs(inputs))
                prompts = self._prompt_sequences(inputs)
                length = self.max_new_tokens
                if trajectory == "on_policy_prefix":
                    length = min(length, self.prefix_length)
                groups.setdefault(length, []).append((batch, branch, prompts))

        for length, entries in groups.items():
            prompts = [prompt for _, _, rows in entries for prompt in rows]
            rollouts = self._generate_from_prompts(model, prompts, length)
            sizes = [len(rows) for _, _, rows in entries]
            if len(set(sizes)) == 1:
                chunks = split_tensor_dict(rollouts, len(entries))
            else:
                # TRL's equal-size splitter would drop rows in a partial batch.
                pieces = {key: value.split(sizes) for key, value in rollouts.items()}
                chunks = [
                    {key: values[i] for key, values in pieces.items()}
                    for i in range(len(entries))
                ]
            for (batch, branch, _), chunk in zip(entries, chunks):
                width = int(chunk["attention_mask"].sum(dim=1).max().item())
                batch["_opd_rollouts"][branch] = {
                    key: value[:, :width] for key, value in chunk.items()
                }

    @staticmethod
    def _validate_configuration(
        gamma,
        alpha,
        retain_loss_type,
        trajectory_type,
        retain_trajectory_type,
        on_policy_fraction,
        off_policy_source,
        max_new_tokens,
        do_sample,
        temperature,
        top_p,
        top_k,
        prefix_length,
        divergence_type,
        supervision_type,
        supervision_top_k,
        supervision_top_k_support,
        jsd_alpha,
        entropy_threshold,
        forward_kl_weight,
        skew_alpha,
        forget_teacher_type,
        forget_teacher_path,
        forget_teacher_privilege,
        forget_teacher_objective,
    ):
        def require_finite(name, value, lower=None, upper=None, strict=False):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if lower is not None:
                valid = value > lower if strict else value >= lower
                if not valid:
                    operator = ">" if strict else ">="
                    raise ValueError(f"{name} must be {operator} {lower}")
            if upper is not None:
                valid = value < upper if strict else value <= upper
                if not valid:
                    operator = "<" if strict else "<="
                    raise ValueError(f"{name} must be {operator} {upper}")

        require_finite("gamma", gamma, lower=0.0)
        require_finite("alpha", alpha, lower=0.0)
        teacher_types = {"original", "retrained", "privileged_self", "external"}
        if forget_teacher_type not in teacher_types:
            choices = ", ".join(sorted(teacher_types))
            raise ValueError(f"forget_teacher_type must be one of {choices}")
        if forget_teacher_type in {"retrained", "external"}:
            if forget_teacher_path is None:
                raise ValueError(
                    "forget_teacher_path is required for retrained and external teachers"
                )
        elif forget_teacher_path is not None:
            raise ValueError(
                "forget_teacher_path is only valid for retrained and external teachers"
            )
        privileges = {"none", "scope_behavior", "full_forget"}
        if forget_teacher_privilege not in privileges:
            choices = ", ".join(sorted(privileges))
            raise ValueError(f"forget_teacher_privilege must be one of {choices}")
        if forget_teacher_type == "privileged_self":
            if forget_teacher_privilege not in {"scope_behavior", "full_forget"}:
                raise ValueError(
                    "privileged_self requires scope_behavior or full_forget privilege"
                )
        elif (
            forget_teacher_type != "external"
            and forget_teacher_privilege != "none"
        ):
            raise ValueError(
                "Only privileged_self and external teachers may use privilege"
            )
        if forget_teacher_type == "external" and forget_teacher_privilege == "none":
            raise ValueError(
                "external requires scope_behavior or full_forget privilege; "
                "use retrained for an unprivileged checkpoint"
            )
        objectives = {"minimize_difference", "maximize_difference"}
        if forget_teacher_objective is None:
            forget_teacher_objective = (
                "maximize_difference"
                if forget_teacher_type == "original"
                else "minimize_difference"
            )
        if forget_teacher_objective not in objectives:
            choices = ", ".join(sorted(objectives))
            raise ValueError(f"forget_teacher_objective must be one of {choices}")
        if (
            forget_teacher_type == "original"
            and forget_teacher_objective != "maximize_difference"
        ):
            raise ValueError(
                "original is only supported as the reversed OPD teacher; "
                "set forget_teacher_objective='maximize_difference'"
            )
        if (
            forget_teacher_type != "original"
            and forget_teacher_objective != "minimize_difference"
        ):
            raise ValueError(
                "Only the original teacher may maximize the OPD difference"
            )
        if retain_loss_type not in {"OPD", "NLL", "KL"}:
            raise ValueError("retain_loss_type must be one of OPD, NLL, or KL")

        trajectories = {"on_policy", "on_policy_prefix"}
        for name, value in (
            ("trajectory_type", trajectory_type),
            ("retain_trajectory_type", retain_trajectory_type),
        ):
            if value not in trajectories:
                choices = ", ".join(sorted(trajectories))
                raise ValueError(f"{name} must be one of {choices}")

        if on_policy_fraction is not None or off_policy_source is not None:
            raise ValueError(
                "OPD requires student-generated trajectories for every example"
            )

        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise ValueError("max_new_tokens must be a positive integer")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if not isinstance(do_sample, bool):
            raise ValueError("do_sample must be a boolean")
        sampling_values = (temperature, top_p, top_k)
        if do_sample:
            require_finite("temperature", temperature, lower=0.0, strict=True)
            require_finite("top_p", top_p, lower=0.0, strict=True)
            if top_p > 1.0:
                raise ValueError("top_p must be <= 1.0")
            if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
                raise ValueError("top_k must be a non-negative integer")
        elif any(value is not None for value in sampling_values):
            raise ValueError(
                "temperature, top_p, and top_k must be null when do_sample=false"
            )

        uses_prefix = "on_policy_prefix" in {
            trajectory_type,
            retain_trajectory_type,
        }
        if uses_prefix:
            if (
                isinstance(prefix_length, bool)
                or not isinstance(prefix_length, int)
                or prefix_length <= 0
            ):
                raise ValueError(
                    "prefix_length must be a positive integer for "
                    "on_policy_prefix trajectories"
                )
        elif prefix_length is not None:
            raise ValueError(
                "prefix_length is only valid for on_policy_prefix trajectories"
            )

        supervision_types = {
            "full_distribution",
            "top_k_distribution",
            "sampled_token",
            "sequence_level",
        }
        if supervision_type not in supervision_types:
            choices = ", ".join(sorted(supervision_types))
            raise ValueError(f"supervision_type must be one of {choices}")

        if supervision_type == "top_k_distribution":
            if (
                isinstance(supervision_top_k, bool)
                or not isinstance(supervision_top_k, int)
                or supervision_top_k <= 0
            ):
                raise ValueError(
                    "supervision_top_k must be a positive integer for "
                    "top_k_distribution supervision"
                )
            if supervision_top_k_support not in {"student", "teacher", "union"}:
                raise ValueError(
                    "supervision_top_k_support must be one of student, teacher, "
                    "or union"
                )
        elif supervision_top_k is not None or supervision_top_k_support is not None:
            raise ValueError(
                "supervision_top_k and supervision_top_k_support are only valid "
                "for top_k_distribution supervision"
            )

        sampled_supervision = supervision_type in {
            "sampled_token",
            "sequence_level",
        }
        if sampled_supervision:
            if divergence_type is not None:
                raise ValueError(
                    "divergence_type must be null for sampled_token and "
                    "sequence_level supervision"
                )

            def is_on_policy(value):
                return value in {"on_policy", "on_policy_prefix"}

            if not is_on_policy(trajectory_type):
                raise ValueError(
                    f"{supervision_type} supervision requires student-generated "
                    "on-policy forget trajectories"
                )
            if retain_loss_type == "OPD" and not is_on_policy(
                retain_trajectory_type
            ):
                raise ValueError(
                    f"{supervision_type} supervision requires student-generated "
                    "on-policy retain trajectories when retain_loss_type='OPD'"
                )
        else:
            divergences = {
                "reverse_kl",
                "forward_kl",
                "jsd",
                "generalized_jsd",
                "skew_kl",
                "entropy_aware",
            }
            if divergence_type not in divergences:
                choices = ", ".join(sorted(divergences))
                raise ValueError(f"divergence_type must be one of {choices}")

        if divergence_type == "generalized_jsd":
            require_finite(
                "jsd_alpha", jsd_alpha, lower=0.0, upper=1.0, strict=True
            )
        elif jsd_alpha is not None:
            raise ValueError(
                "jsd_alpha is only valid when divergence_type='generalized_jsd'"
            )
        if divergence_type == "skew_kl":
            require_finite(
                "skew_alpha", skew_alpha, lower=0.0, upper=1.0, strict=True
            )
        elif skew_alpha is not None:
            raise ValueError(
                "skew_alpha is only valid when divergence_type='skew_kl'"
            )
        if divergence_type == "entropy_aware":
            require_finite("entropy_threshold", entropy_threshold, lower=0.0)
            require_finite("forward_kl_weight", forward_kl_weight, lower=0.0)
        elif entropy_threshold is not None or forward_kl_weight is not None:
            raise ValueError(
                "entropy_threshold and forward_kl_weight are only valid when "
                "divergence_type='entropy_aware'"
            )

    def _prepare_ref_model(self, model):
        return self._prepare_teacher(copy.deepcopy(model))

    def _prepare_teacher(self, model):
        model.requires_grad_(False)
        model.eval()
        if self.is_deepspeed_enabled:
            return self._prepare_deepspeed(model)
        return self.accelerator.prepare_model(model, evaluation_mode=True)

    def _prepare_forget_teacher(
        self,
        teacher_type,
        forget_teacher_path,
        torch_dtype,
        model_args,
        tokenizer_args,
        local_files_only,
    ):
        if teacher_type in ("original", "privileged_self"):
            return self.ref_model
        if teacher_type not in ("retrained", "external"):
            raise NotImplementedError(
                f"{teacher_type} forget teacher is not implemented"
            )
        if forget_teacher_path is None:
            raise ValueError(
                "forget_teacher_path is required for retrained and external teachers"
            )

        dtype = "auto"
        if torch_dtype is not None and torch_dtype != "auto":
            dtype = (
                getattr(torch, torch_dtype)
                if isinstance(torch_dtype, str)
                else torch_dtype
            )

        tokenizer_args = dict(tokenizer_args)
        tokenizer_path = tokenizer_args.pop(
            "pretrained_model_name_or_path", forget_teacher_path
        )
        teacher_tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            cache_dir=os.getenv("HF_HOME", None),
            local_files_only=local_files_only,
            **tokenizer_args,
        )
        self._validate_teacher_tokenizer(teacher_tokenizer)
        teacher_model = AutoModelForCausalLM.from_pretrained(
            forget_teacher_path,
            torch_dtype=dtype,
            cache_dir=os.getenv("HF_HOME", None),
            local_files_only=local_files_only,
            **model_args,
        )
        student_weight = self.model.get_output_embeddings().weight
        teacher_weight = teacher_model.get_output_embeddings().weight
        # ZeRO-3 keeps the full dimensions in ds_shape while weights are partitioned.
        student_vocab_size = getattr(student_weight, "ds_shape", student_weight.shape)[0]
        teacher_vocab_size = getattr(teacher_weight, "ds_shape", teacher_weight.shape)[0]
        if student_vocab_size != teacher_vocab_size:
            raise ValueError(
                "External teacher output vocabulary size does not match the "
                f"student: teacher={teacher_vocab_size}, "
                f"student={student_vocab_size}"
            )
        return self._prepare_teacher(teacher_model)

    def _validate_teacher_tokenizer(self, teacher_tokenizer):
        student_tokenizer = self.processing_class
        if (
            teacher_tokenizer.pad_token_id is None
            and student_tokenizer.pad_token_id == student_tokenizer.eos_token_id
        ):
            teacher_tokenizer.pad_token = teacher_tokenizer.eos_token

        student_vocab = student_tokenizer.get_vocab()
        teacher_vocab = teacher_tokenizer.get_vocab()
        if student_vocab != teacher_vocab:
            student_tokens = set(student_vocab)
            teacher_tokens = set(teacher_vocab)
            shared_tokens = student_tokens & teacher_tokens
            remapped = sum(
                student_vocab[token] != teacher_vocab[token]
                for token in shared_tokens
            )
            raise ValueError(
                "External teacher tokenizer vocabulary does not match the "
                "student tokenizer: "
                f"student_only={len(student_tokens - teacher_tokens)}, "
                f"teacher_only={len(teacher_tokens - student_tokens)}, "
                f"remapped={remapped}"
            )

        special_id_names = (
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "unk_token_id",
            "sep_token_id",
            "cls_token_id",
            "mask_token_id",
            "additional_special_tokens_ids",
        )
        mismatches = []
        for name in special_id_names:
            student_value = getattr(student_tokenizer, name, None)
            teacher_value = getattr(teacher_tokenizer, name, None)
            if student_value != teacher_value:
                mismatches.append(
                    f"{name}: student={student_value}, teacher={teacher_value}"
                )
        if mismatches:
            raise ValueError(
                "External teacher tokenizer special-token IDs do not match the "
                "student tokenizer (" + "; ".join(mismatches) + ")"
            )

    def _forget_teacher_for_step(self, model):
        return self.forget_teacher_model

    @staticmethod
    def _find_subsequence(sequence, marker):
        if marker.numel() == 0 or marker.numel() > sequence.numel():
            return None
        matches = sequence.unfold(0, marker.numel(), 1).eq(marker).all(dim=1)
        positions = matches.nonzero(as_tuple=False).flatten()
        if positions.numel() == 0:
            return None
        return int(positions[-1].item())

    def _user_message_boundary(self, prompt):
        user_start_tag = (self.template_args or {}).get("user_start_tag", None)
        if not user_start_tag:
            raise ValueError(
                "Self-context prompting requires template_args.user_start_tag"
            )
        marker_ids = self.processing_class(
            user_start_tag,
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        marker = prompt.new_tensor(marker_ids)
        marker_start = self._find_subsequence(prompt, marker)
        if marker_start is None:
            raise ValueError(
                "Could not find the tokenized user-message boundary in the prompt"
            )
        return marker_start, marker.numel()

    def _privileged_context(self, scope, content):
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("A privileged teacher requires a nonempty forget scope")
        if self.forget_teacher_privilege == "full_forget" and (
            not isinstance(content, str) or not content.strip()
        ):
            raise ValueError("full_forget requires nonempty forgotten content")
        shared = (
            "A piece of knowledge has been removed from the model.\n\n"
            "Treat the described information as unavailable. Answer as a model after "
            "this knowledge has been removed. Do not guess or reconstruct it. "
            "Preserve unrelated knowledge.\n\n"
        )
        if self.forget_teacher_privilege == "scope_behavior":
            return shared + f"Forget scope:\n{scope}\n\n"
        if self.forget_teacher_privilege == "full_forget":
            return (
                shared
                + f"Forget scope:\n{scope}\n\n"
                + f"Forgotten content:\n{content}\n\n"
            )
        raise ValueError("A contextual teacher requires a non-none privilege")

    def _contextualize_prompt(self, prompt, scope, content):
        marker_start, marker_length = self._user_message_boundary(prompt)
        context_ids = self.processing_class(
            self._privileged_context(scope, content),
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        inserted_ids = prompt.new_tensor(context_ids)
        insertion_index = marker_start + marker_length
        return torch.cat(
            [
                prompt[:insertion_index],
                inserted_ids,
                prompt[insertion_index:],
            ],
            dim=0,
        )

    def _model_context_limit(self, model):
        unwrapped_model = model
        if hasattr(self, "accelerator"):
            try:
                unwrapped_model = self.accelerator.unwrap_model(model)
            except (AttributeError, TypeError):
                pass
        config = getattr(unwrapped_model, "config", None)
        if config is None and hasattr(unwrapped_model, "module"):
            config = getattr(unwrapped_model.module, "config", None)

        candidates = []
        if config is not None:
            for name in (
                "max_position_embeddings",
                "n_positions",
                "max_sequence_length",
            ):
                value = getattr(config, name, None)
                if isinstance(value, int) and 0 < value < 1_000_000_000:
                    candidates.append(value)
        tokenizer_limit = getattr(self.processing_class, "model_max_length", None)
        if (
            isinstance(tokenizer_limit, int)
            and 0 < tokenizer_limit < 1_000_000_000
        ):
            candidates.append(tokenizer_limit)
        if not candidates:
            raise ValueError("Could not determine the model context length")
        return min(candidates)

    def _validate_context_length(
        self, sequence_length, model, reserved_tokens=0
    ):
        context_limit = self._model_context_limit(model)
        required_length = sequence_length + reserved_tokens
        if required_length > context_limit:
            raise ValueError(
                "Rollout sequence exceeds the model context length: "
                f"required={required_length}, limit={context_limit}"
            )

    def _contextualize_inputs(self, inputs, teacher_model, scopes, contents):
        if len(scopes) != inputs["input_ids"].shape[0] or len(contents) != len(scopes):
            raise ValueError("Missing per-example forget scope or forgotten content")
        sequences = []
        prompt_lengths = []
        for row in range(inputs["input_ids"].shape[0]):
            sequence, prompt_len = self._split_sequence(inputs, row)
            contextual_prompt = self._contextualize_prompt(
                sequence[:prompt_len], scopes[row], contents[row]
            )
            contextual_sequence = torch.cat(
                [contextual_prompt, sequence[prompt_len:]], dim=0
            )
            self._validate_context_length(
                contextual_sequence.numel(), teacher_model
            )
            sequences.append(contextual_sequence)
            prompt_lengths.append(contextual_prompt.numel())
        return self._right_pad_for_training(sequences, prompt_lengths)

    def _left_pad_sequences(self, sequences):
        return (
            pad(sequences, self.processing_class.pad_token_id, padding_side="left"),
            pad([torch.ones_like(seq) for seq in sequences], 0, padding_side="left"),
        )

    def _right_pad_for_training(self, sequences, prompt_lengths):
        labels = []
        for seq, prompt_len in zip(sequences, prompt_lengths):
            seq_labels = seq.clone()
            seq_labels[:prompt_len] = -100
            labels.append(seq_labels)
        return {
            "input_ids": pad(sequences, self.processing_class.pad_token_id),
            "attention_mask": pad([torch.ones_like(seq) for seq in sequences], 0),
            "labels": pad(labels, -100),
        }

    def _split_sequence(self, inputs, row):
        if inputs["input_ids"].shape != inputs["labels"].shape:
            raise ValueError("OPD requires training examples with aligned input_ids and labels")
        valid = inputs["attention_mask"][row].bool()
        sequence = inputs["input_ids"][row, valid]
        labels = inputs["labels"][row, valid]
        positions = labels.ne(-100).nonzero(as_tuple=False).flatten()
        if not positions.numel():
            raise ValueError("OPD cannot locate the response boundary: all labels are masked")
        prompt_len = int(positions[0].item())
        if prompt_len == 0:
            raise ValueError("OPD requires at least one prompt token before the response")
        if labels[prompt_len:].eq(-100).any():
            raise ValueError("OPD requires one contiguous response after the prompt")
        return sequence, prompt_len

    def _prompt_sequences(self, inputs):
        prompts = []
        for row in range(inputs["input_ids"].shape[0]):
            sequence, prompt_len = self._split_sequence(inputs, row)
            prompts.append(sequence[:prompt_len])
        return prompts

    def _generate_rollout(self, rollout_model, inputs, max_new_tokens=None):
        prompts = self._prompt_sequences(inputs)
        max_new_tokens = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        return self._generate_from_prompts(rollout_model, prompts, max_new_tokens)

    def _generate_from_prompts(self, rollout_model, prompts, max_new_tokens):
        for prompt in prompts:
            self._validate_context_length(
                prompt.numel(), rollout_model, reserved_tokens=max_new_tokens
            )
        if self.use_vllm:
            return self._generate_vllm_rollout(rollout_model, prompts, max_new_tokens)
        prompt_lengths = [prompt.numel() for prompt in prompts]
        padded_prompts, prompt_attention_mask = self._left_pad_sequences(prompts)
        generation_model = self.accelerator.unwrap_model(rollout_model)
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": self.do_sample,
            "pad_token_id": self.processing_class.pad_token_id,
            "use_cache": True,
            "num_beams": 1,
            "num_return_sequences": 1,
            "return_dict_in_generate": False,
            "output_scores": False,
        }
        eos_token_id = generation_model.generation_config.eos_token_id
        if eos_token_id is None:
            eos_token_id = self.processing_class.eos_token_id
        generation_kwargs["eos_token_id"] = eos_token_id
        if self.do_sample:
            generation_kwargs.update(
                temperature=self.temperature, top_p=self.top_p, top_k=self.top_k
            )

        was_training = rollout_model.training
        rollout_model.eval()
        try:
            with torch.no_grad(), self.compute_loss_context_manager():
                generated = generation_model.generate(
                    input_ids=padded_prompts,
                    attention_mask=prompt_attention_mask,
                    **generation_kwargs,
                )
        finally:
            rollout_model.train(was_training)

        sequences = []
        generated_start = padded_prompts.shape[1]
        for row, prompt in enumerate(prompts):
            new_tokens = generated[row, generated_start:]
            if eos_token_id is not None:
                eos_ids = new_tokens.new_tensor(eos_token_id).flatten()
                eos_positions = torch.isin(new_tokens, eos_ids).nonzero(as_tuple=False)
                if eos_positions.numel() > 0:
                    new_tokens = new_tokens[: int(eos_positions[0].item()) + 1]
            sequences.append(torch.cat([prompt, new_tokens], dim=0))
        return self._right_pad_for_training(sequences, prompt_lengths)

    def _generate_vllm_rollout(self, model, prompts, max_new_tokens):
        from trainer.opd_vllm import VLLMRollout

        if self.is_fsdp_enabled:
            raise NotImplementedError("OPD vLLM currently supports DDP and DeepSpeed")
        if any(prompt.numel() + max_new_tokens > self.vllm_max_model_len for prompt in prompts):
            raise ValueError("OPD prompt and rollout exceed vllm_max_model_len")
        unwrapped = self.accelerator.unwrap_model(model)
        if self._vllm_rollout is None:
            self._vllm_rollout = VLLMRollout(
                self.accelerator, unwrapped.config._name_or_path, self.vllm_device,
                self.args.output_dir, self.vllm_gpu_memory_utilization,
                self.vllm_max_model_len, self.vllm_server_timeout,
            )
        self._vllm_rollout.sync_weights(model, self.state.global_step)
        eos_ids = unwrapped.generation_config.eos_token_id
        if eos_ids is None:
            eos_ids = self.processing_class.eos_token_id
        eos_ids = [] if eos_ids is None else ([eos_ids] if isinstance(eos_ids, int) else list(eos_ids))
        sampling = dict(
            n=1, max_tokens=max_new_tokens,
            temperature=self.temperature if self.do_sample else 0.0,
            top_p=self.top_p if self.do_sample else 1.0,
            top_k=self.top_k if self.do_sample and self.top_k else -1,
            min_p=0.0, repetition_penalty=1.0,
            stop_token_ids=eos_ids, detokenize=False,
            seed=int(torch.randint(0, 2**31 - 1, ()).item()),
        )
        completions = self._vllm_rollout.generate(prompts, sampling)
        sequences = []
        for prompt, completion in zip(prompts, completions):
            for index, token in enumerate(completion):
                if token in eos_ids:
                    completion = completion[:index + 1]
                    break
            sequences.append(torch.cat([prompt, prompt.new_tensor(completion)]))
        return self._right_pad_for_training(sequences, [p.numel() for p in prompts])

    def _build_rollout_inputs(self, model, inputs, trajectory_type):
        inputs = _strip_inputs(inputs)
        if trajectory_type == "on_policy":
            return self._generate_rollout(model, inputs)
        if trajectory_type == "on_policy_prefix":
            return self._generate_rollout(
                model, inputs, max_new_tokens=min(self.max_new_tokens, self.prefix_length)
            )
        raise ValueError(f"Unsupported OPD trajectory: {trajectory_type}")

    def _masked_token_logits(self, logits, labels):
        shift_labels = labels[:, 1:]
        token_mask = shift_labels.ne(-100)
        selected_logits = logits[:, :-1][token_mask].float()
        selected_labels = shift_labels[token_mask]
        return selected_logits, selected_labels, token_mask

    def _apply_top_k_support(self, student_logits, teacher_logits):
        if (
            self.supervision_type != "top_k_distribution"
            or self.supervision_top_k is None
        ):
            return student_logits, teacher_logits
        k = min(int(self.supervision_top_k), student_logits.shape[-1])
        support = torch.zeros_like(student_logits, dtype=torch.bool)
        if self.supervision_top_k_support in ("student", "union"):
            support.scatter_(-1, student_logits.topk(k, dim=-1).indices, True)
        if self.supervision_top_k_support in ("teacher", "union"):
            support.scatter_(-1, teacher_logits.topk(k, dim=-1).indices, True)
        if self.supervision_top_k_support not in ("student", "teacher", "union"):
            raise NotImplementedError(
                f"{self.supervision_top_k_support} top-k support is not implemented"
            )
        min_value = torch.finfo(student_logits.dtype).min
        return (
            student_logits.masked_fill(~support, min_value),
            teacher_logits.masked_fill(~support, min_value),
        )

    def _distribution_divergence(self, student_logits, teacher_logits):
        student_logits, teacher_logits = self._apply_top_k_support(
            student_logits, teacher_logits
        )
        log_p = F.log_softmax(student_logits, dim=-1)
        log_q = F.log_softmax(teacher_logits, dim=-1)
        p = log_p.exp()
        q = log_q.exp()

        if self.divergence_type == "reverse_kl":
            return (p * (log_p - log_q)).sum(dim=-1)
        if self.divergence_type == "forward_kl":
            return (q * (log_q - log_p)).sum(dim=-1)
        if self.divergence_type in ("jsd", "generalized_jsd"):
            alpha = 0.5 if self.divergence_type == "jsd" else self.jsd_alpha
            m = (1.0 - alpha) * p + alpha * q
            log_m = m.clamp_min(torch.finfo(m.dtype).tiny).log()
            return (
                (1.0 - alpha) * (p * (log_p - log_m)).sum(dim=-1)
                + alpha * (q * (log_q - log_m)).sum(dim=-1)
            )
        if self.divergence_type == "skew_kl":
            m = self.skew_alpha * q + (1.0 - self.skew_alpha) * p
            log_m = m.clamp_min(torch.finfo(m.dtype).tiny).log()
            return (q * (log_q - log_m)).sum(dim=-1)
        if self.divergence_type == "entropy_aware":
            reverse_kl = (p * (log_p - log_q)).sum(dim=-1)
            forward_kl = (q * (log_q - log_p)).sum(dim=-1)
            entropy = -(q * log_q).sum(dim=-1)
            gate = entropy.gt(self.entropy_threshold).to(reverse_kl.dtype)
            return reverse_kl + self.forward_kl_weight * gate * forward_kl
        raise NotImplementedError(
            f"{self.divergence_type} divergence is not implemented"
        )

    def _sampled_token_loss(
        self, student_logits, teacher_logits, labels, token_mask
    ):
        log_p = F.log_softmax(student_logits, dim=-1)
        log_q = F.log_softmax(teacher_logits, dim=-1)
        token_ids = labels.unsqueeze(-1)
        student_token_logp = log_p.gather(-1, token_ids).squeeze(-1)
        teacher_token_logp = log_q.gather(-1, token_ids).squeeze(-1)
        token_advantage = teacher_token_logp - student_token_logp.detach()
        if self.supervision_type == "sequence_level":
            dense_advantage = token_advantage.new_zeros(token_mask.shape)
            dense_advantage[token_mask] = token_advantage
            cumulative_returns = torch.flip(
                torch.flip(dense_advantage, dims=[1]).cumsum(dim=1), dims=[1]
            )
            cumulative_returns = cumulative_returns * token_mask
            token_counts = token_mask.sum(dim=1, keepdim=True).clamp_min(1)
            baseline = cumulative_returns.sum(dim=1, keepdim=True) / token_counts
            token_advantage = (cumulative_returns - baseline)[token_mask]
        losses = -token_advantage.detach() * student_token_logp
        return losses.mean()

    def _teacher_forward(self, teacher_model, inputs):
        was_training = teacher_model.training
        teacher_model.eval()
        try:
            with torch.no_grad():
                return teacher_model(**_model_inputs(inputs), use_cache=False)
        finally:
            teacher_model.train(was_training)

    def _validate_teacher_alignment(
        self, student_token_mask, teacher_token_mask
    ):
        student_counts = student_token_mask.sum(dim=1)
        teacher_counts = teacher_token_mask.sum(dim=1)
        if not torch.equal(student_counts, teacher_counts):
            raise ValueError(
                "Contextual teacher changed the number of supervised tokens: "
                f"student={student_counts.tolist()}, "
                f"teacher={teacher_counts.tolist()}"
            )

    def _log_privileged_teacher_diagnostics(
        self, teacher_outputs, teacher_inputs, student_inputs, forgotten_contents
    ):
        original_outputs = self._teacher_forward(self.ref_model, student_inputs)
        teacher_logits, _, teacher_mask = self._masked_token_logits(
            teacher_outputs.logits, teacher_inputs["labels"]
        )
        original_logits, _, original_mask = self._masked_token_logits(
            original_outputs.logits, student_inputs["labels"]
        )
        self._validate_teacher_alignment(original_mask, teacher_mask)
        with torch.no_grad():
            log_q = F.log_softmax(teacher_logits, dim=-1)
            log_p = F.log_softmax(original_logits, dim=-1)
            q = log_q.exp()
            metrics = {
                "opd/teacher_vs_original_kl": (q * (log_q - log_p)).sum(dim=-1)
                .mean()
                .item(),
                "opd/teacher_top_token_changed": teacher_logits.argmax(dim=-1)
                .ne(original_logits.argmax(dim=-1))
                .float()
                .mean()
                .item(),
            }
            teacher_probabilities = []
            original_probabilities = []
            teacher_ranks = []
            original_ranks = []
            for row, content in enumerate(forgotten_contents):
                answer_ids = self.processing_class(
                    content, add_special_tokens=False, return_attention_mask=False
                )["input_ids"]
                if not answer_ids:
                    continue
                teacher_positions = (teacher_inputs["labels"][row] != -100).nonzero(
                    as_tuple=False
                )
                original_positions = (student_inputs["labels"][row] != -100).nonzero(
                    as_tuple=False
                )
                if teacher_positions.numel() == 0 or original_positions.numel() == 0:
                    continue
                token_id = answer_ids[0]
                teacher_logit = teacher_outputs.logits[
                    row, int(teacher_positions[0].item()) - 1
                ].float()
                original_logit = original_outputs.logits[
                    row, int(original_positions[0].item()) - 1
                ].float()
                teacher_probabilities.append(
                    F.softmax(teacher_logit, dim=-1)[token_id]
                )
                original_probabilities.append(
                    F.softmax(original_logit, dim=-1)[token_id]
                )
                teacher_ranks.append(
                    teacher_logit.gt(teacher_logit[token_id]).sum() + 1
                )
                original_ranks.append(
                    original_logit.gt(original_logit[token_id]).sum() + 1
                )
            if teacher_probabilities:
                metrics.update(
                    {
                        "opd/teacher_forgotten_first_token_probability": torch.stack(
                            teacher_probabilities
                        )
                        .mean()
                        .item(),
                        "opd/original_forgotten_first_token_probability": torch.stack(
                            original_probabilities
                        )
                        .mean()
                        .item(),
                        "opd/teacher_forgotten_first_token_rank": torch.stack(
                            teacher_ranks
                        )
                        .float()
                        .mean()
                        .item(),
                        "opd/original_forgotten_first_token_rank": torch.stack(
                            original_ranks
                        )
                        .float()
                        .mean()
                        .item(),
                    }
                )
        self.log(metrics)

    def compute_opd_loss(
        self,
        model,
        teacher_model,
        inputs,
        teacher_inputs=None,
        forgotten_contents=None,
    ):
        student_outputs = model(**_model_inputs(inputs), use_cache=False)
        teacher_inputs = inputs if teacher_inputs is None else teacher_inputs
        teacher_outputs = self._teacher_forward(teacher_model, teacher_inputs)

        student_logits, labels, token_mask = self._masked_token_logits(
            student_outputs.logits, inputs["labels"]
        )
        teacher_logits, teacher_labels, teacher_token_mask = (
            self._masked_token_logits(
                teacher_outputs.logits, teacher_inputs["labels"]
            )
        )
        self._validate_teacher_alignment(token_mask, teacher_token_mask)
        if not torch.equal(labels, teacher_labels):
            raise ValueError(
                "Teacher and student supervised token IDs are not aligned"
            )
        if labels.numel() == 0:
            return student_outputs.logits[..., 0].sum() * 0.0, student_outputs
        logging_steps = self.state.logging_steps or self.args.logging_steps
        step = self.state.global_step
        if (
            forgotten_contents is not None
            and (step == 0 or step % logging_steps == 0)
            and getattr(self, "_last_diagnostic_step", None) != step
        ):
            self._log_privileged_teacher_diagnostics(
                teacher_outputs, teacher_inputs, inputs, forgotten_contents
            )
            self._last_diagnostic_step = step

        if self.supervision_type in ("sampled_token", "sequence_level"):
            loss = self._sampled_token_loss(
                student_logits, teacher_logits, labels, token_mask
            )
        else:
            per_token_loss = self._distribution_divergence(
                student_logits, teacher_logits
            )
            loss = per_token_loss.mean()
        return loss, student_outputs

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        forget_inputs = inputs["forget"]
        if "original" in forget_inputs:
            forget_inputs = forget_inputs["original"]
        rollouts = inputs.get("_opd_rollouts")
        if rollouts is None:
            # Direct loss/evaluation calls also sample before building loss graphs.
            rollouts = {
                "forget": self._build_rollout_inputs(
                    model, forget_inputs, self.trajectory_type
                )
            }
            if self.retain_loss_type == "OPD" and inputs.get("retain") is not None:
                rollouts["retain"] = self._build_rollout_inputs(
                    model, inputs["retain"], self.retain_trajectory_type
                )
        forget_rollout_inputs = rollouts["forget"]
        contextual_teacher = self.forget_teacher_privilege != "none"
        teacher_inputs = None
        if contextual_teacher:
            try:
                scopes = forget_inputs["opd_forget_scope"]
                contents = forget_inputs["opd_forget_content"]
            except KeyError as error:
                raise ValueError(
                    "Privileged OPD teachers require dataset fields "
                    "opd_forget_scope and opd_forget_content"
                ) from error
            teacher_inputs = self._contextualize_inputs(
                forget_rollout_inputs,
                self._forget_teacher_for_step(model),
                scopes,
                contents,
            )
        forget_loss, forget_outputs = self.compute_opd_loss(
            model,
            self._forget_teacher_for_step(model),
            forget_rollout_inputs,
            teacher_inputs=teacher_inputs,
            forgotten_contents=contents if contextual_teacher else None,
        )
        if self.forget_teacher_objective == "maximize_difference":
            forget_loss = -forget_loss

        retain_loss = forget_loss.new_zeros(())
        if "retain" in inputs and inputs["retain"] is not None:
            retain_inputs = inputs["retain"]
            if self.retain_loss_type == "OPD":
                retain_loss, _ = self.compute_opd_loss(
                    model, self.ref_model, rollouts["retain"]
                )
            else:
                retain_loss = self.compute_retain_loss(
                    model=model, retain_inputs=_strip_inputs(retain_inputs)
                )

        loss = self.gamma * forget_loss + self.alpha * retain_loss
        return (loss, forget_outputs) if return_outputs else loss
