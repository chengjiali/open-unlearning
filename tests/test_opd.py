"""CPU regression tests using local randomly initialized models and tokenizers."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from datasets import Dataset
from hydra import compose, initialize_config_dir
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, TrainingArguments

from data.collators import DataCollatorForSupervisedDataset
from data.qa import QADataset
from trainer import TRAINER_REGISTRY
from trainer.unlearn.opd import OPD


def tokenizer():
    words = ["PAD", "BOS", "EOS", "UNK", "USER", "ASSISTANT", "Who", "Alice", "secret"]
    words += [f"token{i}" for i in range(55)]
    backend = Tokenizer(WordLevel(dict(zip(words, range(len(words)))), unk_token="UNK"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="PAD", bos_token="BOS", eos_token="EOS",
        unk_token="UNK", model_max_length=256,
    )


def model():
    return GPT2LMHeadModel(GPT2Config(
        vocab_size=64, n_positions=256, n_embd=16, n_layer=1, n_head=2,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    ))


class OPDTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.tokenizer = tokenizer()
        self.collator = DataCollatorForSupervisedDataset(self.tokenizer)
        self.examples = [
            {"input_ids": torch.tensor([1, 4, 6, 5, 8, 2]),
             "labels": torch.tensor([-100, -100, -100, -100, 8, 2]),
             "opd_forget_scope": "Who Alice", "opd_forget_content": "secret"},
            {"input_ids": torch.tensor([1, 4, 6, 7, 5, 8, 2]),
             "labels": torch.tensor([-100, -100, -100, -100, -100, 8, 2]),
             "opd_forget_scope": "Who Alice", "opd_forget_content": "secret"},
        ]

    def trainer(self, **kwargs):
        training_args = dict(
            output_dir=self.directory.name, use_cpu=True, report_to=[],
            remove_unused_columns=False, per_device_train_batch_size=2,
            max_steps=1, save_strategy="no", disable_tqdm=True,
        )
        training_args.update(kwargs.pop("training_args", {}))
        options = dict(forget_teacher_type="privileged_self", forget_teacher_privilege="scope_behavior", use_vllm=False)
        options.update(kwargs)
        return OPD(
            model=model(), processing_class=self.tokenizer, data_collator=self.collator,
            args=TrainingArguments(**training_args),
            template_args={"user_start_tag": "USER"}, max_new_tokens=3,
            **options,
        )

    def batch(self):
        return self.collator(self.examples)

    def test_registry_and_all_experiment_configs(self):
        self.assertIs(TRAINER_REGISTRY["OPD"], OPD)
        root = str(Path(__file__).resolve().parents[1] / "configs")
        experiments = [
            ("opd_original_reversed", "original", False),
            ("opd_gold_retrained", "retrained", False),
            ("opd_privileged_scope_behavior", "privileged_self", True),
            ("opd_privileged_full_forget", "privileged_self", True),
            ("opd_external_scope_behavior", "external", True),
        ]
        with initialize_config_dir(config_dir=root, version_base=None):
            for index, (experiment, kind, has_metadata) in enumerate(experiments):
                overrides = [f"experiment=unlearn/tofu/{experiment}", "task_name=test"]
                if kind in {"retrained", "external"}:
                    overrides.append("trainer.method_args.forget_teacher_path=/tmp/teacher")
                cfg = compose(config_name="unlearn", overrides=overrides)
                self.assertEqual(cfg.trainer.handler, "OPD")
                self.assertTrue(cfg.trainer.method_args.use_vllm)
                self.assertEqual(cfg.trainer.method_args.forget_teacher_type, kind)
                self.assertEqual(cfg.mode, "unlearn")
                if has_metadata:
                    self.assertTrue(cfg.data.forget.TOFU_QA_forget.args.include_opd_metadata)

    def test_rollout_uses_only_student_prompt_and_handles_multiple_eos(self):
        trainer = self.trainer()
        trainer.model.generation_config.eos_token_id = [2, 10]
        trainer.model.train()
        seen = {}

        def generate(input_ids, attention_mask, **kwargs):
            seen.update(input_ids=input_ids.clone(), attention_mask=attention_mask, kwargs=kwargs)
            continuation = torch.tensor([[9, 10, 0], [11, 12, 2]])
            return torch.cat([input_ids, continuation], dim=1)

        with patch.object(trainer.model, "generate", side_effect=generate), patch.object(
            trainer.ref_model, "generate", side_effect=AssertionError("teacher generated")
        ):
            rollout = trainer._build_rollout_inputs(trainer.model, self.batch(), "on_policy")
        self.assertTrue(trainer.model.training)
        self.assertEqual(seen["input_ids"].tolist(), [[0, 1, 4, 6, 5], [1, 4, 6, 7, 5]])
        self.assertEqual(seen["kwargs"]["top_k"], 0)
        self.assertEqual(rollout["labels"][0].tolist(), [-100] * 4 + [9, 10, -100, -100])
        self.assertEqual(rollout["attention_mask"][0].sum().item(), 6)
        self.assertEqual(rollout["labels"][1].tolist(), [-100] * 5 + [11, 12, 2])

    def test_privilege_preserves_actual_response_tokens(self):
        trainer = self.trainer()
        inputs = self.batch()
        for privilege in ("scope_behavior", "full_forget"):
            trainer.forget_teacher_privilege = privilege
            teacher = trainer._contextualize_inputs(
                inputs, trainer.ref_model, inputs["opd_forget_scope"], inputs["opd_forget_content"]
            )
            for row in range(2):
                student_seq, student_len = trainer._split_sequence(inputs, row)
                teacher_seq, teacher_len = trainer._split_sequence(teacher, row)
                torch.testing.assert_close(student_seq[student_len:], teacher_seq[teacher_len:])
                self.assertGreater(teacher_len, student_len)
            context = trainer._privileged_context("Who Alice", "secret")
            self.assertEqual("secret" in context, privilege == "full_forget")

    def test_frozen_teachers_and_real_optimizer_step(self):
        trainer = self.trainer()
        self.assertIs(trainer.ref_model, trainer.forget_teacher_model)
        self.assertTrue(all(not p.requires_grad for p in trainer.ref_model.parameters()))
        original = [p.clone() for p in trainer.ref_model.parameters()]
        batch = self.batch()
        loss = trainer.compute_loss(trainer.model, {"forget": batch, "retain": batch})
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainer.model.parameters()))
        self.assertTrue(all(p.grad is None for p in trainer.ref_model.parameters()))
        optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
        optimizer.step()
        for previous, current in zip(original, trainer.ref_model.parameters()):
            torch.testing.assert_close(previous, current)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(original, trainer.model.parameters())))
        metrics = trainer.state.log_history[0]
        self.assertIn("opd/teacher_vs_original_kl", metrics)
        self.assertIn("opd/teacher_top_token_changed", metrics)

    def test_full_forget_teacher_observes_student_generated_response(self):
        trainer = self.trainer(forget_teacher_privilege="full_forget")
        batch = self.batch()

        def generate(input_ids, **kwargs):
            return torch.cat([input_ids, torch.tensor([[9, 2], [10, 2]])], dim=1)

        with patch.object(trainer.model, "generate", side_effect=generate), patch.object(
            trainer.ref_model, "generate", side_effect=AssertionError("teacher generated")
        ), patch.object(trainer, "_teacher_forward", wraps=trainer._teacher_forward) as forward:
            loss = trainer.compute_loss(trainer.model, {"forget": batch})
        self.assertTrue(torch.isfinite(loss))
        teacher_inputs = forward.call_args_list[0].args[1]
        self.assertEqual(teacher_inputs["labels"][0][teacher_inputs["labels"][0] != -100].tolist(), [9, 2])
        self.assertEqual(teacher_inputs["labels"][1][teacher_inputs["labels"][1] != -100].tolist(), [10, 2])
        loss.backward()

    def test_divergence_gradient_is_zero_at_identical_distributions(self):
        trainer = self.trainer(forget_teacher_type="original", forget_teacher_privilege="none")
        student_logits = torch.tensor([[0.2, 0.8, -0.3]], requires_grad=True)
        teacher_logits = student_logits.detach().clone()
        loss = -trainer._distribution_divergence(student_logits, teacher_logits).mean()
        loss.backward()
        torch.testing.assert_close(student_logits.grad, torch.zeros_like(student_logits), atol=1e-7, rtol=0)

    def test_f0_reverses_only_forget_loss(self):
        trainer = self.trainer(forget_teacher_type="original", forget_teacher_privilege="none")
        trainer.gamma, trainer.alpha = 2.0, 3.0
        batch = self.batch()
        with torch.no_grad():
            trainer.model.lm_head.weight[8].add_(torch.linspace(-0.5, 0.5, 16))
        positive, _ = trainer.compute_opd_loss(trainer.model, trainer.ref_model, batch)
        self.assertGreater(positive.item(), 0)
        expected_grad = torch.autograd.grad(positive, trainer.model.lm_head.weight)[0]
        with patch.object(trainer, "_build_rollout_inputs", return_value=batch):
            negative = trainer.compute_loss(trainer.model, {"forget": batch})
            torch.testing.assert_close(negative, -2 * positive)
            negative_grad = torch.autograd.grad(negative, trainer.model.lm_head.weight)[0]
            torch.testing.assert_close(negative_grad, -2 * expected_grad)
            combined = trainer.compute_loss(trainer.model, {"forget": batch, "retain": batch})
            torch.testing.assert_close(combined, positive)

    def test_loaded_teachers_are_frozen_and_vocabulary_checked(self):
        checkpoint = Path(self.directory.name) / "teacher"
        model().save_pretrained(checkpoint)
        self.tokenizer.save_pretrained(checkpoint)
        for kind, privilege in [("retrained", "none"), ("external", "scope_behavior")]:
            trainer = self.trainer(
                forget_teacher_type=kind, forget_teacher_privilege=privilege,
                forget_teacher_path=str(checkpoint), teacher_torch_dtype="auto",
                teacher_local_files_only=True,
            )
            self.assertIsNot(trainer.ref_model, trainer.forget_teacher_model)
            self.assertTrue(all(not p.requires_grad for p in trainer.forget_teacher_model.parameters()))
            loss = trainer.compute_loss(trainer.model, {"forget": self.batch(), "retain": self.batch()})
            self.assertTrue(torch.isfinite(loss))
        wrong_tokenizer = copy.deepcopy(self.tokenizer)
        wrong_tokenizer.add_tokens(["new-token"])
        with self.assertRaisesRegex(ValueError, "vocabulary does not match"):
            trainer._validate_teacher_tokenizer(wrong_tokenizer)

    def test_teacher_checkpoint_with_separate_tokenizer(self):
        checkpoint = Path(self.directory.name) / "teacher-weights"
        tokenizer_path = Path(self.directory.name) / "teacher-tokenizer"
        model().save_pretrained(checkpoint)
        self.tokenizer.save_pretrained(tokenizer_path)
        tokenizer_args = {"pretrained_model_name_or_path": str(tokenizer_path)}
        trainer = self.trainer(
            forget_teacher_type="retrained",
            forget_teacher_privilege="none",
            forget_teacher_path=str(checkpoint),
            teacher_tokenizer_args=tokenizer_args,
            teacher_local_files_only=True,
        )
        self.assertEqual(
            tokenizer_args, {"pretrained_model_name_or_path": str(tokenizer_path)}
        )
        loss = trainer.compute_loss(
            trainer.model, {"forget": self.batch(), "retain": self.batch()}
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(
            all(not p.requires_grad for p in trainer.forget_teacher_model.parameters())
        )

    def test_teacher_loading_checks_full_partitioned_vocabulary(self):
        trainer = self.trainer()
        student_head = trainer.model.get_output_embeddings()
        original_weight = student_head.weight
        for partition_student in (False, True):
            for partition_teacher in (False, True):
                for teacher_vocab_size in (64, 65):
                    with self.subTest(
                        partition_student=partition_student,
                        partition_teacher=partition_teacher,
                        teacher_vocab_size=teacher_vocab_size,
                    ):
                        student_head.weight = original_weight
                        teacher = model()
                        teacher_head = teacher.get_output_embeddings()
                        teacher_head.weight = torch.nn.Parameter(
                            torch.zeros(teacher_vocab_size, 16)
                        )
                        for head, partition in (
                            (student_head, partition_student),
                            (teacher_head, partition_teacher),
                        ):
                            if partition:
                                full_shape = head.weight.shape
                                head.weight = torch.nn.Parameter(torch.empty(0))
                                head.weight.ds_shape = full_shape
                        with patch(
                            "trainer.unlearn.opd.AutoTokenizer.from_pretrained",
                            return_value=self.tokenizer,
                        ), patch(
                            "trainer.unlearn.opd.AutoModelForCausalLM.from_pretrained",
                            return_value=teacher,
                        ), patch.object(
                            trainer, "_prepare_teacher", return_value=teacher
                        ) as prepare:
                            args = dict(
                                teacher_type="retrained",
                                forget_teacher_path="local-test-checkpoint",
                                torch_dtype=None,
                                model_args={},
                                tokenizer_args={},
                                local_files_only=True,
                            )
                            if teacher_vocab_size == 64:
                                loaded = trainer._prepare_forget_teacher(**args)
                                self.assertIs(loaded, teacher)
                                prepare.assert_called_once_with(teacher)
                            else:
                                with self.assertRaisesRegex(
                                    ValueError, "teacher=65, student=64"
                                ):
                                    trainer._prepare_forget_teacher(**args)
                                prepare.assert_not_called()
        student_head.weight = original_weight

    def test_reject_invalid_teachers_and_trajectories(self):
        invalid = [
            dict(forget_teacher_type="original", forget_teacher_privilege="none", forget_teacher_objective="minimize_difference"),
            dict(forget_teacher_type="retrained", forget_teacher_privilege="none"),
            dict(trajectory_type="teacher"), dict(trajectory_type="mixed"),
            dict(forget_teacher_type="privileged_self", forget_teacher_privilege="none"),
        ]
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.trainer(**options)

    def test_rollout_errors_restore_training_mode(self):
        trainer = self.trainer()
        trainer.model.train()
        with patch.object(trainer.model, "generate", side_effect=RuntimeError("generation failed")):
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                trainer._generate_rollout(trainer.model, self.batch())
        self.assertTrue(trainer.model.training)
        batch = self.batch()
        batch["labels"].fill_(-100)
        with self.assertRaisesRegex(ValueError, "all labels are masked"):
            trainer._prompt_sequences(batch)
        with self.assertRaisesRegex(ValueError, "context length"):
            trainer._validate_context_length(256, trainer.model, reserved_tokens=1)

    def test_metadata_opt_in_does_not_change_other_datasets(self):
        data = Dataset.from_dict({"question": ["Who Alice"], "answer": ["secret"]})
        template = dict(apply_chat_template=False, user_start_tag="USER ", user_end_tag=" ",
                        asst_start_tag="ASSISTANT ", asst_end_tag=" EOS")
        with patch("data.qa.load_hf_dataset", return_value=data):
            plain = QADataset({}, template, self.tokenizer)[0]
            privileged = QADataset({}, template, self.tokenizer, include_opd_metadata=True)[0]
        self.assertNotIn("opd_forget_scope", plain)
        self.assertEqual(privileged["opd_forget_content"], "secret")
        collated = self.collator([privileged])
        self.assertEqual(collated["opd_forget_scope"], ["Who Alice"])
        torch.testing.assert_close(plain["input_ids"], privileged["input_ids"])

    def test_trainer_training_loop(self):
        trainer = self.trainer()
        trainer.train_dataset = [{"forget": item, "retain": item} for item in self.examples]
        output = trainer.train()
        self.assertEqual(output.global_step, 1)
        self.assertTrue(torch.isfinite(torch.tensor(output.training_loss)))

    def test_batched_rollouts_preserve_uneven_rows_metadata_and_eos(self):
        trainer = self.trainer()
        batches = [
            {"forget": {"original": self.batch()}, "retain": self.batch()},
            {"forget": self.collator(self.examples[:1]),
             "retain": self.collator(self.examples[1:])},
        ]
        original_scope = batches[0]["forget"]["original"]["opd_forget_scope"][:]

        def generate(input_ids, **kwargs):
            self.assertFalse(torch.is_grad_enabled())
            response = torch.tensor([[9 + i, 2, 0] for i in range(len(input_ids))])
            response[-1] = torch.tensor([2, 0, 0])
            return torch.cat([input_ids, response], dim=1)

        with patch.object(trainer.model, "generate", side_effect=generate) as sampling:
            trainer._prepare_rollout_batches(trainer.model, batches)
        self.assertEqual(sampling.call_count, 1)
        self.assertEqual(sampling.call_args.kwargs["input_ids"].shape[0], 6)
        self.assertEqual(batches[0]["forget"]["original"]["opd_forget_scope"], original_scope)
        row_index = 0
        for batch in batches:
            for branch in ("forget", "retain"):
                source = batch[branch].get("original", batch[branch])
                rollout = batch["_opd_rollouts"][branch]
                self.assertEqual(rollout["input_ids"].shape[0], source["input_ids"].shape[0])
                for row in range(rollout["input_ids"].shape[0]):
                    sequence, prompt_len = trainer._split_sequence(rollout, row)
                    expected = [9 + row_index, 2] if row_index < 5 else [2]
                    self.assertEqual(sequence[prompt_len:].tolist(), expected)
                    torch.testing.assert_close(
                        sequence[:prompt_len], trainer._prompt_sequences(source)[row]
                    )
                    row_index += 1

    def test_vllm_preserves_prompt_ids_sampling_and_eos(self):
        trainer = self.trainer(use_vllm=True)
        trainer.model.generation_config.eos_token_id = [2, 10]
        with patch("trainer.opd_vllm.VLLMRollout") as backend, patch.object(
            trainer.model, "generate", side_effect=AssertionError("HF generation used")
        ):
            backend.return_value.generate.return_value = [[9, 10, 0], [11, 12, 2]]
            rollout = trainer._generate_rollout(trainer.model, self.batch())
            prompts, sampling = backend.return_value.generate.call_args.args
            self.assertEqual([p.tolist() for p in prompts], [[1, 4, 6, 5], [1, 4, 6, 7, 5]])
            self.assertEqual(sampling["stop_token_ids"], [2, 10])
            self.assertEqual(sampling["top_k"], -1)
            self.assertEqual(sampling["temperature"], 1.0)
            self.assertEqual(sampling["max_tokens"], 3)
            backend.return_value.sync_weights.assert_called_once_with(trainer.model, 0)
        self.assertEqual(rollout["labels"][0].tolist(), [-100] * 4 + [9, 10, -100, -100])
        self.assertEqual(rollout["labels"][1].tolist(), [-100] * 5 + [11, 12, 2])

    def test_vllm_server_closed_after_training_failure(self):
        trainer = self.trainer(use_vllm=True)
        trainer.train_dataset = [{"forget": item, "retain": item} for item in self.examples]
        with patch("trainer.opd_vllm.VLLMRollout") as backend:
            backend.return_value.generate.side_effect = RuntimeError("server failed")
            with self.assertRaisesRegex(RuntimeError, "server failed"):
                trainer.train()
            backend.return_value.close.assert_called_once()
        self.assertIsNone(trainer._vllm_rollout)

    def test_vllm_sync_once_per_step_and_reset_cache(self):
        from trainer.opd_vllm import VLLMRollout
        from unittest.mock import Mock

        trainer = self.trainer()
        backend = VLLMRollout(trainer.accelerator, "unused", "1", self.directory.name)
        backend.client = Mock()
        backend.started = True
        parameters = list(trainer.model.named_parameters())
        backend.sync_weights(trainer.model, 0)
        backend.sync_weights(trainer.model, 0)
        self.assertEqual(backend.client.update_named_param.call_count, len(parameters))
        self.assertEqual(backend.client.reset_prefix_cache.call_count, 1)
        with torch.no_grad():
            parameters[0][1].add_(0.5)
        backend.sync_weights(trainer.model, 1)
        self.assertEqual(backend.client.update_named_param.call_count, 2 * len(parameters))
        self.assertEqual(backend.client.reset_prefix_cache.call_count, 2)

    def test_vllm_routes_unequal_rank_batches(self):
        from trainer.opd_vllm import VLLMRollout
        from types import SimpleNamespace
        from unittest.mock import Mock

        accelerator = SimpleNamespace(is_main_process=True, process_index=0)
        backend = VLLMRollout(accelerator, "unused", "1", self.directory.name)
        backend.client = Mock()
        backend.client.base_url = "http://127.0.0.1:8000"
        backend.client.session.post.return_value.json.return_value = {"completion_ids": [[9], [10], [11]]}
        per_rank = [[[1, 4], [1, 5]], [[1, 6]]]
        with patch("trainer.opd_vllm.gather_object", return_value=per_rank), patch(
            "trainer.opd_vllm.broadcast_object_list"
        ):
            rows = backend.generate([torch.tensor(p) for p in per_rank[0]], {"max_tokens": 1})
        self.assertEqual(rows, [[9], [10]])
        self.assertEqual(backend.client.session.post.call_args.kwargs["json"]["prompts"],
                         [[1, 4], [1, 5], [1, 6]])
        accelerator.is_main_process = False
        accelerator.process_index = 1
        def broadcast(result, **kwargs):
            result[:] = [[[9], [10], [11]], None]
        with patch("trainer.opd_vllm.gather_object", return_value=per_rank), patch(
            "trainer.opd_vllm.broadcast_object_list", side_effect=broadcast
        ):
            rows = backend.generate([torch.tensor([1, 6])], {"max_tokens": 1})
        self.assertEqual(rows, [[11]])

    def test_batched_and_individual_rollouts_have_same_loss_and_gradients(self):
        trainer = self.trainer()
        batches = [{"forget": self.batch(), "retain": self.batch()} for _ in range(2)]

        def generate(input_ids, **kwargs):
            token = input_ids.sum(dim=1, keepdim=True) % 20 + 9
            return torch.cat([input_ids, token, torch.full_like(token, 2)], dim=1)

        with patch.object(trainer.model, "generate", side_effect=generate):
            trainer._prepare_rollout_batches(trainer.model, batches)
            for batch in batches:
                prepared_loss = trainer.compute_loss(trainer.model, batch)
                prepared_grads = torch.autograd.grad(prepared_loss, tuple(trainer.model.parameters()))
                individual = {key: batch[key] for key in ("forget", "retain")}
                individual_loss = trainer.compute_loss(trainer.model, individual)
                individual_grads = torch.autograd.grad(individual_loss, tuple(trainer.model.parameters()))
                torch.testing.assert_close(prepared_loss, individual_loss)
                for actual, expected in zip(prepared_grads, individual_grads):
                    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)

    def test_batched_rollouts_respect_branch_lengths_and_nll_retain(self):
        trainer = self.trainer(retain_trajectory_type="on_policy_prefix", prefix_length=1)

        def generate(input_ids, max_new_tokens, **kwargs):
            continuation = input_ids.new_full((len(input_ids), max_new_tokens), 9)
            return torch.cat([input_ids, continuation], dim=1)

        batches = [{"forget": self.batch(), "retain": self.batch()} for _ in range(2)]
        with patch.object(trainer.model, "generate", side_effect=generate) as sampling:
            trainer._prepare_rollout_batches(trainer.model, batches)
        self.assertEqual([c.kwargs["max_new_tokens"] for c in sampling.call_args_list], [3, 1])
        for batch in batches:
            self.assertEqual(batch["_opd_rollouts"]["forget"]["labels"].ne(-100).sum().item(), 6)
            self.assertEqual(batch["_opd_rollouts"]["retain"]["labels"].ne(-100).sum().item(), 2)
        trainer.retain_loss_type = "NLL"
        with patch.object(trainer.model, "generate", side_effect=generate) as sampling:
            trainer._prepare_rollout_batches(trainer.model, batches)
        self.assertEqual(sampling.call_count, 1)
        self.assertEqual(sampling.call_args.kwargs["input_ids"].shape[0], 4)
        self.assertNotIn("retain", batches[0]["_opd_rollouts"])
        self.assertTrue(torch.isfinite(trainer.compute_loss(trainer.model, batches[0])))

    def test_accumulation_generates_once_per_update_including_epoch_tail(self):
        trainer = self.trainer(training_args=dict(gradient_accumulation_steps=2, max_steps=3))
        trainer.train_dataset = [
            {"forget": self.examples[i % 2], "retain": self.examples[i % 2]}
            for i in range(5)
        ]
        events = []
        generate = trainer.model.generate
        compute = trainer.compute_opd_loss

        def sample(**kwargs):
            events.append(("generate", trainer.state.global_step, len(kwargs["input_ids"])))
            return generate(**kwargs)

        def loss(*args, **kwargs):
            events.append(("loss", trainer.state.global_step))
            return compute(*args, **kwargs)

        with patch.object(trainer.model, "generate", side_effect=sample), patch.object(
            trainer, "compute_opd_loss", side_effect=loss
        ):
            output = trainer.train()
        self.assertEqual(output.global_step, 3)
        self.assertEqual([e for e in events if e[0] == "generate"], [
            ("generate", 0, 8), ("generate", 1, 2), ("generate", 2, 8),
        ])
        for step in range(3):
            self.assertEqual(next(e[0] for e in events if e[1] == step), "generate")
        self.assertIsNone(trainer._opd_pending_batches)

    def test_batched_rollouts_resume_with_same_samples_and_weights(self):
        settings = dict(gradient_accumulation_steps=2, max_steps=3,
                        save_strategy="steps", save_steps=1)
        trainer = self.trainer(training_args=settings)
        dataset = [
            {"forget": self.examples[i % 2], "retain": self.examples[i % 2]}
            for i in range(8)
        ]
        trainer.train_dataset = dataset
        expected_samples = []
        generate = trainer.model.generate

        def sample(**kwargs):
            result = generate(**kwargs)
            if trainer.state.global_step >= 1:
                expected_samples.append(result.clone())
            return result

        with patch.object(trainer.model, "generate", side_effect=sample):
            trainer.train()
        resumed = self.trainer(training_args=settings)
        # Both runs use the same frozen initial teacher checkpoint.
        resumed.ref_model.load_state_dict(trainer.ref_model.state_dict())
        resumed.train_dataset = dataset
        actual_samples = []
        resumed_generate = resumed.model.generate

        def resumed_sample(**kwargs):
            result = resumed_generate(**kwargs)
            actual_samples.append(result.clone())
            return result

        with patch.object(resumed.model, "generate", side_effect=resumed_sample):
            resumed.train(resume_from_checkpoint=str(Path(self.directory.name) / "checkpoint-1"))
        self.assertEqual(len(actual_samples), len(expected_samples))
        for actual, expected in zip(actual_samples, expected_samples):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(resumed.model.parameters(), trainer.model.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
