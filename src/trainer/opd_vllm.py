"""Dedicated-GPU OPD rollouts with TRL's vLLM client and weight transfer."""

import atexit
from contextlib import nullcontext
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from accelerate.utils import broadcast_object_list, gather_object


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class VLLMRollout:
    def __init__(self, accelerator, model_path, device, output_dir,
                 memory_fraction=0.85, max_model_len=2048, timeout=300):
        self.accelerator = accelerator
        self.model_path = model_path
        self.device = str(device)
        self.memory_fraction = memory_fraction
        self.max_model_len = max_model_len
        self.timeout = timeout
        self.log_path = Path(output_dir) / "vllm-server.log"
        self.client = None
        self.process = None
        self.log_file = None
        self.last_sync_step = None
        self.started = False

    def start(self):
        if self.started:
            return
        status = [None]
        if self.accelerator.is_main_process:
            try:
                from trl.extras.vllm_client import VLLMClient
                import requests

                if self.accelerator.device.type != "cuda":
                    raise RuntimeError("use_vllm=true requires CUDA")
                import vllm  # Ensure the optional dependency is installed before spawning.

                visible = os.environ.get("CUDA_VISIBLE_DEVICES")
                if visible is None or self.device in visible.split(","):
                    raise ValueError(
                        "Set CUDA_VISIBLE_DEVICES for training to exclude vllm_device="
                        + self.device
                    )
                port = free_port()
                environment = os.environ.copy()
                for key in list(environment):
                    if key in {"RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
                               "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK", "ROLE_RANK",
                               "ROLE_WORLD_SIZE"} or key.startswith(("TORCHELASTIC_", "VLLM_DP_")):
                        environment.pop(key)
                environment["CUDA_VISIBLE_DEVICES"] = self.device
                environment["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                self.log_file = self.log_path.open("a")
                self.process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).with_name("opd_vllm_server.py")),
                     "--model", self.model_path, "--port", str(port),
                     "--memory-fraction", str(self.memory_fraction),
                     "--max-model-len", str(self.max_model_len)],
                    env=environment, stdout=self.log_file, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                atexit.register(self.close)
                url = f"http://127.0.0.1:{port}"
                deadline = time.monotonic() + self.timeout
                while True:
                    if self.process.poll() is not None:
                        raise RuntimeError(f"vLLM server exited; see {self.log_path}")
                    try:
                        if requests.get(url + "/health/", timeout=1).ok:
                            break
                    except requests.RequestException:
                        pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"vLLM startup timed out; see {self.log_path}")
                    time.sleep(0.2)
                self.client = VLLMClient(base_url=url, group_port=free_port())
                self.client.init_communicator(device=self.accelerator.device)
            except Exception as error:
                status[0] = f"{type(error).__name__}: {error}"
                self.close()
        broadcast_object_list(status, from_process=0)
        if status[0] is not None:
            raise RuntimeError(status[0])
        self.started = True

    def sync_weights(self, model, step):
        if self.last_sync_step == step:
            return
        self.start()
        plugin = self.accelerator.state.deepspeed_plugin
        zero3 = plugin is not None and plugin.zero_stage == 3
        if zero3:
            import deepspeed
        unwrapped = self.accelerator.unwrap_model(model)
        if hasattr(unwrapped, "peft_config"):
            raise NotImplementedError("OPD vLLM weight sync currently supports full-parameter models")
        # Same parameter-at-a-time transfer as TRL GRPO's server mode.
        for name, parameter in unwrapped.named_parameters():
            context = deepspeed.zero.GatheredParameters([parameter]) if zero3 else nullcontext()
            status = [None]
            with context:
                if self.accelerator.is_main_process:
                    try:
                        name = name.replace("_checkpoint_wrapped_module.", "")
                        self.client.update_named_param(name, parameter.data)
                    except Exception as error:
                        status[0] = str(error)
            broadcast_object_list(status, from_process=0)
            if status[0] is not None:
                raise RuntimeError(status[0])
        status = [None]
        if self.accelerator.is_main_process:
            try:
                self.client.reset_prefix_cache()
            except Exception as error:
                status[0] = str(error)
        broadcast_object_list(status, from_process=0)
        if status[0] is not None:
            raise RuntimeError(status[0])
        self.last_sync_step = step

    def generate(self, prompts, sampling):
        local_ids = [prompt.tolist() for prompt in prompts]
        # Keeping per-rank lists handles unequal local batch sizes without offsets assumptions.
        per_rank = gather_object([local_ids])
        result = [None, None]
        if self.accelerator.is_main_process:
            try:
                response = self.client.session.post(
                    self.client.base_url + "/generate_ids/",
                    json={"prompts": [ids for rows in per_rank for ids in rows],
                          "sampling": sampling}, timeout=self.timeout,
                )
                response.raise_for_status()
                completions = response.json()["completion_ids"]
                if len(completions) != sum(map(len, per_rank)):
                    raise RuntimeError("vLLM returned a different number of completions than prompts")
                result[0] = completions
            except Exception as error:
                result[1] = str(error)
        broadcast_object_list(result, from_process=0)
        if result[1] is not None:
            raise RuntimeError(result[1])
        start = sum(len(rows) for rows in per_rank[:self.accelerator.process_index])
        return result[0][start:start + len(local_ids)]

    def close(self):
        if self.client is not None:
            atexit.unregister(self.client.close_communicator)
            self.client.session.close()
            # The server's entire process group is owned by this trainer.
            self.client = None
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
            except ProcessLookupError:
                pass
            self.process = None
        if self.log_file is not None:
            self.log_file.close()
            self.log_file = None
        atexit.unregister(self.close)
        self.last_sync_step = None
        self.started = False
