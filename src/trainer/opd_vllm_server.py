"""Local token-ID rollout server using TRL's NCCL weight-sync worker extension."""

import argparse
from contextlib import asynccontextmanager
import multiprocessing as mp


def worker(connection, model, memory_fraction, max_model_len):
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=memory_fraction,
        max_model_len=max_model_len,
        skip_tokenizer_init=True,
        enable_prefix_caching=True,
        worker_extension_cls="trl.scripts.vllm_serve.WeightSyncWorkerExtension",
    )
    connection.send("ready")
    while True:
        request = connection.recv()
        if request["method"] == "shutdown":
            break
        try:
            if request["method"] == "generate":
                outputs = llm.generate(
                    [{"prompt_token_ids": ids} for ids in request["prompts"]],
                    sampling_params=SamplingParams(**request["sampling"]),
                    use_tqdm=False,
                )
                result = [list(output.outputs[0].token_ids) for output in outputs]
            else:
                result = getattr(llm, request["method"])(**request.get("kwargs", {}))
            if request.get("reply", True):
                connection.send({"result": result})
        except Exception as error:
            connection.send({"error": str(error)})
            raise


def main():
    from fastapi import FastAPI, HTTPException
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--memory-fraction", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=2048)
    args = parser.parse_args()
    context = mp.get_context("spawn")
    connection, child = context.Pipe()
    process = context.Process(
        target=worker,
        args=(child, args.model, args.memory_fraction, args.max_model_len),
    )

    def receive():
        while not connection.poll(1):
            if not process.is_alive():
                raise HTTPException(500, "vLLM worker exited; see the server log")
        result = connection.recv()
        if "error" in result:
            raise HTTPException(500, result["error"])
        return result["result"]

    @asynccontextmanager
    async def lifespan(app):
        process.start()
        try:
            while not connection.poll(1):
                if not process.is_alive():
                    raise RuntimeError("vLLM startup failed; see the server log")
            assert connection.recv() == "ready"
            yield
        finally:
            if process.is_alive():
                connection.send({"method": "shutdown"})
                process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)

    app = FastAPI(lifespan=lifespan)

    @app.get("/health/")
    async def health():
        return {"status": "ok"}

    @app.get("/get_world_size/")
    async def world_size():
        return {"world_size": 1}

    @app.post("/generate_ids/")
    async def generate(request: dict):
        connection.send({"method": "generate", **request})
        return {"completion_ids": receive()}

    @app.post("/init_communicator/")
    async def init_communicator(request: dict):
        connection.send({"method": "collective_rpc", "reply": False,
                         "kwargs": {"method": "init_communicator", "kwargs": request}})
        return {"status": "ok"}

    @app.post("/update_named_param/")
    async def update_named_param(request: dict):
        connection.send({"method": "collective_rpc", "reply": False,
                         "kwargs": {"method": "update_named_param",
                                    "args": (request["name"], request["dtype"], request["shape"])}})
        return {"status": "ok"}

    @app.post("/reset_prefix_cache/")
    async def reset_prefix_cache():
        connection.send({"method": "reset_prefix_cache"})
        receive()
        return {"status": "ok"}

    @app.post("/close_communicator/")
    async def close_communicator():
        connection.send({"method": "collective_rpc", "reply": False,
                         "kwargs": {"method": "close_communicator"}})
        return {"status": "ok"}

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
