import subprocess
from enum import Enum
import os
import logging
import threading
import time


class Status(Enum):
    NotStarted = 0
    Running = 1
    Stopped = 2


class SGLang:
    cmd_template = " ".join(
        [
            "python -m sglang.launch_server",
            "--host {host}",
            "--port {port}",
            "--model-path {model_dir}",
            "--served-model-name {model_name}",
            "--tp {tensor_parallel_size}",
            "--trust-remote-code",
        ]
    )

    def __init__(
        self,
        model_path,
        device_id="0",
        host="0.0.0.0",
        port=5000,
        model_name="default",
        dtype="auto",
        disable_cuda_graph=True,
        mem_fraction_static=None,
        attention_backend="flashinfer",
        enable_soft_thinking=False,
        max_topk=15,
        disable_overlap_schedule=False,
        sampling_backend="flashinfer",
        max_generated_tokens=32768,
    ):
        self.model_path = model_path
        self.device_id = device_id
        self.host = host
        self.port = port
        self.dtype = dtype
        self.cmd = SGLang.cmd_template
        
        if dtype != "auto":
             self.cmd += f" --dtype {dtype}"

        if disable_cuda_graph:
            self.cmd += " --disable-cuda-graph"

        if mem_fraction_static is not None:
            self.cmd += f" --mem-fraction-static {mem_fraction_static}"

        if attention_backend:
            self.cmd += f" --attention-backend {attention_backend}"

        if enable_soft_thinking:
            self.cmd += " --enable-soft-thinking"

        if max_topk:
            self.cmd += f" --max-topk {max_topk}"

        if disable_overlap_schedule:
            self.cmd += " --disable-overlap-schedule"

        if sampling_backend:
            self.cmd += f" --sampling-backend {sampling_backend}"

        if max_generated_tokens:
            self.cmd += f" --max-total-tokens {max_generated_tokens}"

        self.model_name = model_name
        self.tensor_parallel_size = len(str(device_id).split(","))
        self.status = Status.NotStarted
        self.process = None
        self.logs = []

    @property
    def endpoint(self):
        return f"http://{self.host}:{self.port}/v1/"

    def start(self):
        def _drain(pipe):
            for line in iter(pipe.readline, ""):
                self.logs.append(line)
                print(line, end="")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.device_id
        # env["NCCL_DEBUG"] = "TRACE" 
        
        self.process = subprocess.Popen(
            self.cmd.format(
                host=self.host,
                port=self.port,
                model_dir=self.model_path,
                model_name=self.model_name,
                tensor_parallel_size=self.tensor_parallel_size,
            ).split(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            shell=False,
            env=env,
        )
        t = threading.Thread(target=_drain, args=(self.process.stdout,), daemon=True)
        t.start()

        while True:
            while not any(self.logs):
                time.sleep(1)
            line = self.logs.pop(0)
            if "The server is fired up and ready to roll" in line or "Application startup complete" in line:
                logging.info("SGLang process started successfully.")
                self.status = Status.Running
                break
    
    def stop(self):
        if self.process:
            self.process.terminate()
            self.process.wait()
            self.status = Status.Stopped
