from fastapi import FastAPI, Request, Response
from contextlib import asynccontextmanager
import httpx
import argparse
import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional
import logging

from .sglang_facade import SGLang, Status

# Try to setup CUDA_HOME from pip-installed nvidia-cuda-nvcc-cu12 if available
if "CUDA_HOME" not in os.environ:
    cuda_home_set = False
    try:
        import nvidia.cuda_nvcc
        # Try to find nvcc in the nvidia.cuda_nvcc package directory
        import importlib.util
        spec = importlib.util.find_spec("nvidia.cuda_nvcc")
        if spec and spec.submodule_search_locations:
            for search_path in spec.submodule_search_locations:
                cuda_path = Path(search_path)
                nvcc_path = cuda_path / "bin" / "nvcc"
                if nvcc_path.exists():
                    logging.info(f"Found pip-installed nvcc at {cuda_path}")
                    os.environ["CUDA_HOME"] = str(cuda_path)
                    os.environ["PATH"] = f"{cuda_path}/bin:{os.environ.get('PATH', '')}"
                    lib_path = cuda_path / "lib64"
                    if lib_path.exists():
                        current_ld = os.environ.get("LD_LIBRARY_PATH", "")
                        os.environ["LD_LIBRARY_PATH"] = f"{lib_path}:{current_ld}"
                    cuda_home_set = True
                    break
    except (ImportError, AttributeError):
        pass
    
    # Fallback: set a dummy CUDA_HOME to avoid deep_gemm initialization error
    if not cuda_home_set:
        # Check common CUDA installation paths
        for potential_cuda in ["/usr/local/cuda", "/opt/cuda", "/usr/local/cuda-12", "/usr/local/cuda-11"]:
            if Path(potential_cuda).exists():
                logging.info(f"Using system CUDA at {potential_cuda}")
                os.environ["CUDA_HOME"] = potential_cuda
                cuda_home_set = True
                break
        
        # Last resort: set a dummy path to avoid assertion error in deep_gemm
        if not cuda_home_set:
            logging.warning("CUDA_HOME not found. Setting dummy path to avoid deep_gemm error.")
            os.environ["CUDA_HOME"] = "/usr/local/cuda"

try:
    from aztool.azcp import AzFolder, LocalFolder
except ImportError:  # keep old behaviour when aztool missing
    AzFolder = None
    LocalFolder = None

try:
    from huggingface_hub import snapshot_download
except ImportError:
    snapshot_download = None

# Hardcoded HuggingFace model ID for automatic download
DEFAULT_HF_MODEL_ID = "microsoft/Fara-7B"


def _is_azure_blob_url(model_path: str) -> bool:
    return (
        model_path.startswith(("https://", "http://"))
        and "blob.core.windows.net" in model_path
    )


def _download_model_from_hf(
    output_dir: Path, model_id: str = DEFAULT_HF_MODEL_ID
) -> str:
    """Download model from HuggingFace Hub if not already present."""
    if snapshot_download is None:
        raise ImportError(
            "huggingface_hub is required for automatic model download. "
            "Install it with: pip install huggingface_hub"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"Downloading {model_id} from HuggingFace to {output_dir}")
    logging.info("This may take a while depending on your internet connection...")

    try:
        snapshot_download(
            repo_id=model_id,
            local_dir=str(output_dir),
            local_dir_use_symlinks=False,
        )
        logging.info(f"Successfully downloaded model to {output_dir}")
        return str(output_dir.resolve())
    except Exception as e:
        logging.error(f"Error downloading model: {e}")
        logging.error("If you're getting authentication errors, you may need to:")
        logging.error("  1. Install huggingface-cli: pip install -U huggingface_hub")
        logging.error("  2. Login: huggingface-cli login")
        logging.error("  3. Or set HF_TOKEN environment variable")
        raise


def _extract_model_name(model_url: str) -> str:
    """Extract model name from URL for consistent naming."""
    url_parts = model_url.rstrip("/").split("/")
    return url_parts[-1] if url_parts else model_url


def _cache_model(model_url: str) -> str:
    if AzFolder is None:
        raise RuntimeError(
            "Azure support not available. Install aztool or run without --cache."
        )

    cache_root = Path(args.cache_dir or os.path.expanduser("~/.cache/sglang_models"))
    cache_root.mkdir(parents=True, exist_ok=True)

    model_name = _extract_model_name(model_url)
    cache_key = f"{model_name}_{hashlib.md5(model_url.encode()).hexdigest()[:8]}"
    cached_model_path = cache_root / cache_key

    if cached_model_path.exists() and cached_model_path.is_dir():
        return str(cached_model_path)

    model_az = AzFolder.from_uri(model_url)
    context = model_az.mount()
    context.mount()
    copy_error: Optional[Exception] = None
    try:
        if cached_model_path.exists():
            shutil.rmtree(cached_model_path)
        shutil.copytree(context.path, cached_model_path)
    except OSError as exc:
        copy_error = exc
    finally:
        context.unmount()
        if copy_error:
            raise copy_error

    return str(cached_model_path)


def _prepare_cached_model(model_url: str) -> str:
    if _is_azure_blob_url(model_url):
        return _cache_model(model_url)

    model_path = Path(model_url).expanduser()
    if not model_path.exists():
        # Try downloading from HF
        hf_cache_dir = Path(args.cache_dir or os.path.expanduser("~/.cache/sglang_models")) / "hf"
        return _download_model_from_hf(hf_cache_dir / model_url, model_url)
    return str(model_path.resolve())


class AzSGLang:
    def __init__(
        self,
        model_url,
        port,
        device_id,
        dtype="auto",
        use_external_endpoint=False,
        disable_cuda_graph=True,
        mem_fraction_static=0.8,
        attention_backend="flashinfer",
        enable_soft_thinking=False,
        max_topk=10,
        disable_overlap_schedule=False,
        sampling_backend="flashinfer",
        max_generated_tokens=32768,
    ):
        self.model_az = None
        self.local_model_path = None
        self.sglang = None
        self.context = None
        self.device_id = device_id
        self.dtype = dtype
        self.disable_cuda_graph = disable_cuda_graph
        self.mem_fraction_static = mem_fraction_static
        self.attention_backend = attention_backend
        self.enable_soft_thinking = enable_soft_thinking
        self.max_topk = max_topk
        self.disable_overlap_schedule = disable_overlap_schedule
        self.sampling_backend = sampling_backend
        self.max_generated_tokens = max_generated_tokens
        self.use_external_endpoint = use_external_endpoint
        if model_url and not use_external_endpoint:
            if _is_azure_blob_url(model_url):
                self.model_az = AzFolder.from_uri(model_url)
            else:
                model_path = Path(model_url).expanduser()
                if not model_path.exists():
                    logging.warning(f"Local model directory not found: {model_url}")
                    logging.info(f"Attempting to download {DEFAULT_HF_MODEL_ID} from HuggingFace...")
                    hf_cache_dir = Path(args.cache_dir or os.path.expanduser("~/.cache/sglang_models")) / "hf"
                    self.local_model_path = _download_model_from_hf(hf_cache_dir / model_url, model_url)
                else:
                    self.local_model_path = str(model_path.resolve())
            self.port = port

    def __enter__(self):
        if self.use_external_endpoint:
            print("Using external endpoint, skipping SGLang startup")
            return self

        if self.model_az:
            self.context = self.model_az.mount()
            self.context.mount()
            print(f"SGLang has mounted model at {self.context.path}, contents:")
            for root, dirs, files in os.walk(self.context.path):
                for file in files:
                    print(f"\t{os.path.join(root, file)}")
            
            self.sglang = SGLang(
                model_path=self.context.path,
                port=self.port,
                device_id=self.device_id,
                model_name=_extract_model_name(args.model_url),
                dtype=self.dtype,
                disable_cuda_graph=self.disable_cuda_graph,
                mem_fraction_static=self.mem_fraction_static,
                attention_backend=self.attention_backend,
                enable_soft_thinking=self.enable_soft_thinking,
                max_topk=self.max_topk,
                disable_overlap_schedule=self.disable_overlap_schedule,
                sampling_backend=self.sampling_backend,
                max_generated_tokens=self.max_generated_tokens,
            )
            self.sglang.start()
            print("SGLang has started")
        elif self.local_model_path:
            print(f"SGLang using on-disk model at path {self.local_model_path}, contents:")
            for root, dirs, files in os.walk(self.local_model_path):
                for file in files:
                    print(f"\t{os.path.join(root, file)}")
            
            self.sglang = SGLang(
                model_path=self.local_model_path,
                port=self.port,
                device_id=self.device_id,
                model_name=_extract_model_name(args.model_url),
                dtype=self.dtype,
                disable_cuda_graph=self.disable_cuda_graph,
                mem_fraction_static=self.mem_fraction_static,
                attention_backend=self.attention_backend,
                enable_soft_thinking=self.enable_soft_thinking,
                max_topk=self.max_topk,
                disable_overlap_schedule=self.disable_overlap_schedule,
                sampling_backend=self.sampling_backend,
                max_generated_tokens=self.max_generated_tokens,
            )
            self.sglang.start()
            print("SGLang has started")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.sglang:
            if self.sglang.status == Status.Running:
                self.sglang.stop()
        if self.context:
            self.context.unmount()


@asynccontextmanager
async def lifespan(app: FastAPI):
    cached_sglang: Optional[SGLang] = None
    az_sglang: Optional[AzSGLang] = None

    try:
        app.state.resolved_model_path = None
        app.state.model_name = None
        
        if args.cache and args.model_url:
            model_path = _prepare_cached_model(args.model_url)
            app.state.resolved_model_path = model_path
            app.state.model_name = _extract_model_name(args.model_url)
            cached_sglang = SGLang(
                model_path=model_path,
                port=args.sglang_port,
                device_id=args.device_id,
                model_name=_extract_model_name(args.model_url),
                dtype=args.dtype,
                disable_cuda_graph=args.disable_cuda_graph,
                mem_fraction_static=args.mem_fraction_static,
                attention_backend=args.attention_backend,
                enable_soft_thinking=args.enable_soft_thinking,
                max_topk=args.max_topk,
                disable_overlap_schedule=args.disable_overlap_schedule,
                sampling_backend=args.sampling_backend,
                max_generated_tokens=args.max_generated_tokens,
            )
            cached_sglang.start()
        else:
            az_sglang = AzSGLang(
                model_url=args.model_url,
                port=args.sglang_port,
                device_id=args.device_id,
                dtype=args.dtype,
                disable_cuda_graph=args.disable_cuda_graph,
                mem_fraction_static=args.mem_fraction_static,
                attention_backend=args.attention_backend,
                enable_soft_thinking=args.enable_soft_thinking,
                max_topk=args.max_topk,
                disable_overlap_schedule=args.disable_overlap_schedule,
                sampling_backend=args.sampling_backend,
                max_generated_tokens=args.max_generated_tokens,
            )
            az_sglang.__enter__()
            if az_sglang.sglang:
                app.state.resolved_model_path = az_sglang.sglang.model_path
                app.state.model_name = az_sglang.sglang.model_name
            elif az_sglang.local_model_path:
                 app.state.resolved_model_path = az_sglang.local_model_path
                 app.state.model_name = _extract_model_name(args.model_url) if args.model_url else "default"

        yield
    finally:
        if cached_sglang and cached_sglang.status == Status.Running:
            cached_sglang.stop()
        if az_sglang:
            az_sglang.__exit__(None, None, None)
        app.state.resolved_model_path = None
        app.state.model_name = None


app = FastAPI(lifespan=lifespan)


@app.post("/v1/chat/completions")
async def post_v1_chat_completions(request: Request):
    body = await request.body()
    
    # Parse the request to check if streaming is enabled
    import json
    try:
        request_data = json.loads(body)
        is_streaming = request_data.get("stream", False)
    except:
        is_streaming = False
    
    if is_streaming:
        # Handle streaming response
        async def stream_response():
            async with httpx.AsyncClient() as client:
                async with client.stream(
                    "POST",
                    f"http://localhost:{args.sglang_port}/v1/chat/completions",
                    content=body,
                    headers=dict(request.headers),
                    timeout=None,
                ) as resp:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
        
        from fastapi.responses import StreamingResponse
        return StreamingResponse(
            stream_response(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            }
        )
    else:
        # Handle non-streaming response
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"http://localhost:{args.sglang_port}/v1/chat/completions",
                content=body,
                headers=dict(request.headers),
                timeout=None,
            )
            return Response(
                content=resp.content, status_code=resp.status_code, headers=resp.headers
            )


@app.get("/model")
async def get_model():
    return {"model": app.state.model_name, "model_url": args.model_url}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run sglang from azure blob model")
    parser.add_argument("--model_url", type=str, default=None, help="Model URL")
    parser.add_argument("--port", type=int, default=5000, help="port")
    parser.add_argument("--sglang_port", type=int, default=5001, help="sglang port")
    parser.add_argument("--device_id", type=str, default="0", help="device id")
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["auto", "half", "float16", "bfloat16", "float", "float32"],
        default="auto",
        help="Data type for SGLang model (default: auto)",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Enable caching / local path serving instead of Azure mount",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Directory to cache downloaded models (default: ~/.cache/sglang_models)",
    )
    parser.add_argument(
        "--disable-cuda-graph",
        action="store_true",
        help="Disable CUDA graph capture (useful if nvcc is missing)",
    )
    parser.add_argument(
        "--mem-fraction-static",
        type=float,
        default=None,
        help="Fraction of GPU memory to allocate statically (e.g., 0.8 or 0.7)",
    )
    parser.add_argument(
        "--attention-backend",
        type=str,
        choices=["flashinfer", "triton", "torch_native"],
        default="flashinfer",
        help="Attention backend to use (use 'triton' or 'torch_native' to avoid nvcc requirement)",
    )
    parser.add_argument(
        "--enable-soft-thinking",
        action="store_true",
        help="Enable Soft Thinking mode for improved reasoning",
    )
    parser.add_argument(
        "--max-topk",
        type=int,
        default=15,
        help="Maximum top-k value for Soft Thinking (default: 15)",
    )
    parser.add_argument(
        "--disable-overlap-schedule",
        action="store_true",
        help="Disable overlap scheduling (required for Soft Thinking)",
    )
    parser.add_argument(
        "--sampling-backend",
        type=str,
        choices=["flashinfer", "pytorch"],
        default="flashinfer",
        help="Sampling backend to use (default: flashinfer)",
    )
    parser.add_argument(
        "--max-generated-tokens",
        type=int,
        default=32768,
        help="Maximum number of tokens to generate (default: 32768)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature (default: 0.6)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p (nucleus) sampling parameter (default: 0.95)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=30,
        help="Top-k sampling parameter (default: 30)",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=0.0,
        help="Min-p sampling parameter (default: 0.0)",
    )
    parser.add_argument(
        "--after-thinking-temperature",
        type=float,
        default=0.6,
        help="Temperature after thinking phase (default: 0.6)",
    )
    parser.add_argument(
        "--after-thinking-top-p",
        type=float,
        default=0.95,
        help="Top-p after thinking phase (default: 0.95)",
    )
    parser.add_argument(
        "--after-thinking-top-k",
        type=int,
        default=30,
        help="Top-k after thinking phase (default: 30)",
    )
    parser.add_argument(
        "--after-thinking-min-p",
        type=float,
        default=0.0,
        help="Min-p after thinking phase (default: 0.0)",
    )
    parser.add_argument(
        "--early-stopping-entropy-threshold",
        type=float,
        default=0.0,
        help="Entropy threshold for early stopping (default: 0.0)",
    )
    parser.add_argument(
        "--early-stopping-length-threshold",
        type=int,
        default=256,
        help="Length threshold for early stopping (default: 256)",
    )
    args = parser.parse_args()
    # Print arguments for debugging
    print("Starting AzSGLang with arguments:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")
        
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=args.port)
