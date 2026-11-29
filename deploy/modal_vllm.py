"""Serverless shared-base Multi-LoRA vLLM deployment for Kosera SPK on Modal.com.

Serves a single cached Qwen/Qwen2.5-7B-Instruct base model in bfloat16 on an
NVIDIA L4 GPU (24 GB VRAM) using vLLM's OpenAI-compatible HTTP server with
Hermes tool calling, scale-to-zero, and dynamic Multi-LoRA adapter discovery
under /models/adapters/<adapter-name>.
"""

import json
import os
import re
import subprocess
from pathlib import Path

import modal

APP_NAME = os.environ.get("MODAL_APP_NAME", "kosera-vllm")
BASE_MODEL_ID = os.environ.get("KOSERA_BASE_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
VLLM_PORT = 8000
MINUTES = 60

GPU_TYPE = os.environ.get("KOSERA_MODAL_GPU", "L4")
SCALEDOWN_WINDOW = int(os.environ.get("KOSERA_SCALEDOWN_SECONDS", str(3 * MINUTES)))
FAST_BOOT = os.environ.get("KOSERA_FAST_BOOT", "true").strip().lower() in ("1", "true", "yes")
MAX_MODEL_LEN = int(os.environ.get("KOSERA_MAX_MODEL_LEN", "4096"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("KOSERA_GPU_MEMORY_UTILIZATION", "0.90"))
DEFAULT_MAX_LORAS = int(os.environ.get("KOSERA_MAX_LORAS", "4"))
DEFAULT_MAX_LORA_RANK = int(os.environ.get("KOSERA_MAX_LORA_RANK", "32"))

MODELS_MOUNT = "/models"
ADAPTERS_DIR = "/models/adapters"
SECRET_NAME = "kosera-llm-secret"
ADAPTER_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")

app = modal.App(APP_NAME)

model_vol = modal.Volume.from_name("kosera-models", create_if_missing=True)
hf_cache_vol = modal.Volume.from_name("kosera-hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("kosera-vllm-cache", create_if_missing=True)

hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_transfer]>=0.26.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm>=0.8.5",
        "huggingface_hub[hf_transfer]>=0.26.0",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


def _discover_lora_adapters(adapters_root: Path) -> tuple[list[tuple[str, Path]], int]:
    """Scan adapters_root for valid PEFT LoRA directories and return (adapters, max_rank)."""
    max_rank = DEFAULT_MAX_LORA_RANK
    adapters: list[tuple[str, Path]] = []

    if not adapters_root.is_dir():
        return adapters, max_rank

    for child in sorted(adapters_root.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        if not ADAPTER_NAME_PATTERN.match(child.name):
            print(f"Warning: skipping adapter directory with unsupported name: {child.name}")
            continue
        config_path = child / "adapter_config.json"
        if not config_path.is_file():
            print(f"Warning: skipping {child} (missing adapter_config.json)")
            continue

        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            rank = config.get("r")
            if isinstance(rank, int) and not isinstance(rank, bool) and rank > 0:
                max_rank = max(max_rank, rank)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Warning: failed to read {config_path}: {exc}")

        adapters.append((child.name, child))

    return adapters, max_rank


@app.function(
    image=hf_image,
    timeout=30 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
    },
)
def cache_base_model() -> None:
    """Pre-download and commit the shared base model snapshot to hf_cache_vol."""
    import time

    from huggingface_hub import snapshot_download

    t0 = time.time()
    print(f"Pre-caching base model '{BASE_MODEL_ID}' into /root/.cache/huggingface...")
    local_path = snapshot_download(repo_id=BASE_MODEL_ID)
    hf_cache_vol.commit()
    print(f"Cached '{BASE_MODEL_ID}' at {local_path} in {time.time() - t0:.1f}s.")


@app.function(
    image=vllm_image,
    gpu=GPU_TYPE,
    scaledown_window=SCALEDOWN_WINDOW,
    timeout=10 * MINUTES,
    volumes={
        MODELS_MOUNT: model_vol,
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
    secrets=[modal.Secret.from_name(SECRET_NAME)],
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve() -> None:
    """Start the OpenAI-compatible Multi-LoRA vLLM HTTP server on Modal."""
    model_vol.reload()
    hf_cache_vol.reload()

    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            f"LLM_API_KEY is missing or empty in Modal secret '{SECRET_NAME}'. "
            "Create it with: modal secret create kosera-llm-secret LLM_API_KEY=<secret>"
        )

    adapters, max_rank = _discover_lora_adapters(Path(ADAPTERS_DIR))

    cmd = [
        "vllm",
        "serve",
        BASE_MODEL_ID,
        "--served-model-name",
        BASE_MODEL_ID,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(GPU_MEMORY_UTILIZATION),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--api-key",
        api_key,
    ]

    if adapters:
        max_loras = max(DEFAULT_MAX_LORAS, len(adapters))
        cmd.extend([
            "--enable-lora",
            "--max-loras",
            str(max_loras),
            "--max-lora-rank",
            str(max_rank),
            "--lora-modules",
        ])
        cmd.extend(f"{name}={path}" for name, path in adapters)
    else:
        print(
            f"Warning: no LoRA adapters found under {ADAPTERS_DIR}. "
            f"Serving base model '{BASE_MODEL_ID}' only."
        )

    if FAST_BOOT:
        cmd.append("--enforce-eager")

    redacted = list(cmd)
    redacted[redacted.index("--api-key") + 1] = "***"
    print(
        f"Starting vLLM server for '{BASE_MODEL_ID}' "
        f"({len(adapters)} adapter(s)): {' '.join(redacted)}"
    )
    subprocess.Popen(cmd)
