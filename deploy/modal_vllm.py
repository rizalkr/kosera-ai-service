"""Serverless vLLM deployment and LoRA merge helper for Kosera SPK on Modal.com.

Serves the merged Qwen2.5-7B-Instruct + Phase 4 QLoRA model on an NVIDIA L4
GPU (24 GB VRAM) using vLLM's OpenAI-compatible HTTP server with Hermes tool
calling and scale-to-zero enabled.
"""

import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "kosera-vllm"
BASE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SERVED_MODEL_NAME = "kosera-qwen2.5-7b"
VLLM_PORT = 8000
MINUTES = 60

GPU_TYPE = os.environ.get("KOSERA_MODAL_GPU", "L4")
SCALEDOWN_WINDOW = int(os.environ.get("KOSERA_SCALEDOWN_SECONDS", str(3 * MINUTES)))
FAST_BOOT = os.environ.get("KOSERA_FAST_BOOT", "true").strip().lower() in ("1", "true", "yes")
MAX_MODEL_LEN = int(os.environ.get("KOSERA_MAX_MODEL_LEN", "4096"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("KOSERA_GPU_MEMORY_UTILIZATION", "0.90"))

MODELS_MOUNT = "/models"
ADAPTER_DIR = "/models/lora_adapter"
MERGED_DIR = "/models/merged_bf16"
SECRET_NAME = "kosera-llm-secret"

app = modal.App(APP_NAME)

model_vol = modal.Volume.from_name("kosera-models", create_if_missing=True)
hf_cache_vol = modal.Volume.from_name("kosera-hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("kosera-vllm-cache", create_if_missing=True)

merge_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.46.0",
        "peft>=0.14.0",
        "accelerate>=1.0.0",
        "safetensors>=0.4.5",
        "huggingface_hub[hf_transfer]>=0.26.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
    )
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


@app.function(
    image=merge_image,
    gpu=GPU_TYPE,
    timeout=30 * MINUTES,
    volumes={
        MODELS_MOUNT: model_vol,
        "/root/.cache/huggingface": hf_cache_vol,
    },
)
def merge_adapter(force: bool = False) -> None:
    """Merge the uploaded Phase 4 QLoRA adapter into bfloat16 base weights."""
    import json
    import shutil
    import time

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_vol.reload()

    adapter_dir = Path(ADAPTER_DIR)
    merged_dir = Path(MERGED_DIR)

    if (merged_dir / "config.json").exists() and not force:
        print(f"Merged model already exists at {merged_dir}. Pass --force to rebuild.")
        return

    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Missing LoRA adapter at {adapter_dir}. Upload it first with: "
            "modal volume put kosera-models outputs-phase-4/lora_adapter /lora_adapter"
        )

    t0 = time.time()
    print(f"Loading base model {BASE_MODEL_ID} in bfloat16...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"Attaching and merging adapter from {adapter_dir}...")
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()
    merged_model.eval()

    merged_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged bfloat16 weights to {merged_dir}...")
    merged_model.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(merged_dir))

    adapter_template = adapter_dir / "chat_template.jinja"
    target_template = merged_dir / "chat_template.jinja"
    if adapter_template.exists():
        shutil.copy2(adapter_template, target_template)
    elif getattr(tokenizer, "chat_template", None):
        template_text = (
            tokenizer.chat_template
            if isinstance(tokenizer.chat_template, str)
            else json.dumps(tokenizer.chat_template)
        )
        target_template.write_text(template_text, encoding="utf-8")

    model_vol.commit()
    hf_cache_vol.commit()

    saved_files = sorted(p.name for p in merged_dir.iterdir())
    print(f"Merge complete in {time.time() - t0:.1f}s. Files ({len(saved_files)}): {saved_files}")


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
    """Start the OpenAI-compatible vLLM HTTP server on Modal."""
    model_vol.reload()

    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            f"LLM_API_KEY is missing or empty in Modal secret '{SECRET_NAME}'. "
            "Create it with: modal secret create kosera-llm-secret LLM_API_KEY=<secret>"
        )

    hf_model_id = os.environ.get("HF_MODEL_ID", "").strip()
    if hf_model_id:
        model_target = hf_model_id
    elif (Path(MERGED_DIR) / "config.json").exists():
        model_target = MERGED_DIR
    else:
        raise RuntimeError(
            f"No merged model found at {MERGED_DIR} and HF_MODEL_ID is not set. "
            "Run `modal run deploy/modal_vllm.py::merge_adapter` after uploading "
            "`outputs-phase-4/lora_adapter`, or set HF_MODEL_ID in `kosera-llm-secret`."
        )

    cmd = [
        "vllm",
        "serve",
        model_target,
        "--served-model-name",
        SERVED_MODEL_NAME,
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
    if FAST_BOOT:
        cmd.append("--enforce-eager")

    redacted = cmd[:-1] + ["***"] if not FAST_BOOT else cmd[:-2] + ["***", "--enforce-eager"]
    print(f"Starting vLLM server for '{model_target}': {' '.join(redacted)}")
    subprocess.Popen(cmd)
