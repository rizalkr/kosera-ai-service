# Persistent Deployment Recipes (Phase 7.2)

This folder provides production deployment recipes for serving the merged **`Qwen/Qwen2.5-7B-Instruct` + QLoRA** model (`outputs-phase-7/`) outside ephemeral Google Colab sessions.

---

## Option A1: Serverless Scale-to-Zero GPU on Modal.com (`$30/mo` Starter Credit)

Best for low-to-medium production traffic and 24/7 availability without paying for idle GPU time, as well as sharing one **`Qwen/Qwen2.5-7B-Instruct`** base model across multiple QLoRA projects. `deploy/modal_vllm.py` serves `Qwen/Qwen2.5-7B-Instruct` in `bfloat16` on an **NVIDIA L4 (24 GB VRAM)** with `scaledown_window=180s` (3 minutes), persistent Modal Volumes (`kosera-models`, `kosera-hf-cache`, `kosera-vllm-cache`), `--enable-lora` Multi-LoRA routing, and `--enforce-eager` for faster cold starts.

### 1. Install Modal CLI and Authenticate

```bash
pip install modal
modal setup
```

### 2. Create Volume and Upload Phase 4 LoRA Adapter

Create the shared `kosera-models` volume and upload `outputs-phase-4/lora_adapter/` into `/adapters/kosera-qwen2.5-7b` (no merge step required):

```bash
modal volume create kosera-models
modal volume put kosera-models outputs-phase-4/lora_adapter /adapters/kosera-qwen2.5-7b
modal volume ls kosera-models /adapters/kosera-qwen2.5-7b
```

### 3. Create the Required Modal Secret

Create `kosera-llm-secret` before running any `modal run` or `modal deploy` command (Modal hydrates all app functions, including `serve()`, on invocation):

```bash
LLM_API_KEY=$(openssl rand -hex 24)
echo "Generated LLM_API_KEY: $LLM_API_KEY"
modal secret create kosera-llm-secret LLM_API_KEY="$LLM_API_KEY"
```

### 4. Pre-Cache the Shared Base Model (CPU-Only, One-Time)

Download `Qwen/Qwen2.5-7B-Instruct` into the persistent `kosera-hf-cache` volume on CPU so GPU cold starts do not wait on Hugging Face downloads:

```bash
modal run deploy/modal_vllm.py::cache_base_model
```

### 5. Deploy the Multi-LoRA vLLM Endpoint

```bash
modal deploy deploy/modal_vllm.py
```

Modal will print your permanent HTTPS URL, for example:
`https://<your-workspace>--kosera-vllm-serve.modal.run`

Optional deploy-time overrides: `MODAL_APP_NAME` (default `kosera-vllm`), `KOSERA_BASE_MODEL_ID` (default `Qwen/Qwen2.5-7B-Instruct`), `KOSERA_MODAL_GPU` (default `L4`), `KOSERA_SCALEDOWN_SECONDS` (default `180`), `KOSERA_FAST_BOOT` (default `true`), `KOSERA_MAX_MODEL_LEN` (default `4096`), `KOSERA_MAX_LORAS` (default `4`), `KOSERA_MAX_LORA_RANK` (default `32`).

### 6. Configure `kosera-spk/.env.local` and Smoke Test

```env
AI_SERVICE_URL=http://localhost:8000
LLM_PROVIDER=openai-compatible
LLM_SERVICE_URL=https://<your-workspace>--kosera-vllm-serve.modal.run
LLM_MODEL_NAME=kosera-qwen2.5-7b
LLM_API_KEY=<your-generated-key>
LLM_SKIP_HEALTH_PROBE=true
```

Verify `/v1/models` and `/v1/chat/completions` (first request after idle incurs ~20-45s container cold start):

```bash
curl -s https://<your-workspace>--kosera-vllm-serve.modal.run/v1/models \
  -H "Authorization: Bearer $LLM_API_KEY" | jq .

curl -s https://<your-workspace>--kosera-vllm-serve.modal.run/v1/chat/completions \
  -H "Authorization: Bearer $LLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "kosera-qwen2.5-7b",
    "temperature": 0,
    "messages": [{"role": "user", "content": "Halo Kosera!"}]
  }' | jq .
```

### Adding Additional QLoRA Projects (Multi-LoRA)

Any new project fine-tuned on **`Qwen/Qwen2.5-7B-Instruct`** can share this exact same base model and GPU endpoint:

```bash
modal volume put kosera-models /path/to/lora_adapter /adapters/<project-name>
modal deploy deploy/modal_vllm.py
```

Each application hits the same `LLM_SERVICE_URL` and `LLM_API_KEY`, selecting its own adapter by setting `"model": "<project-name>"` (valid characters: `A-Za-z0-9._-`).

> **Scale-to-Zero Cost & Health-Check Notice (`kosera-spk`):**
> `kosera-spk` calls `/api/ai/health` on page load (`useAIServiceStatus` refreshes every `60000 ms`, and `KoseraChatWidget` checks on mount/open). Setting `LLM_SKIP_HEALTH_PROBE=true` in `kosera-spk/.env.local` causes `/api/ai/health` to return `standby` (`AI Siap` in the chat widget) without probing `/v1/models`, preventing background browser tabs from resetting Modal's `scaledown_window` and burning idle GPU credits. Modal then wakes automatically only when a user sends a real chat message to `/api/chat`.

---

## Option A2: Dedicated GPU Instance / RunPod with `vLLM` (`vllm_launch.sh`)

Best for always-on dedicated GPU VMs (`>= 20 GB VRAM` for `bfloat16`, e.g., RunPod, AWS `g5.xlarge` A10G, GCP `g2-standard-4` L4). Latency is typically **1.5 - 3.5 seconds** per turn.

### 1. Export Merged `bfloat16` Weights
Run `notebooks/phase7_export_model.ipynb` on Colab Pro (L4/A100) to generate `outputs-phase-7/merged_bf16/` (or push to a private HuggingFace Hub repo).

### 2. Launch `vLLM`
```bash
pip install "vllm>=0.6.3"
chmod +x deploy/vllm_launch.sh
MODEL_PATH=/path/to/outputs-phase-7/merged_bf16 \
LLM_API_KEY=your-secret-key \
./deploy/vllm_launch.sh
```

### 3. Configure `kosera-spk/.env.local`
```env
AI_SERVICE_URL=http://localhost:8000
LLM_PROVIDER=openai-compatible
LLM_SERVICE_URL=http://<vllm-host>:8001
LLM_MODEL_NAME=kosera-qwen2.5-7b
LLM_API_KEY=your-secret-key
```

---

## Option B: Local / Edge Serving with `Ollama` (`GGUF Q4_K_M`, ~4.5 GB)

Best for running the fine-tuned model locally on a developer machine or a low-cost server with `>= 6 GB VRAM` (or `16 GB` unified RAM).

### 1. Create the Ollama Model
Using the `kosera-qwen2.5-7b-q4_k_m.gguf` and `Modelfile` generated in `outputs-phase-7/gguf/` by `notebooks/phase7_export_model.ipynb` (or `deploy/Modelfile.template`):

```bash
cd outputs-phase-7/gguf
ollama create kosera-spk -f Modelfile
```

### 2. Configure `kosera-spk/.env.local`
```env
AI_SERVICE_URL=http://localhost:8000
LLM_PROVIDER=openai-compatible
LLM_SERVICE_URL=http://localhost:11434
LLM_MODEL_NAME=kosera-spk
```

---

## Option C: Colab Pro FastAPI + Cloudflare Tunnel (Phase 6 Default)

Still supported out-of-the-box when `LLM_PROVIDER` is omitted or set to `colab-fastapi`:

```env
AI_SERVICE_URL=http://localhost:8000
LLM_PROVIDER=colab-fastapi
LLM_SERVICE_URL=https://<tunnel>.trycloudflare.com
LLM_API_KEY=<secret>
```
