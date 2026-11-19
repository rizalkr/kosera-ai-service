# Persistent Deployment Recipes (Phase 7.2)

This folder provides production deployment recipes for serving the merged **`Qwen/Qwen2.5-7B-Instruct` + QLoRA** model (`outputs-phase-7/`) outside ephemeral Google Colab sessions.

---

## Option A: Persistent GPU Hosting with `vLLM` (Recommended for Production)

Best for RunPod, Modal, AWS/GCP GPU instances, or a dedicated GPU VPS (`>= 20 GB VRAM` for `bfloat16`). Latency is typically **1.5 - 3.5 seconds** per turn.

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
