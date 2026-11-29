# Kosera SPK & AI Service — Complete End-to-End Setup Guide (Offline, Hybrid, Online)

This document explains how to set up and run the entire **Kosera SPK** platform — from the PostgreSQL + `pgvector` database, the 384-dim semantic embedding microservice, and the Next.js 15 web application, all the way to the fine-tuned **`Qwen/Qwen2.5-7B-Instruct` + QLoRA** conversational AI assistant — in three supported deployment topologies:

1. **Mode 1: Offline (100% Local)** — Every component runs on your local machine (`PostgreSQL + pgvector` + `Local CPU Embedding Service` + `Local Ollama GGUF Q4_K_M` + `Local Next.js`). Requires zero cloud GPU or external internet after setup.
2. **Mode 2: Hybrid (Local Web App + Remote Colab Pro GPU)** — Local `PostgreSQL + pgvector`, local CPU embedding service, and local Next.js connected to a remote **Google Colab Pro GPU** (`L4` / `A100`) over a `cloudflared` tunnel.
3. **Mode 3: Online (100% Cloud / Production)** — Managed cloud PostgreSQL (`pgvector`), hosted embedding service, persistent GPU `vLLM` server (RunPod / Modal / GPU VPS), and production Next.js deployment.

---

## 1. Architecture & Service Roles

Kosera SPK uses **two separate AI services** that must never be mixed into the same environment variable:

| Service | Purpose | Default Port | Configured Via |
| :--- | :--- | :--- | :--- |
| **1. Embedding Service** (`kosera-spk/ai-service/`) | Converts Indonesian kos descriptions and search queries into 384-dim vectors (`paraphrase-multilingual-MiniLM-L12-v2`) for `pgvector` HNSW cosine similarity search and SPK Hybrid ranking. Runs fast on CPU. | `8000` | `AI_SERVICE_URL` (`AI_API_KEY` optional) |
| **2. LLM Chat Service** (`kosera-ai-service/server/` or `vLLM` / `Ollama`) | Runs the fine-tuned `Qwen/Qwen2.5-7B-Instruct` + QLoRA conversational agent that extracts tool filters (`semanticSearch`, `getHybridRecommendations`) and streams grounded Indonesian answers. | `8001` (FastAPI/vLLM) or `11434` (Ollama) | `LLM_PROVIDER`, `LLM_SERVICE_URL`, `LLM_MODEL_NAME`, `LLM_API_KEY` |

---

## 2. Prerequisites

- **Node.js** `>= 20.x` and `npm`
- **Python** `>= 3.10` (with `venv` and `pip`)
- **Docker & Docker Compose** (recommended for running PostgreSQL 16 with `pgvector` 0.8+)
- **PostgreSQL Client (`psql`)** (optional, for applying SQL migrations directly)
- **For Mode 1 (Offline LLM):** [Ollama](https://ollama.com) installed locally (`>= 6 GB VRAM` GPU or `>= 16 GB` system RAM)
- **For Mode 2 (Hybrid LLM):** A Google Colab Pro account (`L4` or `A100` GPU) with `kosera-ai-service` uploaded to Google Drive (`/content/drive/MyDrive/kosera-ai-service`)
- **For Mode 3 (Online LLM):** A persistent GPU instance (`>= 20 GB VRAM`, e.g., L4 / A10G / RTX 4090 / A100) running `vLLM`

---

## 3. Base Application Setup (Required for Offline & Hybrid Modes)

Follow these steps once on your local machine to prepare the database, seed the 7,000 kos dataset, and start the CPU embedding service.

### Step 3.1: Install Dependencies & Create `.env.local`

```bash
cd /home/rizalkurnia/Projects/kosera-spk
npm install
cp .env.example .env.local
```

Make sure the base variables in `kosera-spk/.env.local` are set:

```env
NEXT_PUBLIC_API_URL=http://localhost:3000
POSTGRES_DB=kosera
POSTGRES_USER=kosera
POSTGRES_PASSWORD=kosera123
DATABASE_URL=postgresql://kosera:kosera123@localhost:5434/kosera
JWT_SECRET=replace-with-a-secure-64-char-random-secret-key-for-local-dev
```

### Step 3.2: Start PostgreSQL 16 (`pgvector`) & Apply Migrations

Start the Docker PostgreSQL container on host port `5434`:

```bash
cd /home/rizalkurnia/Projects/kosera-spk
docker compose up -d db
```

Apply the Drizzle schema and SQL migrations (including `pgvector`, HNSW index, and `chat_feedback` table):

```bash
npm run db:push
psql "postgresql://kosera:kosera123@localhost:5434/kosera" -f migrations/0009_add_mamikos_kos_fields_and_hnsw.sql
psql "postgresql://kosera:kosera123@localhost:5434/kosera" -f migrations/0010_add_chat_feedback.sql
```

### Step 3.3: Seed Kos Listings & Local Photos

If starting from an empty database, seed the base data, the 7,000 Mamikos kos listings, and local room photos:

```bash
npm run db:seed
npm run db:seed-mamikos
npm run db:seed-photos
```

### Step 3.4: Start the Local CPU Embedding Service (Port `8000`)

You can run the embedding service either via Docker Compose or natively in a Python virtual environment.

**Option A — Run via Docker Compose:**
```bash
cd /home/rizalkurnia/Projects/kosera-spk
docker compose up -d ai-service
```

**Option B — Run Natively via Python `uvicorn`:**
```bash
cd /home/rizalkurnia/Projects/kosera-spk/ai-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Verify the embedding service is ready:
```bash
curl http://localhost:8000/health
# Expected: {"status":"AI Service is running","model":"sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2","dimension":384,"ready":true}
```

### Step 3.5: Index `pgvector` Embeddings for All Kos Listings

Once `http://localhost:8000/health` returns `"ready": true`, generate embeddings for any unindexed kos rows:

```bash
cd /home/rizalkurnia/Projects/kosera-spk
npm run ai:index
```

*(Note: After initial indexing, any kos created, edited, or restored through the Kosera web app automatically updates its own embedding in the background via `scheduleKosReindex()`).*

---

## 4. Mode 1: Offline Setup (100% Local with Ollama GGUF)

Use this mode when you want the entire stack — including the fine-tuned conversational AI assistant — to run offline on your own computer without internet or Google Colab.

### Step 4.1: Obtain the Exported GGUF & `Modelfile`

If you have not exported the quantized `GGUF Q4_K_M` file yet, run `notebooks/phase7_export_model.ipynb` once on Google Colab Pro (`L4`/`A100`) and download the `outputs-phase-7/gguf/` folder to:

```text
/home/rizalkurnia/Projects/kosera-ai-service/outputs-phase-7/gguf/
├── kosera-qwen2.5-7b-q4_k_m.gguf   (~4.5 GB)
└── Modelfile
```

*(If `Modelfile` is missing in that folder, copy `/home/rizalkurnia/Projects/kosera-ai-service/deploy/Modelfile.template` to `outputs-phase-7/gguf/Modelfile`).*

### Step 4.2: Register the Model in Local Ollama

```bash
cd /home/rizalkurnia/Projects/kosera-ai-service/outputs-phase-7/gguf
ollama create kosera-spk -f Modelfile
```

Verify Ollama is serving the model on port `11434`:
```bash
curl http://localhost:11434/v1/models
```

### Step 4.3: Configure `kosera-spk/.env.local` for Offline Mode

Edit `/home/rizalkurnia/Projects/kosera-spk/.env.local`:

```env
# 1. Local CPU Embedding Service
AI_SERVICE_URL=http://localhost:8000
AI_API_KEY=

# 2. Local Ollama OpenAI-Compatible Server
LLM_PROVIDER=openai-compatible
LLM_SERVICE_URL=http://localhost:11434
LLM_MODEL_NAME=kosera-spk
LLM_API_KEY=
```

### Step 4.4: Start Next.js & Use the App

```bash
cd /home/rizalkurnia/Projects/kosera-spk
npm run dev
```

Open `http://localhost:3000` and click **"Tanya AI Kosera"** in the bottom-right corner. The status badge will show **AI Online**.

---

## 5. Mode 2: Hybrid Setup (Local App + Remote Google Colab Pro GPU)

Use this mode during development or demos when your local machine does not have a dedicated GPU for the 7B LLM, so the database, embedding service, and Next.js run locally while the fine-tuned LLM runs on a Colab Pro `NVIDIA L4` or `A100`.

### Step 5.1: Sync `kosera-ai-service` to Google Drive

Ensure `/content/drive/MyDrive/kosera-ai-service` in your Google Drive contains:
- `server/chat_app.py` and `server/requirements.txt`
- `configs/system_prompt.txt` and `configs/tool_schemas.json`
- `outputs-phase-4/lora_adapter/` (`adapter_config.json`, `adapter_model.safetensors`, tokenizer files)
- `notebooks/phase6_serve_colab.ipynb`

### Step 5.2: Launch the Colab GPU Server & Cloudflare Tunnel

1. Open `notebooks/phase6_serve_colab.ipynb` in **Google Colab Pro**.
2. Select **Runtime -> Change runtime type -> GPU (`L4` or `A100`)**.
3. Run **Cell 1** (mount Drive & check GPU) and **Cell 2** (install dependencies, uninstall conflicting `torchao`, install `cloudflared`).
4. Run **Cell 3** to start `uvicorn server.chat_app:app` on port `8001` (loads `Qwen/Qwen2.5-7B-Instruct` + merges `lora_adapter` in `bfloat16`).
5. Run **Cell 4** to open the Cloudflare Quick Tunnel. It will print a snippet like:
   ```env
   LLM_SERVICE_URL=https://example-words-here.trycloudflare.com
   LLM_API_KEY=kosera-llm-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
   ```
6. Run **Cell 5** to verify the tunnel passes the 3-step smoke test (`/health`, tool-call JSON, and SSE stream).

### Step 5.3: Configure `kosera-spk/.env.local` for Hybrid Mode

Paste the tunnel URL and API key into `/home/rizalkurnia/Projects/kosera-spk/.env.local`:

```env
# 1. Local CPU Embedding Service
AI_SERVICE_URL=http://localhost:8000
AI_API_KEY=

# 2. Remote Colab Pro FastAPI SSE Server via Cloudflare Tunnel
LLM_PROVIDER=colab-fastapi
LLM_SERVICE_URL=https://example-words-here.trycloudflare.com
LLM_API_KEY=kosera-llm-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

### Step 5.4: Start Next.js & Use the App

Restart the Next.js dev server so it picks up the updated `.env.local`:

```bash
cd /home/rizalkurnia/Projects/kosera-spk
npm run dev
```

---

## 6. Mode 3: Online Setup (100% Cloud / Persistent Production)

Use this mode when deploying Kosera SPK to production so users can access the web app and AI assistant 24/7 without keeping your local laptop or a Colab tab open.

### Step 6.1: Cloud PostgreSQL (`pgvector`)

1. Provision a managed PostgreSQL 16 database with `pgvector` support (e.g., Supabase, Neon, Railway, or a cloud VM running `pgvector/pgvector:pg16`).
2. Set `DATABASE_URL` in your production environment and run the schema + SQL migrations (`0009_add_mamikos_kos_fields_and_hnsw.sql` and `0010_add_chat_feedback.sql`).

### Step 6.2: Cloud CPU Embedding Service (`AI_SERVICE_URL`)

Deploy `kosera-spk/ai-service/` (using `kosera-spk/ai-service/Dockerfile`) to a CPU container host (e.g., HuggingFace Spaces Docker, Railway, Fly.io, or Cloud Run) on port `8000`:

```bash
docker build -t kosera-embedding-service ./ai-service
docker run -d -p 8000:8000 \
  -e EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  -e AI_API_KEY=your-embedding-secret \
  kosera-embedding-service
```

### Step 6.3: Cloud GPU `vLLM` Server (`LLM_SERVICE_URL`)

Choose either **Serverless Scale-to-Zero on Modal.com** or a **Dedicated GPU VM**:

- **Option 1 — Modal.com Serverless GPU (Recommended for `$30/mo` Starter Credit):** Deploy [`deploy/modal_vllm.py`](../deploy/modal_vllm.py) on an NVIDIA `L4` (24 GB VRAM) serving a shared cached `Qwen/Qwen2.5-7B-Instruct` base model with Multi-LoRA (`--enable-lora`, no merge step required) and `scaledown_window=180s` via `modal deploy deploy/modal_vllm.py`. See [`deploy/README.md`](../deploy/README.md) for volume upload, secret setup, base model pre-caching, and `curl` verification commands.
- **Option 2 — Dedicated GPU Instance (RunPod / AWS `g5.xlarge` A10G / GCP `g2-standard-4` L4):**
  1. Export the merged `bfloat16` model (`outputs-phase-7/merged_bf16/`) using `notebooks/phase7_export_model.ipynb` (and optionally push it to a private HuggingFace Hub repository via **Cell 6**).
  2. Clone `kosera-ai-service`, install `vllm>=0.6.3`, and run `deploy/vllm_launch.sh`:

```bash
pip install "vllm>=0.6.3"
chmod +x deploy/vllm_launch.sh

MODEL_PATH=/path/to/outputs-phase-7/merged_bf16 \
SERVED_MODEL_NAME=kosera-qwen2.5-7b \
LLM_API_KEY=your-production-llm-secret \
PORT=8001 \
./deploy/vllm_launch.sh
```

*(Note: Both `deploy/modal_vllm.py` and `deploy/vllm_launch.sh` enable `--enable-auto-tool-choice --tool-call-parser hermes`, which natively parses Qwen2.5 `<tool_call>` outputs into OpenAI `delta.tool_calls` chunks).*

### Step 6.4: Production Next.js Environment Variables

Configure your Next.js production environment (`.env.production` or hosting dashboard):

```env
NODE_ENV=production
NEXT_PUBLIC_API_URL=https://kosera.yourdomain.com
DATABASE_URL=postgresql://user:pass@your-cloud-pg-host:5432/kosera
JWT_SECRET=your-production-64-char-jwt-secret

# Cloud Embedding Service
AI_SERVICE_URL=https://embedding.yourdomain.com
AI_API_KEY=your-embedding-secret

# Persistent Cloud GPU vLLM Server
LLM_PROVIDER=openai-compatible
LLM_SERVICE_URL=https://llm.yourdomain.com
LLM_MODEL_NAME=kosera-qwen2.5-7b
LLM_API_KEY=your-production-llm-secret
CHAT_FEEDBACK_SALT=your-production-random-salt
```

Build and start the production Next.js server:
```bash
npm run build
npm run start
```

---

## 7. Quick Comparison Matrix

| Setting / Component | Mode 1: Offline (Local) | Mode 2: Hybrid (Local + Colab) | Mode 3: Online (Cloud Production) |
| :--- | :--- | :--- | :--- |
| **PostgreSQL + `pgvector`** | Local Docker (`localhost:5434`) | Local Docker (`localhost:5434`) | Managed Cloud PG (`pgvector`) |
| **Embedding Service** | Local Docker/Python (`localhost:8000`) | Local Docker/Python (`localhost:8000`) | Cloud CPU Container (`https://...`) |
| **LLM Inference Backend** | Local `Ollama` (`GGUF Q4_K_M`) | Colab Pro FastAPI + Cloudflare Tunnel | Cloud GPU `vLLM` (`merged_bf16`) |
| **`LLM_PROVIDER`** | `openai-compatible` | `colab-fastapi` | `openai-compatible` |
| **`LLM_SERVICE_URL`** | `http://localhost:11434` | `https://<id>.trycloudflare.com` | `https://<your-vllm-host>` |
| **`LLM_MODEL_NAME`** | `kosera-spk` | *(unused by colab-fastapi)* | `kosera-qwen2.5-7b` |
| **`LLM_API_KEY`** | *(optional / empty)* | Colab `LLM_API_KEY` | vLLM `--api-key` secret |

---

## 8. End-to-End Verification & Smoke Tests

Regardless of which mode you run, use these 4 checks to confirm everything is wired properly.

### 8.1 Check Unified AI Health (Embedding + LLM)
```bash
curl -s http://localhost:3000/api/ai/health | jq .
```
Expected output:
- `data.status`: `"online"` (Embedding service is online and `data.indexing.percentComplete` is `100`)
- `data.llm.status`: `"online"` (LLM service is reachable)

### 8.2 Test Direct Semantic Search API
```bash
curl -s "http://localhost:3000/api/kos/semantic-search?q=kos+putri+sleman+ac+wifi&limit=3" | jq '.data.results | length'
```

### 8.3 Test Conversational Agentic Chat API (Non-Streaming JSON)
```bash
curl -s -X POST http://localhost:3000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "stream": false,
    "messages": [
      {"role": "user", "content": "Carikan kos putri di Sleman budget maksimal 1,5 juta yang ada AC dan WiFi"}
    ]
  }' | jq '{toolsUsed: .data.toolsUsed, cardCount: (.data.cards | length), message: .data.message}'
```

### 8.4 Exporting User Chat Feedback for SFT v2 Retraining
As users click **"Membantu"** or **"Kurang tepat"** beneath assistant responses in the chat widget, anonymized rows are stored in `chat_feedback`. Export flagged responses into an SFT v2 review queue anytime with:

```bash
cd /home/rizalkurnia/Projects/kosera-ai-service
python3 scripts/export_feedback_to_sft.py --rating down
```

---

## 9. Troubleshooting Common Issues

1. **Chat badge shows `Belum Terhubung` (`unconfigured`):**
   - `LLM_SERVICE_URL` in `kosera-spk/.env.local` is empty, or Next.js was not restarted after editing `.env.local`.
2. **Chat badge shows `AI Offline` in Hybrid Mode:**
   - The Cloudflare Quick Tunnel URL changes every time you restart Cell 4 in `phase6_serve_colab.ipynb`. Copy the new `https://*.trycloudflare.com` URL into `kosera-spk/.env.local` and restart `npm run dev`.
   - Newly created `*.trycloudflare.com` subdomains take 5-15 seconds for DNS propagation.
3. **`ImportError: Found an incompatible version of torchao` on Google Colab:**
   - Always run `pip uninstall -y torchao` after installing `peft` on Colab (already included in Cell 2 of both `phase6_serve_colab.ipynb` and `phase7_export_model.ipynb`).
4. **Semantic search returns 0 results on a fresh database:**
   - Ensure the CPU embedding service on port `8000` is running (`curl http://localhost:8000/health`) and run `npm run ai:index` inside `kosera-spk`.
5. **Modal.com vLLM shows `AI Offline` on first load or stays warm unexpectedly:**
   - Set `LLM_SKIP_HEALTH_PROBE=true` in `kosera-spk/.env.local` when hosting on Modal.com. Otherwise, background `/api/ai/health` polling (`useAIServiceStatus` every 60s) keeps resetting Modal's `scaledown_window` (`180s`) and cold-start wakeups exceed `checkLLMHealth()`'s `6000 ms` timeout. With `LLM_SKIP_HEALTH_PROBE=true`, the widget displays `AI Siap` (`standby`) and Modal only wakes on real `POST /api/chat` requests (~20-45s on the first cold turn).
