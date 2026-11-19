# Kosera SPK AI Service Roadmap (Semantic Search & Chatbot)

End-to-end architecture, model strategy, and 7-phase implementation roadmap for the Kosera AI Service (Semantic Search + Conversational RAG Chatbot integrated with Profile Matching SPK in `/home/rizalkurnia/Projects/kosera-spk`).

---

## 1. Architecture Overview

```mermaid
flowchart LR
    User["User (Web UI)"] --> NextJS["Next.js App (Auth, DB, SPK Logic)"]
    NextJS -->|"SQL + pgvector"| Postgres["PostgreSQL + pgvector"]
    NextJS -->|"POST /vectorize"| EmbLocal["Local Embedding Service (CPU)"]
    NextJS -->|"POST /chat (SSE)"| Tunnel["Tunnel (Cloudflare / ngrok)"]
    Tunnel --> FastAPI["Python FastAPI LLM Service (Colab Pro GPU)"]
    FastAPI --> LLM["Fine-Tuned Qwen2.5-7B-Instruct + LoRA Adapter (4-bit)"]
```

### Architectural Principles
1. **Separate Embedding and LLM Roles:**
   - **Embedding model** (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384-dim, CPU) runs in Docker (`kosera-ai-service` on port `8000`) for `pgvector` indexing and semantic search.
   - **LLM** (`Qwen/Qwen2.5-7B-Instruct` + QLoRA adapter, 4-bit NF4) runs on Google Colab Pro GPU for natural language understanding, structured tool calling, and grounded SPK explanations.
2. **Next.js as Gateway:** Next.js retains authentication, database queries (`semanticSearch`, `getHybridRecommendations`), and Profile Matching scoring.
3. **Strict Grounding:** The LLM must never memorize dynamic kos prices or room availability via fine-tuning. All listing facts come live from PostgreSQL (`pgvector` + SQL filters).

---

## 2. Model & Storage Strategy

| Component | Selected / Target Choice | Storage Location |
| :--- | :--- | :--- |
| **Embedding (384-dim)** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Docker container (`hf_cache` volume, CPU) |
| **Base LLM (Winner from Phase 2)** | `Qwen/Qwen2.5-7B-Instruct` | HuggingFace Hub (pulled at runtime) |
| **Fine-Tuning Method** | **QLoRA (4-bit NF4) + SFT** (`Unsloth` + `trl` `SFTTrainer`) | LoRA Adapter (~40-150 MB) on Google Drive / local |
| **Training Dataset** | 300-1,000 Indonesian SPK chat + tool-call examples (`.jsonl`) | `datasets/` in `kosera-ai-service` + Google Drive |
| **Final Merged Model (Phase 7)** | Merged + Quantized **GGUF (`Q4_K_M`)** or vLLM format | Private HuggingFace Hub Repository |

---

## 3. Implementation Phases

### Phase 1: Data Preparation & Semantic Search Baseline
- Import 7,000 Mamikos kos listings into PostgreSQL + `pgvector` with structured columns (`gender`, `subdistrict`, `room_size`, `nearby_facilities`, `rules`, `source_url`), B-tree indexes, and an HNSW vector index.
- Stand up the local CPU FastAPI embedding microservice (`/health`, `/vectorize`, `/vectorize/batch`).
- Enrich embedding text (`buildEmbeddingText`) and configure `hnsw.iterative_scan = relaxed_order` for filtered semantic queries.

### Phase 2: LLM Baseline Comparison (`Qwen2.5-7B-Instruct` vs `Sailor2-8B-Chat`)
- Evaluate both candidate base models in 4-bit NF4 on Google Colab Pro against 25 Indonesian prompts (`casual_slang`, `multi_constraint`, `spk_reasoning`, `empty_result`, `out_of_scope`) using identical system prompts and tool schemas.
- Score JSON/tool-call validity, filter extraction accuracy, groundedness, and latency. Select the winning base model.

### Phase 3: Fine-Tuning Dataset Construction
- Generate and curate **300-1,000 high-quality conversations** in JSONL (`messages`: `system`, `user`, `assistant`, plus tool-call and tool-response turns).
- Cover parameter extraction for `semanticSearch` and `getHybridRecommendations`, Profile Matching SPK explanations, honest empty-result handling, out-of-scope refusal, and synthetic kos entries to prevent memorization.
- Split into Train Set (85-90%) and Validation/Test Set (10-15%) with zero overlap.

### Phase 4: QLoRA Fine-Tuning on Google Colab Pro
- Fine-tune `Qwen/Qwen2.5-7B-Instruct` in 4-bit NF4 via `Unsloth` and `trl` (`SFTTrainer`) with response-only loss masking.
- Log train vs validation loss across epochs and save the LoRA adapter to Google Drive.

### Phase 5: Pre- vs Post-Training Evaluation
- Benchmark Base Model vs Base Model + LoRA Adapter on the held-out Test Set from Phase 3 across tool-call validity, filter extraction accuracy, and groundedness.
- Refine dataset or hyperparameters if failure cases remain.

### Phase 6: FastAPI Service & Next.js Integration
- Build the Colab Pro GPU FastAPI `/chat` (SSE) endpoint secured with `X-API-Key` and exposed via tunnel (`cloudflared` or `ngrok`).
- Wire Next.js `/api/chat` in `kosera-spk` to execute `semanticSearch` / `getHybridRecommendations` tool calls against PostgreSQL and stream grounded responses to the UI.

### Phase 7: Production Deployment & Continuous Improvement
- Move LLM serving off Colab to persistent GPU hosting (e.g., `vLLM` or `Ollama` with merged GGUF `Q4_K_M`).
- Automate embedding re-indexing on kos CRUD updates and collect user feedback for iterative retraining (`v2`, `v3`).
