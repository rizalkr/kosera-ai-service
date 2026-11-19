# Phase 7 Implementation Plan: Production Deployment & Continuous Improvement

Status: **Completed (2026-11-19)** — Workstreams 7.1, 7.2, 7.3, and 7.4 implemented and verified (`149/149` unit tests passing).
Target Workspaces:
- `/home/rizalkurnia/Projects/kosera-ai-service` (model export, serving configs, SFT v2 curation)
- `/home/rizalkurnia/Projects/kosera-spk` (SPK scale fix, provider adapter, auto re-indexing, chat feedback)

---

## Goals

Phase 1-6 delivered a fully working end-to-end Semantic Search + Fine-Tuned Conversational RAG Chatbot (`Qwen/Qwen2.5-7B-Instruct` + QLoRA adapter) verified live on Colab Pro (`NVIDIA L4`) + local `kosera-spk`.

Phase 7 hardens the system for persistent production use and iterative quality improvement:
1. Fix the Profile Matching vs Semantic score scale mismatch in `getHybridRecommendations`.
2. Export permanent merged model artifacts (`safetensors` for `vLLM`, `GGUF Q4_K_M` + `Modelfile` for `Ollama`) and support OpenAI-compatible inference backends so serving does not depend on ephemeral Colab sessions.
3. Automatically keep `pgvector` embeddings fresh whenever kos listings are created or edited.
4. Capture anonymized chat feedback from the UI to build future `sft_v2` retraining datasets.

---

## Workstream 7.1: SPK Hybrid Score Scale Normalization (`kosera-spk`)

### Problem Discovered During Phase 6 Live Testing
- `calculateMatchingScore` in `src/lib/profile-matching/scoring.ts` returns `score` on the Kusrini (2007) GAP weight scale of **`1.00 - 5.00`**.
- `getHybridRecommendations` in `src/lib/ai/hybrid.ts` normalizes `semanticScore` to **`0 - 100`**, then combines `(weightPM * pmScore) + (weightAI * semanticScore)`.
- Mixing a `1-5` score with a `0-100` score causes the `30%` AI semantic weight to overpower the `70%` Profile Matching (user account preference) weight whenever a `query` is provided.

### Implementation Tasks
1. In `kosera-spk/src/lib/ai/hybrid.ts`:
   - Add `normalizeProfileMatchingScore(pmScore: number): number` mapping `[0..5]` -> `[0..100]` (`Math.round(Math.max(0, Math.min(5, pmScore)) / 5 * 100)`).
   - Use the normalized `0-100` `pmScoreNormalized` when computing `hybridScore` and populate `hybridDetails.profileMatchingScore` consistently on the `0-100` scale (while preserving `matchingScore` raw `0-5` compatibility for any existing UI consumers, or verifying all consumers like `GlobalCompareDock.tsx` and `MatchingResultCard.tsx` handle `0-100` cleanly).
   - Ensure guest fallback (`preferences === null`) also applies `availableRooms > 0` filtering consistently with `effectivePreferences.needsAvailableRoom: true`.
2. Update / add unit tests in `kosera-spk/tests/unit/ai-module.test.ts` and `kosera-spk/tests/unit/ai-chat.test.ts` verifying that a `0.7 PM / 0.3 AI` blend gives `70%` influence to user preferences on the same `0-100` scale.

### Acceptance Criteria
- `npm run typecheck` and `npm run test:unit` pass with zero regressions.
- Live test with a logged-in user who has saved `user_preferences` visibly ranks kos matching their saved city/budget/facilities above generic listings.

---

## Workstream 7.2: Model Merge, Quantization & Persistent Serving (`kosera-ai-service` + `kosera-spk`)

### Implementation Tasks
1. **Create `kosera-ai-service/notebooks/phase7_export_model.ipynb` (Colab Pro GPU):**
   - Load `Qwen/Qwen2.5-7B-Instruct` in `bfloat16` + `outputs-phase-4/lora_adapter` via standard HuggingFace `transformers` + `peft.PeftModel` (never Unsloth `for_inference`).
   - Run `merged = peft_model.merge_and_unload()` and save full `bfloat16` merged weights + tokenizer + `chat_template.jinja` to `outputs-phase-7/merged_bf16/`.
   - Convert `merged_bf16` to GGUF (`f16` -> `Q4_K_M`, ~4.5 GB) via `llama.cpp` (`convert_hf_to_gguf.py` + `llama-quantize`) and save to `outputs-phase-7/gguf/kosera-qwen2.5-7b-q4_k_m.gguf`.
   - Generate `outputs-phase-7/gguf/Modelfile` pre-configured with `configs/system_prompt.txt`, Qwen2.5 ChatML template, `temperature 0`, and `num_ctx 4096`.
   - Include an optional gated cell to push `merged_bf16` and/or GGUF to a **private HuggingFace Hub repository** using `HF_TOKEN`.
   - Run a post-export sanity check verifying tool-call JSON output and grounded Indonesian response on the merged model (confirming zero quantization degradation).
2. **Add `kosera-ai-service/deploy/` recipes:**
   - `deploy/vllm.Dockerfile` or `deploy/vllm_launch.sh` (serving `merged_bf16` with `--enable-auto-tool-choice --tool-call-parser hermes` on persistent GPU hosting such as RunPod / Modal / GPU VPS for ~2-4s latency).
   - `deploy/Modelfile.template` + instructions for running `ollama create kosera-spk -f Modelfile`.
3. **Add Provider Switch in `kosera-spk/src/lib/ai/chat.ts`:**
   - Support `LLM_PROVIDER=colab-fastapi` (default, current SSE server) and `LLM_PROVIDER=openai-compatible` (works out-of-the-box with `vLLM`, `Ollama /v1/chat/completions`, `llama-server`, and OpenAI-compatible gateways using `LLM_SERVICE_URL`, `LLM_API_KEY`, and `LLM_MODEL_NAME`).
   - Keep `POST /api/chat` SSE output format (`status`, `cards`, `token`, `done`, `error`) 100% identical regardless of backend provider.

### Acceptance Criteria
- Merged model artifacts exported and validated with zero token corruption.
- Unit tests in `kosera-spk/tests/unit/ai-chat.test.ts` cover both `colab-fastapi` and `openai-compatible` streaming adapters.

---

## Workstream 7.3: Automated Embedding Re-Indexing on Kos CRUD (`kosera-spk`)

### Implementation Tasks
1. Audit all kos create/update routes in `kosera-spk/src/app/api/`:
   - `src/app/api/kos/route.ts` (`POST`)
   - `src/app/api/kos/[id]/route.ts` (`PUT` / `PATCH`)
   - `src/app/api/seller/kos/[id]/route.ts` (`PUT` / `PATCH`)
   - `src/app/api/admin/kos/[id]/route.ts` (`PUT` / `PATCH`)
   - `src/app/api/admin/kos/[id]/restore/route.ts` (`POST`)
2. Create a helper `scheduleKosReindex(kosId: number)` in `kosera-spk/src/lib/ai/indexer.ts`:
   - Calls `reindexKos(kosId)` asynchronously (fire-and-forget / `after()` if supported in Next.js 15, wrapped in `try/catch` with structured warning logs) so API mutations stay fast and never fail even if the local embedding service is temporarily down.
3. Wire `scheduleKosReindex(kosId)` into each kos mutation route after the DB transaction commits.
4. Add unit tests confirming that create/update handlers trigger re-indexing without failing when the embedding service returns an error.

### Acceptance Criteria
- Editing a kos title, price, city, or facilities immediately updates its `kos.embedding` column in PostgreSQL when the embedding service is online.
- CRUD requests still return `200/201` gracefully when the embedding service is offline.

---

## Workstream 7.4: Anonymized Chat Feedback & SFT v2 Pipeline (`kosera-spk` + `kosera-ai-service`)

### Implementation Tasks
1. **Database Schema & Migration (`kosera-spk`):**
   - Add `chat_feedback` table in `src/db/schema.ts` + Drizzle SQL migration:
     - `id` (serial PK)
     - `sessionHash` (varchar 64, SHA-256 anonymized session identifier)
     - `userPrompt` (text)
     - `assistantResponse` (text)
     - `toolsUsed` (jsonb string array)
     - `rating` (varchar 10: `'up'` | `'down'`)
     - `comment` (text, nullable, max 500 chars)
     - `createdAt` (timestamp default now)
2. **Feedback Endpoint & UI (`kosera-spk`):**
   - Create `POST /api/chat/feedback` with Zod validation and basic rate/size limits.
   - Add subtle "Membantu / Kurang tepat" feedback buttons beneath completed assistant bubbles in `KoseraChatWidget.tsx` (no emoticons; clean inline SVG icons).
3. **SFT v2 Curation Script (`kosera-ai-service`):**
   - Create `scripts/export_feedback_to_sft.py` to export flagged/downvoted anonymized feedback rows into a reviewable JSONL queue for curating `datasets/sft_v2/` and running `scripts/validate_sft_dataset.py`.

### Acceptance Criteria
- Users can submit feedback on any completed assistant response; records persist cleanly in PostgreSQL.
- `npm run typecheck`, `npm run lint`, and `npm run test:unit` all pass.

---

## Suggested Execution Order in Next Session

1. **Workstream 7.1** (quick, high-impact SPK accuracy win, ~15 min)
2. **Workstream 7.3** (automated re-indexing hooks in `kosera-spk`, ~20 min)
3. **Workstream 7.4** (feedback table + endpoint + UI buttons + export script, ~30 min)
4. **Workstream 7.2** (provider adapter in `kosera-spk` + `phase7_export_model.ipynb` + Colab export run, ~30-45 min)
