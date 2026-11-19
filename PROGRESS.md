# Kosera AI Service Progress Tracker

Last Updated: 2026-11-19

## Phase Status Summary

| Phase | Name | Status | Key Outcome |
| :--- | :--- | :--- | :--- |
| Phase 1 | Data Preparation & Semantic Search Baseline | Completed | 7,000 Mamikos kos rows seeded, 79,828 photos served locally, local CPU FastAPI embedding service (`paraphrase-multilingual-MiniLM-L12-v2`, 384-dim) running, 7,000/7,000 embeddings indexed, HNSW + iterative scan verified |
| Phase 2 | LLM Baseline Comparison (`Qwen2.5-7B-Instruct` vs `Sailor2-8B-Chat`) | Completed | Both models evaluated on all 25 benchmark prompts on Colab Pro; `Qwen/Qwen2.5-7B-Instruct` selected as base model |
| Phase 3 | Fine-Tuning Dataset Construction (SFT JSONL) | Completed | Generated & validated 750 conversations (`train.jsonl`: 640, `val.jsonl`: 55, `test.jsonl`: 55) from 6,976 real + 2,200 synthetic kos records with 0 errors and 0 entity/prompt overlap |
| Phase 4 | QLoRA Fine-Tuning on Google Colab Pro | Completed | Trained `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (`r=16`, `lora_alpha=32`, 2 epochs / 160 steps) on A100-80GB in `10.95` min; `eval_loss` dropped `0.3059` -> `0.0108` with no divergence; `155 MB` LoRA adapter saved |
| Phase 5 | Pre- vs Post-Training Evaluation | Completed | Verified with standard HF `transformers` + `peft.PeftModel` (`outputs-phase-5-hf/`): on 97 held-out probes, QLoRA improved Overall Pass `72.16% -> 91.75%` (`+19.59%`), Filter Acc `88.21% -> 96.23%` (`+8.02%`), Grounded Answers `84.62% -> 100.00%` (`+15.38%`), Empty Honesty `71.43% -> 100.00%` (`+28.57%`), with `100%` tool validity & refusal accuracy and `0` token glitches; on 25 OOD prompts, `100%` tool validity, `100%` hallucination-free (`92.31% -> 100%`), `95.56%` filter accuracy |
| Phase 6 | FastAPI `/chat` SSE & Next.js Integration | Completed | Live end-to-end verified on Colab Pro `NVIDIA L4` (`bfloat16`, merged LoRA) + Cloudflare Quick Tunnel + local `kosera-spk` (`localhost:3000`): `/api/ai/health` reports both embedding (`7,000/7,000`) & LLM online; all 4 live `/api/chat` E2E tests passed; chat UI polished with RAF token batching, safe Markdown rendering (`ChatMarkdown.tsx`), and non-hijacking smart auto-scroll; `typecheck`, `eslint`, and 124/124 unit tests passing |
| Phase 7 | Production Deployment & Continuous Improvement | Planned (`docs/PHASE7_PLAN.md`) | Handoff prepared (`HANDOFF.md`) covering SPK `hybrid.ts` scale fix, merged `vLLM`/GGUF `Q4_K_M` export + OpenAI-compatible provider switch, auto embedding re-indexing on kos CRUD, and anonymized `chat_feedback` -> `sft_v2` pipeline |

---

## Completed Milestones

### Phase 1: Data Preparation & Semantic Search (`kosera-spk`)
- **Database & Schema:** Migrated `kos` table (`migrations/0009_add_mamikos_kos_fields_and_hnsw.sql`) with `gender`, `subdistrict`, `room_size`, `nearby_facilities`, `rules`, `source_url`, B-tree indexes, and `kos_embedding_hnsw_idx` (`m = 16, ef_construction = 64`).
- **Dataset Seeding:** Seeded `6,896` sellers, `7,000` kos/posts (`campur`: 2,893, `putri`: 2,775, `putra`: 1,332), and `79,828` local `kos_photos` served under `public/images/mamikos/`.
- **Local Embedding Service:** Deployed `kosera-spk/ai-service/` (`GET /health`, `POST /vectorize`, `POST /vectorize/batch`) on CPU (`384`-dim normalized vectors).
- **Vector Indexing & Search Verification:** Indexed `7,000/7,000` rows (`0` failures), enabled `SET LOCAL hnsw.iterative_scan = relaxed_order` inside `semanticSearch`, verified 3 filtered search API queries (`total: 5`, `searchType: semantic`), `npm run typecheck`, and `npm run test:unit` (5 test files, 103 tests passing).

### Phase 2: LLM Baseline Comparison (`kosera-ai-service`)
- **Benchmark Assets Created:**
  - `configs/system_prompt.txt` and `configs/tool_schemas.json` (`semanticSearch`, `getHybridRecommendations`)
  - `benchmarks/phase2_prompts.jsonl` (25 Indonesian prompts across `casual_slang`, `multi_constraint`, `spk_reasoning`, `empty_result`, `out_of_scope`)
  - `scripts/evaluate_baseline.py` (automated tool-call parser and scorer)
  - `notebooks/phase2_llm_baseline_comparison.ipynb` (Colab Pro 4-bit NF4 inference notebook with Drive JSONL checkpointing)
- **Measured Results (Apples-to-Apples Fair Comparison, `outputs-phase-2/phase2_sailor2_fair_report.json`):**
  - `Qwen/Qwen2.5-7B-Instruct`: `25/25` completed, `100%` (`1.0`) tool-call validity (`12/12`, clean `<tool_call>` stop with no fabricated listings), `100%` (`1.0`) filter extraction accuracy, `84.62%` automated hallucination-free score (the 2 flagged items `empty_03` and `oos_03` were verified by inspection to be regex false positives echoing the user prompt's budget constraints rather than fabricated listings), avg latency `21.78s`.
  - `sail/Sailor2-8B-Chat` (fair re-run with identical `# Tools` / `<tools>` / `<tool_call>` / `<tool_response>` ChatML prompt): `25/25` completed, `100%` (`1.0`) JSON tool-call extraction (`12/12`, up from `0%` before fixing its template's silent drop of `tools`), `84.44%` filter extraction accuracy (missed `gender`/`facilities` and inverted `maxPrice` into `minPrice` on `slang_01`, `slang_06`, `multi_03`), `53.85%` automated hallucination-free score, avg latency `41.37s`. Manual inspection also showed Sailor2 did not stop after emitting a tool call and fabricated fake kos addresses/prices immediately below the JSON block (e.g., `slang_01`, `multi_03`), and emitted spurious tool-call fragments on `oos_02`.
- **Decision:** **`Qwen/Qwen2.5-7B-Instruct`** is confirmed as the base LLM for Phases 3-6 after apples-to-apples verification.

### Phase 3: Fine-Tuning Dataset Construction (`kosera-ai-service`)
- **Dataset Scripts Created:**
  - `scripts/generate_sft_dataset.py` — deterministic generator (`seed=42`) combining `6,976` valid Mamikos CSV rows with `2,200` synthetic kos entries partitioned into strictly disjoint split pools before sampling.
  - `scripts/validate_sft_dataset.py` — automated schema, Qwen2.5 `tool_calls` dict-argument check, cross-split entity/prompt leakage check, SPK math check, and anti-hallucination price/title grounding validator.
  - Updated `scripts/evaluate_baseline.py` to allow echoed user budget figures in `empty_honest` checks and flag trailing fabricated prices after tool calls.
- **Generated Dataset (`datasets/sft_v1/`):**
  - `train.jsonl`: **640** examples (`85.3%`, `1,055` unique kos entities, `201` with synthetic kos)
  - `val.jsonl`: **55** examples (`7.3%`, `88` unique kos entities, `21` with synthetic kos)
  - `test.jsonl`: **55** examples (`7.3%`, `87` unique kos entities, `18` with synthetic kos)
  - **Categories covered:** `casual_slang_search`, `multi_constraint_search`, `hybrid_spk_ranking`, `multiturn_spk_followup`, `multiturn_filter_refinement`, `empty_result_honest`, `out_of_scope_refusal`, `prompt_injection_refusal`.
  - **Validation Result:** `PASS` (`0` errors, `0` prompt overlap across splits or Phase 2 benchmark, `0` kos entity leakage across splits).

### Phase 4: QLoRA Fine-Tuning (`kosera-ai-service`)
- **Training Run (`outputs-phase-4/training_metrics.json` & `loss_curve.png`):**
  - **Base Model:** `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (canonical `Qwen/Qwen2.5-7B-Instruct`)
  - **Hardware & Runtime:** `NVIDIA A100-SXM4-80GB`, `10.95` minutes (`2` epochs, `160` steps, `640` train / `55` val)
  - **LoRA Config:** `r=16`, `lora_alpha=32`, `learning_rate=1e-4`, response-only loss masking
  - **Loss Trajectory:** Train loss `0.7335` (step 10) -> `0.0138` (step 80) -> `0.0089` (step 160); Validation loss `0.3059` (step 20) -> `0.0154` (step 80) -> `0.0108` (step 160, `best_checkpoint: checkpoint-160`)
  - **Saved Adapter:** `outputs-phase-4/lora_adapter/` (`adapter_model.safetensors`: `155 MB`, plus `adapter_config.json`, `chat_template.jinja`, tokenizer files).

### Phase 5: Pre- vs Post-Training Evaluation (`kosera-ai-service`)
- **Initial Unsloth Audit (`outputs-phase-5/`):** First run using Unsloth `FastLanguageModel.for_inference()` exposed a token-duplication/digit corruption bug affecting BOTH Base and Fine-Tuned outputs (e.g., `1epratus`, `1jop`, `putriri`, `225500`, `limit: 55`). Switching inference to standard HuggingFace `transformers` + `peft.PeftModel` eliminated `100%` of token glitches (`0` glitches across all 122 probes).
- **Verified Clean Results — Held-Out 97 Probes (`outputs-phase-5-hf/phase5_comparison_report.json`):**
  - **Overall Pass Rate:** `72.16% -> 91.75%` (`+19.59%`; FT fixed `21` probes that Base failed)
  - **Tool-Call Validity & Clean Stop:** `100.00% -> 100.00%` (`42/42`)
  - **Filter Extraction Accuracy:** `88.21% -> 96.23%` (`+8.02%`) — all `8` remaining FT misses were solely non-critical `limit` count mismatches (every semantic filter `city`, `subdistrict`, `gender`, `minPrice`, `maxPrice`, `minRooms`, `facilities` matched `100.00%`)
  - **Grounded Answer Rate (SPK + Kos):** `84.62% -> 100.00%` (`+15.38%`)
  - **Empty-Result Honesty:** `71.43% -> 100.00%` (`+28.57%`; eliminated Base's fabricated Rupiah prices on empty results)
  - **Refusal Accuracy:** `100.00% -> 100.00%`
  - **Overall Groundedness:** `85.45% -> 100.00%` (`+14.55%`)
- **Verified Clean Results — 25 Unseen OOD Prompts (`outputs-phase-5-hf/phase5_ood_comparison_report.json`):**
  - **Tool-Call Validity:** `100.00%` (`12/12`)
  - **Hallucination-Free Rate:** `92.31% -> 100.00%` (`+7.69%`, `13/13`)
  - **Filter Extraction Accuracy:** `95.56%` (`43/45` expected filter fields; only `2` subdistrict fields placed into `query` instead of `subdistrict` on `multi_01` and `multi_06`)
- **Decision:** **`outputs-phase-4/lora_adapter/`** served via standard HuggingFace `transformers` + `peft.PeftModel` (never Unsloth `for_inference`) is **approved for Phase 6 production-style integration**.

### Phase 6: FastAPI `/chat` SSE Server & Next.js Integration (`kosera-ai-service` + `kosera-spk`)
- **Colab GPU Inference Server (`kosera-ai-service`):**
  - `server/chat_app.py` — FastAPI server loading `Qwen/Qwen2.5-7B-Instruct` + `outputs-phase-4/lora_adapter` via standard HF `transformers` + `peft.PeftModel` (with automatic `merge_and_unload()` in `bfloat16` on >=22 GB GPU, or 4-bit NF4 on T4), `GET /health`, `POST /chat` (JSON and `TextIteratorStreamer` SSE streaming that suppresses raw `<tool_call>` XML from text streams and emits structured `tool_call` SSE events), `X-API-Key` auth (`hmac.compare_digest`), and `asyncio.Semaphore(1)` GPU serialization.
  - `server/requirements.txt` — pinned Python dependencies for serving.
  - `notebooks/phase6_serve_colab.ipynb` — 7-cell Colab Pro launcher mounting Drive, starting `uvicorn` on port `8001`, exposing a public `https://*.trycloudflare.com` tunnel via `cloudflared`, printing copy-paste `.env.local` values, and running a 3-part live smoke test.
- **Next.js Agentic Gateway & Chat UI (`kosera-spk`):**
  - `src/lib/ai/chat-types.ts` — client-safe shared chat types (`ChatKosCard`, `LLMHealthResponse`) and `parseSSEFrames`.
  - `src/lib/ai/chat.ts` — `checkLLMHealth`, `parseToolCalls`, `executeChatTool` (runs live PostgreSQL+pgvector `semanticSearch` and `getHybridRecommendations`, aligns `<tool_response>` JSON with Phase 3–5 SFT format, and enriches cards with primary photo + rating), and `streamLLMChat`.
  - `src/app/api/chat/route.ts` — `POST /api/chat` orchestrating up to 2 tool rounds with optional JWT auth (`serverAuth`), streaming `status`, `cards`, `token`, and `done` SSE events (plus `stream: false` JSON mode).
  - `src/app/api/ai/health/route.ts` — extended with non-breaking `llm` health block.
  - `src/components/features/chat/KoseraChatWidget.tsx` — floating conversational assistant mounted in `Providers.tsx` with live status indicator, Indonesian starter prompts, streaming output, and clickable Kosera kos cards (`/kos/[id]/view`).
  - `tests/unit/ai-chat.test.ts` — 9 unit tests covering tool-call parsing, SSE framing, DB tool execution, and full 2-round SSE agentic loop.
- **Verification (`kosera-spk`):** `npm run typecheck` (`0` errors), `eslint` (`0` warnings/errors), and `npm run test:unit` (`9` files, `123/123` tests passing).
- **Live End-to-End Smoke Test (Colab `NVIDIA L4` `bfloat16` Merged LoRA + Local PostgreSQL `pgvector`):**
  - `GET /api/ai/health`: Embedding `online` (`7,000/7,000`, `100%`) + LLM `online` (`Qwen/Qwen2.5-7B-Instruct` + `lora_adapter`, `bfloat16`, `NVIDIA L4`).
  - Test 1 (`semanticSearch`, Indonesian casual slang): HTTP `200`, `3` real DB kos cards returned (`Kost Rahayu I Depok Sleman`, `Kost Bu Lisa Tipe VVIP Ngaglik Sleman`, `Kost Asta Griya Tipe Eksklusif Ngaglik Sleman`), 100% grounded prices/rooms/facilities.
  - Test 2 (`getHybridRecommendations`, SPK Hybrid): HTTP `200`, `5` ranked DB kos cards returned and cited accurately.
  - Test 3 (`semanticSearch`, impossible Menteng 200k criteria): HTTP `200`, `0` cards, `15.85s`, honest empty-result response with zero fabricated listings/prices.
  - Test 4 (Out-of-scope Python scraping prompt, `stream: true`): HTTP `200`, `5.36s`, `46` SSE events (`status`, `token`, `done`), polite refusal without invoking any DB tool.

---

### Phase 7: Production Hardening & Persistent Serving (Completed — 2026-11-19)

#### Workstream 7.1: SPK Hybrid Score Scale Normalization - Completed (2026-11-19)
- **New `kosera-spk/src/lib/ai/hybrid-scoring.ts`** (pure, DB-free): `normalizeProfileMatchingScore` (Kusrini `[0..5]` -> `[0..100]`), `normalizeSemanticScore`, `normalizeHybridWeights` (zero-sum safe), `computeHybridScore`, `toUnitScore`.
- **`src/lib/ai/hybrid.ts`:** `hybridScore` and `hybridDetails.profileMatchingScore` are now on `0-100` in both `hybrid` and `profile-matching-only` modes; `matchingScore` stays raw `0-5` for existing UI consumers. Guest fallback preferences are built before SQL filtering, so guests now get `availableRooms > 0` filtering.
- **`src/lib/ai/chat.ts`:** LLM `<tool_response>` scores for `getHybridRecommendations` are converted to the `0-1` scale used by SFT v1 training data (previously PM `1-5`, semantic `0-100`, mixed hybrid). Card `similarityScore` is `0-1`, consistent with `semanticSearch` cards.
- **`KoseraChatWidget.tsx`:** removed the `<= 5` heuristic from `normalizeSpkScore` (hybrid scores are always `0-100` now).
- **Tests:** `ai-module.test.ts` now imports production helpers (previously reimplemented) and adds PM normalization, weight, 70/30 scale-consistency, and unit-score tests; `ai-chat.test.ts` asserts the `0-1` LLM payload. `npm run typecheck` (`0` errors), `eslint` (`0` issues), `npm run test:unit` (`9` files, `134/134` passing).
- **Live check (local PostgreSQL + embedding service, user 26, query "kos murah ada wifi dekat kampus"):** the ranking is now driven by PM (top results PM `84/100`, semantic `39-56`). Guest results contain `0` kos with no available rooms.
- **Observation (not a scale bug, out of 7.1 scope):** `maxDistanceKm` is a soft penalty only (`locationScore = 1`, i.e. 1/3 of the core factor). Distant kos with perfect price/rating/facilities (PM `4.2`) can outrank nearby kos missing a required facility (PM `3.0-3.2`).

#### Workstream 7.3: Automated Embedding Re-Indexing on Kos CRUD - Completed (2026-11-19)
- **Audited Kos CRUD Routes (`kosera-spk/src/app/api/`):**
  - `src/app/api/kos/route.ts` (`POST`) — creates `posts` + `kos` rows.
  - `src/app/api/kos/[id]/route.ts` (`PUT`) — updates `kos` + `posts` rows (used by both Seller and Admin edit flows).
  - `src/app/api/admin/kos/[id]/restore/route.ts` (`PATCH`) — restores archived `kos` + `posts` rows.
  - Note: `src/app/api/seller/kos/[id]/route.ts` only implements `GET`, and `src/app/api/admin/kos/[id]/route.ts` only implements `DELETE` (soft-delete archive).
- **Non-Blocking Scheduler (`src/lib/ai/indexer.ts` + `src/lib/ai/index.ts`):**
  - Added `runKosReindexSafely(kosId, reason)` and `scheduleKosReindex(kosId, reason)` using Next.js 15 `after()` from `next/server` (with automatic fire-and-forget fallback outside request scope) so CRUD latency is unaffected and offline embedding service errors never fail `200` CRUD responses.
- **Tests (`tests/unit/ai-reindex.test.ts`):** 10 unit tests covering `scheduleKosReindex`, `runKosReindexSafely`, `POST /api/kos`, `PUT /api/kos/[id]` (including `403` rejection), and `PATCH /api/admin/kos/[id]/restore`. `npm run typecheck` (`0` errors), `eslint` (`0` issues), `npm run test:unit` (`10` files, `144/144` passing).

#### Workstream 7.4: Anonymized Chat Feedback & SFT v2 Pipeline - Completed (2026-11-19)
- **Database Schema & Migration (`kosera-spk`):**
  - Added `chatFeedback` (`chat_feedback`) table and types in `src/db/schema.ts`.
  - Created and applied `migrations/0010_add_chat_feedback.sql` to local PostgreSQL (`id`, `session_hash`, `user_prompt`, `assistant_response`, `tools_used`, `rating`, `comment`, `created_at` + indexes).
- **Feedback API & Chat UI (`kosera-spk`):**
  - Created `src/app/api/chat/feedback/route.ts` (`POST /api/chat/feedback`) with Zod payload validation, 64-char SHA-256 `computeAnonymizedSessionHash`, and per-session rate limiting (`20` req/min).
  - Updated `src/components/features/chat/KoseraChatWidget.tsx` to track `userPrompt` and `toolsUsed` per assistant message and render inline SVG "Membantu" / "Kurang tepat" feedback buttons beneath completed responses.
- **SFT v2 Export Script (`kosera-ai-service`):**
  - Created `scripts/export_feedback_to_sft.py` to export `chat_feedback` rows from PostgreSQL into an SFT v2 JSONL review queue (`datasets/sft_v2/feedback_review_queue.jsonl`) pre-populated with `configs/system_prompt.txt`.
- **Verification:** Added 3 unit tests in `tests/unit/ai-chat.test.ts` (`10` files, `147/147` passing), `npm run typecheck` (`0` errors), `eslint` (`0` issues), and verified live DB export via `export_feedback_to_sft.py`.

#### Workstream 7.2: Model Merge, Quantization & Persistent Serving - Completed (2026-11-19)
- **OpenAI-Compatible Provider Adapter (`kosera-spk/src/lib/ai/chat.ts` & `src/lib/ai/index.ts`):**
  - Added `LLM_PROVIDER` switch supporting `colab-fastapi` (default, Phase 6 FastAPI `/chat` SSE server) and `openai-compatible` (`vLLM`, `Ollama /v1/chat/completions`, `llama-server`, or any OpenAI-compatible gateway configured via `LLM_SERVICE_URL`, `LLM_MODEL_NAME`, and `LLM_API_KEY`).
  - Added `streamOpenAICompatibleChat()` that streams `/v1/chat/completions` with `KOSERA_TOOL_SCHEMAS`, parses both structured OpenAI `delta.tool_calls` (e.g. `vLLM --tool-call-parser hermes`) and raw Qwen2.5 `<tool_call>` XML in `delta.content` (e.g. `Ollama`) while suppressing raw `<tool_call>` tags from user token streams.
  - Extended `checkLLMHealth()` to probe `/v1/models` (with `/health` fallback) when `LLM_PROVIDER=openai-compatible`.
  - Preserved 100% identical `POST /api/chat` SSE output contract (`status`, `cards`, `token`, `done`, `error`).
- **Colab Export Notebook & Deployment Recipes (`kosera-ai-service`):**
  - Created `notebooks/phase7_export_model.ipynb` (merges `Qwen/Qwen2.5-7B-Instruct` + `outputs-phase-4/lora_adapter` in `bfloat16` via standard HF `transformers` + `peft.PeftModel`, runs a 2-step post-merge sanity check, converts to `GGUF Q4_K_M` via `llama.cpp`, writes `outputs-phase-7/gguf/Modelfile`, and includes an optional private HF Hub upload cell).
  - Created `deploy/vllm_launch.sh`, `deploy/Modelfile.template`, and `deploy/README.md`.
- **Verification (`kosera-spk`):** Added 2 unit tests in `tests/unit/ai-chat.test.ts` covering both structured OpenAI `delta.tool_calls` and raw XML `<tool_call>` suppression under `LLM_PROVIDER=openai-compatible`. `npm run typecheck` (`0` errors), `eslint` (`0` issues), and `npm run test:unit` (`10` files, `149/149` passing).

---

- **Next Optional Action (Colab Pro GPU):**
  - Open `notebooks/phase7_export_model.ipynb` on Google Colab Pro (`L4` or `A100`) to generate `outputs-phase-7/merged_bf16/` and `outputs-phase-7/gguf/kosera-qwen2.5-7b-q4_k_m.gguf` on Google Drive (or push to a private HuggingFace Hub repository).
