# Session Handoff: Kosera SPK AI Service (Phases 1-7 Completed)

Last Updated: 2026-11-19
Status: **Phases 1-7 Completed and Verified**. All 4 Phase 7 workstreams (`7.1` SPK scale normalization, `7.2` OpenAI-compatible provider + model export notebook/recipes, `7.3` automated embedding re-indexing on CRUD, `7.4` anonymized chat feedback + SFT v2 exporter) are implemented and unit-tested (`10` test files, `149/149` passing).

---

## 1. Workspaces & Conventions

- **AI Service Workspace:** `/home/rizalkurnia/Projects/kosera-ai-service`
  - Stores all plans, progress logs, benchmarks, SFT datasets, Colab Pro notebooks, GPU FastAPI server, and phase outputs.
- **Main Web App Workspace:** `/home/rizalkurnia/Projects/kosera-spk`
  - Next.js 15 + React 19 + TypeScript + Drizzle ORM + PostgreSQL 16 (`pgvector` 0.8+) + local CPU FastAPI embedding microservice (`kosera-spk/ai-service/`, port `8000`).
- **Source Dataset:** `/home/rizalkurnia/Projects/mamikos_output/mamikos_kost_dataset.csv` (`7,000` Mamikos kos records; `6,976` valid rows >= Rp 300k).
- **Mandatory User Rules:**
  - Never use any emoticons anywhere.
  - Use **English** for all code, comments, notebooks, and project documentation; use **Indonesian** only for conversation with the user.
  - Keep all roadmap/plan/progress documentation inside `/home/rizalkurnia/Projects/kosera-ai-service/`.

---

## 2. Completed Phases Summary (Verified)

| Phase | Status | Verified Outcome |
| :--- | :--- | :--- |
| **Phase 1** | Completed | Migrated `kos` table (`0009_add_mamikos_kos_fields_and_hnsw.sql`), seeded `7,000` kos + `79,828` local photos, local CPU embedding service (`paraphrase-multilingual-MiniLM-L12-v2`, 384-dim) indexed `7,000/7,000` (`100%`), `SET LOCAL hnsw.iterative_scan = relaxed_order` verified. |
| **Phase 2** | Completed | Apples-to-apples Colab benchmark (`outputs-phase-2/phase2_sailor2_fair_report.json`): **`Qwen/Qwen2.5-7B-Instruct`** decisively beat `sail/Sailor2-8B-Chat` (`100%` tool validity & filter acc, clean stop vs Sailor2's `84.44%` filter acc and post-tool fabrication). |
| **Phase 3** | Completed | Generated & validated `datasets/sft_v1/` (`train`: 640, `val`: 55, `test`: 55; total 750 examples across 8 categories; `0` validation errors, `0` cross-split entity/prompt leakage). |
| **Phase 4** | Completed | 4-bit QLoRA fine-tuning (`r=16`, `lora_alpha=32`, 2 epochs / 160 steps, `lr=1e-4`, response-only loss masking) on Colab Pro A100-80GB (`10.95` min). Train loss `0.7335 -> 0.0089`, Eval loss `0.3059 -> 0.0108`. Adapter saved at `outputs-phase-4/lora_adapter/` (`155 MB`). |
| **Phase 5** | Completed | Verified via standard HF `transformers` + `peft.PeftModel` (`outputs-phase-5-hf/`): on 97 held-out probes, QLoRA improved Overall Pass `72.16% -> 91.75%` (`+19.59%`), Filter Acc `88.21% -> 96.23%` (`100%` on all semantic filters; only 8 `limit` diffs), Grounded Answers `84.62% -> 100%`, Empty Honesty `71.43% -> 100%`, Refusal `100%`, `0` token glitches. On 25 unseen OOD prompts: `100%` tool validity, `100%` hallucination-free (`92.31% -> 100%`), `95.56%` filter acc. |
| **Phase 6** | Completed | Built Colab GPU FastAPI SSE server (`server/chat_app.py`), Colab launcher + Cloudflare tunnel notebook (`notebooks/phase6_serve_colab.ipynb`), Next.js `/api/chat` 2-round agentic gateway (`kosera-spk/src/app/api/chat/route.ts`), and polished floating chat UI (`KoseraChatWidget.tsx` + `ChatMarkdown.tsx`). Live end-to-end verified on Colab `NVIDIA L4` (`bfloat16`, merged LoRA) + local PostgreSQL across 4 live tests (slang search, SPK hybrid, empty honesty, SSE refusal). |
| **Phase 7** | Completed | **7.1:** Normalized Kusrini `1-5` PM score to `0-100` in `hybrid.ts` + `hybrid-scoring.ts` and aligned LLM `<tool_response>` scores to `0-1` SFT schema. **7.2:** Added `LLM_PROVIDER=openai-compatible` (`vLLM`/`Ollama`) adapter in `chat.ts`, `notebooks/phase7_export_model.ipynb` (`merged_bf16` + `GGUF Q4_K_M`), and `deploy/` recipes. **7.3:** Added non-blocking `scheduleKosReindex()` (`after()`) across kos `POST`/`PUT`/`restore` routes. **7.4:** Added `chat_feedback` table (`0010_add_chat_feedback.sql`), `POST /api/chat/feedback`, UI feedback buttons, and `scripts/export_feedback_to_sft.py`. |

---

## 3. Current Architecture & Runtime Contract

### Environment Variables (`kosera-spk/.env.local`)
- `AI_SERVICE_URL=http://localhost:8000` -> Local CPU embedding microservice (`kosera-spk/ai-service/`). **Keep this separate from the LLM URL.**
- `LLM_SERVICE_URL=https://<tunnel>.trycloudflare.com` -> Remote Colab Pro GPU FastAPI server (or persistent `vLLM`/`Ollama` URL in Phase 7).
- `LLM_API_KEY=<secret>` -> Sent via `X-API-Key` header on `POST /chat` (verified with `hmac.compare_digest`).

### Key Files Built in Phase 6
- **`kosera-ai-service/`**
  - `server/chat_app.py` — FastAPI `/health` + `/chat` (JSON & `TextIteratorStreamer` SSE with `<tool_call>` prefix suppression so XML never leaks into user text).
  - `server/requirements.txt` — Python serving dependencies.
  - `notebooks/phase6_serve_colab.ipynb` — 7-cell Colab Pro launcher (`uvicorn` port `8001` + `cloudflared` tunnel + DNS-retry smoke test).
- **`kosera-spk/`**
  - `src/lib/ai/chat-types.ts` — Client-safe shared types (`ChatKosCard`, `LLMHealthResponse`) and `parseSSEFrames`.
  - `src/lib/ai/chat.ts` — `checkLLMHealth`, `parseToolCalls`, `executeChatTool` (`semanticSearch` & `getHybridRecommendations` aligned with SFT `<tool_response>` JSON schema), and `streamLLMChat`.
  - `src/app/api/chat/route.ts` — `POST /api/chat` (Zod validation, optional `serverAuth` JWT for personalized SPK, up to 2 tool rounds, SSE `status`/`cards`/`token`/`done`/`error` + `stream: false` JSON mode).
  - `src/app/api/ai/health/route.ts` — Extended with non-breaking `llm` health status object.
  - `src/components/features/chat/ChatMarkdown.tsx` — Zero-dependency XSS-safe markdown renderer (bold, italic, inline code, ordered & nested bullet lists, streaming marker sanitizer).
  - `src/components/features/chat/KoseraChatWidget.tsx` — Floating chat drawer mounted in `src/components/layouts/Providers.tsx` with `requestAnimationFrame` token batching, `React.memo` message rows, non-hijacking smart auto-scroll + "Ke bawah" button, Stop button, and clickable kos cards (`/kos/[id]/view`).
  - `tests/unit/ai-chat.test.ts` — 10 Vitest unit tests.

### Current Verification & Git State (`kosera-spk`)
- Last verified checks: `npm run typecheck` (`0` errors), `npx eslint` on all Phase 6 files (`0` warnings/errors), `npm run test:unit` (**9 files, 124/124 tests passing**).
- Uncommitted working-tree changes in `kosera-spk` (from the latest chat UI smoothness/markdown/scroll polish):
  - `M src/components/features/chat/KoseraChatWidget.tsx`
  - `M tests/unit/ai-chat.test.ts`
  - `?? src/components/features/chat/ChatMarkdown.tsx`
- Note: `kosera-ai-service` is not initialized as a git repo yet.

---

## 4. Critical Guardrails & Lessons Learned (Do Not Regress)

1. **NEVER use Unsloth `FastLanguageModel.for_inference()` for inference, evaluation, or serving.**
   - In Phase 5, Unsloth `for_inference()` caused severe token/digit duplication on both Base and LoRA (`1epratus`, `putriri`, `225500`, `limit: 55`).
   - Always use standard HuggingFace `transformers` + `peft.PeftModel` (with `merge_and_unload()` in `bfloat16` on >=22 GB GPU) or `vLLM` / `llama.cpp` GGUF.
2. **Colab `torchao==0.10.0` vs newer `peft` conflict:**
   - Newer `peft` raises `ImportError: Found an incompatible version of torchao` when loading LoRA adapters on Colab.
   - Always run `pip uninstall -y torchao` after installing `peft` in Colab notebooks (already baked into Cell 2 of `phase6_serve_colab.ipynb`; include it in `phase7_export_model.ipynb` as well).
3. **Cloudflare Quick Tunnel DNS delay:**
   - Newly spawned `*.trycloudflare.com` URLs take 5-15 seconds to propagate DNS. Always retry `/health` before running smoke tests.
4. **Qwen2.5 `apply_chat_template` tool-call arguments MUST be a `dict`:**
   - Qwen2.5's Jinja template applies `| tojson`. Passing a JSON string double-escapes arguments.
5. **Next.js `kosera-spk` API Error Envelope:**
   - `fail(errorCode, message, details, init)` in `src/types/api.ts` returns `{ success: false, error: ErrorCode, message?: string }`, and `errorCode` must be registered in `src/types/error-codes.ts` (use `'ai_service_unavailable'`).
6. **Client/Server Bundle Separation:**
   - Keep `src/lib/ai/chat-types.ts` free of `@/db` / Node imports so `'use client'` components like `KoseraChatWidget.tsx` never pull `pg` into client bundles.
7. **Known Bug Targeted in Phase 7 (Workstream 7.1):**
   - `src/lib/ai/hybrid.ts` currently mixes `pmScore` (`1-5` scale from `scoring.ts`) with `semanticScore` (`0-100` scale). Normalize `pmScore` to `0-100` in Workstream 7.1.

---

## 5. Next Session Kickoff

Read `docs/PHASE7_PLAN.md` and execute Workstreams 7.1 -> 7.4 (or whichever subset the user selects).

### Copy-Paste Starter Prompt for New Session

```text
Lanjutkan proyek Kosera SPK AI Service ke Phase 7. Baca /home/rizalkurnia/Projects/kosera-ai-service/HANDOFF.md dan /home/rizalkurnia/Projects/kosera-ai-service/docs/PHASE7_PLAN.md terlebih dahulu, lalu konfirmasi urutan pengerjaan Workstream 7.1 sampai 7.4 sebelum mulai mengedit kode.
```
