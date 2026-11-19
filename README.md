# Kosera AI Service (`kosera-ai-service`)

Dedicated workspace for Google Colab Pro LLM experiments, fine-tuning datasets, QLoRA training, evaluation, and FastAPI inference serving for **Kosera SPK** (`kosera-spk`).

## Structure

```text
kosera-ai-service/
├── HANDOFF.md                               # Cross-session handoff summary, guardrails, and next-session prompt
├── PROGRESS.md                              # Live phase status, verified metrics, and next steps
├── docs/
│   ├── ROADMAP.md                           # 7-phase architecture and implementation roadmap
│   ├── PHASE7_PLAN.md                       # Detailed Phase 7 implementation plan (Workstreams 7.1-7.4)
│   └── SETUP_GUIDE.md                       # End-to-end App + AI setup guide (Offline, Hybrid, Online)
├── benchmarks/
│   └── phase2_prompts.jsonl                 # 25 Indonesian prompts for zero-shot baseline evaluation
├── configs/
│   ├── system_prompt.txt                    # Shared Kosera SPK assistant system prompt
│   └── tool_schemas.json                    # Function schemas (semanticSearch, getHybridRecommendations)
├── datasets/
│   ├── sft_v1/                              # Phase 3 SFT JSONL splits (train: 640, val: 55, test: 55)
│   └── sft_v2/                              # Phase 7.4 exported chat feedback review queue (generated on demand)
├── deploy/
│   ├── README.md                            # Persistent serving instructions (vLLM, Ollama, Colab FastAPI)
│   ├── Modelfile.template                   # Ollama Modelfile template for kosera-qwen2.5-7b-q4_k_m.gguf
│   └── vllm_launch.sh                       # vLLM OpenAI-compatible server launcher with Hermes tool parser
├── notebooks/
│   ├── phase2_llm_baseline_comparison.ipynb # Colab Pro notebook: Qwen2.5-7B-Instruct vs Sailor2-8B-Chat
│   ├── phase2_sailor2_only.ipynb            # Standalone fair re-run notebook for Sailor2-8B-Chat
│   ├── phase4_qlora_training.ipynb          # Colab Pro 4-bit QLoRA fine-tuning (Unsloth + trl SFTTrainer)
│   ├── phase5_evaluation.ipynb              # Colab Pro Pre- vs Post-Training eval (HF + PEFT on 97 probes + 25 OOD)
│   ├── phase6_serve_colab.ipynb             # Colab Pro GPU FastAPI /chat launcher + Cloudflare Quick Tunnel
│   └── phase7_export_model.ipynb            # Colab Pro bfloat16 LoRA merge + llama.cpp GGUF Q4_K_M exporter
├── outputs-phase-2/                         # Completed Phase 2 baseline outputs and comparison reports
├── outputs-phase-4/                         # Completed Phase 4 QLoRA adapter (155 MB), metrics, and loss curve
├── outputs-phase-5/                         # Initial Unsloth inference audit outputs (superseded)
├── outputs-phase-5-hf/                      # Verified Phase 5 HF + PEFT evaluation reports and charts
├── server/
│   ├── chat_app.py                          # FastAPI GPU /chat SSE inference server (HF transformers + PEFT)
│   └── requirements.txt                     # Inference server Python dependencies
└── scripts/
    ├── evaluate_baseline.py                 # Automated scoring for tool-call validity, filters, and groundedness
    ├── evaluate_phase5.py                   # Held-out 97-probe Base vs LoRA evaluator
    ├── export_feedback_to_sft.py            # Phase 7.4 PostgreSQL chat_feedback -> SFT v2 JSONL exporter
    ├── generate_sft_dataset.py              # Phase 3 SFT dataset generator (real + synthetic kos)
    └── validate_sft_dataset.py              # Schema, leakage, SPK math, and groundedness validator
```

See [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md) for the complete end-to-end installation and usage guide (**Offline**, **Hybrid**, and **Online** modes), [PROGRESS.md](PROGRESS.md) for current milestone status, and [docs/ROADMAP.md](docs/ROADMAP.md) for the full roadmap.

## Phase 2: Running the Baseline Comparison on Google Colab Pro

1. Upload or clone `kosera-ai-service` into Google Drive (e.g. `/content/drive/MyDrive/kosera-ai-service`) or directly into the Colab session.
2. Open `notebooks/phase2_llm_baseline_comparison.ipynb` in Google Colab Pro with a **T4 (16 GB)** or **L4 (24 GB)** GPU runtime.
3. Run all cells sequentially to benchmark:
   - `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4)
   - `sail/Sailor2-8B-Chat` (4-bit NF4)
4. Inspect the generated comparison report (`outputs/phase2_comparison_report.json` and `outputs/phase2_side_by_side.csv`) to choose the winning base model before starting Phase 3 (SFT dataset construction).

## Planned Phases

- **Phase 2:** Base model benchmark (`Qwen2.5-7B-Instruct` vs `Sailor2-8B-Chat`)
- **Phase 3:** SFT conversation + tool-call dataset generation (`.jsonl`)
- **Phase 4:** 4-bit QLoRA fine-tuning (`Unsloth` + `trl` `SFTTrainer`)
- **Phase 5:** Pre- vs post-training evaluation
- **Phase 6:** FastAPI `/chat` (SSE) service + tunnel integration with `kosera-spk`
