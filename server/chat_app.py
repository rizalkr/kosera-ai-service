"""
Kosera SPK GPU Chat Inference Server (Phase 6)

Serves the fine-tuned Qwen2.5-7B-Instruct + QLoRA adapter using standard
HuggingFace `transformers` + `peft.PeftModel` (never Unsloth `for_inference`,
which exhibited token-duplication bugs in Phase 5).

Endpoints:
- GET  /health : Liveness and loaded model/adapter metadata.
- POST /chat   : Conversational RAG + tool-call endpoint supporting both JSON
                 and Server-Sent Events (SSE) streaming via TextIteratorStreamer.

Environment Variables:
- BASE_MODEL_ID      : HuggingFace base model ID (default: Qwen/Qwen2.5-7B-Instruct)
- LORA_ADAPTER_PATH  : Path to PEFT LoRA adapter directory (default: outputs-phase-4/lora_adapter)
- SYSTEM_PROMPT_PATH : Path to system prompt text file (default: configs/system_prompt.txt)
- TOOL_SCHEMAS_PATH  : Path to tool schemas JSON file (default: configs/tool_schemas.json)
- LLM_API_KEY        : Required X-API-Key header value for POST /chat (falls back to AI_API_KEY)
- MERGE_LORA         : Set to "1" or "true" to merge LoRA weights into bfloat16 base for faster inference
- CORS_ALLOW_ORIGINS : Comma-separated allowed CORS origins (default: *)
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Literal

import torch
from fastapi import FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

# =============================================================================
# Configuration
# =============================================================================

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
LORA_ADAPTER_PATH = Path(
    os.getenv("LORA_ADAPTER_PATH", str(REPO_ROOT / "outputs-phase-4" / "lora_adapter"))
)
SYSTEM_PROMPT_PATH = Path(
    os.getenv("SYSTEM_PROMPT_PATH", str(REPO_ROOT / "configs" / "system_prompt.txt"))
)
TOOL_SCHEMAS_PATH = Path(
    os.getenv("TOOL_SCHEMAS_PATH", str(REPO_ROOT / "configs" / "tool_schemas.json"))
)
MERGE_LORA = os.getenv("MERGE_LORA", "true").strip().lower() in {"1", "true", "yes"}
DEFAULT_MAX_NEW_TOKENS = int(os.getenv("DEFAULT_MAX_NEW_TOKENS", "768"))

TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
TOOL_PREFIX_TRIGGER = "<tool_call>"


def _get_expected_api_key() -> str:
    return (os.getenv("LLM_API_KEY") or os.getenv("AI_API_KEY") or "").strip()


def _load_default_system_prompt() -> str:
    if SYSTEM_PROMPT_PATH.exists():
        return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    return (
        "Kamu adalah asisten AI resmi untuk Kosera SPK. "
        "Gunakan tool yang tersedia untuk mencari data kos secara akurat dan jangan mengarang data."
    )


def _load_default_tool_schemas() -> list[dict[str, Any]]:
    if TOOL_SCHEMAS_PATH.exists():
        return json.loads(TOOL_SCHEMAS_PATH.read_text(encoding="utf-8"))
    return []


# =============================================================================
# Tool-Call Parsing & Message Normalization
# =============================================================================


def parse_tool_calls(raw_text: str) -> list[dict[str, Any]]:
    """Extract Qwen2.5 <tool_call>{...}</tool_call> payloads into OpenAI-style tool call objects."""
    parsed_calls: list[dict[str, Any]] = []
    for match in TOOL_CALL_PATTERN.finditer(raw_text or ""):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue

        name = payload.get("name")
        arguments = payload.get("arguments", {})
        if not isinstance(name, str) or not name.strip():
            continue
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}

        parsed_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": name.strip(),
                    "arguments": arguments,
                },
            }
        )
    return parsed_calls


def strip_tool_call_blocks(raw_text: str) -> str:
    """Remove <tool_call>...</tool_call> blocks from assistant text."""
    return TOOL_CALL_PATTERN.sub("", raw_text or "").strip()


def normalize_messages_for_qwen(
    messages: list[dict[str, Any]],
    default_system_prompt: str,
) -> list[dict[str, Any]]:
    """
    Normalize incoming chat messages so Qwen2.5's `apply_chat_template` matches
    the exact format used during Phase 4 QLoRA training and Phase 5 evaluation.

    Specifically:
    - Prepends the Kosera SPK system prompt if no system message is provided.
    - Ensures `tool_calls[].function.arguments` is a Python `dict` (Qwen2.5's
      Jinja template applies `| tojson`, so passing a string would double-escape).
    - Ensures `tool` role content is a string (JSON-serialized if passed as dict/list).
    """
    normalized: list[dict[str, Any]] = []
    has_system = any(m.get("role") == "system" for m in messages)
    if not has_system:
        normalized.append({"role": "system", "content": default_system_prompt})

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        entry: dict[str, Any] = {"role": role}

        if role == "tool":
            if msg.get("name"):
                entry["name"] = str(msg["name"])
            if isinstance(content, (dict, list)):
                entry["content"] = json.dumps(content, ensure_ascii=False)
            else:
                entry["content"] = "" if content is None else str(content)
            normalized.append(entry)
            continue

        entry["content"] = "" if content is None else str(content)

        if role == "assistant" and msg.get("tool_calls"):
            clean_calls: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict):
                    continue
                name = fn.get("name")
                if not isinstance(name, str) or not name.strip():
                    continue
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                if not isinstance(args, dict):
                    args = {}
                clean_calls.append(
                    {
                        "type": "function",
                        "function": {"name": name.strip(), "arguments": args},
                    }
                )
            if clean_calls:
                entry["tool_calls"] = clean_calls

        normalized.append(entry)

    return normalized


# =============================================================================
# Model Runtime State
# =============================================================================


class ModelRuntime:
    """Holds the loaded HF Transformers + PEFT model and serializes GPU generation."""

    def __init__(self) -> None:
        self.model: Any = None
        self.tokenizer: Any = None
        self.device_name: str = "unloaded"
        self.vram_gb: float = 0.0
        self.dtype_label: str = "unloaded"
        self.adapter_loaded: bool = False
        self.adapter_merged: bool = False
        self.loaded_at: float | None = None
        self.default_system_prompt: str = _load_default_system_prompt()
        self.default_tools: list[dict[str, Any]] = _load_default_tool_schemas()
        self.generation_semaphore = asyncio.Semaphore(1)

    def load(self) -> None:
        """Load base model + PEFT LoRA adapter using standard HuggingFace transformers."""
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required to run Kosera LLM inference server.")

        self.device_name = torch.cuda.get_device_name(0)
        self.vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        use_4bit = self.vram_gb < 22.0

        print(
            f"[kosera-llm] Loading {BASE_MODEL_ID} on {self.device_name} "
            f"({self.vram_gb} GB VRAM, mode={'4-bit NF4' if use_4bit else 'bfloat16'})"
        )

        tokenizer_source = (
            str(LORA_ADAPTER_PATH)
            if LORA_ADAPTER_PATH.exists() and (LORA_ADAPTER_PATH / "tokenizer_config.json").exists()
            else BASE_MODEL_ID
        )
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_ID,
                quantization_config=bnb_config,
                device_map="auto",
            )
            self.dtype_label = "nf4-4bit"
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_ID,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
            self.dtype_label = "bfloat16"

        if LORA_ADAPTER_PATH.exists() and (LORA_ADAPTER_PATH / "adapter_config.json").exists():
            print(f"[kosera-llm] Attaching PEFT LoRA adapter from {LORA_ADAPTER_PATH}")
            peft_model = PeftModel.from_pretrained(base_model, str(LORA_ADAPTER_PATH))
            self.adapter_loaded = True

            # Merging LoRA into bfloat16 weights avoids per-step LoRA matmul overhead.
            if MERGE_LORA and not use_4bit:
                print("[kosera-llm] Merging LoRA adapter into bfloat16 base weights for faster serving...")
                self.model = peft_model.merge_and_unload()
                self.adapter_merged = True
            else:
                self.model = peft_model
                self.adapter_merged = False
        else:
            print(
                f"[kosera-llm] WARNING: LoRA adapter not found at {LORA_ADAPTER_PATH}; "
                "serving base model only."
            )
            self.model = base_model
            self.adapter_loaded = False
            self.adapter_merged = False

        self.model.eval()
        self.loaded_at = time.time()
        print(
            f"[kosera-llm] Ready! dtype={self.dtype_label}, "
            f"adapter_loaded={self.adapter_loaded}, merged={self.adapter_merged}"
        )

    def build_prompt_inputs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, torch.Tensor]:
        normalized = normalize_messages_for_qwen(messages, self.default_system_prompt)
        active_tools = self.default_tools if tools is None else tools
        prompt_text = self.tokenizer.apply_chat_template(
            normalized,
            tools=active_tools if active_tools else None,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self.tokenizer(prompt_text, return_tensors="pt")
        return {k: v.to(self.model.device) for k, v in encoded.items()}

    def build_generate_kwargs(
        self,
        inputs: dict[str, torch.Tensor],
        max_new_tokens: int,
        temperature: float,
        streamer: TextIteratorStreamer | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if temperature > 0.0:
            kwargs["do_sample"] = True
            kwargs["temperature"] = temperature
            kwargs["top_p"] = 0.9
        else:
            kwargs["do_sample"] = False
        if streamer is not None:
            kwargs["streamer"] = streamer
        return kwargs


runtime = ModelRuntime()


# =============================================================================
# FastAPI Schemas & Security
# =============================================================================


class ToolFunctionPayload(BaseModel):
    name: str
    arguments: dict[str, Any] | str = Field(default_factory=dict)


class ToolCallPayload(BaseModel):
    id: str | None = None
    type: str = "function"
    function: ToolFunctionPayload


class ChatMessageIn(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: Any = ""
    name: str | None = None
    tool_calls: list[ToolCallPayload] | None = None


class ChatRequest(BaseModel):
    messages: list[ChatMessageIn] = Field(..., min_length=1)
    tools: list[dict[str, Any]] | None = None
    stream: bool = True
    max_new_tokens: int = Field(default=DEFAULT_MAX_NEW_TOKENS, ge=16, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)


def verify_api_key(x_api_key: str | None) -> None:
    expected = _get_expected_api_key()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )


def format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# =============================================================================
# FastAPI App
# =============================================================================


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("SKIP_MODEL_LOAD", "").strip().lower() not in {"1", "true"}:
        runtime.load()
    yield


app = FastAPI(
    title="Kosera SPK LLM Chat Service",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if runtime.model is not None else "loading",
        "model": BASE_MODEL_ID,
        "adapter": str(LORA_ADAPTER_PATH.name) if runtime.adapter_loaded else None,
        "adapter_loaded": runtime.adapter_loaded,
        "adapter_merged": runtime.adapter_merged,
        "dtype": runtime.dtype_label,
        "device": runtime.device_name,
        "vram_gb": runtime.vram_gb,
        "default_tools": [t["function"]["name"] for t in runtime.default_tools],
    }


@app.post("/chat")
async def chat_endpoint(
    payload: ChatRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    verify_api_key(x_api_key)

    if runtime.model is None or runtime.tokenizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM model is still loading",
        )

    raw_messages = [m.model_dump(exclude_none=True) for m in payload.messages]

    if not payload.stream:
        async with runtime.generation_semaphore:
            return await asyncio.to_thread(
                _generate_sync,
                raw_messages,
                payload.tools,
                payload.max_new_tokens,
                payload.temperature,
            )

    return StreamingResponse(
        _stream_chat_sse(
            raw_messages,
            payload.tools,
            payload.max_new_tokens,
            payload.temperature,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _generate_sync(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_new_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    inputs = runtime.build_prompt_inputs(messages, tools)
    prompt_tokens = int(inputs["input_ids"].shape[1])

    gen_kwargs = runtime.build_generate_kwargs(inputs, max_new_tokens, temperature)
    with torch.inference_mode():
        output_ids = runtime.model.generate(**gen_kwargs)

    new_ids = output_ids[0][prompt_tokens:]
    completion_tokens = int(len(new_ids))
    raw_output = runtime.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    tool_calls = parse_tool_calls(raw_output)
    clean_content = strip_tool_call_blocks(raw_output) if tool_calls else raw_output
    latency_sec = round(time.perf_counter() - started, 3)

    return {
        "content": clean_content,
        "tool_calls": tool_calls,
        "raw_output": raw_output,
        "finish_reason": "tool_calls" if tool_calls else "stop",
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "latency_sec": latency_sec,
    }


async def _stream_chat_sse(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_new_tokens: int,
    temperature: float,
) -> AsyncGenerator[str, None]:
    """
    Stream tokens as SSE events while suppressing raw `<tool_call>` XML from reaching the client.

    SSE Event Protocol:
    - event: token      | data: {"delta": "..."}
    - event: tool_call  | data: {"tool_calls": [...], "raw_output": "..."}
    - event: done       | data: {"finish_reason": "stop"|"tool_calls", "content": "...", "latency_sec": ...}
    - event: error      | data: {"detail": "..."}
    """
    async with runtime.generation_semaphore:
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def _producer() -> None:
            try:
                inputs = runtime.build_prompt_inputs(messages, tools)
                streamer = TextIteratorStreamer(
                    runtime.tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=True,
                )
                gen_kwargs = runtime.build_generate_kwargs(
                    inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    streamer=streamer,
                )

                gen_error: list[BaseException] = []

                def _run_generate() -> None:
                    try:
                        with torch.inference_mode():
                            runtime.model.generate(**gen_kwargs)
                    except BaseException as exc:  # noqa: BLE001
                        gen_error.append(exc)
                        streamer.end()

                gen_thread = threading.Thread(target=_run_generate, daemon=True)
                gen_thread.start()

                for text_chunk in streamer:
                    if text_chunk:
                        loop.call_soon_threadsafe(queue.put_nowait, ("chunk", text_chunk))

                gen_thread.join()
                if gen_error:
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", str(gen_error[0])))
                else:
                    loop.call_soon_threadsafe(queue.put_nowait, ("eof", None))
            except BaseException as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))

        producer_thread = threading.Thread(target=_producer, daemon=True)
        producer_thread.start()

        # Prefix state machine: decide whether output starts with `<tool_call>` before streaming text.
        mode: Literal["detecting", "text", "tool_call"] = "detecting"
        pending_buffer = ""
        full_output_parts: list[str] = []

        while True:
            kind, value = await queue.get()
            if kind == "error":
                yield format_sse("error", {"detail": value})
                return

            if kind == "eof":
                break

            chunk = str(value)
            full_output_parts.append(chunk)

            if mode == "detecting":
                pending_buffer += chunk
                stripped = pending_buffer.lstrip()
                if not stripped:
                    continue
                if stripped.startswith(TOOL_PREFIX_TRIGGER):
                    mode = "tool_call"
                elif TOOL_PREFIX_TRIGGER.startswith(stripped):
                    # Still a valid prefix of `<tool_call>`, keep buffering a few more chars.
                    continue
                else:
                    mode = "text"
                    yield format_sse("token", {"delta": pending_buffer})
                    pending_buffer = ""
            elif mode == "text":
                yield format_sse("token", {"delta": chunk})
            # In "tool_call" mode we keep buffering silently until generation completes.

        raw_output = "".join(full_output_parts).strip()
        latency_sec = round(time.perf_counter() - started, 3)

        # Handle very short outputs that finished while still in "detecting" mode.
        if mode == "detecting" and pending_buffer:
            parsed_short = parse_tool_calls(raw_output)
            if parsed_short:
                mode = "tool_call"
            else:
                mode = "text"
                yield format_sse("token", {"delta": pending_buffer})

        tool_calls = parse_tool_calls(raw_output)
        if tool_calls:
            yield format_sse(
                "tool_call",
                {"tool_calls": tool_calls, "raw_output": raw_output},
            )
            yield format_sse(
                "done",
                {
                    "finish_reason": "tool_calls",
                    "content": strip_tool_call_blocks(raw_output),
                    "latency_sec": latency_sec,
                },
            )
            return

        # Fallback: if we entered tool_call mode on malformed XML without valid JSON, emit raw text.
        if mode == "tool_call" and raw_output:
            yield format_sse("token", {"delta": raw_output})

        yield format_sse(
            "done",
            {
                "finish_reason": "stop",
                "content": raw_output,
                "latency_sec": latency_sec,
            },
        )
