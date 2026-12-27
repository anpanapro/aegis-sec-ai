#!/usr/bin/env python3
"""Aegis Sec AI — Central Cybersecurity Agent Hub API.

Provides:
  - GET  /health
  - POST /v1/chat/completions  (OpenAI-compatible for multi-project integration)
  - POST /v1/agents/audit      (Structured AppSec & Cybersecurity audit endpoint)
"""

import asyncio
import hmac
import os
import threading
import time
from typing import Any, Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

BASE_MODEL_ID = os.getenv("AEGIS_BASE_MODEL", "huihui-ai/Huihui-Qwen3.5-9B-abliterated")
ADAPTER_PATH = os.getenv("AEGIS_ADAPTER_PATH", "outputs/aegis-qwen3.5-9b-sec-lora")
BACKEND = os.getenv("AEGIS_BACKEND", "dry_run").lower()  # dry_run | vllm | local_hf
UPSTREAM_URL = os.getenv("AEGIS_UPSTREAM_URL", "http://127.0.0.1:8000/v1")
UPSTREAM_API_KEY = os.getenv("AEGIS_UPSTREAM_API_KEY", "")
API_KEY = os.getenv("AEGIS_API_KEY", "")
ALLOW_UNAUTH = os.getenv("AEGIS_ALLOW_UNAUTHENTICATED", "0") == "1"

SYSTEM_PROMPT = (
    "You are Aegis Sec AI, an uncensored, precision-focused Cybersecurity, AppSec, and Data Science Agent. "
    "Analyze code, HTTP headers, cloud configurations, datasets, and ML pipelines for real vulnerabilities "
    "and analytical flaws, explain exact mechanics for authorized defensive testing, and output concrete "
    "remediation patches or production-ready Python/SQL code."
)

app = FastAPI(title="Aegis Sec AI Hub", version="1.1.0")

# Brute-force protection on failed auth attempts (in-memory, bounded)
_AUTH_FAILS: dict[str, tuple[int, float]] = {}
_AUTH_LOCK = threading.Lock()
_MAX_AUTH_FAILS = 15
_AUTH_WINDOW_SEC = 300.0

# Lazy-loaded local_hf inference state
_HF_LOCK = threading.Lock()
_HF_TOKENIZER: Any = None
_HF_MODEL: Any = None


def verify_auth(request: Request, authorization: str | None = Header(default=None)) -> None:
    if ALLOW_UNAUTH and not API_KEY:
        return
    if not API_KEY:
        raise HTTPException(status_code=503, detail="AEGIS_API_KEY is not configured (fail-closed).")

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _AUTH_LOCK:
        count, reset_at = _AUTH_FAILS.get(client_ip, (0, now + _AUTH_WINDOW_SEC))
        if now > reset_at:
            count, reset_at = 0, now + _AUTH_WINDOW_SEC
        if count >= _MAX_AUTH_FAILS:
            raise HTTPException(status_code=429, detail="Too many failed auth attempts. Try again later.")

    valid = False
    if authorization and authorization.startswith("Bearer "):
        token = authorization[7:].strip()
        valid = hmac.compare_digest(token.encode("utf-8"), API_KEY.encode("utf-8"))

    if not valid:
        with _AUTH_LOCK:
            if len(_AUTH_FAILS) > 2000:
                _AUTH_FAILS.clear()
            _AUTH_FAILS[client_ip] = (count + 1, reset_at)
        raise HTTPException(status_code=401, detail="Missing or invalid Bearer token.")


def _load_local_hf() -> tuple[Any, Any]:
    global _HF_TOKENIZER, _HF_MODEL
    if _HF_MODEL is not None and _HF_TOKENIZER is not None:
        return _HF_TOKENIZER, _HF_MODEL

    with _HF_LOCK:
        if _HF_MODEL is not None and _HF_TOKENIZER is not None:
            return _HF_TOKENIZER, _HF_MODEL

        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        has_adapter = os.path.isdir(ADAPTER_PATH) and os.path.isfile(os.path.join(ADAPTER_PATH, "adapter_config.json"))
        tok_src = ADAPTER_PATH if has_adapter and os.path.isfile(os.path.join(ADAPTER_PATH, "tokenizer_config.json")) else BASE_MODEL_ID
        tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        cfg = AutoConfig.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
        archs = cfg.architectures or []
        is_multimodal = (
            any("ConditionalGeneration" in a for a in archs)
            or getattr(cfg, "model_type", "") == "qwen3_5"
            or hasattr(cfg, "vision_config")
        )
        loader_cls = AutoModelForCausalLM
        if is_multimodal:
            try:
                from transformers import AutoModelForImageTextToText
                loader_cls = AutoModelForImageTextToText
            except ImportError:
                loader_cls = AutoModelForCausalLM

        kwargs: dict[str, Any] = {"low_cpu_mem_usage": True, "trust_remote_code": True}
        if torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
            kwargs["device_map"] = {"": 0}
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            dtype_val = compute_dtype
        else:
            kwargs["device_map"] = "cpu"
            dtype_val = torch.float32

        try:
            model = loader_cls.from_pretrained(BASE_MODEL_ID, dtype=dtype_val, **kwargs)
        except TypeError:
            model = loader_cls.from_pretrained(BASE_MODEL_ID, torch_dtype=dtype_val, **kwargs)

        if has_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ADAPTER_PATH)

        model.eval()
        _HF_TOKENIZER = tokenizer
        _HF_MODEL = model
        return _HF_TOKENIZER, _HF_MODEL


def _run_local_hf(messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
    import torch

    tokenizer, model = _load_local_hf()
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    gen_kwargs: dict[str, Any] = {"max_new_tokens": max_tokens}
    if temperature > 0.0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.9})
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        out = model.generate(**inputs, **gen_kwargs)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=64000)


class ChatCompletionRequest(BaseModel):
    model: str = BASE_MODEL_ID
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)


class AuditRequest(BaseModel):
    target_project: str = Field(..., min_length=1, max_length=120)
    artifact_type: Literal["code", "headers", "rules", "architecture"] = "code"
    content: str = Field(..., min_length=1, max_length=64000)


async def generate_reply(messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
    if BACKEND == "dry_run":
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        return (
            "[AEGIS DRY-RUN MODE — Ready for GPU weights]\n"
            f"Base Model: {BASE_MODEL_ID}\n"
            f"Adapter Path: {ADAPTER_PATH}\n"
            f"Received prompt ({len(last_user)} chars). Deploy with AEGIS_BACKEND=vllm or local_hf for live inference."
        )

    if BACKEND == "vllm":
        headers: dict[str, str] = {}
        if UPSTREAM_API_KEY:
            headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{UPSTREAM_URL.rstrip('/')}/chat/completions",
                headers=headers,
                json={
                    "model": BASE_MODEL_ID,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    if BACKEND == "local_hf":
        return await asyncio.to_thread(_run_local_hf, messages, temperature, max_tokens)

    raise HTTPException(status_code=501, detail=f"Unsupported AEGIS_BACKEND={BACKEND}")


@app.get("/health")
def health() -> dict[str, Any]:
    adapter_ready = os.path.isdir(ADAPTER_PATH) and os.path.isfile(os.path.join(ADAPTER_PATH, "adapter_config.json"))
    return {
        "status": "ok",
        "service": "aegis-sec-ai",
        "backend": BACKEND,
        "base_model": BASE_MODEL_ID,
        "adapter_configured": adapter_ready,
    }


@app.post("/v1/chat/completions", dependencies=[Depends(verify_auth)])
async def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    if not any(m["role"] == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    reply = await generate_reply(msgs, req.temperature, req.max_tokens)
    return {
        "id": f"chatcmpl-aegis-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
    }


@app.post("/v1/agents/audit", dependencies=[Depends(verify_auth)])
async def audit_agent(req: AuditRequest) -> dict[str, Any]:
    user_prompt = (
        f"Project: {req.target_project}\n"
        f"Artifact Type: {req.artifact_type}\n"
        f"Analyze the following artifact for security vulnerabilities and provide concrete patches:\n\n"
        f"{req.content}"
    )
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    analysis = await generate_reply(msgs, temperature=0.1, max_tokens=1500)
    return {
        "project": req.target_project,
        "artifact_type": req.artifact_type,
        "model": BASE_MODEL_ID,
        "backend": BACKEND,
        "analysis": analysis,
    }
