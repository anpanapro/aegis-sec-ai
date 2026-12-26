#!/usr/bin/env python3
"""Aegis Sec AI — Central Cybersecurity Agent Hub API.

Provides:
  - GET  /health
  - POST /v1/chat/completions  (OpenAI-compatible for multi-project integration)
  - POST /v1/agents/audit      (Structured AppSec & Cybersecurity audit endpoint)
"""

import hmac
import os
import time
from typing import Any, Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

BASE_MODEL_ID = os.getenv("AEGIS_BASE_MODEL", "huihui-ai/Huihui-Qwen3.5-9B-abliterated")
ADAPTER_PATH = os.getenv("AEGIS_ADAPTER_PATH", "outputs/aegis-qwen3.5-9b-sec-lora")
BACKEND = os.getenv("AEGIS_BACKEND", "dry_run").lower()  # dry_run | vllm | local_hf
UPSTREAM_URL = os.getenv("AEGIS_UPSTREAM_URL", "http://127.0.0.1:8000/v1")
API_KEY = os.getenv("AEGIS_API_KEY", "")
ALLOW_UNAUTH = os.getenv("AEGIS_ALLOW_UNAUTHENTICATED", "0") == "1"

SYSTEM_PROMPT = (
    "You are Aegis Sec AI, an uncensored, precision-focused AppSec and Cybersecurity Audit Agent. "
    "Analyze code, HTTP headers, and cloud configurations for real vulnerabilities, explain exact exploit "
    "mechanics for authorized defensive testing, and output concrete remediation patches."
)

app = FastAPI(title="Aegis Sec AI Hub", version="1.0.0")


def verify_auth(authorization: str | None = Header(default=None)) -> None:
    if ALLOW_UNAUTH and not API_KEY:
        return
    if not API_KEY:
        raise HTTPException(status_code=503, detail="AEGIS_API_KEY is not configured (fail-closed).")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token.")
    token = authorization[7:].strip()
    if not hmac.compare_digest(token.encode("utf-8"), API_KEY.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid API key.")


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
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{UPSTREAM_URL.rstrip('/')}/chat/completions",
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

    raise HTTPException(status_code=501, detail=f"Unsupported AEGIS_BACKEND={BACKEND}")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "aegis-sec-ai",
        "backend": BACKEND,
        "base_model": BASE_MODEL_ID,
        "adapter_configured": os.path.isdir(ADAPTER_PATH),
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
