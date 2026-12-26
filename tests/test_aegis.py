#!/usr/bin/env python3
"""Automated pre-flight & API tests for Aegis Sec AI."""

import os
import sys
from pathlib import Path

os.environ["AEGIS_BACKEND"] = "dry_run"
os.environ["AEGIS_API_KEY"] = "test-aegis-secret-key-123456"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402
from data.validate_dataset import validate_jsonl  # noqa: E402
from server.app import app  # noqa: E402


def run_tests() -> None:
    count, _ = validate_jsonl(Path("data/cyber_audit_train.jsonl"))
    assert count >= 10, f"Expected >= 10 training examples, got {count}"

    client = TestClient(app)

    # 1. Health endpoint (public)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["base_model"] == "huihui-ai/Huihui-Qwen3.5-9B-abliterated"

    # 2. Auth fail-closed check
    r_unauth = client.post("/v1/agents/audit", json={"target_project": "citepulse", "content": "test"})
    assert r_unauth.status_code == 401

    headers = {"Authorization": "Bearer test-aegis-secret-key-123456"}

    # 3. Audit endpoint
    r_audit = client.post(
        "/v1/agents/audit",
        headers=headers,
        json={"target_project": "citepulse", "artifact_type": "code", "content": "fetch(url)"},
    )
    assert r_audit.status_code == 200
    assert "Huihui-Qwen3.5-9B-abliterated" in r_audit.json()["analysis"]

    # 4. OpenAI-compatible chat completions endpoint
    r_chat = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"messages": [{"role": "user", "content": "Check CSP header"}]},
    )
    assert r_chat.status_code == 200
    assert len(r_chat.json()["choices"]) == 1

    print(f"ALL TESTS PASSED ({count} dataset rows, 4 API assertions).")


if __name__ == "__main__":
    run_tests()
