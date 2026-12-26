"""Lightweight Python client for Aegis Sec AI Hub."""

import os
import httpx


class AegisClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = (base_url or os.getenv("AEGIS_HUB_URL", "http://127.0.0.1:8090")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("AEGIS_API_KEY", "")
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def audit(self, target_project: str, content: str, artifact_type: str = "code") -> dict:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/v1/agents/audit",
                headers=self._headers(),
                json={
                    "target_project": target_project,
                    "artifact_type": artifact_type,
                    "content": content,
                },
            )
            resp.raise_for_status()
            return resp.json()

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2, max_tokens: int = 1024) -> dict:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/v1/chat/completions",
                headers=self._headers(),
                json={
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            return resp.json()
