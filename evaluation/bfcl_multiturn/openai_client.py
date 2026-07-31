"""Small OpenAI-compatible chat completion client."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import requests


_THREAD_LOCAL = threading.local()


def get_request_session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "request_session", None)
    if session is None:
        session = requests.Session()
        session.trust_env = False
        _THREAD_LOCAL.request_session = session
    return session


@dataclass
class OpenAIChatClient:
    base_url: str
    model: str | None = None
    timeout: int = 120

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url = f"{self.base_url}/v1"
        if self.model is None:
            self.model = self.get_model_name()

    @classmethod
    def from_port(cls, port: int, model: str | None = None, timeout: int = 120) -> "OpenAIChatClient":
        return cls(base_url=f"http://127.0.0.1:{port}/v1", model=model, timeout=timeout)

    def get_model_name(self) -> str:
        resp = get_request_session().get(f"{self.base_url}/models", timeout=10)
        resp.raise_for_status()
        models = resp.json()["data"]
        if not models:
            raise RuntimeError(f"No models returned by {self.base_url}/models")
        return str(models[0]["id"])

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": False,
        }
        resp = get_request_session().post(
            f"{self.base_url}/chat/completions",
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        result = resp.json()
        return result["choices"][0]["message"].get("content", "") or ""
