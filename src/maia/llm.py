from __future__ import annotations

import hashlib
import json
import os
import time
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Protocol

from .local_npu import LocalNPUChatClient


Message = Dict[str, str]
DEFAULT_VLLM_BASE_URL = "http://127.0.0.1:8006/v1"
DEFAULT_VLLM_MODEL = "qwen3-8b"


class ChatClient(Protocol):
    def chat(self, messages: List[Message], *, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        ...


@dataclass
class OpenAICompatibleClient:
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    timeout: float = 60.0
    max_retries: int = 3

    def __post_init__(self) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install openai to use OpenAICompatibleClient: pip install openai") from exc
        self.api_key = self.api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = self.base_url or os.environ.get("OPENAI_BASE_URL")
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)

    def chat(self, messages: List[Message], *, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:  # pragma: no cover - depends on network provider
                last_exc = exc
                time.sleep(min(2**attempt, 10))
        raise RuntimeError(f"LLM request failed after {self.max_retries} retries: {last_exc}")


@dataclass
class RequestsOpenAICompatibleClient:
    """OpenAI-compatible client using requests.

    This is useful for local model servers where the Python openai package is not
    installed and where localhost traffic must bypass proxy environment vars.
    Multiple comma-separated base URLs are used in round-robin order.
    """

    model: str
    base_url: str
    api_key: Optional[str] = None
    timeout: float = 300.0
    max_retries: int = 3
    trust_env: bool = False

    def __post_init__(self) -> None:
        import requests

        urls = [url.strip().rstrip("/") for url in self.base_url.split(",") if url.strip()]
        if not urls:
            raise ValueError("At least one base_url is required")
        self.base_urls = urls
        self.api_key = self.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        self._session = requests.Session()
        self._session.trust_env = self.trust_env
        self._lock = threading.Lock()
        self._next = 0

    @staticmethod
    def _chat_url(base_url: str) -> str:
        if base_url.endswith("/v1"):
            return f"{base_url}/chat/completions"
        if base_url.endswith("/v1/chat/completions"):
            return base_url
        return f"{base_url}/v1/chat/completions"

    def _pick_base_url(self) -> str:
        with self._lock:
            base_url = self.base_urls[self._next % len(self.base_urls)]
            self._next += 1
        return base_url

    def chat(self, messages: List[Message], *, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            base_url = self._pick_base_url()
            try:
                resp = self._session.post(
                    self._chat_url(base_url),
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    },
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                payload = resp.json()
                return payload["choices"][0]["message"]["content"] or ""
            except Exception as exc:  # pragma: no cover - depends on server
                last_exc = exc
                time.sleep(min(2**attempt, 10))
        raise RuntimeError(f"Local OpenAI-compatible request failed after {self.max_retries} retries: {last_exc}")


@dataclass
class CachedChatClient:
    inner: ChatClient
    cache_path: str | Path

    def __post_init__(self) -> None:
        self.cache_path = Path(self.cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()
        if self.cache_path.exists():
            with self.cache_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    self._cache[row["key"]] = row["value"]

    @staticmethod
    def _key(messages: Iterable[Message], temperature: float, max_tokens: int) -> str:
        payload = json.dumps(
            {"messages": list(messages), "temperature": temperature, "max_tokens": max_tokens},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def chat(self, messages: List[Message], *, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        key = self._key(messages, temperature, max_tokens)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        value = self.inner.chat(messages, temperature=temperature, max_tokens=max_tokens)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            self._cache[key] = value
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")
        return value


class HeuristicChatClient:
    """Small deterministic client for smoke tests and dry runs."""

    def chat(self, messages: List[Message], *, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        prompt = messages[-1]["content"] if messages else ""
        lower = prompt.lower()
        if "return strict json: a list of objects" in lower:
            input_text = prompt.split("Input:", 1)[-1].strip()
            return json.dumps(
                [
                    {"text": input_text, "transformation": "original"},
                    {"text": f"Problem statement:\n{input_text}\nQuestion: determine the requested answer.", "transformation": "structured"},
                    {"text": f"Given the following information, solve the task: {input_text}", "transformation": "plain"},
                ],
                ensure_ascii=False,
            )
        if "return strict json: a list of strings" in lower:
            input_text = prompt.split("Input:", 1)[-1].strip()
            return json.dumps([input_text, f"Please solve this equivalent task: {input_text}"], ensure_ascii=False)
        if "return strict json with keys" in lower and "faithful" in lower:
            return json.dumps({"faithful": True, "score": 0.85, "reason": "heuristic"})
        if "return strict json with keys \"index\"" in lower:
            return json.dumps({"index": 0, "reason": "heuristic"})
        if "rewrite the following" in lower:
            input_text = prompt.split("Input:", 1)[-1].strip()
            return f"Problem statement:\n{input_text}\nQuestion: determine the requested answer."
        if "return the final answer" in lower:
            return "Final: 0"
        return prompt[:max_tokens]


def build_client(
    provider: str,
    model: str | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    cache_path: str | Path | None = None,
) -> ChatClient:
    provider = provider.lower()
    if provider in {"heuristic", "mock", "dry-run"}:
        client: ChatClient = HeuristicChatClient()
    elif provider in {"vllm", "vllm-local"}:
        model = model or os.environ.get("VLLM_MODEL") or DEFAULT_VLLM_MODEL
        base_url = base_url or os.environ.get("VLLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_VLLM_BASE_URL
        client = RequestsOpenAICompatibleClient(model=model, api_key=api_key, base_url=base_url, trust_env=False)
    elif provider in {"npu-direct", "local-npu", "qwen35-npu"}:
        model_path = model or os.environ.get("LOCAL_MODEL_PATH") or "models/local-model"
        npu = int(os.environ.get("LOCAL_NPU", "4"))
        client = LocalNPUChatClient(model_path=model_path, npu=npu)
    elif provider in {"local", "local-openai", "requests-openai"}:
        if not model:
            raise ValueError("model is required for local OpenAI-compatible provider")
        base_url = base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_VLLM_BASE_URL
        client = RequestsOpenAICompatibleClient(model=model, api_key=api_key, base_url=base_url, trust_env=False)
    elif provider in {"openai", "openai-compatible", "compatible"}:
        if not model:
            raise ValueError("model is required for OpenAI-compatible provider")
        try:
            client = OpenAICompatibleClient(model=model, api_key=api_key, base_url=base_url)
        except RuntimeError:
            base_url = base_url or os.environ.get("OPENAI_BASE_URL")
            if not base_url:
                raise
            client = RequestsOpenAICompatibleClient(model=model, api_key=api_key, base_url=base_url)
    else:
        raise ValueError(f"Unknown provider: {provider}")
    if cache_path:
        client = CachedChatClient(client, cache_path=cache_path)
    return client
