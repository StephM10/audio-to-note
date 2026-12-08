"""Universal OpenAI-compatible /v1/chat/completions LLM client (vLLM, llama-server, Ollama, OpenAI, etc.)."""

from __future__ import annotations

import json
import time
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

from ..discovery import detect_wsl_windows_host
from . import LLMProvider, LLMResponse, TokenCallback


def normalize_openai_base_url(raw_url: str) -> str:
    """Normalize shorthand URLs like ``127.0.0.1:8080`` into ``http://127.0.0.1:8080/v1``."""
    url = raw_url.strip()
    if not url:
        return ""
    if "://" not in url:
        url = f"http://{url}"
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    if not path:
        path = "/v1"
    return urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))


def _candidate_base_urls(raw_url: str) -> list[str]:
    primary = normalize_openai_base_url(raw_url)
    if not primary:
        return []
    candidates = [primary]
    parsed = urlparse(primary)
    if parsed.hostname in ("127.0.0.1", "localhost"):
        wsl = detect_wsl_windows_host()
        win_ip = wsl.get("host_ip") if wsl.get("is_wsl") else ""
        if win_ip and win_ip != parsed.hostname:
            netloc = f"{win_ip}:{parsed.port}" if parsed.port else win_ip
            fallback = urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))
            if fallback not in candidates:
                candidates.append(fallback)
    return candidates


class OpenAICompatLLMProvider(LLMProvider):
    id = "openai_compat"
    label = "OpenAI-Compatible LLM"

    def _headers(self, api_key: str) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _effective_opts(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        return {**self.provider_config, **(options or {})}

    def _list_models_with_url(self, options: dict[str, Any] | None = None) -> tuple[list[str], str]:
        opts = self._effective_opts(options)
        raw_url = str(opts.get("base_url", "http://127.0.0.1:11434/v1"))
        candidates = _candidate_base_urls(raw_url)
        if not candidates:
            raise ValueError("LLM Base URL is empty.")
        api_key = str(opts.get("api_key", "")).strip()
        client_timeout = httpx.Timeout(connect=2.5, read=10.0, write=5.0, pool=2.5)

        last_exc: Exception | None = None
        for base_url in candidates:
            try:
                with httpx.Client(timeout=client_timeout) as client:
                    resp = client.get(f"{base_url}/models", headers=self._headers(api_key))
                    resp.raise_for_status()
                    payload = resp.json()
                models = [
                    str(item["id"])
                    for item in payload.get("data", [])
                    if isinstance(item, dict) and item.get("id")
                ]
                return sorted(models), base_url
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_exc = exc
                continue
        assert last_exc is not None
        raise last_exc

    def list_models(self, options: dict[str, Any] | None = None) -> list[str]:
        models, _ = self._list_models_with_url(options=options)
        return models

    def test_connection(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            models, used_url = self._list_models_with_url(options=options)
            return {
                "ok": True,
                "models": models,
                "base_url": used_url,
                "detail": f"Connected to {used_url} ({len(models)} models)" if models else f"Connected to {used_url}",
            }
        except httpx.HTTPStatusError as exc:
            return {"ok": False, "models": [], "detail": f"HTTP {exc.response.status_code}: {exc.response.text[:300]}"}
        except Exception as exc:
            return {"ok": False, "models": [], "detail": str(exc)}

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        on_token: TokenCallback | None = None,
        options: dict[str, Any] | None = None,
    ) -> LLMResponse:
        opts = self._effective_opts(options)
        raw_url = str(opts.get("base_url", "http://127.0.0.1:11434/v1"))
        candidates = _candidate_base_urls(raw_url)
        if not candidates:
            raise ValueError("LLM Base URL is empty.")
        api_key = str(opts.get("api_key", "")).strip()
        timeout = float(opts.get("timeout_seconds", 300))
        model_name = (model or str(self.llm_config.get("model", "")) or str(opts.get("model", ""))).strip()
        if not model_name:
            raise ValueError("LLM model name is empty. Set llm.model in config or select a model in the UI.")

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        use_stream = on_token is not None
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": use_stream,
        }

        started = time.monotonic()
        headers = self._headers(api_key)
        client_timeout = httpx.Timeout(connect=3.0, read=timeout, write=30.0, pool=5.0)
        last_exc: Exception | None = None

        for base_url in candidates:
            url = f"{base_url}/chat/completions"
            try:
                if not use_stream:
                    with httpx.Client(timeout=client_timeout) as client:
                        resp = client.post(url, headers=headers, json=payload)
                        resp.raise_for_status()
                        data = resp.json()
                    choice = (data.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    text = str(message.get("content") or "").strip()
                    if not text and message.get("reasoning_content"):
                        raise RuntimeError(
                            f"Model '{model_name}' exhausted max_tokens ({max_tokens}) inside reasoning_content "
                            "before emitting final content. Increase llm.max_tokens (e.g. 8192) or disable thinking mode on the server."
                        )
                    usage = data.get("usage") or {}
                    return LLMResponse(
                        text=text,
                        model=str(data.get("model") or model_name),
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                        latency_seconds=time.monotonic() - started,
                    )

                chunks: list[str] = []
                with httpx.Client(timeout=client_timeout) as client:
                    with client.stream("POST", url, headers=headers, json=payload) as resp:
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            raw_data = line[5:].strip()
                            if raw_data == "[DONE]":
                                break
                            try:
                                event = json.loads(raw_data)
                            except json.JSONDecodeError:
                                continue
                            delta = ((event.get("choices") or [{}])[0]).get("delta") or {}
                            token = delta.get("content")
                            if token:
                                chunks.append(token)
                                on_token(token)

                return LLMResponse(
                    text="".join(chunks).strip(),
                    model=model_name,
                    latency_seconds=time.monotonic() - started,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_exc = exc
                continue

        assert last_exc is not None
        raise last_exc
