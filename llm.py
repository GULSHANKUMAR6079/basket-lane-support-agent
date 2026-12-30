"""A tiny client for any OpenAI-compatible chat endpoint, with tool calling. Standard library only.

Set these environment variables (no .env file required):
    LLM_BASE_URL  e.g. https://generativelanguage.googleapis.com/v1beta/openai/  (Google AI Studio Gemini)
                  or https://<your-resource>.openai.azure.com/openai/v1  (Azure OpenAI)
                  or http://localhost:11434/v1  (explicit local Ollama)
    LLM_MODEL     e.g. gemini-3.5-flash-lite, your Azure deployment name, or qwen2.5:7b
    LLM_API_KEY   your provider API key (optional only for explicit localhost endpoints)
    LLM_EXTRA     optional JSON added to every request, for a model's own settings,
                  e.g. {"reasoning_effort": "none"} (some GPT models need it for tool calls)

We run your agent with our own model settings, so don't hard-code yours.

    from llm import chat
    msg = chat([{"role": "user", "content": "hi"}], tools=TOOL_SCHEMAS)
    msg["content"], msg.get("tool_calls")   # tool_calls[i]["function"]["name"] / ["arguments"] (a JSON string)
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request


class LLMConfigError(ValueError):
    """Raised when no explicit LLM provider configuration is supplied in the environment."""


def _is_gemini_endpoint(base_url: str) -> bool:
    host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    return host == "generativelanguage.googleapis.com" or host.endswith(".googleapis.com")


def _is_local_endpoint(base_url: str) -> bool:
    host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1")


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    """POST the chat and return the reply. Newer models (e.g. GPT-5-class on Azure) refuse `temperature` 0 and
    `max_tokens`: when the model says so, ask once more without them."""
    for attempt in range(2):
        req = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace") if e.code == 400 else ""
            if attempt or not any(k in detail for k in ("temperature", "max_tokens")):
                raise
            body = {k: v for k, v in body.items() if k not in ("temperature", "max_tokens")}
    raise AssertionError("unreachable")


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0, timeout: int = 120) -> dict:
    """Send the chat and return the assistant's message: {"role": "assistant", "content": ..., "tool_calls": [...]}."""
    base = (os.environ.get("LLM_BASE_URL") or "").strip().rstrip("/")
    model = (os.environ.get("LLM_MODEL") or "").strip()
    key = (os.environ.get("LLM_API_KEY") or "").strip()

    if not base or not model:
        raise LLMConfigError("LLM provider is not configured: set LLM_BASE_URL and LLM_MODEL.")
    if not key:
        if _is_local_endpoint(base):
            key = "ollama"
        else:
            raise LLMConfigError("LLM API key is not configured: set LLM_API_KEY.")

    body: dict = {"model": model, "messages": messages, "temperature": temperature}
    if tools:
        body["tools"] = tools
    body.update(json.loads(os.environ.get("LLM_EXTRA") or "{}"))

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    if not _is_gemini_endpoint(base):
        headers["api-key"] = key

    return _post(f"{base}/chat/completions", body, headers, timeout)["choices"][0]["message"]


if __name__ == "__main__":
    print(chat([{"role": "user", "content": "Say hello in five words."}]).get("content"))
