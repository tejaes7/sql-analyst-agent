"""Provider-agnostic LLM client with token, latency, and cost telemetry."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx
from dotenv import load_dotenv
from groq import Groq

# Load .env locally if present, and optionally fall back to sibling Rag scratch .env for dev
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if (_PROJECT_ROOT / ".env").exists():
    load_dotenv(_PROJECT_ROOT / ".env")
elif (_PROJECT_ROOT.parent / "Rag scratch" / ".env").exists():
    load_dotenv(_PROJECT_ROOT.parent / "Rag scratch" / ".env")

# Reference pricing in USD per 1M tokens (input, output) for cost telemetry
PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.075, 0.30),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "qwen/qwen3.8-27b": (0.20, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.075, 0.30),
    "mock": (0.0, 0.0),
}


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float
    model: str


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, user: str, json_mode: bool = False) -> LLMResponse: ...


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = PRICING_PER_1M.get(model, (0.15, 0.60))
    return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000, 6)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from model output, handling code fences or think blocks."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class GroqLLMClient:
    """Thin Groq chat completions wrapper with retry-on-429 and telemetry."""

    def __init__(self, model: str = "openai/gpt-oss-20b", api_key: str | None = None):
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set.")
        self.client = Groq(api_key=key)
        self.model = model

    def complete(self, system: str, user: str, json_mode: bool = False) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
            "max_tokens": 4096,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(3):
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                usage = resp.usage
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "completion_tokens", 0) or 0)
                content = resp.choices[0].message.content or ""
                return LLMResponse(
                    text=content,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_ms=latency_ms,
                    cost_usd=estimate_cost(self.model, pt, ct),
                    model=self.model,
                )
            except Exception as exc:
                last_err = exc
                if "json_validate_failed" in str(exc) or "response_format" in str(exc):
                    # Reasoning models can hit Groq's strict json_object validation;
                    # drop response_format and let extract_json_object() parse the output.
                    kwargs.pop("response_format", None)
                else:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Groq request failed after retries: {last_err}") from last_err


class GeminiLLMClient:
    """Direct REST client for Google Gemini models (no extra SDK dependency)."""

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None):
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        self.api_key = key
        self.model = model

    def complete(self, system: str, user: str, json_mode: bool = False) -> LLMResponse:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        gen_cfg: dict[str, Any] = {"temperature": 0.0}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_cfg,
        }
        last_err: Exception | None = None
        for attempt in range(3):
            t0 = time.perf_counter()
            try:
                r = httpx.post(url, params={"key": self.api_key}, json=payload, timeout=45.0)
                r.raise_for_status()
                data = r.json()
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                parts = data["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts)
                meta = data.get("usageMetadata", {})
                pt = int(meta.get("promptTokenCount", 0) or 0)
                ct = int(meta.get("candidatesTokenCount", 0) or 0)
                return LLMResponse(
                    text=text,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_ms=latency_ms,
                    cost_usd=estimate_cost(self.model, pt, ct),
                    model=self.model,
                )
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Gemini request failed after retries: {last_err}") from last_err


class ScriptedMockLLMClient:
    """Deterministic scripted LLM backend for fast, zero-cost unit tests."""

    def __init__(self, replies: list[str] | None = None, model: str = "mock"):
        self.replies = list(replies or [])
        self.calls: list[tuple[str, str]] = []
        self.model = model

    def complete(self, system: str, user: str, json_mode: bool = False) -> LLMResponse:
        self.calls.append((system, user))
        text = self.replies.pop(0) if self.replies else '{"answer": "No scripted reply left."}'
        return LLMResponse(
            text=text,
            prompt_tokens=max(1, len(system + user) // 4),
            completion_tokens=max(1, len(text) // 4),
            latency_ms=1.0,
            cost_usd=0.0,
            model=self.model,
        )


def build_llm_client(provider: str = "groq", model: str | None = None) -> LLMClient:
    """Factory returning the configured LLM provider."""
    p = provider.lower()
    if p == "groq":
        return GroqLLMClient(model=model or "openai/gpt-oss-20b")
    if p == "gemini":
        return GeminiLLMClient(model=model or "gemini-2.5-flash")
    raise ValueError(f"Unknown LLM provider: {provider}")
