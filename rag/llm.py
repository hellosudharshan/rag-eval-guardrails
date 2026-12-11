"""LLM providers behind one tiny interface: generate(system, prompt, json_mode) -> LLMResult.

ollama     local model (default, free)
mock       deterministic fake for tests and CI (no network)
anthropic  optional hosted model, needs ANTHROPIC_API_KEY in .env
openai     optional hosted model, needs OPENAI_API_KEY in .env
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import requests

from rag.config import get_config

JUDGE_MARKER = "You are a strict evaluator"


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class OllamaLLM:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def generate(self, system: str, prompt: str, json_mode: bool = False) -> LLMResult:
        body = {
            "model": self.cfg["model"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": self.cfg["temperature"],
                "num_predict": self.cfg["max_tokens"],
                "num_ctx": self.cfg["num_ctx"],
            },
        }
        if json_mode:
            body["format"] = "json"
        resp = requests.post(f"{self.cfg['base_url']}/api/chat", json=body, timeout=self.cfg["timeout_s"])
        resp.raise_for_status()
        data = resp.json()
        return LLMResult(
            text=data["message"]["content"].strip(),
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
        )


class MockLLM:
    """Answers with the first sentence of source [1] and cites it. Judge prompts get fixed scores."""

    def generate(self, system: str, prompt: str, json_mode: bool = False) -> LLMResult:
        if JUDGE_MARKER in system:
            return LLMResult(text='{"claims": 1, "supported": 1, "score": 5}')
        match = re.search(r"^\[1\][^\n]*\n(.+?)(?:\n\n|\Z)", prompt, flags=re.M | re.S)
        if not match:
            from rag.answer import IDK

            text = IDK
        else:
            first = re.split(r"(?<=[.!?])\s+", match.group(1).strip())[0][:300]
            text = f"{first.rstrip('.')}. [1]"
        if json_mode:
            text = json.dumps({"answer": text, "citations": [1] if "[1]" in text else []})
        return LLMResult(text=text, prompt_tokens=len(prompt.split()), completion_tokens=len(text.split()))


class AnthropicLLM:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.key = os.environ.get("ANTHROPIC_API_KEY", "")
        self.model = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5")
        if not self.key:
            raise RuntimeError("LLM_PROVIDER=anthropic needs ANTHROPIC_API_KEY in .env")

    def generate(self, system: str, prompt: str, json_mode: bool = False) -> LLMResult:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.key, "anthropic-version": "2023-06-01"},
            json={
                "model": self.model,
                "max_tokens": self.cfg["max_tokens"],
                "temperature": self.cfg["temperature"],
                "system": system + ("\nReply with JSON only." if json_mode else ""),
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=self.cfg["timeout_s"],
        )
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage", {})
        text = "".join(block.get("text", "") for block in data.get("content", []))
        return LLMResult(text.strip(), usage.get("input_tokens", 0), usage.get("output_tokens", 0))


class OpenAILLM:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.key = os.environ.get("OPENAI_API_KEY", "")
        self.model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        if not self.key:
            raise RuntimeError("LLM_PROVIDER=openai needs OPENAI_API_KEY in .env")

    def generate(self, system: str, prompt: str, json_mode: bool = False) -> LLMResult:
        body = {
            "model": self.model,
            "temperature": self.cfg["temperature"],
            "max_tokens": self.cfg["max_tokens"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json=body,
            timeout=self.cfg["timeout_s"],
        )
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage", {})
        text = data["choices"][0]["message"]["content"]
        return LLMResult(text.strip(), usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))


def get_llm(provider: str | None = None):
    cfg = get_config()["llm"]
    provider = provider or cfg["provider"]
    if provider == "ollama":
        return OllamaLLM(cfg)
    if provider == "mock":
        return MockLLM()
    if provider == "anthropic":
        return AnthropicLLM(cfg)
    if provider == "openai":
        return OpenAILLM(cfg)
    raise ValueError(f"unknown LLM_PROVIDER {provider}")
