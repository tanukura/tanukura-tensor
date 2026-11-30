"""Minimal OpenAI-compatible chat client (httpx) used by the compiler and bridge.

Kept tiny on purpose: one POST, return text + finish_reason. Reasoning models
(the GB10 node runs with --thinking) may put a <think>...</think> block in
`content` or a separate `reasoning_content`; only the answer is returned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

_THINK = re.compile(r"<think>.*?</think>", re.S)


@dataclass
class Completion:
    content: str
    finish_reason: str | None
    usage: dict


def strip_reasoning(text: str) -> str:
    text = _THINK.sub("", text or "")
    if "</think>" in text:  # opening tag consumed by the template
        text = text.split("</think>", 1)[1]
    return text.strip()


class ChatClient:
    def __init__(self, base_url: str, *, timeout: float = 600.0, transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport)

    async def chat(self, model: str, messages: list[dict], **params) -> Completion:
        r = await self._client.post(f"{self.base_url}/chat/completions",
                                    json={"model": model, "messages": messages, **params})
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]
        return Completion(strip_reasoning(choice["message"].get("content") or ""), choice.get("finish_reason"),
                          data.get("usage") or {})

    async def aclose(self) -> None:
        await self._client.aclose()
