"""A local model served by Ollama, for fully offline LLM answers. Uses its /api/chat route."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from docqa.answer.base import NO_ANSWER, Draft, GeneratorError, Passage, is_no_answer
from docqa.answer.prompt import SYSTEM_PROMPT, build_user_prompt


class OllamaGenerator:
    name = "ollama"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def generate(self, question: str, passages: Sequence[Passage]) -> Draft:
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, passages)},
            ],
        }
        try:
            response = await self._client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
            text = str(data["message"]["content"]).strip()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise GeneratorError(f"ollama request failed: {exc}") from exc
        if not text or is_no_answer(text):
            return Draft(text=NO_ANSWER, abstained=True)
        return Draft(text=text, truncated=data.get("done_reason") == "length")

    async def aclose(self) -> None:
        await self._client.aclose()
