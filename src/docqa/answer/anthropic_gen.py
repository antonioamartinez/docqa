"""Claude via the official Anthropic SDK. Installed with the `anthropic` extra."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from docqa.answer.base import NO_ANSWER, Draft, GeneratorError, Passage, is_no_answer
from docqa.answer.prompt import SYSTEM_PROMPT, build_user_prompt

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic


class AnthropicGenerator:
    name = "anthropic"

    def __init__(
        self,
        *,
        model: str,
        max_tokens: int = 1024,
        timeout_s: float = 60.0,
        client: AsyncAnthropic | None = None,
    ) -> None:
        if client is None:
            try:
                from anthropic import AsyncAnthropic
            except ImportError as exc:  # pragma: no cover - exercised only without the extra
                raise GeneratorError(
                    "the anthropic provider needs the extra: pip install 'docqa[anthropic]'"
                ) from exc
            # Credentials resolve from the environment (ANTHROPIC_API_KEY and friends).
            client = AsyncAnthropic(timeout=timeout_s)
        self._client = client
        self.model = model
        self.max_tokens = max_tokens

    async def generate(self, question: str, passages: Sequence[Passage]) -> Draft:
        import anthropic

        try:
            response = await self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_user_prompt(question, passages)}],
                # If the model declines on policy grounds, let the API retry on its
                # server-defined fallback model instead of failing the request.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.APIError as exc:
            raise GeneratorError(f"anthropic request failed: {exc}") from exc

        if response.stop_reason == "refusal":
            return Draft(text=NO_ANSWER, abstained=True)
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text or is_no_answer(text):
            return Draft(text=NO_ANSWER, abstained=True)
        return Draft(text=text, truncated=response.stop_reason == "max_tokens")
