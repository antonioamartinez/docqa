from __future__ import annotations

from collections.abc import Sequence

from docqa.answer.base import NO_ANSWER, Passage

SYSTEM_PROMPT = f"""You answer questions using only the numbered passages you are given.

Rules:
- Use only facts stated in the passages. Do not add outside knowledge.
- After each sentence, cite the passage it came from with its number in square brackets,
  for example [2]. Cite only numbers that appear in the passages.
- If the passages do not contain the answer, reply with exactly: {NO_ANSWER}
- Keep the answer to three sentences or fewer."""


def build_user_prompt(question: str, passages: Sequence[Passage]) -> str:
    blocks = [f"[{p.number}] {p.chunk.title} > {p.chunk.section}\n{p.chunk.text}" for p in passages]
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
