from __future__ import annotations

import json
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate


class AnswerVerifier:
    """Verifies whether an answer is grounded in retrieved transcript context."""

    def __init__(self, llm: Any):
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a strict transcript-grounding verifier. Return only valid JSON with keys "
                    "is_supported (boolean), unsupported_claims (array of strings), and rationale (string). "
                    "Mark unsupported claims when the answer says something not present in the transcript context.",
                ),
                (
                    "human",
                    "Question:\n{question}\n\nAnswer:\n{answer}\n\nTranscript context:\n{context}",
                ),
            ]
        )

    def verify(self, question: str, answer: str, documents: list[Document]) -> dict:
        context = "\n\n".join(
            f"[{idx}] {doc.page_content}" for idx, doc in enumerate(documents, start=1)
        )
        try:
            message = (self.prompt | self.llm).invoke(
                {"question": question, "answer": answer, "context": context}
            )
            content = getattr(message, "content", str(message))
            return self._parse_json(content)
        except Exception as exc:
            return {
                "is_supported": None,
                "unsupported_claims": [],
                "rationale": f"Verification unavailable: {exc}",
            }

    @staticmethod
    def _parse_json(content: str) -> dict:
        try:
            start = content.find("{")
            end = content.rfind("}") + 1
            payload = content[start:end] if start >= 0 and end > start else content
            parsed = json.loads(payload)
            return {
                "is_supported": parsed.get("is_supported"),
                "unsupported_claims": parsed.get("unsupported_claims") or [],
                "rationale": parsed.get("rationale", ""),
            }
        except Exception:
            return {
                "is_supported": None,
                "unsupported_claims": [],
                "rationale": content[:500],
            }
