from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass(slots=True)
class ConfidenceBreakdown:
    score: int
    retrieval_signal: float
    support_signal: float
    verification_signal: float
    label: str


class ConfidenceScorer:
    """Combines retriever scores, supporting chunks, and verifier output."""

    def score(self, query: str, answer: str, documents: list[Document], verification: dict) -> ConfidenceBreakdown:
        retrieval_signal = self._retrieval_signal(documents)
        support_signal = self._support_signal(answer, documents)
        verification_signal = self._verification_signal(verification)
        score = round((retrieval_signal * 0.35 + support_signal * 0.25 + verification_signal * 0.40) * 100)
        score = max(0, min(100, score))
        return ConfidenceBreakdown(
            score=score,
            retrieval_signal=round(retrieval_signal, 3),
            support_signal=round(support_signal, 3),
            verification_signal=round(verification_signal, 3),
            label=self._label(score),
        )

    @staticmethod
    def _retrieval_signal(documents: list[Document]) -> float:
        scores = [float(doc.metadata.get("retrieval_score", 0.0) or 0.0) for doc in documents]
        if not scores:
            return 0.0
        return min(sum(scores[:4]) / min(len(scores), 4), 1.0)

    @staticmethod
    def _support_signal(answer: str, documents: list[Document]) -> float:
        answer_terms = {term for term in re.findall(r"[a-zA-Z0-9]+", answer.lower()) if len(term) > 3}
        if not answer_terms:
            return 0.0
        supporting_chunks = 0
        for doc in documents:
            doc_terms = set(re.findall(r"[a-zA-Z0-9]+", doc.page_content.lower()))
            if len(answer_terms & doc_terms) / max(len(answer_terms), 1) >= 0.12:
                supporting_chunks += 1
        return min(supporting_chunks / 3, 1.0)

    @staticmethod
    def _verification_signal(verification: dict) -> float:
        if verification.get("is_supported") is True:
            return 1.0
        if verification.get("is_supported") is False:
            return 0.15
        return 0.5

    @staticmethod
    def _label(score: int) -> str:
        if score >= 80:
            return "High"
        if score >= 55:
            return "Medium"
        return "Low"
