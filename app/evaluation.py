from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from langchain_core.documents import Document


@dataclass(slots=True)
class RAGEvaluation:
    context_precision: float
    context_recall: float
    answer_relevancy: float
    faithfulness: float
    hallucination_score: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


class RAGEvaluator:
    """Fast RAG metrics suitable for an online Streamlit dashboard."""

    def evaluate(self, query: str, answer: str, documents: list[Document], verification: dict) -> RAGEvaluation:
        query_terms = self._keywords(query)
        answer_terms = self._keywords(answer)
        context_terms_by_doc = [self._keywords(doc.page_content) for doc in documents]
        context_terms = set().union(*context_terms_by_doc) if context_terms_by_doc else set()

        relevant_docs = [
            terms for terms in context_terms_by_doc
            if query_terms and len(query_terms & terms) / max(len(query_terms), 1) >= 0.15
        ]
        context_precision = len(relevant_docs) / max(len(documents), 1)
        context_recall = len(query_terms & context_terms) / max(len(query_terms), 1) if query_terms else 0.0
        answer_relevancy = len(query_terms & answer_terms) / max(len(query_terms), 1) if query_terms else 0.0

        unsupported_claims = verification.get("unsupported_claims") or []
        if verification.get("is_supported") is True:
            faithfulness = 1.0
        elif answer_terms:
            faithfulness = max(0.0, 1.0 - (len(unsupported_claims) / max(len(self._sentences(answer)), 1)))
        else:
            faithfulness = 0.0

        hallucination_score = 1.0 - faithfulness
        return RAGEvaluation(
            context_precision=round(context_precision, 3),
            context_recall=round(context_recall, 3),
            answer_relevancy=round(answer_relevancy, 3),
            faithfulness=round(faithfulness, 3),
            hallucination_score=round(hallucination_score, 3),
        )

    @staticmethod
    def _keywords(text: str) -> set[str]:
        stopwords = {
            "about", "after", "again", "also", "answer", "because", "before", "being", "does",
            "from", "have", "into", "just", "like", "main", "more", "that", "their", "there",
            "this", "video", "what", "when", "where", "which", "with", "would", "your",
        }
        return {term for term in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(term) > 2 and term not in stopwords}

    @staticmethod
    def _sentences(text: str) -> list[str]:
        return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]
