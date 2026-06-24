from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from langchain_core.documents import Document


@dataclass(slots=True)
class RankedDocument:
    """Document with retrieval and reranking metadata."""

    document: Document
    score: float
    rank: int


class CrossEncoderReranker:
    """Optional cross-encoder reranker with a deterministic lexical fallback."""

    def __init__(self, model_name: str, enabled: bool = True):
        self.model_name = model_name
        self.enabled = enabled
        self._model = None
        self._load_error: str | None = None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _get_model(self):
        if not self.enabled:
            return None
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        except Exception as exc:
            self._load_error = str(exc)
            self._model = None
        return self._model

    def rerank(self, query: str, documents: Iterable[Document], top_k: int) -> list[RankedDocument]:
        docs = list(documents)
        if not docs:
            return []

        model = self._get_model()
        if model is not None:
            pairs = [(query, doc.page_content) for doc in docs]
            scores = [float(score) for score in model.predict(pairs)]
        else:
            scores = [self._lexical_overlap_score(query, doc.page_content) for doc in docs]

        ranked = sorted(
            (RankedDocument(document=doc, score=score, rank=idx + 1) for idx, (doc, score) in enumerate(zip(docs, scores))),
            key=lambda item: item.score,
            reverse=True,
        )

        for rank, item in enumerate(ranked, start=1):
            item.document.metadata["rerank_score"] = round(item.score, 4)
            item.document.metadata["rerank_rank"] = rank
        return ranked[:top_k]

    @staticmethod
    def _lexical_overlap_score(query: str, text: str) -> float:
        query_terms = {term for term in query.lower().split() if len(term) > 2}
        if not query_terms:
            return 0.0
        text_terms = set(text.lower().split())
        return len(query_terms & text_terms) / len(query_terms)
