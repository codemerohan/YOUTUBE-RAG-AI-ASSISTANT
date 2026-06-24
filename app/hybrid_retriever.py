from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.reranker import CrossEncoderReranker
from config.config import Config


@dataclass(slots=True)
class RetrievalResult:
    documents: list[Document]
    query_variants: list[str]
    retrieval_latency_ms: float


class SimpleBM25:
    """Small BM25 implementation to avoid adding a runtime dependency."""

    def __init__(self, documents: Iterable[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self.tokens = [self._tokenize(doc.page_content) for doc in self.documents]
        self.avgdl = sum(len(tokens) for tokens in self.tokens) / max(len(self.tokens), 1)
        self.doc_freqs: Counter[str] = Counter()
        for tokens in self.tokens:
            self.doc_freqs.update(set(tokens))

    def search(self, query: str, top_k: int) -> list[tuple[Document, float]]:
        query_terms = self._tokenize(query)
        if not query_terms:
            return []

        scores: list[tuple[Document, float]] = []
        doc_count = max(len(self.documents), 1)
        for doc, tokens in zip(self.documents, self.tokens):
            frequencies = Counter(tokens)
            doc_len = len(tokens) or 1
            score = 0.0
            for term in query_terms:
                if term not in frequencies:
                    continue
                df = self.doc_freqs.get(term, 0)
                idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
                numerator = frequencies[term] * (self.k1 + 1)
                denominator = frequencies[term] + self.k1 * (1 - self.b + self.b * doc_len / max(self.avgdl, 1))
                score += idf * numerator / denominator
            if score > 0:
                scores.append((doc, score))

        return sorted(scores, key=lambda item: item[1], reverse=True)[:top_k]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9]+", text.lower())


class QueryProcessor:
    """Conversation-aware query rewriting and multi-query expansion."""

    def __init__(self, llm: Any):
        self.llm = llm

    def rewrite_follow_up(self, query: str, chat_history: list[BaseMessage]) -> str:
        if not chat_history:
            return query

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Rewrite the latest user question as a standalone search query for a YouTube transcript. "
                    "Preserve names, numbers, and intent. Return only the rewritten query.",
                ),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        try:
            message = (prompt | self.llm).invoke({"input": query, "chat_history": chat_history[-8:]})
            rewritten = self._message_text(message).strip()
            return rewritten or query
        except Exception:
            return query

    def generate_variants(self, query: str, chat_history: list[BaseMessage]) -> list[str]:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    f"Create up to {Config.MULTI_QUERY_COUNT} alternative search queries for transcript retrieval. "
                    "Use concise lines, no numbering, and include synonyms or likely speaker wording.",
                ),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        try:
            message = (prompt | self.llm).invoke({"input": query, "chat_history": chat_history[-6:]})
            lines = [line.strip(" -0123456789.").strip() for line in self._message_text(message).splitlines()]
            variants = [line for line in lines if line and line.lower() != query.lower()]
            return variants[: Config.MULTI_QUERY_COUNT]
        except Exception:
            return []

    @staticmethod
    def _message_text(message: Any) -> str:
        return str(getattr(message, "content", message))


class HybridRetriever:
    """Combines FAISS semantic search, BM25 lexical search, MMR, and reranking."""

    def __init__(self, vector_store: FAISS):
        self.vector_store = vector_store
        self.documents = self._extract_documents(vector_store)
        self.bm25 = SimpleBM25(self.documents)
        self.reranker = CrossEncoderReranker(
            model_name=Config.CROSS_ENCODER_MODEL_NAME,
            enabled=Config.ENABLE_CROSS_ENCODER_RERANKING,
        )

    def retrieve(self, query: str, query_variants: list[str] | None = None) -> RetrievalResult:
        import time

        started = time.perf_counter()
        variants = self._dedupe_queries([query, *(query_variants or [])])
        dynamic_k = self._dynamic_top_k(query)
        candidate_pool = max(dynamic_k * 3, Config.MIN_RETRIEVAL_POOL)
        merged: dict[str, Document] = {}
        scores: defaultdict[str, list[float]] = defaultdict(list)

        for variant in variants:
            for doc, score in self._faiss_search(variant, candidate_pool):
                key = self._doc_key(doc)
                doc.metadata["faiss_score"] = round(float(score), 4)
                scores[key].append(self._normalize_faiss_score(score))
                merged[key] = doc

            for doc, score in self.bm25.search(variant, candidate_pool):
                key = self._doc_key(doc)
                doc.metadata["bm25_score"] = round(float(score), 4)
                scores[key].append(min(float(score) / 10.0, 1.0))
                merged[key] = doc

            for doc in self._mmr_search(variant, Config.MMR_K):
                key = self._doc_key(doc)
                doc.metadata["mmr_selected"] = True
                scores[key].append(0.65)
                merged[key] = doc

        candidates = list(merged.values())
        for doc in candidates:
            key = self._doc_key(doc)
            doc.metadata["retrieval_score"] = round(max(scores[key]) if scores[key] else 0.0, 4)

        reranked = self.reranker.rerank(query, candidates, top_k=dynamic_k)
        documents = [item.document for item in reranked]
        latency_ms = (time.perf_counter() - started) * 1000
        return RetrievalResult(documents=documents, query_variants=variants, retrieval_latency_ms=latency_ms)

    def as_retriever(self):
        return self

    def invoke(self, query: str, config=None, **kwargs) -> list[Document]:
        return self.retrieve(query).documents

    def get_relevant_documents(self, query: str) -> list[Document]:
        return self.retrieve(query).documents

    def _faiss_search(self, query: str, k: int) -> list[tuple[Document, float]]:
        try:
            return self.vector_store.similarity_search_with_relevance_scores(query, k=k)
        except Exception:
            return self.vector_store.similarity_search_with_score(query, k=k)

    def _mmr_search(self, query: str, k: int) -> list[Document]:
        try:
            return self.vector_store.max_marginal_relevance_search(
                query,
                k=k,
                fetch_k=max(k * 3, Config.MIN_RETRIEVAL_POOL),
                lambda_mult=Config.MMR_LAMBDA,
            )
        except Exception:
            return []

    def _dynamic_top_k(self, query: str) -> int:
        word_count = len(query.split())
        if word_count <= 6:
            return Config.TOP_K_RESULTS
        if word_count <= 16:
            return min(Config.TOP_K_RESULTS + 2, Config.MAX_TOP_K_RESULTS)
        return Config.MAX_TOP_K_RESULTS

    @staticmethod
    def _normalize_faiss_score(score: float) -> float:
        value = float(score)
        if 0 <= value <= 1:
            return value
        return 1 / (1 + max(value, 0))

    @staticmethod
    def _dedupe_queries(queries: Iterable[str]) -> list[str]:
        seen: set[str] = set()
        clean: list[str] = []
        for query in queries:
            normalized = " ".join((query or "").strip().split())
            key = normalized.lower()
            if normalized and key not in seen:
                seen.add(key)
                clean.append(normalized)
        return clean

    @staticmethod
    def _doc_key(doc: Document) -> str:
        metadata = doc.metadata or {}
        return str(metadata.get("chunk_id") or metadata.get("chunk_index") or hash(doc.page_content))

    @staticmethod
    def _extract_documents(vector_store: FAISS) -> list[Document]:
        docstore = getattr(vector_store, "docstore", None)
        store = getattr(docstore, "_dict", {})
        docs = list(store.values())
        for idx, doc in enumerate(docs, start=1):
            doc.metadata.setdefault("chunk_id", idx)
        return docs
