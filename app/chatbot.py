from __future__ import annotations

import time
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

from app.confidence import ConfidenceScorer
from app.evaluation import RAGEvaluator
from app.hybrid_retriever import HybridRetriever, QueryProcessor
from app.observability import RAGObservability
from app.verifier import AnswerVerifier
from config.config import Config
from utils.helpers import format_timestamp_range, translate_text_to_english


class RAGChatbot:
    """Production-oriented RAG pipeline for YouTube transcript question answering."""

    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever
        self.llm = self._initialize_llm()
        self.query_processor = QueryProcessor(self.llm)
        self.verifier = AnswerVerifier(self.llm)
        self.confidence_scorer = ConfidenceScorer()
        self.evaluator = RAGEvaluator()
        self.observability = RAGObservability()

    def _initialize_llm(self):
        """Initializes the LLM based on available API keys in config."""
        if Config.GROQ_API_KEY:
            return ChatGroq(
                api_key=Config.GROQ_API_KEY,
                model_name=Config.GROQ_MODEL_NAME,
                temperature=0.2,
            )
        if Config.GEMINI_API_KEY:
            # Import Gemini lazily so startup does not emit Gemini SDK warnings
            # when Groq is configured and used as the primary provider.
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                google_api_key=Config.GEMINI_API_KEY,
                model="gemini-pro",
                temperature=0.2,
            )
        raise ValueError("No valid API key found for Groq or Gemini.")

    def ask(self, query: str, chat_history: list[BaseMessage]) -> dict:
        """Answer a question and return advanced RAG telemetry for the UI."""
        started = time.perf_counter()
        normalized_query = query
        query_was_translated = False

        if Config.ENABLE_MULTILINGUAL_SUPPORT and Config.TRANSLATE_USER_QUERIES:
            normalized_query, query_was_translated = translate_text_to_english(query, is_query=True)

        standalone_query = self.query_processor.rewrite_follow_up(normalized_query, chat_history)
        query_variants = self.query_processor.generate_variants(standalone_query, chat_history)
        retrieval_result = self.retriever.retrieve(standalone_query, query_variants=query_variants)
        context_docs = retrieval_result.documents

        draft_answer = self._generate_answer(standalone_query, chat_history, context_docs)
        verification = self.verifier.verify(standalone_query, draft_answer, context_docs)
        confidence = self.confidence_scorer.score(standalone_query, draft_answer, context_docs, verification)

        answer = draft_answer
        if confidence.score < Config.LOW_CONFIDENCE_THRESHOLD or verification.get("is_supported") is False:
            answer = "Insufficient evidence in transcript."

        evaluation = self.evaluator.evaluate(standalone_query, answer, context_docs, verification)
        citations = self._build_citations(context_docs)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        response = {
            "answer": answer,
            "draft_answer": draft_answer,
            "context": context_docs,
            "citations": citations,
            "confidence": confidence,
            "confidence_score": confidence.score,
            "verification": verification,
            "evaluation": evaluation,
            "query_variants": retrieval_result.query_variants,
            "standalone_query": standalone_query,
            "latency_ms": latency_ms,
            "retrieval_latency_ms": round(retrieval_result.retrieval_latency_ms, 2),
        }

        if query_was_translated:
            response["original_query"] = query
            response["translated_query"] = normalized_query

        self.observability.log_interaction(
            {
                "question": query,
                "standalone_query": standalone_query,
                "answer": answer,
                "confidence_score": confidence.score,
                "confidence_breakdown": confidence,
                "evaluation": evaluation,
                "verification": verification,
                "latency_ms": latency_ms,
                "retrieval_latency_ms": retrieval_result.retrieval_latency_ms,
                "retrieved_chunks": citations,
            }
        )
        return response

    def _generate_answer(self, query: str, chat_history: list[BaseMessage], documents: list[Document]) -> str:
        if not documents:
            return "Insufficient evidence in transcript."

        context = "\n\n".join(
            f"[Chunk {idx} | {self._doc_time_range(doc)}]\n{doc.page_content}"
            for idx, doc in enumerate(documents, start=1)
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You answer questions about one YouTube video's transcript. Ground every claim in the "
                    "provided transcript context. If the answer is not supported, say there is insufficient "
                    "evidence in the transcript. Be concise and include chunk citations like [Chunk 2].",
                ),
                MessagesPlaceholder("chat_history"),
                (
                    "human",
                    "Question:\n{question}\n\nTranscript context:\n{context}",
                ),
            ]
        )
        message = (prompt | self.llm).invoke(
            {"question": query, "context": context, "chat_history": chat_history[-8:]}
        )
        return self._message_text(message).strip()

    def _build_citations(self, documents: list[Document]) -> list[dict[str, Any]]:
        citations = []
        for idx, doc in enumerate(documents, start=1):
            metadata = doc.metadata or {}
            citations.append(
                {
                    "chunk": idx,
                    "chunk_id": metadata.get("chunk_id", idx),
                    "timestamp": self._doc_time_range(doc),
                    "content": doc.page_content,
                    "source": metadata.get("source"),
                    "retrieval_score": metadata.get("retrieval_score"),
                    "faiss_score": metadata.get("faiss_score"),
                    "bm25_score": metadata.get("bm25_score"),
                    "rerank_score": metadata.get("rerank_score"),
                    "mmr_selected": metadata.get("mmr_selected", False),
                }
            )
        return citations

    @staticmethod
    def _doc_time_range(doc: Document) -> str:
        metadata = doc.metadata or {}
        return format_timestamp_range(
            metadata.get("chunk_start_seconds", metadata.get("start_seconds")),
            metadata.get("chunk_end_seconds", metadata.get("end_seconds")),
        )

    @staticmethod
    def _message_text(message: Any) -> str:
        if isinstance(message, (AIMessage, HumanMessage)):
            return str(message.content)
        return str(getattr(message, "content", message))
