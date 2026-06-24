from __future__ import annotations

from app.chatbot import RAGChatbot
from app.rag_pipeline import process_and_store_video
from app.vector_store import VectorStoreManager


class AppOrchestrator:
    """Coordinates ingestion, vector storage, retrieval, and the chatbot API."""

    def __init__(self):
        self.vector_manager = VectorStoreManager()
        self.vector_store = None
        self.retriever = None
        self.chatbot: RAGChatbot | None = None

    def initialize_video(self, yt_url: str) -> tuple[bool, str]:
        """Process a YouTube video and initialize the advanced RAG stack."""
        try:
            self.vector_store = process_and_store_video(yt_url)
            self.retriever = self.vector_manager.get_retriever(self.vector_store)
            self.chatbot = RAGChatbot(self.retriever)
            return True, "Video processed successfully."
        except Exception as exc:
            return False, f"Error processing video: {exc}"

    def load_existing_index(self) -> bool:
        """Load an existing FAISS index and initialize the advanced RAG stack."""
        self.vector_store = self.vector_manager.load_index()
        if not self.vector_store:
            return False

        self.retriever = self.vector_manager.get_retriever(self.vector_store)
        self.chatbot = RAGChatbot(self.retriever)
        return True

    def get_answer(self, query: str, chat_history: list) -> dict:
        """Return an answer plus confidence, citations, evaluation, and telemetry."""
        if not self.chatbot:
            raise ValueError("Chatbot not initialized. Please load a video first.")
        return self.chatbot.ask(query, chat_history)
