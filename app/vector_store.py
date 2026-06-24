import os
import json
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from app.embeddings import get_embeddings_model
from app.hybrid_retriever import HybridRetriever
from config.config import Config

class VectorStoreManager:
    """Manages the creation, saving, loading, and searching of the FAISS vector database."""
    
    def __init__(self):
        self._embeddings = None
        self.index_path = Config.FAISS_INDEX_PATH
        self.documents_path = os.path.join(self.index_path, "documents.jsonl")

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = get_embeddings_model()
        return self._embeddings
        
    def create_and_save_index(self, documents: list) -> FAISS:
        """
        Creates a new FAISS vector index from chunked documents and saves it locally.
        
        Args:
            documents (list): List of LangChain Document objects (chunks).
            
        Returns:
            FAISS: The initialized vector store.
        """
        # Ensure directory exists
        os.makedirs(self.index_path, exist_ok=True)
        
        # Create the FAISS index from documents
        vector_store = FAISS.from_documents(documents, self.embeddings)
        
        # Save locally to prevent re-embedding on app restart
        vector_store.save_local(self.index_path)
        self.save_documents(documents)
        return vector_store

    def save_documents(self, documents: list[Document]) -> None:
        """Persist the source documents alongside the FAISS index for richer retrieval."""
        os.makedirs(self.index_path, exist_ok=True)
        with open(self.documents_path, "w", encoding="utf-8") as handle:
            for document in documents:
                payload = {
                    "page_content": document.page_content,
                    "metadata": document.metadata,
                }
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def load_documents(self, vector_store: FAISS | None = None) -> list[Document]:
        """Load persisted documents from disk, with a FAISS docstore fallback."""
        if os.path.exists(self.documents_path):
            documents: list[Document] = []
            with open(self.documents_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    payload = json.loads(line)
                    documents.append(
                        Document(
                            page_content=payload.get("page_content", ""),
                            metadata=payload.get("metadata", {}),
                        )
                    )
            return documents

        if vector_store is not None:
            documents = []
            try:
                for doc_id in vector_store.index_to_docstore_id.values():
                    document = vector_store.docstore.search(doc_id)
                    if isinstance(document, Document):
                        documents.append(document)
            except Exception:
                return []
            return documents

        return []
        
    def load_index(self) -> FAISS:
        """
        Loads an existing FAISS index from the local file system.
        
        Returns:
            FAISS: The loaded vector store, or None if it doesn't exist.
        """
        if os.path.exists(os.path.join(self.index_path, "index.faiss")):
            # allow_dangerous_deserialization=True is required in newer LangChain versions 
            # for loading local pickle files. It is safe here since we generated it.
            return FAISS.load_local(
                self.index_path, 
                self.embeddings, 
                allow_dangerous_deserialization=True
            )
        return None
        
    def get_retriever(self, vector_store: FAISS):
        """
        Returns a document retriever configured with search settings from config.
        
        Args:
            vector_store (FAISS): The vector store instance.
            
        Returns:
            HybridRetriever: Configured production retriever object.
        """
        return HybridRetriever(vector_store)
