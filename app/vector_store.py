import os
from langchain_community.vectorstores import FAISS
from app.embeddings import get_embeddings_model
from config.config import Config

class VectorStoreManager:
    """Manages the creation, saving, loading, and searching of the FAISS vector database."""
    
    def __init__(self):
        self.embeddings = get_embeddings_model()
        self.index_path = Config.FAISS_INDEX_PATH
        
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
        return vector_store
        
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
            VectorStoreRetriever: Configured retriever object.
        """
        return vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": Config.TOP_K_RESULTS}
        )
