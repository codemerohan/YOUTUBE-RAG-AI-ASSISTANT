from app.rag_pipeline import process_and_store_video
from app.vector_store import VectorStoreManager
from app.chatbot import RAGChatbot

class AppOrchestrator:
    """
    Main orchestrator for the backend. Integrates data processing,
    vector storage, and the chatbot interfaces into a unified API used by the frontend.
    """
    
    def __init__(self):
        self.vector_manager = VectorStoreManager()
        self.vector_store = None
        self.chatbot = None
        
    def initialize_video(self, yt_url: str):
        """
        Processes a YouTube video and initializes the chatbot engine.
        
        Args:
            yt_url (str): The YouTube URL.
        """
        try:
            # Process video transcript and store in FAISS
            self.vector_store = process_and_store_video(yt_url)
            
            # Setup retriever
            retriever = self.vector_manager.get_retriever(self.vector_store)
            
            # Initialize Chatbot
            self.chatbot = RAGChatbot(retriever)
            return True, "Video processed successfully!"
        except Exception as e:
            return False, f"Error processing video: {str(e)}"
            
    def load_existing_index(self):
        """Attempts to load an existing FAISS index from disk."""
        self.vector_store = self.vector_manager.load_index()
        if self.vector_store:
            retriever = self.vector_manager.get_retriever(self.vector_store)
            self.chatbot = RAGChatbot(retriever)
            return True
        return False
            
    def get_answer(self, query: str, chat_history: list):
        """
        Retrieves answer from the chatbot based on user query.
        
        Args:
            query (str): User question.
            chat_history (list): Chat history.
            
        Returns:
            dict: Contains 'answer' and 'context' (sources).
        """
        if not self.chatbot:
            raise ValueError("Chatbot not initialized. Please load a video first.")
            
        response = self.chatbot.ask(query, chat_history)
        return response
