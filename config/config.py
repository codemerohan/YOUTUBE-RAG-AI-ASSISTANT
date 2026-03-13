import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    """Application configuration settings."""
    
    # API Keys
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    
    # Check for primary LLM key
    if not GROQ_API_KEY and not GEMINI_API_KEY:
        print("Warning: Neither GROQ_API_KEY nor GEMINI_API_KEY found in environment.")

    # LLM Settings
    # Updated to a currently supported Groq production model
    # See: https://console.groq.com/docs/models
    GROQ_MODEL_NAME = "llama-3.1-8b-instant"
    
    # Embedding Model Settings
    # all-MiniLM-L6-v2 is fast and efficient for general text
    EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
    
    # Vector Database Settings
    FAISS_INDEX_PATH = "data/vectorstore"
    
    # Text Splitting Settings
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # Retrieval Settings
    TOP_K_RESULTS = 4
