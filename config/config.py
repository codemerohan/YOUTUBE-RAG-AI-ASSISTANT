import os
import importlib
import importlib.util

# Load environment variables from .env file
dotenv_spec = importlib.util.find_spec("dotenv")
if dotenv_spec is not None:
    dotenv_module = importlib.import_module("dotenv")
    dotenv_module.load_dotenv()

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
    HYBRID_CANDIDATE_POOL = 12
    MAX_TOP_K_RESULTS = 8
    MIN_RETRIEVAL_POOL = HYBRID_CANDIDATE_POOL
    MMR_K = 4
    MMR_LAMBDA = 0.55
    MAX_MULTI_QUERY_VARIANTS = 3
    MULTI_QUERY_COUNT = MAX_MULTI_QUERY_VARIANTS
    ENABLE_CROSS_ENCODER_RERANKING = True
    CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    CONFIDENCE_LOW_THRESHOLD = 45
    LOW_CONFIDENCE_THRESHOLD = CONFIDENCE_LOW_THRESHOLD
    ANSWER_VERIFICATION_THRESHOLD = 0.55

    # Observability / tracing
    ENABLE_LANGSMITH_TRACING = os.getenv("ENABLE_LANGSMITH_TRACING", "false").lower() == "true"
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "youtube-rag-chatbot")
    OBSERVABILITY_LOG_PATH = os.getenv("OBSERVABILITY_LOG_PATH", "data/logs/advanced_rag.jsonl")
    RAG_LOG_PATH = OBSERVABILITY_LOG_PATH

    # Multilingual Support
    ENABLE_MULTILINGUAL_SUPPORT = True
    TRANSLATION_TARGET_LANGUAGE = "en"
    TRANSLATE_NON_ENGLISH_TRANSCRIPTS = True
    TRANSLATE_USER_QUERIES = True
    PREFERRED_TRANSCRIPT_LANGUAGES = ["hi", "hi-IN", "en", "en-IN"]
