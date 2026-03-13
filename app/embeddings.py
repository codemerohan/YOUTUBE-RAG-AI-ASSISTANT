from langchain_huggingface import HuggingFaceEmbeddings
from config.config import Config

# Initialize a global/singleton embedding model to avoid reloading it constantly
_embedding_model = None

def get_embeddings_model():
    """
    Initializes and returns the HuggingFace embeddings model specified in config.
    Uses a singleton pattern so it's only loaded into memory once.
    
    Returns:
        HuggingFaceEmbeddings: The embedding model instance.
    """
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(
            model_name=Config.EMBEDDING_MODEL_NAME,
            # Use 'cpu' or 'cuda' depending on available hardware.
            # Defaulting to cpu since FAISS is using cpu version in our requirements.
            model_kwargs={'device': 'cpu'}, 
            encode_kwargs={'normalize_embeddings': True}
        )
    return _embedding_model
