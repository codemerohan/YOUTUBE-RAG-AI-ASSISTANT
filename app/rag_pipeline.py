from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.youtube_loader import load_youtube_transcript
from app.vector_store import VectorStoreManager
from utils.helpers import clean_text
from config.config import Config

def process_and_store_video(url: str):
    """
    Master pipeline that:
    1. Loads the YouTube transcript.
    2. Cleans the text.
    3. Splits it into chunks.
    4. Creates embeddings and saves to FAISS.
    
    Args:
        url (str): The YouTube video URL.
        
    Returns:
        FAISS: The initialized vector store.
    """
    # 1. Extract Transcript
    documents = load_youtube_transcript(url)
    
    # 2. Clean Text
    for doc in documents:
        doc.page_content = clean_text(doc.page_content)
        # Add metadata for source tracking
        if 'source' not in doc.metadata:
            doc.metadata['source'] = url
            
    # 3. Chunk Documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=len
    )
    chunked_docs = text_splitter.split_documents(documents)
    
    # 4. Create Embeddings and Store in FAISS
    vsm = VectorStoreManager()
    vector_store = vsm.create_and_save_index(chunked_docs)
    
    return vector_store
