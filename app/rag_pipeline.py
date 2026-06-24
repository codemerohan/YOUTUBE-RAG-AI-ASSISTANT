from langchain_core.documents import Document
from app.youtube_loader import load_youtube_transcript
from app.vector_store import VectorStoreManager
from utils.helpers import clean_text, translate_text_to_english
from config.config import Config


def _build_timestamped_chunks(documents: list[Document]) -> list[Document]:
    """Group transcript entries into contiguous, timestamp-aware chunks."""
    chunks: list[Document] = []
    current_group: list[Document] = []
    current_length = 0

    def _flush(group: list[Document]) -> None:
        if not group:
            return

        texts = [clean_text(document.page_content) for document in group if clean_text(document.page_content)]
        if not texts:
            return

        chunk_text = " ".join(texts).strip()
        first_metadata = dict(group[0].metadata or {})
        last_metadata = dict(group[-1].metadata or {})
        timestamps = [dict(document.metadata or {}) for document in group]
        chunks.append(
            Document(
                page_content=chunk_text,
                metadata={
                    **first_metadata,
                    "chunk_id": len(chunks) + 1,
                    "chunk_start_seconds": first_metadata.get("start_seconds", first_metadata.get("start")),
                    "chunk_end_seconds": last_metadata.get("end_seconds", last_metadata.get("end")),
                    "chunk_text": chunk_text,
                    "timestamps": timestamps,
                },
            )
        )

    def _carry_overlap(group: list[Document]) -> list[Document]:
        if Config.CHUNK_OVERLAP <= 0 or len(group) <= 1:
            return []

        overlap_group: list[Document] = []
        overlap_length = 0
        for document in reversed(group):
            overlap_group.insert(0, document)
            overlap_length += len(clean_text(document.page_content))
            if overlap_length >= Config.CHUNK_OVERLAP:
                break
        return overlap_group[-1:] if len(overlap_group) == len(group) else overlap_group

    for document in documents:
        text = clean_text(document.page_content)
        if not text:
            continue

        current_group.append(document)
        current_length += len(text)

        if current_length >= Config.CHUNK_SIZE:
            _flush(current_group)
            current_group = _carry_overlap(current_group)
            current_length = sum(len(clean_text(item.page_content)) for item in current_group)

    if current_group:
        _flush(current_group)

    return chunks


def _translate_chunk_documents(documents: list[Document]) -> list[Document]:
    """Translate transcript chunks in place when multilingual support is enabled."""
    if not Config.ENABLE_MULTILINGUAL_SUPPORT or not Config.TRANSLATE_NON_ENGLISH_TRANSCRIPTS:
        for document in documents:
            document.metadata["translated_to_english"] = False
        return documents

    for document in documents:
        if document.metadata.get("was_translated_to_english"):
            document.metadata["translated_to_english"] = True
            continue

        translated_text, was_translated = translate_text_to_english(document.page_content)
        document.page_content = translated_text if was_translated else document.page_content
        document.metadata["translated_to_english"] = was_translated
        if was_translated:
            document.metadata["original_language"] = document.metadata.get("original_language", "non_english")
    return documents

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
            
    # 3. Build timestamp-aware chunks and translate them if needed.
    chunked_docs = _translate_chunk_documents(_build_timestamped_chunks(documents))
    
    # 4. Create Embeddings and Store in FAISS
    vsm = VectorStoreManager()
    vector_store = vsm.create_and_save_index(chunked_docs)
    
    return vector_store
