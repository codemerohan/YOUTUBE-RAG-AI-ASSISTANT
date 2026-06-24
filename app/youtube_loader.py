from langchain_core.documents import Document
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    CouldNotRetrieveTranscript,
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

from config.config import Config
from utils.helpers import extract_video_id


def _normalize_transcript_entry(entry: dict) -> str:
    """Convert a transcript entry into a clean text fragment."""
    return (entry.get("text") or "").strip()

def load_youtube_transcript(url: str):
    """
    Extracts the transcript from a given YouTube URL using LangChain's YoutubeLoader.
    
    Args:
        url (str): The YouTube video URL.
        
    Returns:
        list: A list containing LangChain Document objects with the transcript text.
        
    Raises:
        ValueError: If the URL is invalid or transcript extraction fails.
    """
    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL. Could not extract video ID.")
    
    try:
        transcript_api = YouTubeTranscriptApi()
        transcript_list = transcript_api.list(video_id)

        transcript = None
        preferred_languages = getattr(Config, "PREFERRED_TRANSCRIPT_LANGUAGES", ["hi", "en"])

        try:
            transcript = transcript_list.find_transcript(preferred_languages)
        except NoTranscriptFound:
            try:
                transcript = transcript_list.find_generated_transcript(preferred_languages)
            except NoTranscriptFound:
                transcript = None

        if transcript is None:
            available_languages = []
            for item in transcript_list:
                available_languages.append(getattr(item, "language_code", "unknown"))
                if getattr(item, "is_translatable", False):
                    try:
                        transcript = item.translate("en")
                        break
                    except Exception:
                        continue

            if transcript is None:
                raise ValueError(
                    "No usable transcript was found. Available transcript languages: "
                    + (", ".join(available_languages) if available_languages else "none")
                )

        original_language_code = getattr(transcript, "language_code", "unknown")
        was_translated_by_youtube = False

        if Config.ENABLE_MULTILINGUAL_SUPPORT and Config.TRANSLATE_NON_ENGLISH_TRANSCRIPTS:
            if original_language_code and not original_language_code.startswith("en"):
                if getattr(transcript, "is_translatable", False):
                    try:
                        transcript = transcript.translate("en")
                        was_translated_by_youtube = True
                    except Exception as e:
                        print(f"Warning: YouTube Transcript API translation failed: {e}")

        transcript_data = transcript.fetch().to_raw_data()
        documents: list[Document] = []

        for index, entry in enumerate(transcript_data):
            text = _normalize_transcript_entry(entry)
            if not text:
                continue

            start_seconds = float(entry.get("start", 0.0) or 0.0)
            duration_seconds = float(entry.get("duration", 0.0) or 0.0)
            end_seconds = start_seconds + duration_seconds

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": url,
                        "video_id": video_id,
                        "chunk_index": index,
                        "start_seconds": start_seconds,
                        "end_seconds": end_seconds,
                        "timestamp": f"{int(start_seconds // 60):02d}:{int(start_seconds % 60):02d}",
                        "language_code": getattr(transcript, "language_code", None),
                        "original_language": original_language_code,
                        "is_generated": getattr(transcript, "is_generated", None),
                        "was_translated_to_english": was_translated_by_youtube or getattr(transcript, "language_code", "unknown").startswith("en"),
                    },
                )
            )

        if not documents:
            raise ValueError("Transcript is empty or entirely unavailable for this video.")

        return documents
    except VideoUnavailable:
        raise ValueError(
            "The YouTube video appears to be unavailable or removed, so a transcript cannot be fetched."
        )
    except (TranscriptsDisabled, NoTranscriptFound, CouldNotRetrieveTranscript, Exception) as e:
        raise ValueError(f"Failed to extract transcript: {str(e)}")
