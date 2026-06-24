import re
from functools import lru_cache
from typing import Optional

try:
    from deep_translator import GoogleTranslator
except ImportError:
    GoogleTranslator = None

def extract_video_id(url: str) -> Optional[str]:
    """
    Extracts the YouTube video ID from various forms of YouTube URLs.
    
    Args:
        url (str): The YouTube URL.
        
    Returns:
        Optional[str]: The extracted 11-character video ID, or None if not found.
    """
    # Regular expression to match standard YouTube URLs, shortened youtu.be URLs,
    # and embed URLs. Extracts the 11 character video ID.
    regex = r"(?:youtube\.com\/(?:[^\/]+\/.+\/|(?:v|e(?:mbed)?)\/|.*[?&]v=)|youtu\.be\/)([^\"&?\/\s]{11})"
    
    match = re.search(regex, url)
    if match:
        return match.group(1)
    return None

def clean_text(text: str) -> str:
    """
    Basic text cleaning utility to remove excessive whitespace and newlines.
    
    Args:
        text (str): Raw text.
        
    Returns:
        str: Cleaned text.
    """
    if not text:
        return ""
    
    # Replace multiple spaces with a single space
    text = re.sub(r'\s+', ' ', text)
    # Remove leading/trailing whitespace
    return text.strip()

def format_timestamp(seconds: float | int | None) -> str:
    """Format a timestamp in seconds as mm:ss or hh:mm:ss."""
    if seconds is None:
        return "unknown"

    try:
        total_seconds = int(float(seconds))
    except (TypeError, ValueError):
        return "unknown"

    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"

def format_timestamp_range(start: float | int | None, end: float | int | None) -> str:
    """Return a human readable time range for chunk metadata."""
    start_text = format_timestamp(start)
    end_text = format_timestamp(end)
    if start_text == "unknown" and end_text == "unknown":
        return "unknown"
    if end_text == "unknown" or start_text == end_text:
        return start_text
    return f"{start_text} - {end_text}"

def build_chunk_title(metadata: dict | None, index: int | None = None) -> str:
    """Create a concise label for a transcript chunk."""
    metadata = metadata or {}
    start = metadata.get("chunk_start_seconds", metadata.get("start"))
    end = metadata.get("chunk_end_seconds", metadata.get("end"))
    time_range = format_timestamp_range(start, end)
    chunk_id = metadata.get("chunk_id", index + 1 if index is not None else None)
    prefix = f"Chunk {chunk_id}" if chunk_id is not None else "Chunk"
    if time_range == "unknown":
        return prefix
    return f"{prefix} · {time_range}"

def contains_devanagari(text: str) -> bool:
    """Returns True when the text contains Devanagari characters such as Hindi."""
    if not text:
        return False

    return bool(re.search(r"[\u0900-\u097F]", text))

def is_mostly_ascii(text: str, threshold: float = 0.85) -> bool:
    """Heuristically checks whether text is mostly ASCII and likely already English."""
    if not text:
        return True

    alpha_chars = [char for char in text if char.isalpha()]
    if not alpha_chars:
        return True

    ascii_alpha_chars = [char for char in alpha_chars if ord(char) < 128]
    return (len(ascii_alpha_chars) / len(alpha_chars)) >= threshold

def should_translate_to_english(text: str) -> bool:
    """Detects whether the given text should be translated into English."""
    if not text:
        return False

    return contains_devanagari(text) or not is_mostly_ascii(text)

@lru_cache(maxsize=512)
def _translate_cached(text: str) -> str:
    if GoogleTranslator is None:
        return text

    translator = GoogleTranslator(source="auto", target="en")
    return translator.translate(text)

def translate_text_to_english(text: str, is_query: bool = False) -> tuple[str, bool]:
    """Translate non-English text to English while failing open on errors."""
    if not text:
        return "", False

    if not is_query and not should_translate_to_english(text):
        return text, False

    if GoogleTranslator is None:
        return text, False

    try:
        translated_text = _translate_cached(text)
        translated_text = translated_text.strip() if translated_text else text
        was_translated = (translated_text.lower() != text.lower())
        return translated_text, was_translated
    except Exception:
        return text, False

def is_valid_youtube_url(url: str) -> bool:
    """
    Checks if a URL is a valid structure for YouTube.
    
    Args:
        url (str): The URL to test.
        
    Returns:
        bool: True if valid, False otherwise.
    """
    return extract_video_id(url) is not None
