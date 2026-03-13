import re
from typing import Optional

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

def is_valid_youtube_url(url: str) -> bool:
    """
    Checks if a URL is a valid structure for YouTube.
    
    Args:
        url (str): The URL to test.
        
    Returns:
        bool: True if valid, False otherwise.
    """
    return extract_video_id(url) is not None
