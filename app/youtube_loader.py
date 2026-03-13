from langchain_community.document_loaders import YoutubeLoader
from utils.helpers import extract_video_id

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
        # Load transcript using the video ID. 
        # add_video_info=False keeps it simple, or True to get title/author.
        loader = YoutubeLoader(video_id=video_id, add_video_info=False)
        documents = loader.load()
        
        if not documents or not documents[0].page_content:
            raise ValueError("Transcript is empty or entirely unavailable for this video.")
            
        return documents
    except Exception as e:
        raise ValueError(f"Failed to extract transcript: {str(e)}")
