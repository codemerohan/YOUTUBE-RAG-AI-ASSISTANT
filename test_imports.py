try:
    import streamlit as st
    print("streamlit ok")
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    print("langchain_text_splitters ok")
    from langchain_huggingface import HuggingFaceEmbeddings
    print("langchain_huggingface ok")
    from langchain_groq import ChatGroq
    print("langchain_groq ok")
    from langchain_google_genai import ChatGoogleGenerativeAI
    print("langchain_google_genai ok")
    from langchain.chains import create_history_aware_retriever, create_retrieval_chain
    print("langchain.chains ok")
    from langchain_community.vectorstores import FAISS
    print("faiss ok")
    from youtube_transcript_api import YouTubeTranscriptApi
    print("youtube-transcript-api ok")
    print("ALL OK")
except ImportError as e:
    print(f"IMPORT ERROR: {e}")
except Exception as e:
    print(f"ERROR: {e}")
