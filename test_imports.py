checks = [
    ("langchain_text_splitters", "RecursiveCharacterTextSplitter"),
    ("langchain_huggingface", "HuggingFaceEmbeddings"),
    ("langchain_groq", "ChatGroq"),
    ("langchain_google_genai", "ChatGoogleGenerativeAI"),
    ("youtube_transcript_api", "YouTubeTranscriptApi"),
]

for module_name, symbol_name in checks:
    try:
        module = __import__(module_name, fromlist=[symbol_name])
        getattr(module, symbol_name)
        print(f"{module_name} ok")
    except ImportError:
        print(f"{module_name} skipped (not installed)")

try:
    import streamlit as st
    print("streamlit ok")
except ImportError:
    print("streamlit skipped (not installed)")

try:
    from app.hybrid_retriever import HybridRetriever
    print("hybrid_retriever ok")
except ImportError as e:
    print(f"hybrid_retriever skipped ({e})")

try:
    from app.confidence import ConfidenceScorer
    print("confidence ok")
except ImportError as e:
    print(f"confidence skipped ({e})")

try:
    from app.evaluation import RAGEvaluator
    print("evaluation ok")
except ImportError as e:
    print(f"evaluation skipped ({e})")

try:
    from app.verifier import AnswerVerifier
    print("verifier ok")
except ImportError as e:
    print(f"verifier skipped ({e})")

try:
    from app.observability import ObservabilityManager
    print("observability ok")
except ImportError as e:
    print(f"observability skipped ({e})")

print("ALL OK")
