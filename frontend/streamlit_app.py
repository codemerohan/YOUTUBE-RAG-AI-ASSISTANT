import os
import sys

# Ensure the root directory is in sys.path to resolve imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
from app.main import AppOrchestrator
from utils.helpers import is_valid_youtube_url

# -----------------
# Page Config
# -----------------
st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom minimal CSS for a modern chat interface look
st.markdown("""
<style>
    .reportview-container {
        background: #fafafa;
    }
    .sidebar .sidebar-content {
        background: #f0f2f6;
    }
    .stChatMessage {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------
# State Initialization
# -----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = AppOrchestrator()
    # Try to load existing index if any
    st.session_state.index_loaded = st.session_state.orchestrator.load_existing_index()

if "current_video" not in st.session_state:
    st.session_state.current_video = None

# -----------------
# Sidebar UI
# -----------------
def process_video():
    """Callback triggered when the 'Process' button is clicked."""
    url = st.session_state.yt_url_input
    
    if not url:
        st.session_state.sidebar_error = "Please enter a YouTube URL."
        return
        
    if not is_valid_youtube_url(url):
        st.session_state.sidebar_error = "Invalid YouTube URL format."
        return
        
    st.session_state.sidebar_error = None
    
    with st.spinner("Extracting transcript, chunking, and vectorizing... (This may take a minute)"):
        success, message = st.session_state.orchestrator.initialize_video(url)
        if success:
            st.session_state.index_loaded = True
            st.session_state.current_video = url
            # Clear chat history when loading a new video
            st.session_state.messages = []
            st.sidebar.success("✅ " + message)
        else:
            st.session_state.sidebar_error = message

with st.sidebar:
    st.title("🤖 Chat with YouTube")
    st.markdown("Enter a YouTube video link and ask questions about its content.")
    
    st.text_input("YouTube Video URL", key="yt_url_input", placeholder="https://www.youtube.com/watch?v=...")
    st.button("Process Video 🚀", on_click=process_video, use_container_width=True)
    
    # Handle rendering sidebar errors
    if "sidebar_error" in st.session_state and st.session_state.sidebar_error:
        st.error(st.session_state.sidebar_error)
        
    st.divider()
    
    if st.session_state.index_loaded:
        st.success("✅ System Ready!")
        if st.session_state.current_video:
            st.caption(f"Loaded: {st.session_state.current_video}")
            
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    else:
        st.warning("⚠️ Waiting for video URL to be processed...")
        
    st.divider()
    st.markdown("### Example Prompts:")
    st.markdown("- *What is the main concept explained in the video?*")
    st.markdown("- *Summarize the key takeaways in 3 points.*")
    st.markdown("- *What does the speaker say about architecture?*")

# -----------------
# Main Chat UI
# -----------------
st.title("YouTube RAG Chatbot")

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Display context sources if available (only for assistant messages)
        if msg.get("context"):
            with st.expander("📚 Source Context"):
                for idx, doc in enumerate(msg.get("context")):
                    st.markdown(f"**Chunk {idx+1}:** {doc.page_content}")

# Chat input
if prompt := st.chat_input("Ask a question about the video..." if st.session_state.index_loaded else "Please process a video first.", disabled=not st.session_state.index_loaded):
    
    # Display user query
    st.chat_message("user").markdown(prompt)
    
    # Format message history for LangChain
    from langchain_core.messages import HumanMessage, AIMessage
    chat_history = []
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            chat_history.append(HumanMessage(content=msg["content"]))
        else:
            chat_history.append(AIMessage(content=msg["content"]))
            
    # Add newly asked prompt into state
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display assistant response placeholder
    with st.chat_message("assistant"):
        with st.spinner("Thinking... 🤔"):
            try:
                # Ask orchestrator
                response = st.session_state.orchestrator.get_answer(prompt, chat_history)
                
                answer = response.get("answer", "I couldn't generate an answer.")
                context_docs = response.get("context", [])
                
                st.markdown(answer)
                
                # Render sources
                if context_docs:
                    with st.expander("📚 Source Context"):
                        for idx, doc in enumerate(context_docs):
                            st.markdown(f"**Chunk {idx+1}:** {doc.page_content}")
                            
                # Save assistant response to state
                
                # Add a property dictionary so we can iterate state easily as above, but with a dict holding context
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer, 
                    "context": context_docs
                })
                
            except Exception as e:
                error_msg = f"Sorry, an error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
