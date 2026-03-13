# YouTube Video Chatbot (RAG)

A production-ready, modular Retrieval-Augmented Generation (RAG) application that allows users to chat with YouTube videos. Provide a YouTube URL, and the system extracts the transcript, embeddings it using Sentence Transformers, stores it in a FAISS vector database, and uses a Large Language Model (like Groq) to answer your questions accurately.

---

## 🚀 Features
- **YouTube Transcript Extraction**: Automatically fetches transcripts from any public YouTube video.
- **RAG Pipeline**: Cleans, chunks, and creates vector embeddings of the transcript for accurate context retrieval.
- **Vector Search**: Uses FAISS (Facebook AI Similarity Search) for high-speed similarity matching.
- **LLM Integration**: Conversational capabilities using Groq API (Llama 3 / Mixtral) for ultra-fast inference.
- **Conversational Memory**: Remembers chat history for contextual follow-up questions.
- **Modern UI**: Clean, interactive Streamlit frontend resembling ChatGPT.
- **Source Citation**: Designed to ensure answers are strictly derived from the provided video content.

---

## 🏗️ Architecture Explanation

1. **Input**: User provides a YouTube Video URL.
2. **Extraction**: `youtube_loader.py` uses `youtube-transcript-api` to pull the video transcript.
3. **Splitting/Chunking**: `rag_pipeline.py` splits the long transcript text into manageable chunks using LangChain's `RecursiveCharacterTextSplitter`.
4. **Embedding**: `embeddings.py` converts the text chunks into numerical vectors using HuggingFace's Sentence Transformers (e.g., `all-MiniLM-L6-v2`).
5. **Vector Database**: `vector_store.py` stores these vectors locally using `FAISS`, allowing for fast similarity searches.
6. **Retrieval**: When a user asks a question, the query is embedded, and FAISS retrieves the most relevant chunks from the transcript.
7. **Generation**: `chatbot.py` formats a prompt containing the user's question and the retrieved chunks, passing it to the LLM (via Groq API) to generate a precise answer.

---

## 💻 Setup Instructions

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd youtube-rag-chatbot
```

### 2. Set Up a Virtual Environment (Recommended)
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Environment Variables
Create a `.env` file in the root directory and add your API keys. You can copy the `.env.example` file:
```bash
cp .env.example .env
```
Add your Groq API key:
```env
GROQ_API_KEY=gsk_your_actual_key_here
```

Optionally, add a Gemini API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 5. Run the Application
Start the Streamlit development server:
```bash
streamlit run frontend/streamlit_app.py
```

---

## 💬 Example Prompts

Once the app is running and a video is processed, try asking these questions:

- **"What is the main concept explained in the video?"**
- **"Summarize the key takeaways in 3 bullet points."**
- **"What does the speaker say about [Specific Topic]?"**
- **"Who is the target audience for this information?"**
- **"Explain the example given at the beginning of the video."**

---

## 🔮 Future Improvements
- **Support for multiple videos**: Allow chatting across a playlist or channel.
- **Timestamps**: Return exact video timestamps referencing the source of the answer.
- **Audio ingestion**: Handle videos without subtitles using Whisper API for transcription.
- **Persistent Storage**: Migrate from local FAISS to a managed vector DB like Pinecone or Weaviate for multi-user scaling.
- **Authentication**: Add JWT/OAuth to secure the application.

---

## 📜 License
MIT License. See `LICENSE` for more information.
