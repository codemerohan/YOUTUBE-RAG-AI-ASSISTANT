# 🎥 YouTube Advanced RAG Assistant

An advanced, production-oriented Retrieval-Augmented Generation (RAG) system for chatting with YouTube videos. This application extracts video transcripts, groups them into timestamp-aware chunks, indexes them using hybrid retrieval, and applies advanced pipeline steps like query rewriting, reranking, and self-verification. All evaluation metrics, confidence scores, and sources are surfaced dynamically in a high-fidelity Streamlit interface.

---

## 🚀 Key Features

*   **Smart YouTube Transcript Loader**: Auto-extracts transcripts (including auto-generated ones), manages multilingual tracks, translates to English when necessary, and preserves detailed segment timestamps.
*   **Hybrid Retrieval (Dense + Sparse)**: Combines semantic dense retrieval (FAISS + HuggingFace Embeddings) with lexical sparse retrieval (BM25) using reciprocal rank fusion (RRF) for high recall.
*   **Cross-Encoder Reranking**: Re-orders retrieved transcript chunks using a cross-encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to prioritize relevant context.
*   **MMR-style Diversity**: Selects diverse transcript segments using Maximal Marginal Relevance (MMR) to prevent redundancy.
*   **Self-Verification & Fallbacks**: Synthesizes responses, then runs an Answer Verifier to check for unsupported claims or hallucinations. Fails gracefully to *"Insufficient evidence in transcript"* if confidence or support score is too low.
*   **Confidence Scoring Engine**: Computes a confidence percentage by blending semantic similarity, verification alignment, and cross-encoder relevance.
*   **Real-time RAG Evaluation**: Calculates context precision, context recall, faithfulness, and hallucination scores on-the-fly.
*   **Aesthetic Streamlit UI**: Includes a responsive layout with a confidence meter, retrieved source citations, latency breakdowns, and query variant analysis.

---

## 🛠️ Architecture Workflow

```mermaid
graph TD
    A[User YouTube URL] --> B[youtube_loader.py]
    B -->|Fetch/Translate Transcript| C[rag_pipeline.py]
    C -->|Chunk & Timestamp Metadata| D[vector_store.py]
    D -->|FAISS & local Indexing| E[hybrid_retriever.py]
    E -->|Sparse + Dense Fusion| F[reranker.py]
    F -->|Cross-Encoder Re-ordering| G[LLM Answer Synthesis]
    G --> H[verifier.py]
    H -->|Verify Claims & Hallucinations| I[confidence.py]
    I -->|Calculate Score| J[Streamlit UI Dashboard]
```

1. **Extraction**: `youtube_loader.py` retrieves the transcript using the `youtube-transcript-api`.
2. **Chunking**: `rag_pipeline.py` partitions the text into overlapping chunks, maintaining correct start/end timestamps.
3. **Indexing**: `vector_store.py` builds and persists a local FAISS index.
4. **Retrieval Planning**: `hybrid_retriever.py` generates query variants, performs hybrid searches, and diversifies outputs using MMR.
5. **Reranking**: `reranker.py` scores chunks with a HuggingFace Cross-Encoder.
6. **Synthesis**: The primary LLM (Groq Llama 3.1 or Gemini fallback) synthesizes the response.
7. **Verification**: `verifier.py` checks response claims against the source context.
8. **Observability**: `observability.py` records latency, queries, scores, and evaluations to a local structured JSONL file.

---

## 📂 Project Structure

```text
├── app/
│   ├── chatbot.py           # Handles conversational loops and message history
│   ├── confidence.py        # Algorithmic confidence scoring engine
│   ├── embeddings.py        # SentenceTransformer embedding configurations
│   ├── evaluation.py        # Context-based validation and evaluation metrics
│   ├── hybrid_retriever.py  # BM25 + FAISS hybrid retrieval & MMR diversification
│   ├── main.py              # Orchestration layer (AppOrchestrator)
│   ├── observability.py     # JSONL file logger and optional LangSmith tracing
│   ├── rag_pipeline.py      # Chunking pipeline and metadata processors
│   ├── reranker.py          # Cross-Encoder neural reranking module
│   ├── vector_store.py      # FAISS vector store managers
│   ├── verifier.py          # Answer self-verification agent
│   └── youtube_loader.py    # Robust transcript fetcher & parser
├── config/
│   └── config.py            # Global application parameter configurations
├── data/
│   ├── logs/                # Structured run logs (ignored by git)
│   └── vectorstore/         # Persisted local vector indexes (ignored by git)
├── frontend/
│   └── streamlit_app.py     # Streamlit UI dashboard and components
├── .env.example             # Template for API credentials and tracing configs
├── .gitignore               # Configured git exclusions
├── requirements.txt         # Pinned python project dependencies
└── README.md                # Project documentation
```

---

## ⚙️ Setup and Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/youtube-rag-ai-assistant.git
cd youtube-rag-ai-assistant
```

### 2. Configure Virtual Environment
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

### 4. Set Up Environment Variables
Create a `.env` file in the root directory:
```env
# Get your Groq API key from https://console.groq.com/keys
GROQ_API_KEY=gsk_your_groq_api_key_here

# Optional: Get your Gemini API key from https://aistudio.google.com/
GEMINI_API_KEY=your_gemini_api_key_here

# Optional: LangSmith Tracing
ENABLE_LANGSMITH_TRACING=false
LANGSMITH_PROJECT=youtube-rag-chatbot
OBSERVABILITY_LOG_PATH=data/logs/advanced_rag.jsonl
```

---

## 🖥️ Running the Application

Launch the Streamlit app from the root of the project:
```bash
python -m streamlit run frontend/streamlit_app.py
```

### Quick Usage Steps:
1. Enter any public YouTube video URL (e.g., `https://www.youtube.com/watch?v=EAR7De6Goz4`) in the sidebar.
2. Click **Process Video**. The backend will extract, chunk, embed, and index the transcript.
3. Start chatting! Ask detailed questions about the video's contents.
4. Toggle open the **Evaluation dashboard** or **Source citations** to view scores, latency, RRF weights, and exact transcript segments.

---

## 📝 Example Prompts

*   *What is the main concept explained in the video?*
*   *Summarize the key takeaways in 3 bullet points with timestamps.*
*   *What evidence does the speaker present to support their main argument?*
*   *Give me a detailed timeline of topics discussed.*

---

## 🛡️ License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
