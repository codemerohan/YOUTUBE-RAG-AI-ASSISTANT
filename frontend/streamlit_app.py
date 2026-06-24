import os
import sys
from dataclasses import asdict, is_dataclass

import streamlit as st

# Ensure the root directory is in sys.path to resolve imports.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.main import AppOrchestrator
from utils.helpers import is_valid_youtube_url


st.set_page_config(
    page_title="Advanced YouTube RAG",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stChatMessage { border-radius: 8px; }
    .metric-card {
        border: 1px solid #e6e8ec;
        border-radius: 8px;
        padding: 0.75rem;
        background: #ffffff;
    }
    .confidence-high { color: #047857; font-weight: 700; }
    .confidence-medium { color: #b45309; font-weight: 700; }
    .confidence-low { color: #b91c1c; font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)


def _to_dict(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return value
    return {}


def _confidence_class(label: str) -> str:
    return {
        "High": "confidence-high",
        "Medium": "confidence-medium",
        "Low": "confidence-low",
    }.get(label, "confidence-low")


def render_confidence(response: dict) -> None:
    confidence = _to_dict(response.get("confidence"))
    score = int(confidence.get("score", response.get("confidence_score", 0)) or 0)
    label = confidence.get("label", "Low")
    st.markdown(
        f'<span class="{_confidence_class(label)}">Confidence: {score}% ({label})</span>',
        unsafe_allow_html=True,
    )
    st.progress(score / 100)

    c1, c2, c3 = st.columns(3)
    c1.metric("Retrieval signal", f"{float(confidence.get('retrieval_signal', 0)):.2f}")
    c2.metric("Support signal", f"{float(confidence.get('support_signal', 0)):.2f}")
    c3.metric("Verifier signal", f"{float(confidence.get('verification_signal', 0)):.2f}")


def render_evaluation(response: dict) -> None:
    evaluation = _to_dict(response.get("evaluation"))
    if not evaluation:
        return

    st.markdown("#### RAG Evaluation")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Context Precision", f"{evaluation.get('context_precision', 0):.2f}")
    c2.metric("Context Recall", f"{evaluation.get('context_recall', 0):.2f}")
    c3.metric("Answer Relevancy", f"{evaluation.get('answer_relevancy', 0):.2f}")
    c4.metric("Faithfulness", f"{evaluation.get('faithfulness', 0):.2f}")
    c5.metric("Hallucination", f"{evaluation.get('hallucination_score', 0):.2f}")


def render_sources(response: dict) -> None:
    citations = response.get("citations") or []
    verification = response.get("verification") or {}

    if verification.get("unsupported_claims"):
        st.warning("Unsupported claims flagged: " + "; ".join(verification["unsupported_claims"]))

    if verification.get("rationale"):
        with st.expander("Verification rationale"):
            st.write(verification["rationale"])

    if citations:
        with st.expander("Source citations and retrieved chunks", expanded=False):
            for citation in citations:
                st.markdown(
                    f"**Chunk {citation.get('chunk_id')} | {citation.get('timestamp')}**"
                )
                st.caption(
                    "FAISS: {faiss} | BM25: {bm25} | Rerank: {rerank} | Hybrid: {hybrid} | MMR: {mmr}".format(
                        faiss=citation.get("faiss_score", "n/a"),
                        bm25=citation.get("bm25_score", "n/a"),
                        rerank=citation.get("rerank_score", "n/a"),
                        hybrid=citation.get("retrieval_score", "n/a"),
                        mmr="yes" if citation.get("mmr_selected") else "no",
                    )
                )
                st.markdown(citation.get("content", ""))
                st.divider()


def render_response_metadata(response: dict) -> None:
    render_confidence(response)
    st.caption(
        f"Latency: {response.get('latency_ms', 0)} ms | Retrieval: {response.get('retrieval_latency_ms', 0)} ms"
    )

    if response.get("standalone_query"):
        with st.expander("Query processing"):
            st.write("Standalone query:", response["standalone_query"])
            st.write("Query variants:", response.get("query_variants", []))

    render_sources(response)
    with st.expander("Evaluation dashboard"):
        render_evaluation(response)


if "messages" not in st.session_state:
    st.session_state.messages = []

if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = AppOrchestrator()
    st.session_state.index_loaded = False

if "current_video" not in st.session_state:
    st.session_state.current_video = None


def process_video() -> None:
    url = st.session_state.yt_url_input

    if not url:
        st.session_state.sidebar_error = "Please enter a YouTube URL."
        return

    if not is_valid_youtube_url(url):
        st.session_state.sidebar_error = "Invalid YouTube URL format."
        return

    st.session_state.sidebar_error = None
    with st.spinner("Extracting transcript, chunking, embedding, and indexing..."):
        success, message = st.session_state.orchestrator.initialize_video(url)
        if success:
            st.session_state.index_loaded = True
            st.session_state.current_video = url
            st.session_state.messages = []
            st.sidebar.success(message)
        else:
            st.session_state.sidebar_error = message


with st.sidebar:
    st.title("Advanced YouTube RAG")
    st.markdown("Hybrid retrieval, reranking, verification, confidence, and source attribution.")

    st.text_input("YouTube Video URL", key="yt_url_input", placeholder="https://www.youtube.com/watch?v=...")
    st.button("Process Video", on_click=process_video, use_container_width=True)

    if st.session_state.get("sidebar_error"):
        st.error(st.session_state.sidebar_error)

    st.divider()

    if st.button("Load Saved Index", use_container_width=True):
        with st.spinner("Loading saved index..."):
            st.session_state.index_loaded = st.session_state.orchestrator.load_existing_index()
        if not st.session_state.index_loaded:
            st.info("No saved index found yet. Process a YouTube video first.")

    if st.session_state.index_loaded:
        st.success("System ready")
        if st.session_state.current_video:
            st.caption(f"Loaded: {st.session_state.current_video}")
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    else:
        st.warning("Waiting for a processed video or saved index.")

    st.divider()
    st.markdown("### Example prompts")
    st.markdown("- What is the main concept explained in the video?")
    st.markdown("- Summarize the key takeaways in 3 points.")
    st.markdown("- What evidence supports that claim?")


st.title("YouTube Transcript Advanced RAG")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("response"):
            render_response_metadata(msg["response"])


if prompt := st.chat_input(
    "Ask a question about the video..." if st.session_state.index_loaded else "Please process a video first.",
    disabled=not st.session_state.index_loaded,
):
    st.chat_message("user").markdown(prompt)

    from langchain_core.messages import AIMessage, HumanMessage

    chat_history = []
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            chat_history.append(HumanMessage(content=msg["content"]))
        else:
            chat_history.append(AIMessage(content=msg["content"]))

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Running advanced RAG pipeline..."):
            try:
                response = st.session_state.orchestrator.get_answer(prompt, chat_history)
                answer = response.get("answer", "I couldn't generate an answer.")

                st.markdown(answer)
                render_response_metadata(response)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "context": response.get("context", []),
                        "response": response,
                    }
                )
            except Exception as exc:
                error_msg = f"Sorry, an error occurred: {exc}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Trigger hot-reload for youtube_loader.py fix

