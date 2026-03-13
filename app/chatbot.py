from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from config.config import Config

class RAGChatbot:
    """Handles the initialization of the LLM and the retrieval chains."""
    
    def __init__(self, retriever):
        self.retriever = retriever
        self.llm = self._initialize_llm()
        self.qa_chain = self._build_chain()
        
    def _initialize_llm(self):
        """Initializes the LLM based on available API keys in config."""
        if Config.GROQ_API_KEY:
            # Using Groq for ultra-fast inference
            return ChatGroq(
                api_key=Config.GROQ_API_KEY, 
                model_name=Config.GROQ_MODEL_NAME,
                temperature=0.3
            )
        elif Config.GEMINI_API_KEY:
            # Fallback to Gemini if Groq is not available
            return ChatGoogleGenerativeAI(
                google_api_key=Config.GEMINI_API_KEY, 
                model="gemini-pro",
                temperature=0.3
            )
        else:
            raise ValueError("No valid API key found for Groq or Gemini.")
            
    def _build_chain(self):
        """Builds the Conversational Retrieval Chain using LangChain's LCEL."""
        
        # 1. Prompt to contextualize the question based on history
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        
        history_aware_retriever = create_history_aware_retriever(
            self.llm, self.retriever, contextualize_q_prompt
        )

        # 2. Prompt for answering the actual question using retrieved context
        qa_system_prompt = (
            "You are an intelligent assistant to help answer questions about a specific YouTube video.\n"
            "Use the following pieces of retrieved context from the video's transcript to answer the question.\n"
            "If you don't know the answer or the context doesn't contain the information, just say that you don't know.\n"
            "Keep your answers clear, concise, and related to the context.\n\n"
            "{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        
        question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
        
        # 3. Combine both chains
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
        return rag_chain
        
    def ask(self, query: str, chat_history: list) -> dict:
        """
        Queries the RAG pipeline with a question and chat history.
        
        Args:
            query (str): The user's question.
            chat_history (list): List of BaseMessage objects.
            
        Returns:
            dict: The response from the chain including 'answer' and 'context'.
        """
        response = self.qa_chain.invoke(
            {"input": query, "chat_history": chat_history}
        )
        return response
