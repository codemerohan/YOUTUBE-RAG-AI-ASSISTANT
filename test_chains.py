try:
    from langchain.chains.history_aware_retriever import create_history_aware_retriever
    print("history_aware_retriever ok")
except ImportError:
    print("history_aware_retriever failed")

try:
    from langchain.chains.retrieval import create_retrieval_chain
    print("retrieval_chain ok")
except ImportError:
    print("retrieval_chain failed")

try:
    from langchain.chains.combine_documents import create_stuff_documents_chain
    print("stuff_documents_chain ok")
except ImportError:
    print("stuff_documents_chain failed")
