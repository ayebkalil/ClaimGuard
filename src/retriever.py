"""
Hybrid Retriever module for ClaimGuard AI.
Combines Qdrant Hybrid Search (Dense + BM25) with Cross-Encoder reranking.
Modeled after the professor's chat_hybrid.py.
"""

from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import (
    COLLECTION_NAME,
    QDRANT_URL,
    QDRANT_STORAGE_DIR,
    DENSE_EMBEDDING_MODEL,
    SPARSE_EMBEDDING_MODEL,
    CANDIDATE_K,
    TOP_N_RERANK,
)
from src.ingestion import is_server_reachable
from src.reranker import rerank_documents


class ClaimGuardRetriever:
    def __init__(
        self,
        collection_name: str = COLLECTION_NAME,
        candidate_k: int = CANDIDATE_K,
        top_n: int = TOP_N_RERANK,
    ):
        self.collection_name = collection_name
        self.candidate_k = candidate_k
        self.top_n = top_n

        dense_embeddings = HuggingFaceEmbeddings(model_name=DENSE_EMBEDDING_MODEL)
        sparse_embeddings = FastEmbedSparse(model_name=SPARSE_EMBEDDING_MODEL)

        server_online = is_server_reachable(QDRANT_URL)
        storage_kwargs = {"url": QDRANT_URL} if server_online else {"path": str(QDRANT_STORAGE_DIR)}

        self.vector_store = QdrantVectorStore.from_existing_collection(
            embedding=dense_embeddings,
            sparse_embedding=sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            collection_name=self.collection_name,
            **storage_kwargs,
        )

        self.base_retriever = self.vector_store.as_retriever(
            search_kwargs={"k": self.candidate_k}
        )

    def retrieve(self, query: str, top_n: Optional[int] = None) -> List[Document]:
        """
        1. Fetches candidate_k documents using Hybrid search (Dense + BM25).
        2. Reranks using Cross-Encoder.
        3. Returns top_n most relevant documents with metadata & rerank_score.
        """
        n = top_n or self.top_n
        candidates = self.base_retriever.invoke(query)
        if not candidates:
            return []
        reranked = rerank_documents(query, candidates, top_n=n)
        return reranked

    def search_with_citations(self, query: str, top_n: Optional[int] = None) -> Dict[str, Any]:
        """Returns structured citations suitable for tool outputs and display."""
        docs = self.retrieve(query, top_n=top_n)
        formatted_passages = []
        citations = []

        for i, doc in enumerate(docs, 1):
            source_file = doc.metadata.get("source_file", "Unknown Policy")
            page = doc.metadata.get("page", 1)
            score = doc.metadata.get("rerank_score", 0.0)
            passage = doc.page_content.strip()

            formatted_passages.append(
                f"[Source #{i} | {source_file} (Page {page + 1 if isinstance(page, int) else page}) - Relevance: {score:.3f}]\n{passage}"
            )
            citations.append({
                "rank": i,
                "source_file": source_file,
                "page": page + 1 if isinstance(page, int) else page,
                "relevance_score": round(score, 3),
                "text": passage
            })

        return {
            "query": query,
            "context_text": "\n\n".join(formatted_passages),
            "citations": citations,
            "raw_documents": docs
        }


# Global singleton retriever instance
_default_retriever: Optional[ClaimGuardRetriever] = None


def get_retriever() -> ClaimGuardRetriever:
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = ClaimGuardRetriever()
    return _default_retriever


if __name__ == "__main__":
    retriever = get_retriever()
    test_query = "What is the return window for an opened laptop and what are the restocking fees?"
    print(f"\n--- Testing Hybrid Retrieval & Reranker for: '{test_query}' ---")
    results = retriever.search_with_citations(test_query, top_n=3)
    for c in results["citations"]:
        print(f"\n[Rank {c['rank']}] {c['source_file']} (Page {c['page']}) Score: {c['relevance_score']}")
        print(c["text"][:250] + "...")
