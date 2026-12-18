"""
Hybrid Retriever module for ClaimGuard AI.
Combines Qdrant Hybrid Search (Dense + BM25) with Cross-Encoder reranking.
Modeled after the professor's chat_hybrid.py.
"""

from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client.models import Filter

from src.config import (
    COLLECTION_NAME,
    CANDIDATE_K,
    TOP_N_RERANK,
)
from src.ingestion import get_client, get_embedding_models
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

        dense_embeddings, sparse_embeddings = get_embedding_models()
        self.vector_store = QdrantVectorStore(
            client=get_client(),
            embedding=dense_embeddings,
            sparse_embedding=sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            collection_name=self.collection_name,
        )

        self.base_retriever = self.vector_store.as_retriever(
            search_kwargs={"k": self.candidate_k}
        )

    def retrieve(self, query: str, top_n: Optional[int] = None, *,
                 filters: Optional[Filter] = None) -> List[Document]:
        """
        1. Fetches candidate_k documents using Hybrid search (Dense + BM25).
        2. Reranks using Cross-Encoder.
        3. Returns top_n most relevant documents with metadata & rerank_score.
        """
        retriever = self.base_retriever
        # Same filtered retriever as the invoice TP, before reranking.
        if filters is not None:
            retriever = self.vector_store.as_retriever(
                search_kwargs={"k": self.candidate_k, "filter": filters}
            )
        candidate_docs = retriever.invoke(query)
        reranked_docs = rerank_documents(query, candidate_docs, top_n=top_n or self.top_n)
        return reranked_docs

    def search_with_citations(self, query: str, top_n: Optional[int] = None, *,
                              filters: Optional[Filter] = None) -> Dict[str, Any]:
        """Returns structured citations suitable for tool outputs and display."""
        docs = self.retrieve(query, top_n=top_n, filters=filters)
        formatted_passages = []
        citations = []

        for i, doc in enumerate(docs, 1):
            source_file = doc.metadata.get("source_file", "Unknown Policy")
            page = doc.metadata.get("page", 0)
            location = "Line" if source_file.endswith(".json") else "Page"
            if location == "Line":
                # The original catalog index kept one-based line numbers under "page".
                page = doc.metadata.get("line_number", page)
            elif isinstance(page, int):
                page += 1
            score = doc.metadata.get("rerank_score", 0.0)
            passage = doc.page_content.strip()

            formatted_passages.append(
                f"[Source #{i} | {source_file} ({location} {page}) - Relevance: {score:.3f}]\n{passage}"
            )
            citations.append({
                "rank": i,
                "source_file": source_file,
                "page": page,
                "location": location,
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


def close_retriever():
    """Release the embedded index before starting another process."""
    global _default_retriever
    if _default_retriever is not None:
        _default_retriever.vector_store.client.close()
        _default_retriever = None


def active_store():
    return _default_retriever.vector_store if _default_retriever else None


if __name__ == "__main__":
    retriever = get_retriever()
    test_query = "What is the return window for an opened laptop and what are the restocking fees?"
    print(f"\n--- Testing Hybrid Retrieval & Reranker for: '{test_query}' ---")
    results = retriever.search_with_citations(test_query, top_n=3)
    for c in results["citations"]:
        print(f"\n[Rank {c['rank']}] {c['source_file']} (Page {c['page']}) Score: {c['relevance_score']}")
        print(c["text"][:250] + "...")
