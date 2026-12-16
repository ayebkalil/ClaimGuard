"""
Reranker module for ClaimGuard AI.
Uses a Cross-Encoder to re-score candidate policy documents retrieved via Hybrid search.
The rerank method is copied from labs/exercise metadata/reranker.py.
"""

from typing import List, Optional
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from src.config import RERANKING_MODEL


class ClaimGuardReranker:
    def __init__(self, model_name: str = RERANKING_MODEL):
        print(f"Loading Cross-Encoder Reranker ({model_name})...")
        self.model_name = model_name
        self.encoder = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_n: int = 5,
    ) -> List[Document]:
        """
        Re-ranks a list of candidate documents against the query.
        Returns the top_n most relevant documents with rerank_score attached to metadata.
        """
        if not documents:
            return []

        # Prepare pairs for cross-encoding [query, document_text]
        pairs = [[query, doc.page_content] for doc in documents]
        scores = self.encoder.predict(pairs)

        # Attach score to document metadata
        for score, doc in zip(scores, documents):
            doc.metadata["rerank_score"] = float(score)

        # Sort documents by score descending
        scored_docs = sorted(zip(scores, documents), key=lambda x: x[0], reverse=True)
        top_docs = [doc for _, doc in scored_docs[:top_n]]

        return top_docs


_default_reranker: Optional[ClaimGuardReranker] = None


def get_reranker() -> ClaimGuardReranker:
    global _default_reranker
    if _default_reranker is None:
        _default_reranker = ClaimGuardReranker()
    return _default_reranker


def rerank_documents(
    query: str,
    documents: List[Document],
    top_n: int = 5,
) -> List[Document]:
    """Helper function to rerank documents directly using default reranker."""
    reranker = get_reranker()
    return reranker.rerank(query, documents, top_n=top_n)


if __name__ == "__main__":
    test_docs = [
        Document(page_content="Best Buy offers standard 15 calendar days for returns."),
        Document(page_content="Cell phones have a $45 restocking fee upon return."),
        Document(page_content="The weather today is cloudy with rain in Seattle."),
    ]
    test_query = "What is the return window for a laptop?"
    print(f"\nQuery: {test_query}\n")
    reranked = rerank_documents(test_query, test_docs, top_n=2)
    for i, doc in enumerate(reranked, 1):
        print(f"Rank {i} (Score: {doc.metadata.get('rerank_score', 0):.4f}): {doc.page_content}")
