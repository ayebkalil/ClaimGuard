"""
Document ingestion pipeline for ClaimGuard AI.
Loads real policy PDFs, chunks them with metadata, calculates SHA-256 hashes,
and indexes into Qdrant using Hybrid (Dense + Sparse BM25) search.
Modeled after the professor's ingesting_hybrid.py.
"""

import hashlib
import json
from uuid import NAMESPACE_URL, uuid5
import urllib.request
from pathlib import Path
from typing import Optional, Callable

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from src.config import (
    COLLECTION_NAME,
    POLICIES_DIR,
    DATA_DIR,
    QDRANT_URL,
    QDRANT_STORAGE_DIR,
    DENSE_EMBEDDING_MODEL,
    FINE_TUNED_DIR,
    SPARSE_EMBEDDING_MODEL,
)


def calculate_file_hash(file_path):
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest()


def is_server_reachable(url: str) -> bool:
    """Tests if a remote Qdrant server is reachable."""
    try:
        req = urllib.request.Request(f"{url}/collections", headers={"User-Agent": "ClaimGuard/1.0"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def get_embedding_models():
    """Use the same local fine-tuned MiniLM for documents and queries."""
    if not (FINE_TUNED_DIR / "model.safetensors").is_file():
        raise FileNotFoundError("Train MiniLM with python evaluation/04_fine_tune_embedding.py, then run python -m src.ingestion.")
    print(f"Loading Dense Embedding model ({DENSE_EMBEDDING_MODEL})...")
    dense_embeddings = HuggingFaceEmbeddings(model_name=DENSE_EMBEDDING_MODEL)

    print(f"Loading Sparse Embedding model ({SPARSE_EMBEDDING_MODEL})...")
    sparse_embeddings = FastEmbedSparse(model_name=SPARSE_EMBEDDING_MODEL)

    return dense_embeddings, sparse_embeddings


def get_client():
    if is_server_reachable(QDRANT_URL):
        return QdrantClient(url=QDRANT_URL)
    return QdrantClient(path=str(QDRANT_STORAGE_DIR))


def indexed_sources(client, collection_name):
    """Read the TP file hashes in one scan, including older records without a hash."""
    sources = {}
    offset = None
    while True:
        points, offset = client.scroll(collection_name, limit=200, offset=offset, with_payload=["metadata"])
        for point in points:
            meta = point.payload.get("metadata", {})
            key = meta.get("source_file")
            sources.setdefault(key, {})[point.id] = (meta.get("file_hash"), meta.get("chunk_count"), meta.get("model_hash"))
        if offset is None:
            return sources


def ingest_policies(
    policies_dir: Path = POLICIES_DIR,
    collection_name: str = COLLECTION_NAME,
    force_reindex: bool = False,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    vector_store=None,
) -> int:
    """TP 04 and the invoice TP, using one Qdrant client for local storage."""
    catalog = DATA_DIR / "1000_real_company_policies.json"
    files = sorted(policies_dir.glob("*.pdf"))
    # The catalog already contains the text of the POL- PDF exports.
    if policies_dir == POLICIES_DIR and catalog.exists():
        records = json.loads(catalog.read_text(encoding="utf-8"))
        exports = {item.get("filename") for item in records}
        files = [p for p in files if p.name not in exports] + [catalog]

    own_client = vector_store is None
    client = get_client() if own_client else vector_store.client
    try:
        if vector_store is None:
            dense_embeddings, sparse_embeddings = get_embedding_models()
            if not client.collection_exists(collection_name):
                client.create_collection(
                    collection_name=collection_name,
                    vectors_config=models.VectorParams(
                        size=len(dense_embeddings.embed_query("policy")), distance=models.Distance.COSINE),
                    sparse_vectors_config={QdrantVectorStore.SPARSE_VECTOR_NAME: models.SparseVectorParams()},
                )
            vector_store = QdrantVectorStore(
                client=client, collection_name=collection_name, embedding=dense_embeddings,
                sparse_embedding=sparse_embeddings, retrieval_mode=RetrievalMode.HYBRID,
            )

        sources = indexed_sources(client, collection_name)
        model_hash = calculate_file_hash(FINE_TUNED_DIR / "model.safetensors")
        splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
        count = 0
        for i, path in enumerate(files, 1):
            if progress_callback:
                progress_callback(i, len(files), path.name)
            file_hash = calculate_file_hash(path)
            previous = sources.get(path.name, {})
            if not force_reindex and set(previous.values()) == {(file_hash, len(previous), model_hash)}:
                continue

            if path == catalog:
                chunks = []
                for item in records:
                    topic = item.get("topic_summary") or item.get("topic", "")
                    chunks.append(Document(
                        page_content=f"[{item['company']}] {topic}: {item['clause_text']}",
                        metadata={"company": item["company"], "topic": topic, "doc_id": item["doc_id"],
                                  "line_number": int(item["line_number"])},
                    ))
            else:
                loader = PyPDFLoader(str(path))
                documents = loader.load()
                chunks = splitter.split_documents(documents)

            if not chunks:
                continue
            for chunk in chunks:
                chunk.metadata.update({"model_hash": model_hash, "embedding_model": FINE_TUNED_DIR.name,
                                       "file_hash": file_hash, "source_file": path.name, "chunk_count": len(chunks),
                                       "policy_name": path.stem.replace("_", " ").title()})
            # Stable IDs allow retries. Retire old chunks only after a successful upsert.
            ids = [str(uuid5(NAMESPACE_URL, f"{path.name}:{file_hash}:{j}")) for j in range(len(chunks))]
            vector_store.add_documents(chunks, ids=ids)
            stale = set(previous).difference(ids)
            if stale:
                client.delete(collection_name, points_selector=list(stale), wait=True)
            count += len(chunks)
        return count
    finally:
        if own_client:
            client.close()


if __name__ == "__main__":
    print("Changed policy chunks:", ingest_policies())
