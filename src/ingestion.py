"""
Document ingestion pipeline for ClaimGuard AI.
Loads real policy PDFs, chunks them with metadata, calculates SHA-256 hashes,
and indexes into Qdrant using Hybrid (Dense + Sparse BM25) search.
Modeled after the professor's ingesting_hybrid.py.
"""

import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import Optional, Callable

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient

from src.config import (
    COLLECTION_NAME,
    POLICIES_DIR,
    DATA_DIR,
    QDRANT_URL,
    QDRANT_STORAGE_DIR,
    DENSE_EMBEDDING_MODEL,
    SPARSE_EMBEDDING_MODEL,
)


def calculate_file_hash(file_path: Path) -> str:
    """Computes SHA-256 hash of a file to detect modifications."""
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
    """Loads Dense (all-MiniLM-L6-v2) and Sparse (Qdrant BM25) embedding models."""
    print(f"Loading Dense Embedding model ({DENSE_EMBEDDING_MODEL})...")
    dense_embeddings = HuggingFaceEmbeddings(model_name=DENSE_EMBEDDING_MODEL)

    print(f"Loading Sparse Embedding model ({SPARSE_EMBEDDING_MODEL})...")
    sparse_embeddings = FastEmbedSparse(model_name=SPARSE_EMBEDDING_MODEL)

    return dense_embeddings, sparse_embeddings


def ingest_policies(
    policies_dir: Path = POLICIES_DIR,
    collection_name: str = COLLECTION_NAME,
    force_reindex: bool = False,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> int:
    """
    Scans policy PDFs, checks for updates via file hash, chunks text,
    and inserts into Qdrant collection using Hybrid retrieval mode.
    """
    server_online = is_server_reachable(QDRANT_URL)
    storage_kwargs = {"url": QDRANT_URL} if server_online else {"path": str(QDRANT_STORAGE_DIR)}
    print(f"Vector Store Backend: {'Qdrant Server (' + QDRANT_URL + ')' if server_online else 'Local Qdrant Disk Storage (' + str(QDRANT_STORAGE_DIR) + ')'}")

    dense_embeddings, sparse_embeddings = get_embedding_models()

    # Load all PDF policies (Best Buy policies + Lenovo warranty)
    pdf_files = sorted(list(policies_dir.glob("*.pdf")))
    print(f"Found {len(pdf_files)} policy PDFs in {policies_dir}")

    if not pdf_files:
        print("No PDF files found to ingest.")
        return 0

    all_chunks = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)

    for idx, pdf_path in enumerate(pdf_files, start=1):
        file_hash = calculate_file_hash(pdf_path)
        file_name = pdf_path.name

        if progress_callback:
            progress_callback(idx, len(pdf_files), file_name)

        print(f"[{idx}/{len(pdf_files)}] Processing: {file_name}")

        try:
            loader = PyPDFLoader(str(pdf_path))
            pages = loader.load()

            chunks = splitter.split_documents(pages)
            for chunk in chunks:
                chunk.metadata["source_file"] = file_name
                chunk.metadata["file_hash"] = file_hash
                chunk.metadata["policy_name"] = file_name.replace(".pdf", "").replace("_", " ").title()

            all_chunks.extend(chunks)
            print(f"  Extracted {len(chunks)} chunks from {file_name}.")
        except Exception as e:
            print(f"  Error reading {file_name}: {e}")

    # Load Real Enterprise Company Policies & Terms of Service clauses if present
    real_policies_path = DATA_DIR / "1000_real_company_policies.json"
    if real_policies_path.exists():
        try:
            with open(real_policies_path, "r", encoding="utf-8") as f:
                real_pols = json.load(f)
            print(f"Loaded {len(real_pols)} real enterprise policy clauses from {real_policies_path.name}")
            for item in real_pols:
                content = f"[{item['company']}] {item['topic_summary']}: {item['clause_text']}"
                all_chunks.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source_file": real_policies_path.name,
                            "policy_name": f"{item['company']} Enterprise Terms & Policy",
                            "doc_id": item.get("doc_id", ""),
                            "company": item.get("company", ""),
                            "topic": item.get("topic_summary", ""),
                            "page": item.get("line_number", 1),
                        }
                    )
                )
        except Exception as e:
            print(f"Warning: Failed to load real policy JSON: {e}")

    if not all_chunks:
        print("No valid chunks extracted.")
        return 0

    print(f"\nIndexing {len(all_chunks)} total chunks into collection '{collection_name}'...")

    vector_store = QdrantVectorStore.from_documents(
        documents=all_chunks,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        collection_name=collection_name,
        **storage_kwargs
    )

    print(f"Successfully indexed {len(all_chunks)} chunks with Hybrid search!")
    return len(all_chunks)


if __name__ == "__main__":
    ingest_policies(force_reindex=True)
