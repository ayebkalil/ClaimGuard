"""
Central configuration for ClaimGuard AI.
Loads environment variables and sets up default paths, models, and parameters.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# LLM Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_API_KEY_BACKUP = os.getenv("GROQ_API_KEY_BACKUP", "").strip()
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# Vector Store & Embedding Configuration
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_STORAGE_DIR = Path(os.getenv("QDRANT_STORAGE_DIR", ROOT_DIR / "qdrant_storage"))
# Keep fine-tuned vectors separate from any existing base MiniLM collection.
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "novaretail_policies").removesuffix("_ft") + "_ft"

BASE_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FINE_TUNED_DIR = ROOT_DIR / "fine_tuning" / "claimguard_domain_embeddings"
DENSE_EMBEDDING_MODEL = str(FINE_TUNED_DIR)
SPARSE_EMBEDDING_MODEL = "Qdrant/bm25"
RERANKING_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Retrieval Parameters
CANDIDATE_K = 15      # Retrieved via hybrid search
TOP_N_RERANK = 5      # Final passages after Cross-Encoder

# Paths
DATA_DIR = ROOT_DIR / "data"
POLICIES_DIR = DATA_DIR / "policies"
ORDERS_DB_PATH = DATA_DIR / "real_orders_database.json"
TICKETS_PATH = DATA_DIR / "1000_real_customer_complaints.json"
# Use the fictional tickets and orders together for a screen-shared demo.
DEMO_MODE = os.getenv("CLAIMGUARD_DEMO") == "1"
if DEMO_MODE or not ORDERS_DB_PATH.exists():
    ORDERS_DB_PATH = DATA_DIR / "demo_orders.json"
if DEMO_MODE or not TICKETS_PATH.exists():
    TICKETS_PATH = DATA_DIR / "demo_tickets.json"
BENCHMARK_DIR = ROOT_DIR / "evaluation"
