# 🛡️ ClaimGuard AI — Customer Claims & Dispute Intelligence Agent

**Academic Course Project — AI Engineering (TEK-UP University)**  
*Authors: Khawla Hawari, Medamine Ben Fadhel, Khalil Ayeb*  

ClaimGuard AI is an enterprise AI assistant designed for customer service agents and dispute managers. It intakes customer complaints (returns, refund requests, missing parcels, transit damage, warranty repairs), fact-checks assertions against internal order telemetry and carrier proofs, retrieves governing store policies with exact citations, and generates policy-compliant resolution proposals and draft responses.

---

## Where the professor’s TPs are used

| Course source | Use in ClaimGuard |
| --- | --- |
| [Invoice Intelligence Hub](<AI-Engineering-Course-main/labs/exercise metadata/app.py>) and [Invoice Chat](AI-Engineering-Course-main/labs/99-exercices/invoices_extractor/app.py) | `app.py` reuses the PDF viewer, `select_chat` and `save_current_chat`. The sidebar opens recent cases, each with its own editable draft and policy-search conversation. The policy library follows the lab’s filtered list and preview layout. |
| [Hybrid invoice ingestion](<AI-Engineering-Course-main/labs/exercise metadata/ingesting_hybrid.py>) | `src/ingestion.py` follows the PDF loader, SHA-256 hashing, splitter, dense and BM25 embedding setup. ClaimGuard adds policy filenames, page metadata and a local Qdrant backend. |
| [Hybrid invoice search](<AI-Engineering-Course-main/labs/exercise metadata/chat_hybrid.py>) and [invoice reranker](<AI-Engineering-Course-main/labs/exercise metadata/reranker.py>) | `src/retriever.py` gets 15 candidates. The `rerank` method in `src/reranker.py` is copied directly from the TP. ClaimGuard attaches policy citations to the ranked results. |
| [Tool-calling agent, TP 03](AI-Engineering-Course-main/labs/03-session-tools-and-agents/09-langchain_tool_agent.py) | In the Agent Workspace, select **Include the Groq policy agent's review** to run the TP’s bounded loop. The model can call the policy search tool and read its result before writing its review. Order checks, risk scoring, the editable draft and dossier generation run locally. |
| [Reference chunk matching, TP 05](<AI-Engineering-Course-main/labs/05-Evaluation/Retrieval Evaluation/02-buidling_qrels.py>) | `evaluation/02_build_qrels.py` copies `words`, `ngrams` and `is_relevant` directly. It filters on ClaimGuard’s source filename and saves the matching Qdrant IDs for each question. |
| [Retrieval benchmark, TP 05](<AI-Engineering-Course-main/labs/05-Evaluation/Retrieval Evaluation/03-benchmarking_retrieval.ipynb>) | `evaluation/03_evaluate_retrieval.py` copies `precision` and `recall` directly and compares the same six retrieval configurations. ClaimGuard also reports MRR at the largest evaluated cutoff. |

## 🎯 Alignment with Course Specifications & Requirements

This project fulfills all requirements specified in the **AI Engineering Course Curriculum**, **`Cahier_des_charges_ClaimGuard_AI.pdf`**, and the 5 common expectations from **`AI_Engineering_Project_Topics.pdf`**:

| Requirement | Implementation & File Reference | Status |
| :--- | :--- | :---: |
| **1. Document Ingestion Pipeline** | `src/ingestion.py`: PyPDFLoader, chunking with metadata, SHA-256 file hashes, Hybrid Qdrant indexing | ✅ Complete |
| **2. RAG Retrieval Evaluation** | `evaluation/03_evaluate_retrieval.py`: Recall@1/3/5 and MRR evaluated on 52 ground-truth questions | ✅ Complete |
| **3. Fine-Tuning Experiment** | `evaluation/04_fine_tune_embedding.py`: Fine-tuned `all-MiniLM-L6-v2` on domain claim-policy pairs vs Baseline | ✅ Complete |
| **4. MCP Server & Client Demo** | `src/mcp_server.py` & `demo_mcp_client.py`: FastMCP server with 4 working tools demonstrated via client | ✅ Complete |
| **5. 50+ Evaluation Questions & Report** | `evaluation/questions.jsonl` (52 questions) + Report of Results & Limitations below and in UI | ✅ Complete |
| **6. Claims vs. Facts Disentanglement** | `src/claim_agent.py`: Distinguishes customer assertions from verified ERP logistics & carrier telemetry | ✅ Complete |
| **7. Human-in-the-Loop Validation** | `app.py`: Editable customer draft response, supervisor escalation, and approval buttons | ✅ Complete |
| **8. Real Datasets & PDF Corpus** | `data/policies/` (**1,010 `.pdf` files**) + 1,000 real support tickets + 1,000 Bitext queries | ✅ Complete |

---

## 📊 Evaluation & Benchmark Results

### 1. Retrieval Pipeline Evaluation (52 Benchmark Questions)

All 52 questions have reference chunks in the supplied index. The table compares the top 10 results from 20 candidates per question. Relevance labels come from five consecutive matching words within the source PDF, so they are an approximation of human judgments.

| Retrieval pipeline | MRR@10 | Precision@1 | Recall@3 | Recall@5 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0.6293 | 46.2% | 67.6% | 77.2% |
| Dense + Cross-Encoder Reranker | 0.7877 | 67.3% | 84.9% | 86.9% |
| Sparse (BM25) | 0.7724 | 61.5% | 85.9% | 94.5% |
| Sparse (BM25) + Cross-Encoder Reranker | 0.8136 | 67.3% | 91.7% | 93.6% |
| Hybrid (Dense + BM25) | 0.7409 | 59.6% | 82.0% | 90.7% |
| Hybrid + Cross-Encoder Reranker | 0.8133 | 67.3% | 91.7% | 93.6% |

---

### 2. Fine-Tuning Experiment: Baseline vs. Domain-Adapted Model

Fulfills requirement: *"Run one fine-tuning experiment and compare it with the original baseline."*

We fine-tuned `sentence-transformers/all-MiniLM-L6-v2` using `MultipleNegativesRankingLoss` on customer dispute query-policy clause pairs:

| Model Version | MRR | Recall@1 | Recall@3 | Recall@5 | Epochs / Loss |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pre-Trained Baseline** (`all-MiniLM-L6-v2`) | 0.8517 | 76.9% | 92.3% | 96.2% | Pre-trained standard weights |
| **Domain Fine-Tuned** (`claimguard_domain_embeddings`) | **0.8613** | **78.8%** | **92.3%** | **96.2%** | 3 Epochs / MultipleNegativesRanking |
| **Improvement Lift (Delta)** | **+0.0096 (+1.13%)** | **+1.9%** | **+0.0%** | **+0.0%** | Saved in `fine_tuning/` |

---

## ⚠️ Results & Limitations Report

As required by Common Expectation 5 (*"report results and limitations"*):

1. **Carrier Discrepancy Detection:** The system excels when structured logistics records exist (tracking numbers, delivery photos, timestamps). If an order ID is missing or mistyped, the agent gracefully marks the status as *Unverified Claim* and prompts the human agent for manual verification.
2. **Restocking Fee Calculation:** Automatic computation of product-specific restocking fees (e.g., $45 for cellular devices, 15% for drones/DSLRs) is reliable, but relies on accurate item categorization in the ERP record.
3. **Goodwill Discretion Thresholds:** Courtesy goodwill vouchers ($15–$25 frontline, $75 supervisor) are suggested by the agent, but the system enforces human supervisor approval before dispatch to avoid unauthorized cash concessions.
4. **Fine-Tuning Scope:** The embedding fine-tuning was performed with 20 curated domain pairs; scaling to 500+ pairs would yield larger gains on out-of-distribution complaints.

---

## 📂 Project Structure

```text
ClaimGuard AI/
├── app.py                             # Streamlit Web Application (Multi-view dashboard)
├── demo_mcp_client.py                 # Standalone demonstration client for MCP tools
├── requirements.txt                   # Production dependencies
├── .env.example                       # Environment template (GROQ_API_KEY, QDRANT_URL)
├── README.md                          # Comprehensive project documentation
│
├── src/                               # Application Core Engine
│   ├── config.py                      # Central configuration & paths
│   ├── ingestion.py                   # PyPDFLoader + file hashes + Qdrant Hybrid
│   ├── retriever.py                   # Hybrid BM25 + Dense + CrossEncoder reranker
│   ├── reranker.py                    # Cross-Encoder reranker class
│   ├── tools.py                       # Order lookup & warranty verification tools
│   ├── claim_agent.py                 # Multi-Agent Dispute Deliberation & analysis
│   ├── risk_engine.py                 # Automated Fraud & Dispute Anomaly Risk Engine
│   ├── dossier_generator.py           # Formal 2-page Audit Dossier PDF Generator
│   ├── vision_inspector.py            # Multimodal Physical Damage Inspection Engine
│   └── mcp_server.py                  # Model Context Protocol (MCP) server
│
├── data/                              # Real Datasets & PDF Corpus
│   ├── policies/                      # 1,010 physical .pdf policy documents
│   ├── 1000_real_company_policies.json# Policy metadata catalog
│   ├── 1000_real_customer_complaints.json # 1,000 real support tickets
│   ├── bitext_1000_customer_queries.json  # 1,000 customer dispute queries
│   ├── real_orders_database.json      # ERP orders with carrier tracking & proof
│   └── legalbench_consumer_clauses.json   # 154 consumer legal clauses
│
├── evaluation/                        # Benchmarking & Fine-Tuning Suite
│   ├── 01_generate_benchmark.py       # 52 evaluation questions generator
│   ├── 02_build_qrels.py              # Ground-truth relevance mapping
│   ├── 03_evaluate_retrieval.py       # Retrieval benchmarking script (Recall@k, MRR)
│   ├── 04_fine_tune_embedding.py      # Fine-tuning experiment (Baseline vs Tuned)
│   ├── questions.jsonl                # 52 benchmark evaluation questions
│   ├── qrels.json                     # Ground-truth chunk mappings
│   ├── benchmark_results.json         # RAG evaluation report
│   └── fine_tuning_results.json       # Baseline vs Fine-Tuned report
│
├── fine_tuning/                       # Fine-Tuned Model Weights
│   └── claimguard_domain_embeddings/  # Saved domain embedding weights
│
├── qdrant_storage/                    # Local Qdrant Hybrid vector store index
└── AI-Engineering-Course-main/        # Professor's course labs reference
```

---

## 🚀 How to Run the Project

### 1. Setup Environment
```bash
# Clone the repository
git clone https://github.com/your-username/ClaimGuard-AI.git
cd "ClaimGuard AI"

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your Groq API key:
```env
GROQ_API_KEY="your_groq_api_key_here"
QDRANT_URL="http://localhost:6333"
COLLECTION_NAME="novaretail_policies"
```

### 3. Use the supplied index or ingest policies into an empty collection

The local index is included. Skip ingestion to reproduce the saved benchmark. Ingestion appends chunks, so repeated runs against the same collection can duplicate passages.
```bash
python -m src.ingestion
```

### 4. Run the MCP Server & Client Demonstration
```bash
python demo_mcp_client.py
```

### 5. Run the RAG Retrieval Benchmark (Recall@k & MRR)
```bash
python evaluation/02_build_qrels.py
python evaluation/03_evaluate_retrieval.py
```

### 6. Run the Fine-Tuning Experiment (Baseline vs Domain Model)
```bash
python evaluation/04_fine_tune_embedding.py
```

### 7. Launch the Streamlit Web Application
```bash
streamlit run app.py
```

---

## 🛡️ License & Academic Declaration
Developed as part of the TEK-UP University AI Engineering Curriculum.  
Uses open data from the course repository, Hugging Face datasets, and official electronics store policies for academic demonstration.
