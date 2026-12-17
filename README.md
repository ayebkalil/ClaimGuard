# ClaimGuard AI

TEK-UP University · AI Engineering
Khawla Hawari, Medamine Ben Fadhel, Khalil Ayeb

ClaimGuard helps a support employee inspect a complaint, compare it with the order record, look up policy passages and edit a reply. A person reviews the draft. Approval and escalation are recorded for the current Streamlit session.

[Rapport technique](RAPPORT.md) · [Présentation et démonstration Jupyter](ClaimGuard_AI_Walkthrough.ipynb)

## Run on Windows

Use Python 3.12 in the project directory. The first run downloads the embedding model, BM25 resources and the Cross-Encoder. Keep your API key in a local `.env` file. The example file shows its format. Groq is needed for the optional policy review, generated answers and live generation benchmarks.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.ingestion
python demo_mcp_client.py
python -m streamlit run app.py
```

A fresh checkout uses four fictional tickets and three orders. The original local exports take priority when present. The catalog supplies the 1,000 company clauses. The local workspace also contains PDF exports of these clauses, which ingestion skips to avoid indexing them twice.

The app uses the configured Qdrant server when reachable. Embedded Qdrant locks its directory while a process uses it. Run the CLI demos and benchmarks before starting Streamlit, or stop Streamlit first. Set `QDRANT_STORAGE_DIR` to use a different local index.

## Demonstration

1. In **Claim workspace**, search by ticket ID, customer or product. The arrows move between tickets. Review the order details and choose **Analyze claim**. Try TCK-4 on the demo dataset to see a missing order. Use **Custom claim** to enter a message and order ID manually.
2. Try **Policy search** with “What is the standard return window for consumer electronics at Best Buy?” Select **Generate an answer with Groq** to use the TP 05 prompt. Check the source files and pages.
3. Edit the draft in **Customer response**, approve it for review, and reopen the case from the sidebar. The downloaded dossier records the initial analysis. The text download includes your edits.
4. Use **Complaint explorer** to filter tickets and send one to the workspace. **Dispute analytics** calculates ticket counts and priority shares from the same data. The carrier chart and expanded operational metrics use sample figures.
5. Open **RAG evaluation** to compare retrieval methods, inspect generated answers and review Ragas coverage, means and errors. Open the notebook in Jupyter from the project root. It includes the same tests and a demonstration of the separate MCP server.

## Reproduce the evaluations

```powershell
python evaluation/02_build_qrels.py
python evaluation/03_evaluate_retrieval.py
python evaluation/05_evaluate_generation.py
python evaluation/06_ragas.py --limit 52
python test_all_systems.py
```

Run `python evaluation/01_generate_benchmark.py` to restore the 52 measured questions in `questions.jsonl` from `curated_questions.json`. To create new questions, run `python evaluation/01_generate_benchmark.py --pdf data/policies/novaretail_return_refund_policy.pdf`. Review the separate candidates file and assign unique IDs before adding any to the benchmark.

Rebuild the reference IDs after changing the index. The bundled scores describe the original 1,105-chunk snapshot. It contains an older edition of the company catalog with different IDs. A rebuilt collection can yield different rankings.

The [baseline](evaluation/baseline/) preserves the original questions, references, generations, scores and two-question Ragas sample. The [technical report](RAPPORT.md) compares both reference sets. Step 05 reuses answers when the question, model, sources and contexts match. For reference edits only, use the following commands to keep retrieval and generation fixed.

```powershell
python evaluation/01_generate_benchmark.py
python evaluation/05_evaluate_generation.py --rescore
python evaluation/06_ragas.py --limit 52
```

Step 06 uses the TP 05 judge and five metrics. It saves each score in [ragas_results.csv](evaluation/ragas_results.csv). The [summary](evaluation/ragas_summary.csv) reports the mean of available scores, count, failures and pending questions per metric. Only rows with all five scores are complete. The original two-question comparison uses Q001 and Q002 only.

Groq quota can make a full run take several days. Run one copy at a time from the project root. After an interruption, repeat step 06 to skip saved scores for unchanged inputs and retry missing scores. Use `--limit 2` for the TP sample. The optional embedding experiment in `04_fine_tune_embedding.py` has its own small evaluation corpus.

## Where the professor’s TPs are used

| Course source | Use in ClaimGuard |
| --- | --- |
| [Question creation, TP 05](<AI-Engineering-Course-main/labs/05-Evaluation/Retrieval Evaluation/01-generate_questions.py>) | The optional PDF generator uses the TP’s `Question`, `QuestionList` and `normalize`. It asks for JSON output and checks that each proposed passage occurs on the cited page. |
| [Invoice Intelligence Hub](<AI-Engineering-Course-main/labs/exercise metadata/app.py>) and [Invoice Chat](AI-Engineering-Course-main/labs/99-exercices/invoices_extractor/app.py) | `app.py` reuses the PDF viewer, `select_chat` and `save_current_chat`. The sidebar opens recent cases, each with its own editable draft and policy-search conversation. The policy library follows the lab’s filtered list and preview layout. |
| [Hybrid invoice ingestion](<AI-Engineering-Course-main/labs/exercise metadata/ingesting_hybrid.py>) | `src/ingestion.py` follows the PDF loader, SHA-256 hashing, splitter, dense and BM25 embedding setup. ClaimGuard adds policy filenames, page metadata and a local Qdrant backend. |
| [Hybrid invoice search](<AI-Engineering-Course-main/labs/exercise metadata/chat_hybrid.py>) and [invoice reranker](<AI-Engineering-Course-main/labs/exercise metadata/reranker.py>) | `src/retriever.py` gets 15 candidates. The `rerank` method in `src/reranker.py` is copied directly from the TP. ClaimGuard attaches policy citations to the ranked results. |
| [Tool-calling agent, TP 03](AI-Engineering-Course-main/labs/03-session-tools-and-agents/09-langchain_tool_agent.py) | In the Agent Workspace, select **Include the Groq policy agent's review** to run the TP’s bounded loop. The TP’s `execute_tool` is reused directly. The model can call the policy search tool and read its result before writing its review. Order checks, risk scoring, the editable draft and dossier generation run locally. |
| [Reference chunk matching, TP 05](<AI-Engineering-Course-main/labs/05-Evaluation/Retrieval Evaluation/02-buidling_qrels.py>) | `evaluation/02_build_qrels.py` copies `words`, `ngrams` and `is_relevant` directly. It filters on ClaimGuard’s source filename and saves the matching Qdrant IDs for each question. |
| [Retrieval benchmark, TP 05](<AI-Engineering-Course-main/labs/05-Evaluation/Retrieval Evaluation/03-benchmarking_retrieval.ipynb>) | `evaluation/03_evaluate_retrieval.py` copies `precision` and `recall` directly and compares the same six retrieval configurations. ClaimGuard also reports MRR at the largest evaluated cutoff. |
| [Generation benchmark, TP 05](<AI-Engineering-Course-main/labs/05-Evaluation/Generation Evaluation/04-benchmarking_generation.ipynb>) | `src/generation.py` copies the prompt and `generate`. The Streamlit policy search and `05_evaluate_generation.py` share this function. `06_ragas.py` reuses the five judge metrics, operating on saved answers. |

The course links refer to the professor’s local `AI-Engineering-Course-main/labs` folder. The project executes independently of that folder. The separate MCP transport, order schema, risk indicators, PDF dossier, session decisions and evaluation reports are ClaimGuard adaptations.
