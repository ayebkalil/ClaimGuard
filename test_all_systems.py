"""
End-to-End System Verification Suite for ClaimGuard AI.
Verifies all 10 core systems demanded by the course specifications:
1. Qdrant Hybrid Storage & Ingestion
2. Hybrid Dense + Sparse BM25 Retrieval
3. Cross-Encoder Reranker
4. Internal Logistics Tools (Lookup, Warranty, Eligibility)
5. Model Context Protocol (MCP) Server & Client
6. Fraud & Dispute Anomaly Risk Engine
7. Multi-Agent Deliberation & Claim Analysis Agent
8. Multimodal Physical Evidence Inspection Engine
9. Formal Dispute Resolution Audit Dossier PDF Generator
10. Fine-Tuning & Retrieval Evaluation Metrics
"""

import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

passed_tests = 0
total_tests = 10


def test_system(step_num: int, name: str, test_fn):
    global passed_tests
    print(f"\n[{step_num}/10] Testing: {name}...")
    try:
        test_fn()
        passed_tests += 1
        print(f"  --> PASSED: {name}")
    except Exception as e:
        print(f"  --> FAILED: {name} (Error: {e})")


# Test 1: Ingestion & Qdrant Collections
def t1():
    from src.config import QDRANT_STORAGE_DIR, COLLECTION_NAME
    coll_dir = QDRANT_STORAGE_DIR / "collection" / COLLECTION_NAME
    assert coll_dir.exists(), f"Qdrant collection directory '{coll_dir}' not found."
    from src.config import POLICIES_DIR
    pdfs = list(POLICIES_DIR.glob("*.pdf"))
    assert any(p.name.startswith("novaretail_") for p in pdfs)
    assert (POLICIES_DIR.parent / "1000_real_company_policies.json").exists()


# Test 2: Hybrid Retrieval
def t2():
    from src.retriever import get_retriever
    retriever = get_retriever()
    res = retriever.retrieve("What is the return window for major appliances?", top_n=2)
    assert len(res) >= 1, "Retriever returned zero documents."


# Test 3: Reranker
def t3():
    from src.reranker import get_reranker
    reranker = get_reranker()
    from langchain_core.documents import Document
    docs = [
        Document(page_content="Major appliances have a 15-day return window.", metadata={"source_file": "test.pdf", "page": 1}),
        Document(page_content="General terms of service apply to users.", metadata={"source_file": "test2.pdf", "page": 1}),
    ]
    ranked = reranker.rerank("return window for appliances", docs, top_n=1)
    assert len(ranked) == 1
    assert "rerank_score" in ranked[0].metadata


# Test 4: Tools
def t4():
    from src.tools import lookup_order, check_warranty_coverage, evaluate_eligibility
    o = lookup_order.invoke({"order_id": "BBY-100001"})
    assert "ORDER FOUND" in o, "Order lookup failed."
    w = check_warranty_coverage.invoke({"order_id": "BBY-100001"})
    assert "Geek Squad Protection" in w, "Warranty lookup failed."
    e = evaluate_eligibility.invoke({"delivery_date": "2026-11-10", "product_category_or_name": "Laptop", "is_opened": True})
    assert "ELIGIBILITY EVALUATION" in e, "Eligibility calculation failed."


# Test 5: MCP Server & Client
def t5():
    from src.mcp_server import verify_customer_order, check_device_warranty, search_retail_policies, assess_return_eligibility
    res_o = verify_customer_order("BBY-100001")
    assert "ORDER FOUND" in res_o
    res_p = search_retail_policies("return policy")
    assert "relevant policy" in res_p.lower()


# Test 6: Risk & Fraud Anomaly Engine
def t6():
    from src.risk_engine import calculate_claim_risk
    order_data = {
        "price": 1599.00,
        "status": "Delivered",
        "carrier_delivery_proof": "Signature obtained: Christopher Robbins at front door",
        "membership_status": "Standard",
        "warranty_plan": "Standard Limited Warranty"
    }
    report = calculate_claim_risk("I never received my package, carrier tracking is false!", order_data, days_elapsed=20, policy_window=15)
    assert report["risk_score"] >= 50, f"Expected elevated risk for signature discrepancy, got {report['risk_score']}."
    assert len(report["red_flags"]) >= 1


# Test 7: Multi-Agent Deliberation & Claim Analysis
def t7():
    from src.claim_agent import run_claim_agent
    claim = "My Sony OLED TV arrived with a smashed display yesterday."
    res = run_claim_agent(claim, order_id="BBY-100003")
    assert res["status"] == "success"
    assert "analysis" in res
    assert "advocate_argument" in res
    assert "auditor_argument" in res
    unknown = run_claim_agent("I need help.", order_id="BBY-999999")
    assert unknown["verdict_type"] == "Unverified"
    assert unknown["risk_report"]["financial_exposure"] is None
    assert "Signature obtained" not in unknown["analysis"]


# Test 8: Multimodal Physical Damage Inspection
def t8():
    from src.vision_inspector import analyze_hardware_evidence
    ev = analyze_hardware_evidence("Cracked OLED Display (Impact Fracture)")
    assert "Spiderweb" in ev["visual_indicators"][0]
    assert "Geek Squad" in ev["policy_admissibility"]


# Test 9: Official Audit Dossier PDF Generation
def t9():
    from src.dossier_generator import DOSSIERS_DIR
    dossiers = list(DOSSIERS_DIR.glob("*.pdf"))
    assert len(dossiers) >= 1, "Expected at least 1 generated audit dossier PDF."


# Test 10: Fine-Tuning & Evaluation Benchmark Reports
def t10():
    ft_file = ROOT_DIR / "evaluation" / "fine_tuning_results.json"
    bm_file = ROOT_DIR / "evaluation" / "benchmark_results.json"
    assert ft_file.exists(), "fine_tuning_results.json missing."
    assert bm_file.exists(), "benchmark_results.json missing."
    with open(ft_file, "r") as f:
        ft_data = json.load(f)
    assert "baseline_metrics" in ft_data and "finetuned_metrics" in ft_data
    results = json.loads(bm_file.read_text(encoding="utf-8"))
    assert len(results) == 6
    for row in results.values():
        assert 0 <= row["MRR"] <= 1
        assert all(0 <= value <= 1 for value in row["Metrics"].values())
    answers = json.loads((bm_file.parent / "generation_results.json").read_text(encoding="utf-8"))
    questions = (bm_file.parent / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(answers) == len(questions)
    assert {a["query_id"] for a in answers} == {json.loads(q)["query_id"] for q in questions}
    assert all(a["answer"].strip() and 0 <= a["word_f1"] <= 1 for a in answers)


def main():
    print("=" * 65)
    print("🛡️  ClaimGuard AI — Full Verification & Readiness Test")
    print("=" * 65)

    test_system(1, "Qdrant Hybrid Storage & Ingestion", t1)
    test_system(2, "Hybrid Dense + BM25 FastEmbed Retrieval", t2)
    test_system(3, "Cross-Encoder Reranker", t3)
    test_system(4, "Internal Logistics Tool Suite", t4)
    test_system(5, "Model Context Protocol (MCP) Server & Client", t5)
    test_system(6, "Fraud & Anomaly Risk Engine", t6)
    test_system(7, "Multi-Agent Deliberation & Claim Analysis Agent", t7)
    test_system(8, "Multimodal Physical Evidence Inspector", t8)
    test_system(9, "Official Dispute Resolution Audit Dossier PDF Generator", t9)
    test_system(10, "Fine-Tuning & Retrieval Evaluation Suite", t10)

    print("\n" + "=" * 65)
    print(f"VERIFICATION SUMMARY: {passed_tests}/{total_tests} SYSTEMS OPERATIONAL")
    if passed_tests == total_tests:
        print("STATUS: 🟢 ALL SYSTEMS VERIFIED — READY FOR PROFESSOR EVALUATION!")
    else:
        print("STATUS: 🔴 SOME SYSTEMS FAILED.")
        raise SystemExit(1)
    print("=" * 65)


if __name__ == "__main__":
    main()
