"""
Tools module for ClaimGuard AI Agent.
Provides LangChain @tool functions for order lookup, warranty verification,
policy retrieval, and eligibility evaluation.
Modeled after the professor's 08-langchain_tools.py.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

from langchain_core.tools import tool

from src.config import ORDERS_DB_PATH
from src.retriever import get_retriever

# Reference system date (representing "today")
SYSTEM_DATE = datetime(2026, 11, 20)

# Load orders database into memory
_orders_db: Dict[str, Any] = {}

def _load_orders():
    global _orders_db
    if not _orders_db and ORDERS_DB_PATH.exists():
        with open(ORDERS_DB_PATH, "r", encoding="utf-8") as f:
            _orders_db = json.load(f)

_load_orders()


@tool
def lookup_order(order_id: str) -> str:
    """
    Look up full order details from the internal ERP database by Order ID (e.g., 'BBY-100001' or 'NR-88410').
    Returns customer details, purchase date, carrier delivery confirmation date, tracking number,
    carrier proof of delivery notes, and purchased items.
    """
    _load_orders()
    clean_id = order_id.strip().upper()
    
    # Direct match or partial match
    order = _orders_db.get(clean_id)
    if not order:
        for k, v in _orders_db.items():
            if clean_id in k or clean_id == str(v.get("ticket_id")):
                order = v
                break

    if not order:
        return f"Order '{order_id}' not found in internal ERP system. Please verify order number."

    res = (
        f"=== ORDER FOUND: {order.get('order_id')} ===\n"
        f"Customer: {order.get('customer_name')} ({order.get('customer_email')})\n"
        f"Product: {order.get('product_purchased')} | Price: ${order.get('item_price', 0.0):.2f}\n"
        f"Purchase Date: {order.get('purchase_date')}\n"
        f"Delivery Date: {order.get('delivery_date')} (Status: {order.get('order_status', 'Delivered')})\n"
        f"Carrier: {order.get('carrier')} | Tracking: {order.get('tracking_number')}\n"
        f"Carrier Delivery Proof: {order.get('carrier_proof')}\n"
        f"Membership Status: {order.get('membership_tier', 'Standard')}\n"
        f"Warranty Plan: {order.get('warranty_type', 'Standard')}"
    )
    return res


@tool
def check_warranty_coverage(order_id: str) -> str:
    """
    Check warranty terms, Geek Squad Protection status, and active coverage for an order.
    """
    _load_orders()
    clean_id = order_id.strip().upper()
    order = _orders_db.get(clean_id)
    if not order:
        for k, v in _orders_db.items():
            if clean_id in k or clean_id == str(v.get("ticket_id")):
                order = v
                break

    if not order:
        return f"Cannot verify warranty: Order '{order_id}' not found."

    w_type = order.get("warranty_type", "Standard 1-Year Manufacturer Warranty")
    has_gsp = "Geek Squad Protection" in w_type or "NovaCare" in w_type

    info = (
        f"Warranty Status for Order {order.get('order_id')} ({order.get('product_purchased')}):\n"
        f"- Active Plan: {w_type}\n"
        f"- Accidental Physical Damage Covered: {'YES (Under Geek Squad / NovaCare Protection with handling deductible)' if has_gsp else 'NO (Standard Manufacturer Warranty strictly excludes drops, cracked screens, and liquid damage)'}\n"
        f"- Battery Health Guarantee: Free battery replacement if capacity drops below 80% within covered term.\n"
        f"- Remedy Hierarchy: 1st Factory Certified Repair -> 2nd Rapid Replacement if repair exceeds 14 days -> 3rd Full Reimbursement/Store Credit."
    )
    return info


@tool
def search_company_policy(query: str) -> str:
    """
    Search official store return, refund, warranty, shipping, and customer service policies.
    Returns the most relevant policy passages with exact citations and page numbers.
    """
    retriever = get_retriever()
    results = retriever.search_with_citations(query, top_n=3)
    if not results["citations"]:
        return f"No matching policy passages found for query: '{query}'."

    output_lines = [f"Found {len(results['citations'])} relevant policy sections:"]
    for c in results["citations"]:
        output_lines.append(
            f"\n--- Citation [Document: {c['source_file']} | Page: {c['page']}] (Score: {c['relevance_score']}) ---\n"
            f"{c['text']}"
        )
    return "\n".join(output_lines)


@tool
def evaluate_eligibility(
    delivery_date: str,
    product_category_or_name: str,
    is_opened: bool = True,
    is_total_member: bool = False
) -> str:
    """
    Calculate exact return eligibility and days elapsed based on delivery date, product type,
    packaging state (opened vs unopened), and membership tier.
    """
    try:
        d_date = datetime.strptime(delivery_date.strip(), "%Y-%m-%d")
    except Exception:
        return f"Error: Invalid date format '{delivery_date}'. Expected YYYY-MM-DD."

    days_elapsed = (SYSTEM_DATE - d_date).days
    prod_lower = product_category_or_name.lower()

    # Rule 1: Activatable cellular devices (14 days strict)
    is_activatable = any(x in prod_lower for x in ["phone", "cellular", "smartwatch", "hotspot"])
    if is_activatable:
        window = 14
        window_type = "Activatable Device (14-day strict window for all customers)"
    elif is_total_member:
        window = 60
        window_type = "My Best Buy Total™ Member Window (60 calendar days)"
    elif is_opened:
        window = 15
        window_type = "Standard Customer Return Window (15 calendar days)"
    else:
        window = 30
        window_type = "Unopened Product in Factory Seal (30 calendar days)"

    is_eligible = days_elapsed <= window

    # Restocking fee check
    restock_fee = "None"
    if is_opened:
        if is_activatable:
            restock_fee = "$45 fixed restocking fee"
        elif any(x in prod_lower for x in ["camera", "dslr", "drone", "projector"]):
            restock_fee = "15% restocking fee"

    verdict = (
        f"=== ELIGIBILITY EVALUATION ===\n"
        f"Days Elapsed Since Delivery: {days_elapsed} day(s)\n"
        f"Applicable Window: {window} days ({window_type})\n"
        f"Return Admissible: {'YES - Within Return Window' if is_eligible else 'NO - Overdue / Outside Return Window'}\n"
        f"Restocking Fee on Return: {restock_fee}\n"
    )
    if not is_eligible:
        verdict += "Note: Return period has expired. Check if customer is eligible for warranty repair instead."
    return verdict


# Tool registry
ALL_TOOLS = [lookup_order, check_warranty_coverage, search_company_policy, evaluate_eligibility]
TOOL_MAP = {t.name: t for t in ALL_TOOLS}


if __name__ == "__main__":
    print("Testing Tool Calling Suite...")
    print(lookup_order.invoke({"order_id": "BBY-100001"}))
    print("\n" + evaluate_eligibility.invoke({
        "delivery_date": "2026-11-10",
        "product_category_or_name": "Dell XPS Laptop",
        "is_opened": True,
        "is_total_member": False
    }))
