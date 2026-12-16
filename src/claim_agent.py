"""Claim review using the TP 03 tool loop and local order checks."""

import re
from typing import Any, Dict, Optional

from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_groq import ChatGroq

from src.config import GROQ_API_KEY, GROQ_MODEL_NAME
from src.tools import find_order, lookup_order, check_warranty_coverage, search_company_policy, evaluate_eligibility
from src.risk_engine import calculate_claim_risk
from src.dossier_generator import generate_claim_dossier_pdf

# Only policy search is exposed to the LLM. Order details stay local.
tools = [search_company_policy]
tool_map = {t.name: t for t in tools}

SYSTEM_PROMPT = SystemMessage(
    "Help a customer service employee review a complaint. Use the supplied policy passages "
    "and search for other policies if needed. Cite the filename and page for each policy "
    "statement. Identify what the customer reports and what the employee still needs to "
    "verify. Leave the decision to the employee."
)


def get_llm():
    if GROQ_API_KEY:
        return ChatGroq(model=GROQ_MODEL_NAME, temperature=0)


def execute_tool(call: dict) -> str:
    """
    Run a single tool call and return its result as a string, or an
    error message if it can't be run. Models occasionally hallucinate a
    tool name that doesn't exist, or send arguments that don't match
    what the function expects - both crash a naive tool_map[name]
    lookup, so both are handled here instead of left to blow up the loop.
    """
    name = call["name"]
    if name not in tool_map:
        return f"error: no tool named '{name}'. available: {list(tool_map)}"

    try:
        return str(tool_map[name].invoke(call["args"]))
    except Exception as e:
        return f"error running '{name}': {e}"


def review_policy_with_agent(complaint_text, passages, max_steps, tool_logs):
    """TP 03, 09-langchain_tool_agent.py, with ClaimGuard's policy search tool."""
    llm = get_llm()
    if llm is None:
        return "Policy review unavailable. Configure GROQ_API_KEY to enable it."
    llm_with_tools = llm.bind_tools(tools)
    user_query = f"Complaint:\n{complaint_text}\n\nRetrieved policy passages:\n{passages}"
    messages = [SYSTEM_PROMPT, HumanMessage(user_query)]
    for _ in range(max_steps):
        response = llm_with_tools.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            return response.content
        for call in response.tool_calls:
            result = execute_tool(call)
            tool_logs.append({"tool": call["name"], "args": call["args"], "result": result})
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
    return "The policy review reached its step limit. Review the cited passages."


def run_claim_agent(
    complaint_text: str,
    order_id: Optional[str] = None,
    customer_name: Optional[str] = None,
    ticket_id: Optional[str] = None,
    max_steps: int = 5,
    use_policy_agent: bool = False,
) -> Dict[str, Any]:
    """Collect evidence, prepare a draft and leave the decision to an employee."""
    match = re.search(r"\b(?:BBY|NR)-\d+\b", complaint_text, re.IGNORECASE)
    order_id = (order_id or (match.group() if match else "UNKNOWN")).strip().upper()
    order = find_order(order_id)
    order_id = order.get("order_id", order_id)
    ticket_id = ticket_id or f"TICK-{order_id[-6:]}"
    name = customer_name or order.get("customer_name") or "Customer"
    product = order.get("product_purchased", "Unverified product")
    tool_logs = []

    def run(tool, **args):
        result = tool.invoke(args)
        tool_logs.append({"tool": tool.name, "args": args, "result": result})
        return result

    facts = run(lookup_order, order_id=order_id)
    warranty = run(check_warranty_coverage, order_id=order_id)
    passages = run(search_company_policy, query=complaint_text)
    policy_review = ""
    if use_policy_agent:
        try:
            policy_review = review_policy_with_agent(complaint_text, passages, max_steps, tool_logs)
        except Exception as exc:
            policy_review = f"Policy review unavailable ({type(exc).__name__}). Check the passages manually."

    # The order database covers only part of the ticket corpus.
    eligibility = "Order or delivery date unverified. Ask for the receipt."
    risk = {
        "risk_score": None, "risk_level": "Unverified", "financial_exposure": None,
        "recommended_action": "MANUAL_REVIEW", "red_flags": [], "positive_indicators": [],
    }
    if order.get("delivery_date"):
        membership = order.get("membership_tier", "")
        eligibility = run(
            evaluate_eligibility, delivery_date=order["delivery_date"],
            product_category_or_name=product, is_opened="unopened" not in complaint_text.lower(),
            is_total_member="Total" in membership or "Plus" in membership,
        )
        days = re.search(r"Days Elapsed Since Delivery: (\d+)", eligibility)
        window = re.search(r"Applicable Window: (\d+)", eligibility)
        if days and window:
            risk = calculate_claim_risk(complaint_text, order, int(days[1]), int(window[1]))

    text = complaint_text.lower()
    if risk["risk_score"] is None:
        kind, verdict = "Unverified", "Verify the order number and purchase receipt."
        reply = "Please send us your order number and a copy of the receipt so we can check your request."
    elif any(word in text for word in ("never received", "didn't receive", "lost package", "never arrived", "stolen")):
        kind, verdict = "Investigation", "Check carrier proof and request a delivery investigation."
        reply = "Please confirm the delivery address so we can check the carrier record with you."
    elif any(word in text for word in ("cracked", "broken", "damaged", "smashed", "puncture")):
        kind, verdict = "Replacement", "Inspect damage and check replacement or repair coverage."
        reply = "Please share photos of the damage and packaging so we can review repair or replacement options."
    elif "NO - Overdue" in eligibility:
        kind, verdict = "Warranty", "Check the warranty and the applicable return deadline."
        reply = "We need to verify the purchase date and coverage before confirming your options."
    else:
        kind, verdict = "Eligible", "Check the product condition and any applicable return fees."
        reply = "Please confirm the product condition and whether the original packaging is available."

    advocate = f"Customer request concerning {product}. {reply}"
    auditor = eligibility.splitlines()[-1] if not order else verdict
    draft = f"Dear {name},\n\nThank you for contacting us. {reply}\n\nCustomer support\nCase {ticket_id}"
    citations = [line.strip("- ") for line in passages.splitlines() if "Citation [" in line]
    dossier = generate_claim_dossier_pdf(
        ticket_id=ticket_id, order_id=order_id, customer_name=name, product_name=product,
        claim_text=complaint_text, verified_facts=facts, policy_citations=citations,
        verdict=verdict, draft_response=draft, risk_data=risk,
        advocate_argument=advocate, auditor_argument=auditor,
    )
    indicators = "\n".join(f"- {item}" for item in risk["red_flags"] + risk["positive_indicators"])
    analysis = f"""### Customer report
{complaint_text}

### Order and warranty
{facts}

{warranty}

### Eligibility and review indicators
{eligibility}

{indicators}

### Retrieved policy passages
{passages}

{policy_review}

### Proposed next step
{verdict}

### Draft for review
{draft}"""
    return {
        "analysis": analysis, "policy_review": policy_review, "tool_logs": tool_logs,
        "tool_calls_made": len(tool_logs), "risk_report": risk,
        "verdict": verdict, "verdict_type": kind, "draft_email": draft,
        "advocate_argument": advocate, "auditor_argument": auditor,
        "dossier_pdf_path": str(dossier), "dossier_pdf_filename": dossier.name,
        "status": "success",
    }


if __name__ == "__main__":
    print(run_claim_agent("My parcel never arrived.", "BBY-100003")["analysis"])
