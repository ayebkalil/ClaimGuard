"""
Fraud & Dispute Anomaly Risk Engine for ClaimGuard AI.
Analyzes customer claims against order telemetry, carrier proof, and policy constraints
to calculate a quantitative Risk Score (0-100) and flag anomalies.
"""

import re
from typing import Dict, Any, List
from datetime import datetime

# "lost" only counts when it describes the parcel, so "I lost my receipt" is ignored.
NON_DELIVERY = re.compile(
    r"never arrived|didn't receive|not delivered|never received|stolen|missing parcel"
    r"|\blost (?:in transit|in the mail|(?:my |the )?(?:package|parcel|shipment)\b)"
    r"|\b(?:package|parcel|shipment|order|delivery) (?:(?:was|is|got|has been) )?lost\b"
)
# Damage already present on arrival, e.g. "arrived with a cracked screen".
# The link breaks at "but", "and", "I"... as in "it arrived fine but I cracked it".
TRANSIT_DAMAGE = re.compile(
    r"\b(?:arrived|delivered|received|came)\b"
    r"(?:(?!\b(?:but|and|then|later|after|until|i)\b)[^.!?]){0,40}?"
    r"\b(?:cracked|smashed|broken|damaged|crushed|water)\b"
)
CUSTOMER_DAMAGE = re.compile(
    r"\bi (?:accidentally |then |have |had )?(?:dropped|spilled|cracked|smashed|stepped on)\b"
)


def calculate_claim_risk(
    claim_text: str,
    order_data: Dict[str, Any],
    days_elapsed: int,
    policy_window: int = 15,
) -> Dict[str, Any]:
    """
    Computes a risk score from 0 (very low risk / legitimate) to 100 (high risk / suspected abuse),
    along with specific anomaly red flags and financial exposure metrics.
    """
    # Also accept the field names used by the supplied ERP export.
    order_data = dict(order_data)
    for key, field in {"price": "item_price", "status": "order_status",
                       "carrier_delivery_proof": "carrier_proof", "membership_status": "membership_tier",
                       "warranty_plan": "warranty_type"}.items():
        order_data.setdefault(key, order_data.get(field))
    risk_score = 10
    red_flags: List[str] = []
    positive_indicators: List[str] = []

    claim_lower = claim_text.lower()
    product_price = order_data.get("price", 100.0) if isinstance(order_data.get("price"), (int, float)) else 100.0

    # 1. Delivery Proof vs Claim Discrepancies (Carrier Fraud / Porch Piracy check)
    carrier_proof = str(order_data.get("carrier_delivery_proof", "")).lower()
    carrier_status = str(order_data.get("status", "")).lower()

    denies_delivery = bool(NON_DELIVERY.search(claim_lower))
    if denies_delivery:
        if "signature obtained" in carrier_proof:
            risk_score += 45
            red_flags.append(f"CRITICAL DISCREPANCY: Customer claims non-receipt, but carrier obtained signature ({order_data.get('carrier_delivery_proof')}).")
        elif "photo" in carrier_proof or "delivered" in carrier_status:
            risk_score += 25
            red_flags.append("ANOMALY: Customer claims package was not delivered, but carrier record indicates delivery.")
        else:
            positive_indicators.append("Legitimate transit loss claim: Carrier tracking lacks definitive delivery confirmation.")

    # 2. Return Window Expiry & Temporal Velocity
    if days_elapsed > policy_window:
        overdue_days = days_elapsed - policy_window
        risk_score += min(35, overdue_days * 3)
        red_flags.append(f"OVERDUE CLAIM: Return requested {overdue_days} day(s) past the official {policy_window}-day policy deadline.")
    else:
        positive_indicators.append(f"Timely claim: Initiated within {days_elapsed} days of delivery (eligible window: {policy_window} days).")

    # 3. High-Value Financial Exposure Threshold
    if product_price >= 1000.0:
        risk_score += 15
        red_flags.append(f"HIGH FINANCIAL VALUE: Claim involves a premium product (${product_price:.2f}) requiring dual manager sign-off.")
    elif product_price < 200.0:
        positive_indicators.append("Low financial exposure (< $200.00), eligible for expedited resolution.")

    # 4. Accidental Damage vs Manufacturing Defect
    claims_accidental = any(w in claim_lower for w in ["dropped", "water", "pool", "spill", "cracked", "stepped on", "smashed"])
    warranty_plan = str(order_data.get("warranty_plan", "")).lower()

    arrived_damaged = bool(TRANSIT_DAMAGE.search(claim_lower)) and not CUSTOMER_DAMAGE.search(claim_lower)

    if arrived_damaged:
        positive_indicators.append("Damage reported on arrival: Check photos and packaging for a transit damage claim.")
    elif claims_accidental:
        if "adh" not in warranty_plan and "accidental" not in warranty_plan:
            risk_score += 30
            red_flags.append("POLICY EXCLUSION: Physical/accidental damage reported, but customer lacks active ADH (Accidental Damage from Handling) plan.")
        else:
            positive_indicators.append("Covered incident: Customer holds active Geek Squad Protection with Accidental Damage (ADH).")

    # 5. Customer Membership & Loyalty Tier
    membership = str(order_data.get("membership_status", "")).lower()
    if "total" in membership or "plus" in membership:
        risk_score = max(5, risk_score - 15)
        positive_indicators.append(f"VIP Loyalty Status: {order_data.get('membership_status')} entitles customer to extended 60-day window.")

    # Normalize score
    risk_score = max(0, min(100, risk_score))

    # Determine Risk Tier
    if risk_score >= 70:
        risk_level = "CRITICAL RISK"
        badge_color = "#DC2626"  # Red
        recommended_action = "MANDATORY_SUPERVISOR_INVESTIGATION"
    elif risk_score >= 45:
        risk_level = "ELEVATED RISK"
        badge_color = "#EA580C"  # Orange
        recommended_action = "CONDITIONAL_APPROVAL_WITH_INSPECTION"
    elif risk_score >= 25:
        risk_level = "MODERATE RISK"
        badge_color = "#CA8A04"  # Amber
        recommended_action = "STANDARD_AGENT_REVIEW"
    else:
        risk_level = "LOW RISK"
        badge_color = "#16A34A"  # Green
        recommended_action = "STANDARD_AGENT_REVIEW"

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "badge_color": badge_color,
        "red_flags": red_flags,
        "positive_indicators": positive_indicators,
        "recommended_action": recommended_action,
        "financial_exposure": product_price,
    }
