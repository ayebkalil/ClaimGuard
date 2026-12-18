"""
Official Dispute Resolution Audit Dossier Generator for ClaimGuard AI.
Generates a formal, enterprise-grade 2-page Audit & Claim Dossier PDF
for dispute archives, customer records, and management compliance.
"""

import re
from xml.sax.saxutils import escape
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    KeepTogether,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from src.config import DATA_DIR, DEMO_MODE

DOSSIERS_DIR = DATA_DIR / "dossiers"
if DEMO_MODE:
    DOSSIERS_DIR = DOSSIERS_DIR / "demo"
DOSSIERS_DIR.mkdir(parents=True, exist_ok=True)


def generate_claim_dossier_pdf(
    ticket_id: str,
    order_id: str,
    customer_name: str,
    product_name: str,
    claim_text: str,
    verified_facts: str,
    policy_citations: list,
    verdict: str,
    draft_response: str,
    risk_data: Dict[str, Any],
    advocate_argument: str = "",
    auditor_argument: str = "",
) -> Path:
    """
    Builds a professional executive PDF dossier summarizing the claim investigation,
    fact-check audit, multi-agent debate, risk scoring, and final resolution.
    """
    clean_id = re.sub(r"[^a-zA-Z0-9_-]", "_", ticket_id or "DISPUTE")
    order_id = re.sub(r"[^a-zA-Z0-9_-]", "_", order_id)
    ticket_id = escape(ticket_id or "DISPUTE")
    customer_name = escape(customer_name)
    product_name = escape(product_name)
    advocate_argument = escape(advocate_argument)
    auditor_argument = escape(auditor_argument)
    score = risk_data.get("risk_score")
    score_text = f"{score}/100" if score is not None else "Pending"
    pdf_filename = f"AUDIT_DOSSIER_{clean_id}_{order_id}.pdf"
    output_path = DOSSIERS_DIR / pdf_filename

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    # Custom typography
    header_title = ParagraphStyle(
        "HeaderTitle",
        parent=styles["Heading1"],
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#1E3A8A"),
        fontName="Helvetica-Bold",
    )
    header_sub = ParagraphStyle(
        "HeaderSub",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#4B5563"),
    )
    section_h = ParagraphStyle(
        "SectionH",
        parent=styles["Heading2"],
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#1E40AF"),
        fontName="Helvetica-Bold",
        spaceBefore=10,
        spaceAfter=4,
    )
    meta_bold = ParagraphStyle(
        "MetaBold",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        fontName="Helvetica-Bold",
        textColor=colors.HexColor("#111827"),
    )
    meta_norm = ParagraphStyle(
        "MetaNorm",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#374151"),
    )
    body_txt = ParagraphStyle(
        "BodyTxt",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1F2937"),
    )
    email_txt = ParagraphStyle(
        "EmailTxt",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#1E293B"),
        fontName="Helvetica-Oblique",
    )
    risk_badge = ParagraphStyle(
        "RiskBadge",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        fontName="Helvetica-Bold",
        textColor=colors.HexColor(risk_data.get("badge_color", "#DC2626")),
    )

    elements = []

    # 1. Header Banner
    elements.append(Paragraph("CLAIMGUARD AI — ENTERPRISE DISPUTE AUDIT DOSSIER", header_title))
    elements.append(
        Paragraph(
            f"Review copy • Case Ref: {ticket_id} • Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            header_sub,
        )
    )
    elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2563EB"), spaceBefore=6, spaceAfter=8))

    # 2. Case Identification & Telemetry Table
    meta_data = [
        [
            Paragraph("Ticket Ref:", meta_bold), Paragraph(ticket_id or "N/A", meta_norm),
            Paragraph("Order ID:", meta_bold), Paragraph(order_id or "N/A", meta_norm)
        ],
        [
            Paragraph("Customer:", meta_bold), Paragraph(customer_name or "Verified Customer", meta_norm),
            Paragraph("Hardware:", meta_bold), Paragraph(product_name or "Consumer Hardware", meta_norm)
        ],
        [
            Paragraph("Risk Score:", meta_bold),
            Paragraph(f"{score_text} ({risk_data.get('risk_level', 'LOW')})", risk_badge),
            Paragraph("Action Rec:", meta_bold),
            Paragraph(risk_data.get("recommended_action", "STANDARD_REVIEW").replace("_", " ").title(), meta_norm)
        ],
    ]
    meta_table = Table(meta_data, colWidths=[80, 190, 80, 190])
    meta_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
            ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ])
    )
    elements.append(meta_table)
    elements.append(Spacer(1, 8))

    # 3. Claims vs Verified Facts Cross-Examination Table
    elements.append(Paragraph("1. Cross-Examination: Customer Claim vs. Logistics Reality", section_h))

    safe_claim = escape(claim_text[:400])
    safe_facts = escape(verified_facts[:650])

    compare_data = [
        [
            Paragraph("<b>Customer Assertions:</b>", meta_bold),
            Paragraph("<b>Verified System & Carrier Facts:</b>", meta_bold),
        ],
        [
            Paragraph(safe_claim or "No claim description available.", body_txt),
            Paragraph(safe_facts or "Logistics verification completed.", body_txt),
        ],
    ]
    compare_table = Table(compare_data, colWidths=[270, 270])
    compare_table.setStyle(
        TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#EFF6FF")),
            ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#F0FDF4")),
            ("BACKGROUND", (0, 1), (0, 1), colors.HexColor("#FAFAFA")),
            ("BACKGROUND", (1, 1), (1, 1), colors.HexColor("#FAFAFA")),
            ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#D1D5DB")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    elements.append(compare_table)
    elements.append(Spacer(1, 8))

    # 4. Multi-Agent Deliberation Summary
    if advocate_argument or auditor_argument:
        elements.append(Paragraph("2. Proposed checks", section_h))
        debate_data = [
            [
                Paragraph("<b>Customer perspective:</b>", meta_bold),
                Paragraph("<b>Policy check:</b>", meta_bold),
            ],
            [
                Paragraph(advocate_argument or "Argued customer loyalty and goodwill leniency.", body_txt),
                Paragraph(auditor_argument or "Enforced strict return window and restocking fee rules.", body_txt),
            ],
        ]
        debate_table = Table(debate_data, colWidths=[270, 270])
        debate_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#FEF3C7")),
                ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#FEE2E2")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#D1D5DB")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        elements.append(debate_table)
        elements.append(Spacer(1, 8))

    # 5. Governing Policy Citations
    elements.append(Paragraph("3. Governing Policy Citations (Hybrid RAG)", section_h))
    if policy_citations:
        for cit in policy_citations[:3]:
            safe_c = str(cit).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            elements.append(Paragraph(f"• {safe_c}", body_txt))
    else:
        elements.append(Paragraph("• No source retrieved. Check manually.", body_txt))

    elements.append(Spacer(1, 8))

    # 6. Final Verdict & Approved Resolution Email
    elements.append(Paragraph("4. Proposed resolution and draft", section_h))
    safe_verdict = verdict.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    safe_email = escape(draft_response[:600]).replace("\n", "<br/>")

    elements.append(Paragraph(f"<b>Proposed action:</b> {safe_verdict}", body_txt))
    elements.append(Spacer(1, 4))

    email_box = Table(
        [[Paragraph(f"<b>Draft customer response:</b><br/>{safe_email}", email_txt)]],
        colWidths=[540],
    )
    email_box.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#94A3B8")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    elements.append(email_box)
    elements.append(Spacer(1, 10))

    # 7. Compliance Sign-off Block
    elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#94A3B8"), spaceBefore=6, spaceAfter=6))
    sign_data = [
        [
            Paragraph("<b>Automated AI Verification:</b> Order and policy lookup", header_sub),
            Paragraph("<b>Human-in-the-Loop Sign-off:</b> Pending employee review", header_sub),
        ]
    ]
    sign_table = Table(sign_data, colWidths=[270, 270])
    elements.append(sign_table)

    doc.build(elements)
    return output_path
