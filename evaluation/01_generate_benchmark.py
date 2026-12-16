"""
Benchmark Question Generator for ClaimGuard AI RAG Evaluation.
Creates 52 high-quality ground-truth evaluation questions paired with exact passages.
Modeled after the professor's 01-generate_questions.py.
"""

import json
from pathlib import Path

BENCHMARK_FILE = Path(__file__).resolve().parent / "questions.jsonl"

BENCHMARK_ITEMS = [
    # --- Category 1: Return & Exchange Windows ---
    {
        "query_id": "Q001",
        "question": "What is the standard return window for consumer electronics at Best Buy?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "General Consumer Electronics: Standard retail customers have 15 calendar days from the verified delivery or pickup date to return or exchange eligible hardware, TVs, computers, audio, and accessories.",
        "answer": "15 calendar days from the delivery or pickup date."
    },
    {
        "query_id": "Q002",
        "question": "How long do My Best Buy Total members have to return purchases?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "My Best Buy Plus™ & My Best Buy Total™ Members: Active members enjoy an extended 60-calendar-day return window on almost all standard product purchases.",
        "answer": "60 calendar days."
    },
    {
        "query_id": "Q003",
        "question": "What is the return timeframe for cellular phones and activatable tablets?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "Activatable Devices: Cellular phones, cellular tablets, smartwatches with cellular connectivity, and mobile hotspots have a strict 14-calendar-day return window for all customers",
        "answer": "A strict 14 calendar days for all customers including Plus and Total members."
    },
    {
        "query_id": "Q004",
        "question": "When does the customer return eligibility period officially begin?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "The return period begins on the day the carrier marks the parcel as delivered, not on the order checkout date.",
        "answer": "On the day the carrier marks the parcel as delivered."
    },
    {
        "query_id": "Q005",
        "question": "Can customer service agents approve overdue return requests beyond standard limits?",
        "source": "novaretail_return_refund_policy.pdf",
        "passage": "Any return requested beyond 14 calendar days for opened items or beyond 30 calendar days for unopened items is strictly inadmissible and must be declined by customer service agents unless authorized by an Operations Director.",
        "answer": "No, it is strictly inadmissible unless authorized by an Operations Director."
    },

    # --- Category 2: Restocking Fees & Product Conditions ---
    {
        "query_id": "Q006",
        "question": "What is the restocking fee for returned cellular phones?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "Activatable Cellular Devices: A fixed $45 restocking fee applies to returns or exchanges of unlocked and carrier-activated cell phones, smartwatches, and cellular tablets.",
        "answer": "A fixed $45 restocking fee."
    },
    {
        "query_id": "Q007",
        "question": "What restocking fee percentage is charged on opened DSLR cameras and drones?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "High-End Imaging & Aerial Equipment: A 15% restocking fee applies to opened DSLR cameras, mirrorless camera bodies, camera lenses, drones, aerial quadcopters, premium camcorders, and motorized projectors.",
        "answer": "A 15% restocking fee."
    },
    {
        "query_id": "Q008",
        "question": "Does a customer pay a restocking fee if the merchandise is completely unopened?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "Unopened Items Exemption: No restocking fee applies if the product packaging remains 100% factory-sealed, uncompromised, and unopened.",
        "answer": "No, no restocking fee applies if the packaging is factory-sealed."
    },
    {
        "query_id": "Q009",
        "question": "What happens if a returned item is missing an essential original accessory?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "Missing Accessories: If an item is returned without original accessories (power adapter, remote, cables), the retail replacement value of the missing accessory will be deducted from the refund.",
        "answer": "The retail replacement value of the missing accessory will be deducted from the refund."
    },
    {
        "query_id": "Q010",
        "question": "What percentage deduction is applied for missing non-essential accessories under NovaRetail policy?",
        "source": "novaretail_return_refund_policy.pdf",
        "passage": "If non-essential accessories (e.g. charging cable) are missing, a 15% restocking fee will be deducted from the refund total.",
        "answer": "A 15% restocking fee will be deducted."
    },

    # --- Category 3: Hygiene Exceptions & Non-Returnable Goods ---
    {
        "query_id": "Q011",
        "question": "Can in-ear headphones or AirPods be returned if the box has been opened?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "Opened Sanitary / In-Ear Audio: In-ear headphones, earbuds (e.g. AirPods, Galaxy Buds, Beats Fit Pro) cannot be returned once the retail box seal is broken due to hygiene and health regulations.",
        "answer": "No, in-ear audio cannot be returned once the seal is broken due to hygiene regulations."
    },
    {
        "query_id": "Q012",
        "question": "Are downloadable digital software codes and gift cards eligible for return?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "Digital Content & Cards: Prepaid gaming cards, downloadable software licenses, Microsoft Office keys, and gift cards.",
        "answer": "They are non-returnable and non-refundable once issued or redeemed."
    },
    {
        "query_id": "Q013",
        "question": "Can opened printer ink cartridges or consumable screen protectors be refunded?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "Opened Consumables: Unsealed printer ink and toner cartridges, opened batteries, cleaning fluids, and peeled screen protector sheets.",
        "answer": "No, opened consumables cannot be returned."
    },
    {
        "query_id": "Q014",
        "question": "Are customized built-to-order computers eligible for standard returns?",
        "source": "novaretail_return_refund_policy.pdf",
        "passage": "Customized or Built-to-Order Computers: Custom PC builds with non-standard hardware configurations requested by the customer are non-returnable.",
        "answer": "No, custom PC builds are non-returnable."
    },
    {
        "query_id": "Q015",
        "question": "Does the hygiene restriction apply if earbuds were used for only a few minutes?",
        "source": "novaretail_return_refund_policy.pdf",
        "passage": "Hygiene restrictions apply immediately upon opening the factory seal, even if the device was used for only a few minutes.",
        "answer": "Yes, hygiene restrictions apply immediately upon unsealing."
    },

    # --- Category 4: Refund Processing & Reversal Timelines ---
    {
        "query_id": "Q016",
        "question": "How long does a mail-in return take to post to a customer account after inspection?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "Mail-In Returns: Inspected at the Best Buy Return Center within 3 to 5 business days of receipt. Refunds post within 7 to 10 business days.",
        "answer": "Within 7 to 10 business days after a 3 to 5 day inspection."
    },
    {
        "query_id": "Q017",
        "question": "Are original delivery and shipping charges refunded during a standard return?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "Shipping Charges: Original delivery and shipping charges are non-refundable unless the return is due to a Best Buy error, carrier damage, or defective merchandise.",
        "answer": "No, unless due to store error, carrier damage, or defect."
    },
    {
        "query_id": "Q018",
        "question": "What bonus is offered to customers who choose store credit instead of cash refund?",
        "source": "novaretail_return_refund_policy.pdf",
        "passage": "If the customer opts for a NovaRetail Store Credit Voucher instead of cash refund, an additional 5% bonus credit is added to their voucher balance.",
        "answer": "An additional 5% bonus credit."
    },
    {
        "query_id": "Q019",
        "question": "How fast do in-store debit/credit card refunds appear on customer accounts?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "Store Returns: Refunds to credit cards or debit cards are initiated immediately upon in-store inspection, posting within 3 to 5 business days depending on your bank.",
        "answer": "They post within 3 to 5 business days."
    },

    # --- Category 5: Damaged on Arrival (DOA) Protocol ---
    {
        "query_id": "Q020",
        "question": "What is the notification deadline for reporting Damaged on Arrival shipments?",
        "source": "bestbuy_shipping_delivery_damaged_items_policy.pdf",
        "passage": "Immediate 48-Hour Notification Window: Customers must report damaged shipments within 48 hours of delivery confirmation.",
        "answer": "Strictly within 48 hours of carrier delivery confirmation."
    },
    {
        "query_id": "Q021",
        "question": "What evidence must a customer provide when reporting shipping transit damage?",
        "source": "bestbuy_shipping_delivery_damaged_items_policy.pdf",
        "passage": "Required Evidence: Customers must furnish clear photos showing: (1) The damaged exterior shipping box with carrier barcode label visible, (2) The inner retail packaging, and (3) The damaged unit displaying its serial number.",
        "answer": "Photos of damaged shipping carton with barcode, inner packaging, and damaged unit with serial number."
    },
    {
        "query_id": "Q022",
        "question": "Does Best Buy wait for carrier claim settlement before dispatching a DOA replacement?",
        "source": "bestbuy_shipping_delivery_damaged_items_policy.pdf",
        "passage": "Best Buy issues a prepaid return label and immediately dispatches an expedited replacement shipment without waiting for carrier claim settlement.",
        "answer": "No, an expedited replacement is dispatched immediately without waiting for settlement."
    },
    {
        "query_id": "Q023",
        "question": "How are damage reports processed if filed later than 48 hours after delivery?",
        "source": "bestbuy_shipping_delivery_damaged_items_policy.pdf",
        "passage": "Claims After 48 Hours: Damage reported after 48 hours is considered accidental damage sustained after delivery and cannot be resolved as transit damage.",
        "answer": "They cannot be handled as transit damage and must be processed under standard warranty or accidental coverage."
    },

    # --- Category 6: Non-Receipt & Missing Package Investigations ---
    {
        "query_id": "Q024",
        "question": "Why is a 24-hour grace window required before filing a missing package tracer?",
        "source": "bestbuy_shipping_delivery_damaged_items_policy.pdf",
        "passage": "24-Hour Carrier Grace Window: Carriers occasionally scan parcels as delivered prematurely. Customers must allow 24 hours for carrier handover before filing a formal tracer.",
        "answer": "Carriers occasionally scan deliveries prematurely; 24 hours allows for actual handover."
    },
    {
        "query_id": "Q025",
        "question": "How long does an official carrier tracer investigation take for a missing package?",
        "source": "bestbuy_shipping_delivery_damaged_items_policy.pdf",
        "passage": "Carrier Tracer Claim: Best Buy customer support files an official tracer with UPS/FedEx (investigation takes 3 to 5 business days).",
        "answer": "Between 3 to 5 business days."
    },
    {
        "query_id": "Q026",
        "question": "What document must a customer sign before receiving a refund for an unreceived package?",
        "source": "novaretail_shipping_delivery_disputes.pdf",
        "passage": "Declaration of Non-Receipt (DNR): The customer must sign a legally binding NovaRetail Declaration of Non-Receipt.",
        "answer": "A legally binding Declaration of Non-Receipt (DNR)."
    },
    {
        "query_id": "Q027",
        "question": "What is required from a customer if a package was stolen with carrier GPS proof?",
        "source": "bestbuy_shipping_delivery_damaged_items_policy.pdf",
        "passage": "Porch Theft with GPS Proof: If the carrier provides geotagged photo proof of delivery to the customer's front door, the parcel is legally treated as stolen. Customers must provide a local police report number for claims exceeding $300.",
        "answer": "A local police report number for claims exceeding $300."
    },

    # --- Category 7: Hardware Warranty vs. Geek Squad Protection ---
    {
        "query_id": "Q028",
        "question": "Does a standard 1-year manufacturer warranty cover accidental screen cracks?",
        "source": "bestbuy_geek_squad_protection_warranty_policy.pdf",
        "passage": "Standard manufacturer warranties strictly exclude accidental physical damage, drops, water immersion, and cracked screens.",
        "answer": "No, standard manufacturer warranties strictly exclude accidental drops and cracked screens."
    },
    {
        "query_id": "Q029",
        "question": "What does Geek Squad Protection with Accidental Damage from Handling (ADH) cover?",
        "source": "bestbuy_geek_squad_protection_warranty_policy.pdf",
        "passage": "GSP with ADH plans cover accidental physical drops, cracked displays, liquid spills, and normal electrical surges for 2, 3, or 5 years.",
        "answer": "Accidental physical drops, cracked displays, liquid spills, and electrical surges."
    },
    {
        "query_id": "Q030",
        "question": "What service deductible applies to laptop accidental damage claims under Geek Squad Protection?",
        "source": "bestbuy_geek_squad_protection_warranty_policy.pdf",
        "passage": "an accidental handling service claim carries a fixed deductible ($49 for mobile devices; $99 for laptops above $1,000).",
        "answer": "$99 for laptops above $1,000."
    },
    {
        "query_id": "Q031",
        "question": "What is the battery health threshold required for a free battery replacement under Geek Squad Protection?",
        "source": "bestbuy_geek_squad_protection_warranty_policy.pdf",
        "passage": "Geek Squad Battery Guarantee: Under Geek Squad Protection, a one-time free battery replacement is provided if the device battery fails to hold at least 80% of its original factory charge capacity during the plan term.",
        "answer": "When the battery fails to hold at least 80% of its original factory capacity."
    },
    {
        "query_id": "Q032",
        "question": "Under a standard manufacturer warranty, within what timeframe must battery degradation occur to be covered?",
        "source": "bestbuy_geek_squad_protection_warranty_policy.pdf",
        "passage": "Manufacturer warranties cover battery defects only within the first 12 months if health drops below 80%. Battery aging after 12 months without GSP is deemed normal wear and tear.",
        "answer": "Only within the first 12 months."
    },
    {
        "query_id": "Q033",
        "question": "What is the priority order of remedy when a hardware failure is verified under Geek Squad terms?",
        "source": "bestbuy_geek_squad_protection_warranty_policy.pdf",
        "passage": "Priority 1 - Factory Certified Repair: The unit is repaired at a Geek Squad Service Center using OEM certified components (turnaround: 7 to 14 business days). Priority 2 - Rapid Unit Replacement... Priority 3 - Store Credit / Full Reimbursement",
        "answer": "1st Certified Repair -> 2nd Rapid Replacement -> 3rd Store Credit / Full Reimbursement."
    },

    # --- Category 8: Customer Goodwill & Employee Conduct ---
    {
        "query_id": "Q034",
        "question": "What priority is assigned to claims alleging disrespectful or rude store staff conduct?",
        "source": "bestbuy_customer_resolution_and_goodwill_guidelines.pdf",
        "passage": "Customers reporting rude, dismissive, or unprofessional conduct by Best Buy store employees or Geek Squad agents are designated Tier-1 Urgent Escalation.",
        "answer": "Tier-1 Urgent Escalation."
    },
    {
        "query_id": "Q035",
        "question": "How quickly must a Store General Manager contact a customer following a conduct complaint?",
        "source": "bestbuy_customer_resolution_and_goodwill_guidelines.pdf",
        "passage": "The incident is dispatched to the Store General Manager (GM) within 24 hours, and the GM or Customer Relations Lead must contact the client within 48 business hours.",
        "answer": "Within 48 business hours."
    },
    {
        "query_id": "Q036",
        "question": "What goodwill concession can a Tier-1 representative offer for a delivery delay exceeding 3 business days?",
        "source": "bestbuy_customer_resolution_and_goodwill_guidelines.pdf",
        "passage": "Carrier Delivery Delay (> 3 business days late): Full refund of shipping charges plus a $10 Best Buy E-Gift Card.",
        "answer": "Full refund of shipping charges plus a $10 Best Buy E-Gift Card."
    },
    {
        "query_id": "Q037",
        "question": "What is the maximum discretionary gift card amount a Tier-1 agent can provide without supervisor approval?",
        "source": "bestbuy_customer_resolution_and_goodwill_guidelines.pdf",
        "passage": "Customer Inconvenience / Store Service Friction: Discretionary Best Buy Gift Card up to $20 without supervisor sign-off.",
        "answer": "Up to $20."
    },
    {
        "query_id": "Q038",
        "question": "What compensation range can a Tier-2 supervisor authorize for major service failures?",
        "source": "bestbuy_customer_resolution_and_goodwill_guidelines.pdf",
        "passage": "Major Service Breakdown (> 7 days delay or repeated failed repair): E-Gift Cards from $25 up to $75, or a 10% promotional discount on the next purchase.",
        "answer": "From $25 up to $75, or a 10% promotional discount."
    },
    {
        "query_id": "Q039",
        "question": "What approval is required if monetary compensation exceeds $75?",
        "source": "bestbuy_customer_resolution_and_goodwill_guidelines.pdf",
        "passage": "Compensation exceeding $75 requires written approval from the District Customer Experience Manager.",
        "answer": "Written approval from the District Customer Experience Manager."
    },

    # --- Category 9: Fact Verification & Fraud Prevention ---
    {
        "query_id": "Q040",
        "question": "What action should an agent take if a customer's statement contradicts carrier logistics records?",
        "source": "bestbuy_customer_resolution_and_goodwill_guidelines.pdf",
        "passage": "Discrepancy Identification: If customer statements contradict system facts (e.g., claiming non-receipt when carrier GPS photo confirms delivery; claiming within 15 days when 30 days have elapsed), the claim must NOT be approved immediately.",
        "answer": "Do not approve immediately; tag as Discrepancy - Human Specialist Review Required."
    },
    {
        "query_id": "Q041",
        "question": "How should an agent communicate with a customer when system discrepancies are identified?",
        "source": "bestbuy_customer_resolution_and_goodwill_guidelines.pdf",
        "passage": "Neutral Protocol: Tag the ticket as 'Discrepancy - Human Specialist Review Required'. Do not accuse the customer; neutrally inform them of system records and request additional verification documentation.",
        "answer": "Do not accuse the customer; inform them neutrally and request verification documents."
    },

    # --- Category 10: Real Lenovo Hardware Warranty Clauses ---
    {
        "query_id": "Q042",
        "question": "Under the Lenovo Limited Warranty, what is Lenovo's primary responsibility when a defect occurs?",
        "source": "real_lenovo_warranty.pdf",
        "passage": "Lenovo warrants that each Lenovo hardware product that you purchase is free from defects in materials and workmanship under normal use during the warranty period.",
        "answer": "To provide warranty service for defects in materials or workmanship under normal use."
    },
    {
        "query_id": "Q043",
        "question": "Under what condition will Lenovo provide a refund under its limited hardware warranty?",
        "source": "real_lenovo_warranty.pdf",
        "passage": "If the Service Provider determines that it is unable to either repair or replace your product, your sole remedy under this Limited Warranty is to return the product to your place of purchase or to Lenovo for a refund of your purchase price.",
        "answer": "Only if the Service Provider determines that it is unable to either repair or replace the product."
    },
    {
        "query_id": "Q044",
        "question": "What parts become the property of Lenovo during a warranty replacement?",
        "source": "real_lenovo_warranty.pdf",
        "passage": "When warranty service involves the replacement of a product or part, the replaced product or part becomes Lenovo's property and the replacement product or part becomes your property.",
        "answer": "The replaced product or part becomes Lenovo's property."
    },
    {
        "query_id": "Q045",
        "question": "Are replacement parts provided by Lenovo brand new or functionally equivalent?",
        "source": "real_lenovo_warranty.pdf",
        "passage": "Replacement products or parts may not be new, but will be in good working order and at least functionally equivalent to the original product or part.",
        "answer": "They may not be new, but must be in good working order and at least functionally equivalent."
    },
    {
        "query_id": "Q046",
        "question": "Does the Lenovo warranty cover uninterrupted or error-free operation of software?",
        "source": "real_lenovo_warranty.pdf",
        "passage": "uninterrupted or error-free operation of a product",
        "answer": "No, uninterrupted or error-free operation is excluded."
    },
    {
        "query_id": "Q047",
        "question": "Are failures resulting from unauthorized modifications or non-Lenovo parts covered by Lenovo?",
        "source": "real_lenovo_warranty.pdf",
        "passage": "failure of, or damage caused by, any third party products, including those that Lenovo may provide or integrate into the Lenovo product at your request",
        "answer": "No, damage caused by third-party products or unauthorized changes is excluded."
    },
    {
        "query_id": "Q048",
        "question": "What is a Customer Replaceable Unit (CRU) in the Lenovo warranty procedure?",
        "source": "real_lenovo_warranty.pdf",
        "passage": "Under CRU Service, the Service Provider will ship CRUs to you at its expense for installation by you.",
        "answer": "A component shipped directly to the customer for self-installation."
    },
    {
        "query_id": "Q049",
        "question": "Who is responsible for packaging when shipping a machine for Lenovo depot warranty service?",
        "source": "real_lenovo_warranty.pdf",
        "passage": "You are responsible for disconnecting the product and packing it in a shipping container provided to you",
        "answer": "The customer is responsible for packing it in the provided shipping container."
    },
    {
        "query_id": "Q050",
        "question": "Does Lenovo assume liability for loss or corruption of confidential customer data during repair?",
        "source": "real_lenovo_warranty.pdf",
        "passage": "loss of, or damage to, your data by a product",
        "answer": "No, loss or damage to data is excluded from warranty liability."
    },
    {
        "query_id": "Q051",
        "question": "Can standard customers return an opened LG Smart TV within 15 days for a full refund?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "General Consumer Electronics: Standard retail customers have 15 calendar days from the verified delivery or pickup date to return or exchange eligible hardware, TVs, computers, audio, and accessories.",
        "answer": "Yes, TVs are covered under the standard 15 calendar day return period."
    },
    {
        "query_id": "Q052",
        "question": "What is the return period for an opened Nintendo Switch if purchased by a My Best Buy Plus member?",
        "source": "bestbuy_return_and_exchange_policy.pdf",
        "passage": "My Best Buy Plus™ & My Best Buy Total™ Members: Active members enjoy an extended 60-calendar-day return window on almost all standard product purchases.",
        "answer": "60 calendar days."
    }
]

def main():
    print(f"Writing {len(BENCHMARK_ITEMS)} benchmark questions to {BENCHMARK_FILE}...")
    with open(BENCHMARK_FILE, "w", encoding="utf-8") as f:
        for item in BENCHMARK_ITEMS:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Successfully generated {len(BENCHMARK_ITEMS)} evaluation questions!")

if __name__ == "__main__":
    main()
