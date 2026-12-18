"""Risk scoring tests. Run with: python -m unittest tests.test_risk_engine"""

import unittest

from src.risk_engine import calculate_claim_risk

ORDER = {
    "price": 849.99,
    "status": "Delivered",
    "carrier_delivery_proof": "Signature obtained",
    "membership_status": "Standard",
    "warranty_plan": "Standard manufacturer warranty",
}


def flags(text):
    return " ".join(calculate_claim_risk(text, ORDER, days_elapsed=10)["red_flags"])


class RiskEngineTests(unittest.TestCase):
    def test_lost_item_other_than_parcel_is_not_non_delivery(self):
        for text in ("I lost my receipt. How can I verify this purchase?",
                     "I have my order number but lost the invoice."):
            with self.subTest(text):
                self.assertEqual(flags(text), "")

    def test_non_delivery_is_still_flagged(self):
        for text in ("I never received my laptop.", "My parcel was lost.",
                     "It was lost in transit.", "The courier lost my package."):
            with self.subTest(text):
                self.assertIn("CRITICAL DISCREPANCY", flags(text))

    def test_damage_on_arrival_is_not_accidental_damage(self):
        for text in ("My TV arrived with a cracked screen.", "The box came smashed."):
            with self.subTest(text):
                report = calculate_claim_risk(text, ORDER, days_elapsed=10)
                self.assertEqual(report["risk_score"], 10)
                self.assertEqual(report["red_flags"], [])
                self.assertIn("Damage reported on arrival", " ".join(report["positive_indicators"]))

    def test_customer_damage_is_still_flagged(self):
        for text in ("I dropped my TV and the screen is cracked.",
                     "It arrived fine but I cracked it.",
                     "It arrived with a cracked corner, then I dropped it."):
            with self.subTest(text):
                self.assertIn("POLICY EXCLUSION", flags(text))


if __name__ == "__main__":
    unittest.main()
