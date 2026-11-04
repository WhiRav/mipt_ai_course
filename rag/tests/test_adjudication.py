import hashlib
import unittest

from adjudicate import apply_review


class TestAdjudication(unittest.TestCase):
    def test_rejections_keep_immutable_evidence_and_category_weight(self):
        metrics = {"Q": 1.0, "details": [{"id": str(i), "category": str(i), "score": 1.0} for i in range(4)]}
        review = {"answers_sha256": hashlib.sha256(b"test").hexdigest(), "rejections": {"0": "False equality"}}
        result = apply_review(metrics, review, b"test")
        self.assertEqual(result["reviewed_Q"], .75)
        self.assertEqual(metrics["details"][0]["score"], 1.0)
        with self.assertRaises(ValueError):
            apply_review(metrics, review, b"different")
