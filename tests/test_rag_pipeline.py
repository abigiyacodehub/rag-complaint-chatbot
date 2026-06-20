import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import VECTOR_INDEX, VECTOR_METADATA
from rag_pipeline import answer_question, retrieve


class RagPipelineTests(unittest.TestCase):
    def test_vector_store_artifacts_exist(self):
        self.assertTrue(VECTOR_INDEX.exists())
        self.assertTrue(VECTOR_METADATA.exists())

    def test_retrieve_returns_traceable_metadata(self):
        results = retrieve("credit card payment issue", top_k=3, product_category="Credit Card")
        self.assertEqual(len(results), 3)
        self.assertIn("complaint_id", results[0])
        self.assertEqual(results[0]["product_category"], "Credit Card")

    def test_answer_question_includes_evidence(self):
        result = answer_question("Why are customers frustrated with credit cards?", product_category="Credit Card")
        self.assertIn("Representative evidence:", result["answer"])
        self.assertTrue(result["retrieved"])


if __name__ == "__main__":
    unittest.main()
