import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chunking_indexing import chunk_text, hashed_embedding


class ChunkingTests(unittest.TestCase):
    def test_chunk_text_returns_non_empty_chunks(self):
        chunks = chunk_text("word " * 300, chunk_size=100, overlap=10)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunks))

    def test_hashed_embedding_has_expected_dimension(self):
        vector = hashed_embedding("billing dispute unauthorized charge")
        self.assertEqual(vector.shape[0], 384)


if __name__ == "__main__":
    unittest.main()
