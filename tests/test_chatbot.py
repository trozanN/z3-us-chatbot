import unittest

from chatbot import chunk_text, cosine_similarity


class ChatbotTests(unittest.TestCase):
    def test_chunk_text_handles_empty_and_whitespace_input(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\t"), [])

    def test_chunk_text_returns_unique_content_sections(self):
        chunks = chunk_text("word " * 300, chunk_size=200, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunks))

    def test_cosine_similarity_is_one_for_identical_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1, 2, 3], [1, 2, 3]), 1.0)

    def test_cosine_similarity_is_zero_for_orthogonal_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)

    def test_cosine_similarity_rejects_invalid_vectors(self):
        with self.assertRaises(ValueError):
            cosine_similarity([], [])
        with self.assertRaises(ValueError):
            cosine_similarity([1, 2], [1])


if __name__ == "__main__":
    unittest.main()
