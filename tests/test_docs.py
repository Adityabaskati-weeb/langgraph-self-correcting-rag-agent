import unittest

from rag_agent_lib.docs import chunk_docs, normalize_text


class DocsTests(unittest.TestCase):
    def test_normalize_text_compacts_whitespace(self):
        self.assertEqual(normalize_text("hello\n\n   world"), "hello world")

    def test_chunk_docs_uses_overlap_and_keeps_source(self):
        docs = [{"source": "doc-a", "content": "a" * 260}]

        chunks = chunk_docs(docs, chunk_size=150, overlap=50)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["source"], "doc-a")
        self.assertEqual(len(chunks[0]["content"]), 150)


if __name__ == "__main__":
    unittest.main()
