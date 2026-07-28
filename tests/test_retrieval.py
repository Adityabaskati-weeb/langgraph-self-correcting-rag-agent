import unittest
from pathlib import Path

from rag_agent_lib.retrieval import retrieve_context, retrieve_lexical_context


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"source": "scheduler", "content": "Use DPMSolverMultistepScheduler for fast inference steps."},
            {"source": "pipeline", "content": "StableDiffusionPipeline creates images from text prompts."},
            {"source": "unrelated", "content": "This page talks about audio processing."},
        ]

    def test_lexical_retrieval_prefers_matching_chunk(self):
        context = retrieve_lexical_context("stable diffusion text image prompt", self.chunks, 1, 500)

        self.assertIn("StableDiffusionPipeline", context)
        self.assertIn("Source: pipeline", context)

    def test_retrieve_context_falls_back_to_lexical_for_missing_semantic_dependency(self):
        context, mode = retrieve_context(
            "fast inference scheduler",
            self.chunks,
            top_k=1,
            char_limit=500,
            mode="lexical",
            embedding_model="unused",
            embedding_cache=Path(".cache/test_embeddings.json"),
        )

        self.assertEqual(mode, "lexical")
        self.assertIn("DPMSolver", context)


if __name__ == "__main__":
    unittest.main()
