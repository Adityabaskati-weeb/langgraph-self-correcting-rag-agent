import unittest
from pathlib import Path

from rag_agent_lib.output import save_solution


class OutputTests(unittest.TestCase):
    def test_save_solution_writes_code_and_metadata(self):
        solution = {
            "output": "print('hello')",
            "description": "demo",
            "explanation": "test metadata",
        }

        output_dir = Path(".tmp") / "test_output"
        script_path, metadata_path = save_solution(solution, output_dir, "make demo")

        self.assertTrue(script_path.exists())
        self.assertTrue(metadata_path.exists())
        self.assertEqual(script_path.read_text(encoding="utf-8"), "print('hello')")
        self.assertIn("make demo", metadata_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
