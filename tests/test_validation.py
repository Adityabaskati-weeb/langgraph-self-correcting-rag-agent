import unittest

from rag_agent_lib.validation import validate_generated_code


class ValidationTests(unittest.TestCase):
    def test_valid_syntax_passes(self):
        success, message = validate_generated_code("print('ok')", "syntax", 5)

        self.assertTrue(success)
        self.assertIn("Syntax validation passed", message)

    def test_eval_is_blocked(self):
        success, message = validate_generated_code("eval('1 + 1')", "syntax", 5)

        self.assertFalse(success)
        self.assertIn("blocked operations", message)

    def test_subprocess_mode_captures_runtime_failure(self):
        success, message = validate_generated_code("raise RuntimeError('boom')", "subprocess", 5)

        self.assertFalse(success)
        self.assertIn("RuntimeError", message)


if __name__ == "__main__":
    unittest.main()
