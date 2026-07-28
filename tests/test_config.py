import os
import unittest
from unittest.mock import patch

from rag_agent_lib.config import Settings, env_int


class ConfigTests(unittest.TestCase):
    def test_env_int_uses_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(env_int("MISSING_VALUE", 7), 7)

    def test_env_int_rejects_invalid_value(self):
        with patch.dict(os.environ, {"BAD_INT": "abc"}):
            with self.assertRaises(ValueError):
                env_int("BAD_INT", 7)

    def test_settings_reads_model_override(self):
        with patch.dict(os.environ, {"GOOGLE_MODEL": "gemini-test"}, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.model_name, "gemini-test")


if __name__ == "__main__":
    unittest.main()
