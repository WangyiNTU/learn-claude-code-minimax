import importlib
import os
import sys
import types
import unittest
from unittest.mock import patch


class LlmConfigTests(unittest.TestCase):
    def load_llm_module(self):
        fake_anthropic = types.ModuleType("anthropic")
        fake_dotenv = types.ModuleType("dotenv")

        class FakeAnthropic:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

        fake_anthropic.Anthropic = FakeAnthropic
        fake_dotenv.load_dotenv = lambda override=True: None

        sys.modules.pop("agents._llm", None)
        with patch.dict(sys.modules, {"anthropic": fake_anthropic, "dotenv": fake_dotenv}):
            return importlib.import_module("agents._llm")

    def test_minimax_key_sets_anthropic_compat_defaults(self) -> None:
        with patch.dict(
            os.environ,
            {"MINIMAX_API_KEY": "mini-key"},
            clear=False,
        ):
            for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "MODEL_ID"):
                os.environ.pop(key, None)

            module = self.load_llm_module()

            self.assertEqual(os.environ["ANTHROPIC_API_KEY"], "mini-key")
            self.assertEqual(os.environ["ANTHROPIC_BASE_URL"], "https://api.minimax.io/anthropic")
            self.assertEqual(os.environ["MODEL_ID"], "MiniMax-M2.7")
            self.assertEqual(module.client.kwargs["base_url"], "https://api.minimax.io/anthropic")
            self.assertEqual(module.MODEL, "MiniMax-M2.7")

    def test_existing_anthropic_settings_are_preserved(self) -> None:
        with patch.dict(
            os.environ,
            {
                "ANTHROPIC_API_KEY": "anth-key",
                "ANTHROPIC_BASE_URL": "https://custom.example/anthropic",
                "MODEL_ID": "custom-model",
                "MINIMAX_API_KEY": "mini-key",
            },
            clear=False,
        ):
            module = self.load_llm_module()

            self.assertEqual(os.environ["ANTHROPIC_API_KEY"], "anth-key")
            self.assertEqual(os.environ["ANTHROPIC_BASE_URL"], "https://custom.example/anthropic")
            self.assertEqual(os.environ["MODEL_ID"], "custom-model")
            self.assertEqual(module.client.kwargs["base_url"], "https://custom.example/anthropic")
            self.assertEqual(module.MODEL, "custom-model")


if __name__ == "__main__":
    unittest.main()
