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
                self.messages = types.SimpleNamespace(create=lambda **kw: {"kwargs": kw, "base_url": kwargs.get("base_url")})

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
            self.assertEqual(os.environ["MODEL_ID"], "MiniMax-M2.7")
            self.assertFalse("ANTHROPIC_BASE_URL" in os.environ)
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

    def test_minimax_client_falls_back_from_cn_to_global(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MINIMAX_API_KEY": "mini-key",
            },
            clear=False,
        ):
            for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "MODEL_ID", "MINIMAX_BASE_URL"):
                os.environ.pop(key, None)

            module = self.load_llm_module()
            module.client._clients[0].messages.create = lambda **kw: (_ for _ in ()).throw(RuntimeError("cn failed"))
            module.client._clients[1].messages.create = lambda **kw: {"ok": True, "base_url": module.client._clients[1].kwargs["base_url"]}

            result = module.client.messages.create(model="test", messages=[])
            self.assertEqual(result["base_url"], "https://api.minimax.io/anthropic")

    def test_explicit_minimax_base_url_overrides_region(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MINIMAX_API_KEY": "mini-key",
                "MINIMAX_BASE_URL": "https://custom.minimax.example/anthropic",
            },
            clear=False,
        ):
            for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "MODEL_ID"):
                os.environ.pop(key, None)

            module = self.load_llm_module()

            self.assertEqual(os.environ["ANTHROPIC_BASE_URL"], "https://custom.minimax.example/anthropic")
            self.assertEqual(module.client.kwargs["base_url"], "https://custom.minimax.example/anthropic")


if __name__ == "__main__":
    unittest.main()
