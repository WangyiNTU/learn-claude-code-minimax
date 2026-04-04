import os
from typing import Any

from anthropic import Anthropic
from dotenv import load_dotenv


MINIMAX_GLOBAL_BASE_URL = "https://api.minimax.io/anthropic"
MINIMAX_CN_BASE_URL = "https://api.minimaxi.com/anthropic"
MINIMAX_MODEL = "MiniMax-M2.7"


class _MessagesFallback:
    def __init__(self, clients: list[Anthropic]):
        self._clients = clients

    def create(self, **kwargs: Any):
        last_error = None
        for client in self._clients:
            try:
                return client.messages.create(**kwargs)
            except Exception as exc:
                last_error = exc
        raise last_error


class _AnthropicFallbackClient:
    def __init__(self, clients: list[Anthropic]):
        self._clients = clients
        self.messages = _MessagesFallback(clients)


def _make_client():
    explicit_anthropic = bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_BASE_URL"))
    explicit_minimax_base_url = os.getenv("MINIMAX_BASE_URL")

    if explicit_minimax_base_url:
        return Anthropic(base_url=explicit_minimax_base_url)

    if explicit_anthropic and not os.getenv("MINIMAX_API_KEY"):
        return Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))

    if os.getenv("MINIMAX_API_KEY") and not os.getenv("ANTHROPIC_BASE_URL"):
        return _AnthropicFallbackClient([
            Anthropic(base_url=MINIMAX_CN_BASE_URL),
            Anthropic(base_url=MINIMAX_GLOBAL_BASE_URL),
        ])

    return Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))


def _configure_env() -> None:
    load_dotenv(override=True)

    minimax_key = os.getenv("MINIMAX_API_KEY")
    if minimax_key and not os.getenv("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = minimax_key

    if os.getenv("MINIMAX_BASE_URL") and not os.getenv("ANTHROPIC_BASE_URL"):
        os.environ["ANTHROPIC_BASE_URL"] = os.getenv("MINIMAX_BASE_URL")

    if minimax_key and not os.getenv("MODEL_ID"):
        os.environ["MODEL_ID"] = MINIMAX_MODEL

    if os.getenv("ANTHROPIC_BASE_URL"):
        os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)


_configure_env()

client = _make_client()
MODEL = os.environ["MODEL_ID"]
