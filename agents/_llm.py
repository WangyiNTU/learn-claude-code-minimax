import os

from anthropic import Anthropic
from dotenv import load_dotenv


MINIMAX_BASE_URL = "https://api.minimax.io/anthropic"
MINIMAX_MODEL = "MiniMax-M2.7"


def _configure_env() -> None:
    load_dotenv(override=True)

    minimax_key = os.getenv("MINIMAX_API_KEY")
    if minimax_key and not os.getenv("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = minimax_key

    if minimax_key and not os.getenv("ANTHROPIC_BASE_URL"):
        os.environ["ANTHROPIC_BASE_URL"] = MINIMAX_BASE_URL

    if minimax_key and not os.getenv("MODEL_ID"):
        os.environ["MODEL_ID"] = MINIMAX_MODEL

    if os.getenv("ANTHROPIC_BASE_URL"):
        os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)


_configure_env()

client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]
