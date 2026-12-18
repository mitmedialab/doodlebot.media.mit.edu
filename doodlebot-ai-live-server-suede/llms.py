from typing import Optional

import openai

from .config import PARLEY_API_KEY, PARLEY_BASE_URL

_openai_client: Optional[openai.OpenAI] = None


def openai_client() -> openai.OpenAI:
    """The process-wide OpenAI SDK client, pointed at Parley and constructed on
    first use."""
    global _openai_client
    if _openai_client is None:
        _openai_client = openai.OpenAI(api_key=PARLEY_API_KEY, base_url=PARLEY_BASE_URL)
    return _openai_client
