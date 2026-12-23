"""The OpenAI-compatible Meta API, behind a one-method protocol so tests and later stages can swap it."""

from typing import Protocol

from openai import OpenAI

from voiceify.config import Settings


class ConfigurationError(Exception):
    """A required setting is missing; the message says which one and where to put it."""


class ChatClient(Protocol):
    """Anything that can answer one system+user prompt with text."""

    def complete(self, system: str, user: str, model: str | None = None, temperature: float | None = None) -> str:
        """Return the model's reply to ``user`` under ``system``."""
        ...


class MetaChat:
    """Chat completions against the Meta API.

    ``max_tokens`` is deliberately never sent: reasoning tokens count against it on Muse models, so a
    small limit silently returns an empty visible answer.
    """

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        """Create the underlying client; ``model`` is the default when a call does not name one."""
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    def complete(self, system: str, user: str, model: str | None = None, temperature: float | None = None) -> str:
        """Return the text of the first choice, or an empty string if the model returned none."""
        response = self._client.chat.completions.create(
            model=model or self._model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    def close(self) -> None:
        """Close pooled connections now rather than when the garbage collector gets round to it."""
        self._client.close()


def build_chat_client(settings: Settings) -> MetaChat:
    """Create the Meta client from settings, failing early with a fix rather than deep inside a run."""
    if settings.meta_api_key is None:
        raise ConfigurationError("META_API_KEY is not set; put it in .env or the environment")
    return MetaChat(settings.meta_api_key.get_secret_value(), settings.meta_base_url, settings.meta_model_id)
