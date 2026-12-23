import openai
import pytest

from voiceify.config import Settings
from voiceify.llm import ConfigurationError, MetaChat, build_chat_client


def test_real_completion_follows_the_instruction(meta_chat: MetaChat) -> None:
    reply = meta_chat.complete("Reply with one word only.", "What colour is a clear daytime sky?", temperature=0)
    assert "blue" in reply.lower()
    assert len(reply.split()) <= 3


def test_a_named_model_overrides_the_default(meta_chat: MetaChat) -> None:
    judge = Settings().meta_judge_model_id
    reply = meta_chat.complete("Reply with digits only.", "What is 2 + 3?", model=judge, temperature=0)
    assert "5" in reply


def test_missing_key_fails_early_with_the_fix() -> None:
    with pytest.raises(ConfigurationError, match="META_API_KEY"):
        build_chat_client(Settings())


def test_client_is_built_from_settings(meta_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("META_API_KEY", "not-a-real-key")
    with pytest.raises(openai.AuthenticationError):
        build_chat_client(Settings()).complete("s", "hello")
