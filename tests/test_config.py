from pathlib import Path

import pytest
from pydantic import ValidationError

from voiceify.config import Settings


def test_defaults() -> None:
    settings = Settings()
    assert settings.log_level == "INFO"
    assert settings.artifacts_dir == Path("artifacts")
    assert settings.documents_path == Path("artifacts/documents.jsonl")


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ARTIFACTS_DIR", "out")
    assert Settings().documents_path == Path("out/documents.jsonl")


def test_primary_editor_timeout_can_be_set_independently(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().source_editor_primary_timeout_seconds == 180
    monkeypatch.setenv("APP_SOURCE_EDITOR_PRIMARY_TIMEOUT_SECONDS", "60")
    settings = Settings()
    assert settings.source_editor_primary_timeout_seconds == 60
    assert settings.upstream_timeout_seconds == 900


def test_environment_variables_win_over_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    Path(".env").write_text("APP_ARTIFACTS_DIR=from_file\nAPP_LOG_LEVEL=DEBUG\n")
    monkeypatch.setenv("APP_ARTIFACTS_DIR", "from_env")
    settings = Settings()
    assert settings.artifacts_dir == Path("from_env")
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize(
    ("key", "value"),
    [("APP_USER_AGENT", ""), ("APP_LOG_LEVEL", "LOUD"), ("APP_SOURCE_EDITOR_PRIMARY_TIMEOUT_SECONDS", "0")],
)
def test_invalid_values_fail_fast(monkeypatch: pytest.MonkeyPatch, key: str, value: str) -> None:
    monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError):
        Settings()


def test_meta_settings_use_the_handbook_variable_names_without_the_app_prefix() -> None:
    Path(".env").write_text("META_API_KEY=from-file\nMETA_MODEL_ID=muse-x\nUNRELATED=1\nMLFLOW_EXPERIMENT_NAME=twin\n")
    settings = Settings()
    assert settings.meta_api_key is not None
    assert settings.meta_api_key.get_secret_value() == "from-file"
    assert settings.meta_model_id == "muse-x"
    assert (settings.meta_base_url, settings.meta_judge_model_id) == ("https://api.meta.ai/v1", "muse-spark-1.3")


def test_the_api_key_never_appears_in_repr_or_dumps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("META_API_KEY", "super-secret")
    settings = Settings()
    assert "super-secret" not in repr(settings)
    assert "super-secret" not in settings.model_dump_json()


def test_no_key_by_default() -> None:
    assert Settings().meta_api_key is None


@pytest.mark.parametrize(("low", "high"), [("500", "500"), ("900", "100")])
def test_chunk_bounds_must_be_ordered(monkeypatch: pytest.MonkeyPatch, low: str, high: str) -> None:
    monkeypatch.setenv("APP_CHUNK_MIN_CHARS", low)
    monkeypatch.setenv("APP_CHUNK_MAX_CHARS", high)
    with pytest.raises(ValidationError, match="smaller than"):
        Settings()


def test_stage_paths_live_under_the_artifacts_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ARTIFACTS_DIR", "out")
    settings = Settings()
    assert settings.chunks_path == Path("out/chunks.jsonl")
    assert settings.index_dir == Path("out/index")
    assert settings.pairs_path == Path("out/pairs.jsonl")


def test_settings_are_immutable() -> None:
    with pytest.raises(ValidationError):
        Settings().log_level = "DEBUG"
