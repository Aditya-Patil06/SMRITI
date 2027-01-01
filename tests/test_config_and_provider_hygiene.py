import hashlib
import os
import pytest

from smriti.config import DEFAULT_CORS_ORIGINS, DEV_SECRET_KEY, Settings, parse_cors_origins
from smriti.embeddings import LocalEmbeddingProvider, MockEmbeddingProvider
import smriti.vector_store as vs_module


def test_default_cors_origins_development(monkeypatch):
    monkeypatch.delenv("SMRITI_ENV", raising=False)
    monkeypatch.delenv("SMRITI_CORS_ORIGINS", raising=False)

    cfg = Settings()
    assert cfg.cors_origins == DEFAULT_CORS_ORIGINS
    assert "*" not in cfg.cors_origins
    assert cfg.secret_key == DEV_SECRET_KEY


def test_default_cors_origins_production_is_empty(monkeypatch):
    monkeypatch.setenv("SMRITI_ENV", "production")
    monkeypatch.delenv("SMRITI_CORS_ORIGINS", raising=False)
    monkeypatch.setenv("SMRITI_SECRET_KEY", "test-prod-secret-value")

    cfg = Settings()
    assert cfg.cors_origins == []
    assert "*" not in cfg.cors_origins


def test_settings_env_kwarg_controls_production_cors_default(monkeypatch):
    monkeypatch.delenv("SMRITI_ENV", raising=False)
    monkeypatch.delenv("SMRITI_CORS_ORIGINS", raising=False)

    cfg = Settings(env="production", secret_key="test-prod-secret-value")
    assert cfg.cors_origins == []
    assert "*" not in cfg.cors_origins


def test_settings_env_kwarg_rejects_wildcard_env_cors_in_production(monkeypatch):
    monkeypatch.delenv("SMRITI_ENV", raising=False)
    monkeypatch.setenv("SMRITI_CORS_ORIGINS", '["*"]')

    with pytest.raises(ValueError, match="Wildcard '\\*' CORS origin"):
        Settings(env="production", secret_key="test-prod-secret-value")


def test_settings_explicit_cors_origins_preserved(monkeypatch):
    monkeypatch.delenv("SMRITI_ENV", raising=False)
    monkeypatch.setenv("SMRITI_CORS_ORIGINS", '["https://env.example.com"]')

    prod_cfg = Settings(
        env="production",
        secret_key="test-prod-secret-value",
        cors_origins=["https://explicit.example.com"],
    )
    assert prod_cfg.cors_origins == ["https://explicit.example.com"]

    dev_cfg = Settings(env="development", cors_origins=["http://localhost:8080"])
    assert dev_cfg.cors_origins == ["http://localhost:8080"]


def test_cors_origins_json_array_parsed(monkeypatch):
    monkeypatch.setenv("SMRITI_ENV", "development")
    monkeypatch.setenv(
        "SMRITI_CORS_ORIGINS",
        '["http://localhost:5173","http://localhost:3000","https://app.example.com"]',
    )

    cfg = Settings()
    assert cfg.cors_origins == [
        "http://localhost:5173",
        "http://localhost:3000",
        "https://app.example.com",
    ]


def test_cors_origins_comma_separated_parsed(monkeypatch):
    monkeypatch.setenv("SMRITI_ENV", "production")
    monkeypatch.setenv("SMRITI_SECRET_KEY", "test-prod-secret-value")
    monkeypatch.setenv("SMRITI_CORS_ORIGINS", "https://one.example.com, https://two.example.com ")

    cfg = Settings()
    assert cfg.cors_origins == ["https://one.example.com", "https://two.example.com"]


def test_cors_origins_explicit_empty_json_array():
    assert parse_cors_origins("[]", env="development") == []
    assert parse_cors_origins("   ", env="development") == DEFAULT_CORS_ORIGINS


@pytest.mark.parametrize("bad_value", ["[not-json", '{"a": 1}', '["http://ok", 123]', '[""]'])
def test_cors_origins_malformed_json_rejected(bad_value):
    with pytest.raises(ValueError, match="SMRITI_CORS_ORIGINS"):
        parse_cors_origins(bad_value, env="development")


def test_cors_wildcard_rejected_in_production(monkeypatch):
    monkeypatch.setenv("SMRITI_ENV", "production")
    monkeypatch.setenv("SMRITI_SECRET_KEY", "test-prod-secret-value")
    monkeypatch.setenv("SMRITI_CORS_ORIGINS", '["*"]')

    with pytest.raises(ValueError, match="Wildcard '\\*' CORS origin"):
        Settings()

    with pytest.raises(ValueError, match="Wildcard '\\*' CORS origin"):
        Settings(env="production", secret_key="test-prod-secret-value", cors_origins=["*"])


@pytest.mark.parametrize("bad_secret", [None, "", "   ", DEV_SECRET_KEY])
def test_production_rejects_missing_or_default_secret_key(monkeypatch, bad_secret):
    monkeypatch.setenv("SMRITI_ENV", "production")
    monkeypatch.delenv("SMRITI_CORS_ORIGINS", raising=False)
    if bad_secret is None:
        monkeypatch.delenv("SMRITI_SECRET_KEY", raising=False)
    else:
        monkeypatch.setenv("SMRITI_SECRET_KEY", bad_secret)

    with pytest.raises(ValueError, match="SMRITI_SECRET_KEY"):
        Settings()


@pytest.mark.parametrize("invalid_provider", ["unknown", "openai", "huggingface", "", "   "])
def test_invalid_embedding_provider_fails_clearly(monkeypatch, invalid_provider):
    monkeypatch.setattr(vs_module, "_provider_instance", None)
    monkeypatch.setattr(vs_module.settings, "embedding_provider", invalid_provider)

    with pytest.raises(ValueError) as exc_info:
        vs_module.get_embedding_provider()

    msg = str(exc_info.value)
    assert "Unsupported SMRITI_EMBEDDING_PROVIDER" in msg
    assert "local" in msg
    assert "mock" in msg


@pytest.mark.parametrize("provider_value", ["mock", " MOCK "])
def test_valid_mock_embedding_provider(monkeypatch, provider_value):
    monkeypatch.setattr(vs_module, "_provider_instance", None)
    monkeypatch.setattr(vs_module.settings, "embedding_provider", provider_value)

    provider = vs_module.get_embedding_provider()
    assert isinstance(provider, MockEmbeddingProvider)
    assert provider.dimension == 128


@pytest.mark.parametrize("provider_value", ["local", " Local "])
def test_valid_local_embedding_provider(monkeypatch, provider_value):
    monkeypatch.setattr(vs_module, "_provider_instance", None)
    monkeypatch.setattr(vs_module.settings, "embedding_provider", provider_value)

    provider = vs_module.get_embedding_provider()
    assert isinstance(provider, LocalEmbeddingProvider)


def test_vector_store_similarity_leaves_default_cache_unchanged(tmp_path):
    from tests.test_smriti_core import test_vector_store_similarity

    default_cache = os.path.join(os.getcwd(), "storage", "vectors.json")
    before_exists = os.path.exists(default_cache)
    before_hash = hashlib.sha256(open(default_cache, "rb").read()).hexdigest() if before_exists else None

    test_vector_store_similarity(tmp_path)

    after_exists = os.path.exists(default_cache)
    after_hash = hashlib.sha256(open(default_cache, "rb").read()).hexdigest() if after_exists else None
    assert after_exists == before_exists
    assert after_hash == before_hash
