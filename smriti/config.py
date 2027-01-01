import json
import os
from typing import Any, List, Optional
from pydantic import BaseModel, Field, model_validator

DEV_SECRET_KEY = "dev-secret-key-smriti-memory-layer"
DEFAULT_CORS_ORIGINS: List[str] = [
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
]


def parse_cors_origins(raw: Optional[str], env: str = "development") -> List[str]:
    """Parse SMRITI_CORS_ORIGINS from a JSON array (documented format) or comma-separated list."""
    is_prod = env.strip().lower() == "production"
    if raw is None or not raw.strip():
        return [] if is_prod else list(DEFAULT_CORS_ORIGINS)

    stripped = raw.strip()
    if stripped.startswith(("[", "{")):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "SMRITI_CORS_ORIGINS must be a valid JSON array of origin strings."
            ) from exc
        if not isinstance(parsed, list) or not all(
            isinstance(origin, str) and origin.strip() for origin in parsed
        ):
            raise ValueError(
                "SMRITI_CORS_ORIGINS JSON array must contain only non-empty strings."
            )
        origins = [origin.strip() for origin in parsed]
    else:
        origins = [origin.strip() for origin in stripped.split(",") if origin.strip()]
        if not origins:
            raise ValueError("SMRITI_CORS_ORIGINS must contain at least one valid origin.")

    if is_prod and "*" in origins:
        raise ValueError("Wildcard '*' CORS origin is not allowed when SMRITI_ENV=production.")

    return origins


def normalize_database_url(url: str) -> str:
    """Normalize PostgreSQL URLs to the psycopg3 SQLAlchemy dialect (postgresql+psycopg://)."""
    cleaned = url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://"):]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://"):]
    return cleaned


def _parse_int_env(name: str, default: int, min_value: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    return value


class Settings(BaseModel):
    env: str = Field(default_factory=lambda: os.getenv("SMRITI_ENV", "development"))
    debug: bool = Field(default_factory=lambda: os.getenv("SMRITI_DEBUG", "true").lower() == "true")
    database_url: str = Field(default_factory=lambda: os.getenv("SMRITI_DATABASE_URL", "sqlite:///./smriti.db"))
    db_pool_size: int = Field(default_factory=lambda: _parse_int_env("SMRITI_DB_POOL_SIZE", 5, 1))
    db_max_overflow: int = Field(default_factory=lambda: _parse_int_env("SMRITI_DB_MAX_OVERFLOW", 10, 0))
    db_pool_timeout: int = Field(default_factory=lambda: _parse_int_env("SMRITI_DB_POOL_TIMEOUT", 30, 1))
    db_pool_recycle: int = Field(default_factory=lambda: _parse_int_env("SMRITI_DB_POOL_RECYCLE", 1800, -1))
    db_pool_pre_ping: bool = Field(
        default_factory=lambda: os.getenv("SMRITI_DB_POOL_PRE_PING", "true").strip().lower() == "true"
    )
    db_connect_timeout: int = Field(default_factory=lambda: _parse_int_env("SMRITI_DB_CONNECT_TIMEOUT", 10, 1))
    storage_dir: str = Field(default_factory=lambda: os.getenv("SMRITI_STORAGE_DIR", "./storage"))
    secret_key: str = Field(default_factory=lambda: os.getenv("SMRITI_SECRET_KEY", DEV_SECRET_KEY))
    cors_origins: List[str] = Field(default_factory=list)
    embedding_provider: str = Field(default_factory=lambda: os.getenv("SMRITI_EMBEDDING_PROVIDER", "local"))
    embedding_model: str = Field(default_factory=lambda: os.getenv("SMRITI_EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    mcp_user_id: Optional[str] = Field(default_factory=lambda: os.getenv("SMRITI_MCP_USER_ID"))
    mcp_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("SMRITI_MCP_API_KEY"))
    actions_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("SMRITI_ACTIONS_API_KEY"))
    actions_user_id: Optional[str] = Field(default_factory=lambda: os.getenv("SMRITI_ACTIONS_USER_ID"))
    audit_read_access: bool = Field(
        default_factory=lambda: os.getenv("SMRITI_AUDIT_READ_ACCESS", "false").strip().lower() == "true"
    )

    @model_validator(mode="before")
    @classmethod
    def _resolve_cors_origins_for_env(cls, data: Any) -> Any:
        if isinstance(data, dict) and "cors_origins" not in data:
            effective_env = data.get("env")
            if effective_env is None:
                effective_env = os.getenv("SMRITI_ENV", "development")
            resolved = dict(data)
            resolved["cors_origins"] = parse_cors_origins(
                os.getenv("SMRITI_CORS_ORIGINS"),
                env=str(effective_env),
            )
            return resolved
        return data

    @model_validator(mode="after")
    def _validate_production_security(self) -> "Settings":
        if self.env.strip().lower() == "production":
            if "*" in self.cors_origins:
                raise ValueError(
                    "Wildcard '*' CORS origin is not allowed when SMRITI_ENV=production."
                )
            if not self.secret_key or not self.secret_key.strip() or self.secret_key.strip() == DEV_SECRET_KEY:
                raise ValueError(
                    "SMRITI_SECRET_KEY must be explicitly set to a non-default value when SMRITI_ENV=production."
                )
        return self


settings = Settings()
