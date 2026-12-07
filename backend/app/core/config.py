import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    # Resolve the project configuration consistently when Uvicorn is launched
    # from either the repository root or another working directory.
    model_config = SettingsConfigDict(env_file=REPOSITORY_ROOT / ".env", extra="ignore")

    app_env: str = "development"
    log_level: str = "INFO"
    database_url: str = Field(default_factory=lambda: f"sqlite:///{REPOSITORY_ROOT / 'healthwise.db'}")
    jwt_secret_key: SecretStr | None = None
    jwt_algorithm: str = "HS256"
    jwt_access_token_minutes: int = Field(default=60, ge=1, le=10080)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=5, ge=0, le=100)
    db_pool_timeout_seconds: int = Field(default=30, ge=1, le=300)

    # Rate limiting configuration
    rate_limit_enabled: bool | None = None
    rate_limit_auth_per_minute: int = Field(default=20, ge=1, le=10000)
    rate_limit_api_per_minute: int = Field(default=120, ge=1, le=10000)

    # Recommendation service configuration (derived from offline experiments, configurable via env)
    rec_strategy_mode: Literal["adaptive", "content_only", "hybrid_weighted", "hybrid_rrf"] = "adaptive"
    rec_cf_weight: float = Field(default=0.60, ge=0.0, le=1.0)
    rec_content_weight: float = Field(default=0.40, ge=0.0, le=1.0)
    rec_limited_cf_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    rec_limited_content_weight: float = Field(default=0.75, ge=0.0, le=1.0)
    rec_min_saves_for_cf: int = Field(default=1, ge=1, le=100)
    rec_min_saves_for_full_hybrid: int = Field(default=3, ge=1, le=100)
    rec_min_cf_candidates: int = Field(default=2, ge=1, le=100)
    rec_rrf_k: int = Field(default=60, ge=1, le=1000)
    rec_diversity_enabled: bool = True
    rec_diversity_lambda: float = Field(default=0.85, ge=0.0, le=1.0)
    rec_default_top_k: int = Field(default=10, ge=1, le=50)
    seed_synthetic_catalog: bool = True

    # Zero-cost assistant policy. No external inference provider is currently enabled.
    healthwise_ai_provider: Literal["local"] = "local"
    healthwise_allow_external_free_api: bool = False
    healthwise_allow_paid_apis: bool = False
    healthwise_web_search_enabled: bool = True
    medlineplus_timeout_seconds: float = Field(default=4.0, ge=1.0, le=10.0)
    healthwise_country: str = "IN"

    # Knowledge assistant. The default is dependency-free local lexical retrieval.
    rag_vector_backend: Literal["lexical", "chroma"] = "lexical"
    rag_chroma_path: Path = REPOSITORY_ROOT / "data" / "knowledge_base" / "chroma"
    rag_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rag_top_k: int = Field(default=3, ge=1, le=20)
    rag_similarity_threshold: float = Field(default=0.015, ge=0.0, le=1.0)
    rag_llm_provider: Literal["extractive"] = "extractive"

    @model_validator(mode="after")
    def validate_security_settings(self):
        env_normalized = self.app_env.strip().casefold()
        production = env_normalized in {"prod", "production"}
        secret = self.jwt_secret_key.get_secret_value() if self.jwt_secret_key else ""
        if production:
            if len(secret.strip()) < 32 or len(set(secret)) < 12:
                raise ValueError("Production requires a high-entropy JWT_SECRET_KEY of at least 32 characters")
            origins = self.allowed_cors_origins
            parsed_origins = [urlparse(origin) for origin in origins]
            if not origins or any(
                parsed.scheme != "https"
                or not parsed.netloc
                or parsed.path
                or parsed.query
                or parsed.fragment
                or parsed.username
                or parsed.password
                for parsed in parsed_origins
            ):
                raise ValueError("Production CORS_ORIGINS must contain explicit HTTPS origins")
        elif not secret:
            object.__setattr__(self, "jwt_secret_key", SecretStr(secrets.token_urlsafe(48)))

        if self.healthwise_allow_external_free_api:
            raise ValueError("External inference is disabled until free-tier eligibility and privacy are verified")
        if self.healthwise_allow_paid_apis:
            raise ValueError("Paid inference is forbidden by the zero-cost HealthWise AI policy")

        if self.rate_limit_enabled is None:
            object.__setattr__(self, "rate_limit_enabled", env_normalized != "test")

        if self.rec_cf_weight + self.rec_content_weight <= 0:
            raise ValueError("rec_cf_weight + rec_content_weight must be positive")
        if self.rec_limited_cf_weight + self.rec_limited_content_weight <= 0:
            raise ValueError("rec_limited_cf_weight + rec_limited_content_weight must be positive")
        if self.rec_min_saves_for_full_hybrid < self.rec_min_saves_for_cf:
            raise ValueError("rec_min_saves_for_full_hybrid must be >= rec_min_saves_for_cf")
        return self

    @property
    def allowed_cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
