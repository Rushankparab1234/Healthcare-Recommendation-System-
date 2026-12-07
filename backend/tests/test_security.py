import secrets
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from app.core.config import Settings, get_settings
from app.core.security import create_access_token, decode_access_token, hash_password, verify_password
from pydantic import SecretStr, ValidationError


def test_development_secret_is_random_and_passwords_use_argon2id():
    first = Settings(
        app_env="development",
        database_url="sqlite://",
        jwt_secret_key=None,
        healthwise_web_search_enabled=True,
    )
    second = Settings(
        app_env="development",
        database_url="sqlite://",
        jwt_secret_key=None,
        healthwise_web_search_enabled=True,
    )
    first_secret = first.jwt_secret_key.get_secret_value()
    assert len(first_secret) >= 32
    assert first_secret != second.jwt_secret_key.get_secret_value()
    assert first.healthwise_web_search_enabled is True

    encoded = hash_password("A-long-secure-password-123")
    assert encoded.startswith("$argon2id$")
    assert verify_password("A-long-secure-password-123", encoded)
    assert not verify_password("different-password", encoded)


def test_production_requires_strong_secret_and_explicit_https_cors():
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(app_env="production", database_url="sqlite://", jwt_secret_key=None)

    with pytest.raises(ValidationError, match="HTTPS"):
        Settings(
            app_env="production",
            database_url="sqlite://",
            jwt_secret_key=SecretStr(secrets.token_urlsafe(48)),
        )
    with pytest.raises(ValidationError, match="high-entropy"):
        Settings(
            app_env="production",
            database_url="sqlite://",
            jwt_secret_key=SecretStr("x" * 48),
            cors_origins="https://healthwise.example.com",
        )
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(
            app_env=" Production ",
            database_url="sqlite://",
            jwt_secret_key=SecretStr(" " * 48),
            cors_origins="https://healthwise.example.com",
        )

    valid = Settings(
        app_env="production",
        database_url="postgresql+psycopg://user:password@localhost/healthwise",
        jwt_secret_key=SecretStr(secrets.token_urlsafe(48)),
        cors_origins="https://healthwise.example.com",
        healthwise_web_search_enabled=False,
    )
    assert valid.allowed_cors_origins == ["https://healthwise.example.com"]


def test_tokens_require_subject_and_valid_expiration():
    settings = get_settings()
    secret = settings.jwt_secret_key.get_secret_value()
    missing_exp = jwt.encode(
        {"sub": "patient-id", "role": "patient"},
        secret,
        algorithm=settings.jwt_algorithm,
    )
    missing_jti = jwt.encode(
        {"sub": "patient-id", "role": "patient", "exp": datetime.now(timezone.utc) + timedelta(minutes=1)},
        secret,
        algorithm=settings.jwt_algorithm,
    )
    expired = jwt.encode(
        {
            "sub": "patient-id",
            "role": "patient",
            "exp": datetime.now(timezone.utc) - timedelta(minutes=1),
        },
        secret,
        algorithm=settings.jwt_algorithm,
    )
    for token in (missing_exp, missing_jti, expired):
        with pytest.raises(ValueError, match="Invalid or expired token"):
            decode_access_token(token)

    valid = decode_access_token(create_access_token("patient-id", "patient"))
    assert valid["sub"] == "patient-id"


def test_verify_password_rejects_corrupt_hash_without_raising():
    assert not verify_password("A-long-secure-password-123", "not-an-argon2-hash")
