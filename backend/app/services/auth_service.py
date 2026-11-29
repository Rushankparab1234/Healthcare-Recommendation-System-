from datetime import datetime, timezone

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import AuthenticationError, ConflictError
from app.core.logging import get_logger
from app.core.security import create_access_token, hash_password, verify_password
from app.models import User
from app.repositories.user_repository import UserRepository
from app.schemas import LoginRequest, RegisterRequest, TokenResponse

logger = get_logger("healthwise.auth")


class AuthService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.users = UserRepository(db)

    def register(self, payload: RegisterRequest) -> TokenResponse:
        email = payload.email.strip().casefold()
        if self.users.get_by_email(email) is not None:
            raise ConflictError("Email is already registered")

        user = self.users.create(
            email=email,
            full_name=payload.full_name,
            hashed_password=hash_password(payload.password),
            role="patient",
        )
        try:
            self.db.commit()
        except IntegrityError as exc:
            self.db.rollback()
            raise ConflictError("Email is already registered") from exc
        self.db.refresh(user)
        logger.info("Registered new user id=%s role=%s", user.id, user.role)
        return TokenResponse(
            access_token=create_access_token(user.id, user.role),
            role=user.role,
            full_name=user.full_name,
        )

    def login(self, payload: LoginRequest) -> TokenResponse:
        email = payload.email.strip().casefold()
        user = self.users.get_by_email(email)
        if user is None or not verify_password(payload.password, user.hashed_password):
            logger.warning("Failed login attempt")
            raise AuthenticationError("Invalid email or password")
        if not user.is_active:
            logger.warning("Inactive user login attempt id=%s", user.id)
            raise AuthenticationError("Inactive or unknown user")
        logger.info("User logged in id=%s role=%s", user.id, user.role)
        return TokenResponse(
            access_token=create_access_token(user.id, user.role),
            role=user.role,
            full_name=user.full_name,
        )

    def logout(self, user: User, token_payload: dict) -> dict[str, str]:
        jti = token_payload.get("jti")
        exp = token_payload.get("exp")
        if isinstance(jti, str) and jti:
            if isinstance(exp, (int, float)):
                expires_at = datetime.fromtimestamp(exp, tz=timezone.utc)
            else:
                expires_at = datetime.now(timezone.utc)
            self.users.revoke_token(jti=jti, user_id=user.id, expires_at=expires_at)
            self.db.commit()
        logger.info("User logged out id=%s", user.id)
        return {"status": "logged_out"}
