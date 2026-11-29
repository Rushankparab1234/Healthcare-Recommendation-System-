from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import RevokedToken, User


class UserRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_by_id(self, user_id: str) -> User | None:
        return self.db.get(User, user_id)

    def get_by_email(self, email: str) -> User | None:
        normalized = email.strip().casefold()
        return self.db.execute(select(User).where(User.email == normalized)).scalar_one_or_none()

    def create(self, email: str, full_name: str, hashed_password: str, role: str = "patient") -> User:
        user = User(
            email=email.strip().casefold(),
            full_name=full_name.strip(),
            hashed_password=hashed_password,
            role=role,
        )
        self.db.add(user)
        return user

    def is_token_revoked(self, jti: str) -> bool:
        return self.db.get(RevokedToken, jti) is not None

    def revoke_token(self, jti: str, user_id: str | None, expires_at: datetime) -> None:
        if self.is_token_revoked(jti):
            return
        self.db.add(
            RevokedToken(
                jti=jti,
                user_id=user_id,
                expires_at=expires_at,
                revoked_at=datetime.now(timezone.utc),
            )
        )
