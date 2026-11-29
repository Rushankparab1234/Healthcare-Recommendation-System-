import json
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import PatientProfile, UserPreference


class ProfileRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_patient_profile(self, user_id: str) -> PatientProfile | None:
        return self.db.execute(
            select(PatientProfile).where(PatientProfile.user_id == user_id)
        ).scalar_one_or_none()

    def get_or_create_patient_profile(self, user_id: str) -> PatientProfile:
        profile = self.get_patient_profile(user_id)
        if profile is None:
            profile = PatientProfile(user_id=user_id)
            self.db.add(profile)
        return profile

    def get_preferences(self, user_id: str) -> UserPreference | None:
        return self.db.execute(
            select(UserPreference).where(UserPreference.user_id == user_id)
        ).scalar_one_or_none()

    def get_or_create_preferences(self, user_id: str) -> UserPreference:
        pref = self.get_preferences(user_id)
        if pref is None:
            pref = UserPreference(user_id=user_id)
            self.db.add(pref)
        return pref

    @staticmethod
    def decode_list(raw: str | None) -> list[str]:
        if not raw:
            return []
        try:
            loaded = json.loads(raw)
        except (TypeError, ValueError):
            return []
        if not isinstance(loaded, list):
            return []
        return [str(item) for item in loaded if str(item).strip()]

    @staticmethod
    def encode_list(values: list[Any]) -> str:
        return json.dumps(list(values))
