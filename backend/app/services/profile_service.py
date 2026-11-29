import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.models import PatientProfile, Recommendation, SavedProvider, SymptomAssessment, User, UserPreference
from app.repositories.interaction_repository import InteractionRepository
from app.repositories.profile_repository import ProfileRepository
from app.schemas import ProfileRequest, UserMeUpdateRequest, UserPreferencesRequest
from app.services.provider_service import provider_response


def utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class ProfileService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.profiles = ProfileRepository(db)
        self.interactions = InteractionRepository(db)

    def get_user_summary(self, user: User) -> dict[str, Any]:
        profile = self.profiles.get_patient_profile(user.id)
        return {
            "id": user.id,
            "email": user.email,
            "full_name": user.full_name,
            "role": user.role,
            "is_active": user.is_active,
            "created_at": utc_datetime(user.created_at).isoformat(),
            "profile": self.serialize_profile(profile),
        }

    def update_user_me(self, user: User, payload: UserMeUpdateRequest) -> dict[str, Any]:
        updates = payload.model_dump(exclude_unset=True)
        if "full_name" in updates and updates["full_name"] is not None:
            user.full_name = updates.pop("full_name").strip()
        else:
            updates.pop("full_name", None)

        if updates:
            profile = self.profiles.get_or_create_patient_profile(user.id)
            self._apply_profile_updates(profile, updates)
        self.db.commit()
        self.db.refresh(user)
        return self.get_user_summary(user)

    @staticmethod
    def serialize_profile(profile: PatientProfile | None) -> dict[str, Any] | None:
        if profile is None:
            return None
        return {
            "age": profile.age,
            "sex": profile.sex,
            "location": profile.location,
            "medical_history": profile.medical_history,
            "allergies": profile.allergies,
            "preferences": profile.preferences,
            "consent_research": profile.consent_research,
            "consent_research_at": (
                utc_datetime(profile.consent_research_at).isoformat()
                if profile.consent_research_at
                else None
            ),
        }

    def get_patient_profile(self, user: User) -> dict[str, Any] | None:
        profile = self.profiles.get_patient_profile(user.id)
        return self.serialize_profile(profile)

    @staticmethod
    def _apply_profile_updates(profile: PatientProfile, updates: dict[str, Any]) -> None:
        if "consent_research" in updates and updates["consent_research"] is not None:
            if updates["consent_research"]:
                if not profile.consent_research or profile.consent_research_at is None:
                    profile.consent_research_at = datetime.now(timezone.utc)
            else:
                profile.consent_research_at = None
        elif "consent_research" in updates and updates["consent_research"] is None:
            updates.pop("consent_research")

        for field, value in updates.items():
            setattr(profile, field, value)

    def update_patient_profile(self, user: User, payload: ProfileRequest) -> dict[str, Any]:
        profile = self.profiles.get_or_create_patient_profile(user.id)
        updates = payload.model_dump(exclude_unset=True)
        self._apply_profile_updates(profile, updates)

        # Keep primary location synced into structured preferences when not already set
        if updates.get("location"):
            pref = self.profiles.get_preferences(user.id)
            if pref is not None:
                locs = self.profiles.decode_list(pref.preferred_locations_json)
                if not locs:
                    pref.preferred_locations_json = self.profiles.encode_list([updates["location"].strip()])

        self.db.commit()
        self.db.refresh(profile)
        return {
            "status": "saved",
            "profile": {
                **updates,
                "consent_research": profile.consent_research,
                "consent_research_at": (
                    utc_datetime(profile.consent_research_at).isoformat()
                    if profile.consent_research_at
                    else None
                ),
            },
        }

    def serialize_preferences(self, pref: UserPreference | None) -> dict[str, Any]:
        if pref is None:
            return {
                "preferred_specialties": [],
                "preferred_locations": [],
                "preferred_consultation_types": [],
                "preferred_languages": [],
                "max_budget_inr": None,
                "min_experience_years": None,
                "preferred_availability": None,
                "updated_at": None,
            }
        return {
            "preferred_specialties": self.profiles.decode_list(pref.preferred_specialties_json),
            "preferred_locations": self.profiles.decode_list(pref.preferred_locations_json),
            "preferred_consultation_types": self.profiles.decode_list(pref.preferred_consultation_types_json),
            "preferred_languages": self.profiles.decode_list(pref.preferred_languages_json),
            "max_budget_inr": pref.max_budget_inr,
            "min_experience_years": pref.min_experience_years,
            "preferred_availability": pref.preferred_availability,
            "updated_at": utc_datetime(pref.updated_at).isoformat() if pref.updated_at else None,
        }

    def get_preferences(self, user: User) -> dict[str, Any]:
        pref = self.profiles.get_preferences(user.id)
        return self.serialize_preferences(pref)

    def update_preferences(self, user: User, payload: UserPreferencesRequest) -> dict[str, Any]:
        pref = self.profiles.get_or_create_preferences(user.id)
        updates = payload.model_dump(exclude_unset=True)
        if "preferred_specialties" in updates and updates["preferred_specialties"] is not None:
            pref.preferred_specialties_json = self.profiles.encode_list(updates["preferred_specialties"])
        if "preferred_locations" in updates and updates["preferred_locations"] is not None:
            pref.preferred_locations_json = self.profiles.encode_list(updates["preferred_locations"])
        if "preferred_consultation_types" in updates and updates["preferred_consultation_types"] is not None:
            pref.preferred_consultation_types_json = self.profiles.encode_list(
                updates["preferred_consultation_types"]
            )
        if "preferred_languages" in updates and updates["preferred_languages"] is not None:
            pref.preferred_languages_json = self.profiles.encode_list(updates["preferred_languages"])
        if "max_budget_inr" in updates:
            pref.max_budget_inr = updates["max_budget_inr"]
        if "min_experience_years" in updates:
            pref.min_experience_years = updates["min_experience_years"]
        if "preferred_availability" in updates:
            pref.preferred_availability = (
                updates["preferred_availability"].strip()
                if isinstance(updates["preferred_availability"], str)
                and updates["preferred_availability"].strip()
                else None
            )

        self.db.commit()
        self.db.refresh(pref)
        return self.serialize_preferences(pref)

    def get_dashboard(self, user: User) -> dict[str, Any]:
        profile = self.profiles.get_patient_profile(user.id)
        assessments = (
            self.db.query(SymptomAssessment)
            .filter(SymptomAssessment.user_id == user.id)
            .order_by(SymptomAssessment.created_at.desc())
            .limit(5)
            .all()
        )
        recommendations = (
            self.db.query(Recommendation)
            .filter(Recommendation.user_id == user.id)
            .order_by(Recommendation.created_at.desc())
            .limit(5)
            .all()
        )
        saved = self.interactions.list_saved_providers(user.id, limit=20)

        profile_fields = ("age", "sex", "location", "medical_history", "allergies", "preferences")
        completed_fields = sum(
            1 for field in profile_fields
            if profile and getattr(profile, field) not in (None, "")
        )
        recent_assessments = [
            {
                "id": item.id,
                "created_at": utc_datetime(item.created_at).isoformat(),
                "severity": item.severity,
                "emergency": item.is_emergency,
                "symptoms": json.loads(item.result_json)["symptom_processing"]["normalized_phrases"],
            }
            for item in assessments
        ]
        recent_recommendations = []
        for item in recommendations:
            result = json.loads(item.result_json)
            result_items = []
            for index, result_item in enumerate(result.get("items") or [], start=1):
                if not isinstance(result_item, dict):
                    continue
                provider_name = result_item.get("provider_name")
                specialty = result_item.get("specialty")
                if not isinstance(provider_name, str) or not provider_name:
                    continue
                if not isinstance(specialty, str) or not specialty:
                    specialty = "Specialty not recorded"
                rank = result_item.get("rank")
                if not isinstance(rank, int) or isinstance(rank, bool):
                    rank = index
                explanation = result_item.get("explanation")
                if not isinstance(explanation, str) or not explanation:
                    explanation = "No ranking explanation was recorded."
                provider_id = result_item.get("provider_id")
                result_items.append({
                    "provider_id": provider_id if isinstance(provider_id, str) else None,
                    "provider_name": provider_name,
                    "specialty": specialty,
                    "rank": rank,
                    "explanation": explanation,
                })
            recent_recommendations.append({
                "id": item.id,
                "created_at": utc_datetime(item.created_at).isoformat(),
                "items": result_items,
            })

        activity = [
            {"type": "assessment", "id": item["id"], "created_at": item["created_at"]}
            for item in recent_assessments
        ] + [
            {"type": "recommendation", "id": item["id"], "created_at": item["created_at"]}
            for item in recent_recommendations
        ]
        activity.sort(key=lambda item: item["created_at"], reverse=True)

        return {
            "assessment_count": self.db.query(SymptomAssessment).filter(SymptomAssessment.user_id == user.id).count(),
            "recommendation_count": self.db.query(Recommendation).filter(Recommendation.user_id == user.id).count(),
            "saved_provider_count": self.db.query(SavedProvider).filter(SavedProvider.user_id == user.id).count(),
            "profile_completion": {
                "completed": completed_fields,
                "total": len(profile_fields),
                "percentage": round(100 * completed_fields / len(profile_fields)),
            },
            "recent_assessments": recent_assessments,
            "recent_recommendations": recent_recommendations,
            "saved_providers": [provider_response(provider) for _, provider in saved],
            "recent_activity": activity[:10],
        }
