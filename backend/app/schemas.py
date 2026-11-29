from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, EmailStr, Field, field_validator


def _clean_string_list(values: list[str] | None, max_items: int = 20, max_len: int = 100) -> list[str]:
    if values is None:
        return []
    if len(values) > max_items:
        raise ValueError(f"At most {max_items} items are allowed")
    cleaned: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = " ".join(str(value).split()).strip()
        if not item:
            continue
        if len(item) > max_len:
            raise ValueError(f"Each item must be {max_len} characters or fewer")
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(item)
    return cleaned


class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=255)
    password: str = Field(min_length=12, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    full_name: str


class LogoutResponse(BaseModel):
    status: str = "logged_out"


class ProfileRequest(BaseModel):
    age: int | None = Field(default=None, ge=0, le=130)
    sex: str | None = Field(default=None, max_length=32)
    location: str | None = Field(default=None, max_length=255)
    medical_history: str | None = Field(default=None, max_length=4000)
    allergies: str | None = Field(default=None, max_length=2000)
    preferences: str | None = Field(default=None, max_length=2000)
    consent_research: bool = False


class UserMeUpdateRequest(BaseModel):
    full_name: str | None = Field(default=None, min_length=2, max_length=255)
    age: int | None = Field(default=None, ge=0, le=130)
    sex: str | None = Field(default=None, max_length=32)
    location: str | None = Field(default=None, max_length=255)
    medical_history: str | None = Field(default=None, max_length=4000)
    allergies: str | None = Field(default=None, max_length=2000)
    preferences: str | None = Field(default=None, max_length=2000)
    consent_research: bool | None = None


class UserPreferencesRequest(BaseModel):
    preferred_specialties: list[str] | None = None
    preferred_locations: list[str] | None = None
    preferred_consultation_types: list[str] | None = None
    preferred_languages: list[str] | None = None
    max_budget_inr: float | None = Field(default=None, ge=0, le=100000)
    min_experience_years: float | None = Field(default=None, ge=0, le=80)
    preferred_availability: str | None = Field(default=None, max_length=64)

    @field_validator(
        "preferred_specialties",
        "preferred_locations",
        "preferred_languages",
    )
    @classmethod
    def validate_string_lists(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _clean_string_list(value, max_items=20, max_len=100)

    @field_validator("preferred_consultation_types")
    @classmethod
    def validate_consultation_types(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = _clean_string_list(value, max_items=5, max_len=32)
        allowed = {"in-person", "video", "hybrid", "online", "both"}
        normalized: list[str] = []
        for item in cleaned:
            low = item.casefold()
            if low not in allowed:
                raise ValueError(f"Unsupported consultation type: {item}")
            mapped = "video" if low == "online" else ("hybrid" if low == "both" else low)
            if mapped not in normalized:
                normalized.append(mapped)
        return normalized


class UserPreferencesResponse(BaseModel):
    preferred_specialties: list[str]
    preferred_locations: list[str]
    preferred_consultation_types: list[str]
    preferred_languages: list[str]
    max_budget_inr: float | None = None
    min_experience_years: float | None = None
    preferred_availability: str | None = None
    updated_at: datetime | None = None


class ProviderCreateRequest(BaseModel):
    id: str | None = Field(default=None, min_length=2, max_length=36)
    name: str = Field(min_length=2, max_length=255)
    specialty: str = Field(min_length=2, max_length=100)
    location: str = Field(min_length=2, max_length=255)
    consultation_type: Literal["in-person", "video", "hybrid"]
    languages: list[str] = Field(default_factory=list, max_length=20)
    experience_years: float | None = Field(default=None, ge=0, le=80)
    consultation_fee_inr: float | None = Field(default=None, ge=0, le=100000)
    availability_pattern: str | None = Field(default=None, max_length=64)
    availability_score: float = Field(default=0.5, ge=0.0, le=1.0)
    description: str | None = Field(default=None, max_length=2000)
    is_demo: bool = True

    @field_validator("languages")
    @classmethod
    def clean_languages(cls, value: list[str]) -> list[str]:
        return _clean_string_list(value, max_items=20, max_len=50)


class ProviderUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=255)
    specialty: str | None = Field(default=None, min_length=2, max_length=100)
    location: str | None = Field(default=None, min_length=2, max_length=255)
    consultation_type: Literal["in-person", "video", "hybrid"] | None = None
    languages: list[str] | None = None
    experience_years: float | None = Field(default=None, ge=0, le=80)
    consultation_fee_inr: float | None = Field(default=None, ge=0, le=100000)
    availability_pattern: str | None = Field(default=None, max_length=64)
    availability_score: float | None = Field(default=None, ge=0.0, le=1.0)
    description: str | None = Field(default=None, max_length=2000)
    is_active: bool | None = None

    @field_validator("languages")
    @classmethod
    def clean_languages(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _clean_string_list(value, max_items=20, max_len=50)


class InteractionCreateRequest(BaseModel):
    provider_id: str = Field(min_length=1, max_length=36)
    interaction_type: Literal["view", "save", "unsave", "click"]
    context: dict[str, Any] | None = None


class InteractionResponse(BaseModel):
    id: str
    user_id: str
    provider_id: str
    provider_name: str | None = None
    provider_specialty: str | None = None
    interaction_type: str
    context: dict[str, Any] | None = None
    created_at: datetime


class DashboardRecommendationItem(BaseModel):
    provider_id: str | None = None
    provider_name: str
    specialty: str
    rank: int
    explanation: str


class DashboardRecommendation(BaseModel):
    id: str
    created_at: datetime
    items: list[DashboardRecommendationItem]


class PatientDashboardResponse(BaseModel):
    assessment_count: int
    recommendation_count: int
    saved_provider_count: int
    profile_completion: dict[str, int]
    recent_assessments: list[dict]
    recent_recommendations: list[DashboardRecommendation]
    saved_providers: list[dict]
    recent_activity: list[dict]


class SymptomAssessmentRequest(BaseModel):
    description: str = Field(min_length=3, max_length=2000)
    duration: str | None = Field(default=None, max_length=100)
    severity: Literal["mild", "moderate", "severe", "critical"] | None = None
    onset: str | None = Field(default=None, max_length=100)
    associated_symptoms: list[str] = Field(default_factory=list, max_length=20)
    relevant_medical_history: str | None = Field(default=None, max_length=2000)
    additional_context: str | None = Field(default=None, max_length=2000)

    @field_validator("associated_symptoms")
    @classmethod
    def limit_associated_symptoms(cls, values: list[str]) -> list[str]:
        if any(len(value) > 100 for value in values):
            raise ValueError("Associated symptom values must be 100 characters or fewer")
        return [value.strip() for value in values if value.strip()]


class RecommendationRequest(BaseModel):
    assessment_id: str | None = None
    description: str | None = Field(default=None, max_length=2000)
    severity: Literal["mild", "moderate", "severe", "critical"] | None = None
    requested_specialty: str | None = Field(default=None, min_length=2, max_length=100)
    location: str | None = Field(default=None, max_length=255)
    consultation_type: Literal["in-person", "video", "hybrid"] | None = None
    languages: list[str] | None = None
    max_budget_inr: float | None = Field(default=None, ge=0, le=100000)
    min_experience_years: float | None = Field(default=None, ge=0, le=80)
    availability_pattern: str | None = Field(default=None, max_length=64)
    top_k: int = Field(default=10, ge=1, le=50)
    exclude_saved: bool = True
    strategy_override: Literal["adaptive", "content_only", "hybrid_weighted", "hybrid_rrf"] | None = None

    @field_validator("languages")
    @classmethod
    def clean_languages(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _clean_string_list(value, max_items=20, max_len=50)


class FeedbackRequest(BaseModel):
    recommendation_id: str
    useful: bool
    comment: str | None = Field(default=None, max_length=500)


class AssistantRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    category: str | None = Field(default=None, max_length=100)
    source_id: str | None = Field(default=None, max_length=120)
    context_conversation_id: str | None = Field(default=None, max_length=36)


class AssistantFeedbackRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=36)
    helpful: bool
    comment: str | None = Field(default=None, max_length=500)
