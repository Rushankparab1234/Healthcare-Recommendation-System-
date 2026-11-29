import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def _utcnow_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(255))
    hashed_password: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(32), default="patient", index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(default=_utcnow_naive)
    updated_at: Mapped[datetime | None] = mapped_column(default=_utcnow_naive, onupdate=_utcnow_naive, nullable=True)

    patient_profile: Mapped["PatientProfile | None"] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    user_preference: Mapped["UserPreference | None"] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    interactions: Mapped[list["ProviderInteraction"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    saved_providers: Mapped[list["SavedProvider"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    recommendations: Mapped[list["Recommendation"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class RevokedToken(Base):
    __tablename__ = "revoked_tokens"
    jti: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class PatientProfile(Base):
    __tablename__ = "patient_profiles"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sex: Mapped[str | None] = mapped_column(String(32), nullable=True)
    location: Mapped[str | None] = mapped_column(String(255), nullable=True)
    medical_history: Mapped[str | None] = mapped_column(Text, nullable=True)
    allergies: Mapped[str | None] = mapped_column(Text, nullable=True)
    preferences: Mapped[str | None] = mapped_column(Text, nullable=True)
    consent_research: Mapped[bool] = mapped_column(Boolean, default=False)
    consent_research_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(default=_utcnow_naive, onupdate=_utcnow_naive, nullable=True)

    user: Mapped["User"] = relationship(back_populates="patient_profile")


class UserPreference(Base):
    __tablename__ = "user_preferences"
    __table_args__ = (
        CheckConstraint("max_budget_inr IS NULL OR max_budget_inr >= 0", name="ck_user_pref_budget_nonneg"),
        CheckConstraint("min_experience_years IS NULL OR min_experience_years >= 0", name="ck_user_pref_exp_nonneg"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True, index=True)
    preferred_specialties_json: Mapped[str] = mapped_column(Text, default="[]")
    preferred_locations_json: Mapped[str] = mapped_column(Text, default="[]")
    preferred_consultation_types_json: Mapped[str] = mapped_column(Text, default="[]")
    preferred_languages_json: Mapped[str] = mapped_column(Text, default="[]")
    max_budget_inr: Mapped[float | None] = mapped_column(Float, nullable=True)
    min_experience_years: Mapped[float | None] = mapped_column(Float, nullable=True)
    preferred_availability: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=_utcnow_naive)
    updated_at: Mapped[datetime] = mapped_column(default=_utcnow_naive, onupdate=_utcnow_naive)

    user: Mapped["User"] = relationship(back_populates="user_preference")


class Provider(Base):
    __tablename__ = "providers"
    __table_args__ = (
        CheckConstraint("availability_score >= 0.0 AND availability_score <= 1.0", name="ck_provider_avail_range"),
        CheckConstraint("experience_years IS NULL OR experience_years >= 0", name="ck_provider_exp_nonneg"),
        CheckConstraint("consultation_fee_inr IS NULL OR consultation_fee_inr >= 0", name="ck_provider_fee_nonneg"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(255), index=True)
    specialty: Mapped[str] = mapped_column(String(100), index=True)
    location: Mapped[str] = mapped_column(String(255), index=True)
    consultation_type: Mapped[str] = mapped_column(String(32), index=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=True)
    availability_score: Mapped[float] = mapped_column(Float, default=0.5)
    languages: Mapped[str | None] = mapped_column(Text, nullable=True)
    experience_years: Mapped[float | None] = mapped_column(Float, nullable=True)
    consultation_fee_inr: Mapped[float | None] = mapped_column(Float, nullable=True, index=True)
    availability_pattern: Mapped[str | None] = mapped_column(String(64), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime | None] = mapped_column(default=_utcnow_naive, nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(default=_utcnow_naive, onupdate=_utcnow_naive, nullable=True)

    saved_by: Mapped[list["SavedProvider"]] = relationship(back_populates="provider", cascade="all, delete-orphan")
    interactions: Mapped[list["ProviderInteraction"]] = relationship(
        back_populates="provider", cascade="all, delete-orphan"
    )


class SavedProvider(Base):
    __tablename__ = "saved_providers"
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    provider_id: Mapped[str] = mapped_column(ForeignKey("providers.id", ondelete="CASCADE"), primary_key=True)
    saved_at: Mapped[datetime] = mapped_column(default=_utcnow_naive)

    user: Mapped["User"] = relationship(back_populates="saved_providers")
    provider: Mapped["Provider"] = relationship(back_populates="saved_by")


class ProviderInteraction(Base):
    __tablename__ = "provider_interactions"
    __table_args__ = (
        Index("ix_provider_interactions_user_created", "user_id", "created_at"),
        Index("ix_provider_interactions_user_provider_type", "user_id", "provider_id", "interaction_type"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    provider_id: Mapped[str] = mapped_column(ForeignKey("providers.id", ondelete="CASCADE"), index=True)
    interaction_type: Mapped[str] = mapped_column(String(32), index=True)
    context_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=_utcnow_naive, index=True)

    user: Mapped["User"] = relationship(back_populates="interactions")
    provider: Mapped["Provider"] = relationship(back_populates="interactions")


class SymptomAssessment(Base):
    __tablename__ = "symptom_assessments"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    description: Mapped[str] = mapped_column(Text)
    duration: Mapped[str | None] = mapped_column(String(64), nullable=True)
    severity: Mapped[str | None] = mapped_column(String(32), nullable=True)
    is_emergency: Mapped[bool] = mapped_column(Boolean, default=False)
    result_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=_utcnow_naive)


class Recommendation(Base):
    __tablename__ = "recommendations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    assessment_id: Mapped[str | None] = mapped_column(
        ForeignKey("symptom_assessments.id", ondelete="SET NULL"), nullable=True, index=True
    )
    requested_specialty: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    strategy_used: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    is_emergency: Mapped[bool] = mapped_column(Boolean, default=False)
    result_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=_utcnow_naive, index=True)

    user: Mapped["User"] = relationship(back_populates="recommendations")


class Feedback(Base):
    __tablename__ = "feedback"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    recommendation_id: Mapped[str] = mapped_column(ForeignKey("recommendations.id", ondelete="CASCADE"), index=True)
    useful: Mapped[bool] = mapped_column(Boolean)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime | None] = mapped_column(default=_utcnow_naive, nullable=True)


class AssistantConversation(Base):
    __tablename__ = "assistant_conversations"
    __table_args__ = (Index("ix_assistant_conversations_user_created", "user_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    explanation: Mapped[str] = mapped_column(Text, default="")
    common_causes_json: Mapped[str] = mapped_column(Text, default="[]")
    self_care_json: Mapped[str] = mapped_column(Text, default="[]")
    warning_signs_json: Mapped[str] = mapped_column(Text, default="[]")
    follow_up_questions_json: Mapped[str] = mapped_column(Text, default="[]")
    limitations: Mapped[str] = mapped_column(Text, default="")
    professional_care: Mapped[str] = mapped_column(Text, default="")
    caution: Mapped[str] = mapped_column(String(500), default="")
    sources_json: Mapped[str] = mapped_column(Text, default="[]")
    retrieval_status: Mapped[str] = mapped_column(String(40), index=True)
    generation: Mapped[str] = mapped_column(String(80))
    retrieval_mode: Mapped[str] = mapped_column(String(40), default="local_only")
    live_search_status: Mapped[str] = mapped_column(String(40), default="disabled")
    title: Mapped[str] = mapped_column(String(160), default="")
    context_json: Mapped[str] = mapped_column(Text, default="{}")
    turn_count: Mapped[int] = mapped_column(Integer, default=1)
    updated_at: Mapped[datetime] = mapped_column(default=_utcnow_naive, index=True)
    created_at: Mapped[datetime] = mapped_column(default=_utcnow_naive, index=True)


class AssistantMessage(Base):
    __tablename__ = "assistant_messages"
    __table_args__ = (
        Index("ix_assistant_messages_conversation_turn", "conversation_id", "turn_index"),
        Index("ix_assistant_messages_user_created", "user_id", "created_at"),
        UniqueConstraint("conversation_id", "turn_index", "role", name="uq_assistant_message_turn_role"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("assistant_conversations.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    turn_index: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    response_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=_utcnow_naive, index=True)


class AssistantFeedback(Base):
    __tablename__ = "assistant_feedback"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("assistant_conversations.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    helpful: Mapped[bool] = mapped_column(Boolean)
    comment: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=_utcnow_naive)
