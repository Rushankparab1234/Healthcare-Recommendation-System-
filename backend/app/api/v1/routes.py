import json
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.rate_limit import rate_limit
from app.database.session import get_db
from app.dependencies.auth import (
    get_current_token_context,
    get_current_user,
    get_optional_current_user,
    require_admin,
)
from app.models import (
    AssistantConversation,
    AssistantFeedback,
    AssistantMessage,
    Feedback,
    Provider,
    Recommendation,
    SymptomAssessment,
    User,
)
from app.schemas import (
    AssistantFeedbackRequest,
    AssistantRequest,
    FeedbackRequest,
    InteractionCreateRequest,
    LoginRequest,
    LogoutResponse,
    PatientDashboardResponse,
    ProfileRequest,
    ProviderCreateRequest,
    ProviderUpdateRequest,
    RecommendationRequest,
    RegisterRequest,
    SymptomAssessmentRequest,
    TokenResponse,
    UserMeUpdateRequest,
    UserPreferencesRequest,
)
from app.services.auth_service import AuthService
from app.services.interaction_service import InteractionService
from app.services.knowledge import (
    answer_from_sources,
    extract_document_metadata,
    get_article,
    list_articles,
    list_sources,
    load_document_bytes,
    register_source,
    related_articles,
)
from app.services.profile_service import ProfileService
from app.services.provider_service import ProviderService
from app.services.rag.conversation import resolve_follow_up, update_context_from_answer
from app.services.rag.ingestion import ingest_document
from app.services.rag.retrieval import index_source
from app.services.rag.schemas import SourceRecord
from app.services.rag.web_search import clear_medlineplus_cache
from app.services.recommendation_service import RecommendationService

router = APIRouter(prefix="/api/v1")


@router.get("/health", tags=["health"])
def health(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {"status": "healthy", "database": "connected", "mode": "local-sqlite-or-configured-database"}


# --- Authentication ---


@router.post(
    "/auth/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit("auth"))],
    tags=["auth"],
)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    return AuthService(db).register(payload)


@router.post(
    "/auth/login",
    response_model=TokenResponse,
    dependencies=[Depends(rate_limit("auth"))],
    tags=["auth"],
)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    return AuthService(db).login(payload)


@router.post(
    "/auth/logout",
    response_model=LogoutResponse,
    tags=["auth"],
)
def logout(
    token_context: tuple[User, dict] = Depends(get_current_token_context),
    db: Session = Depends(get_db),
):
    user, payload = token_context
    return AuthService(db).logout(user, payload)


# --- User Profile & Preferences ---


@router.get("/users/me", tags=["users"])
def me(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return ProfileService(db).get_user_summary(user)


@router.put("/users/me", tags=["users"])
@router.patch("/users/me", tags=["users"])
def update_me(
    payload: UserMeUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return ProfileService(db).update_user_me(user, payload)


@router.get("/users/me/preferences", tags=["users"])
def get_user_preferences(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return ProfileService(db).get_preferences(user)


@router.put("/users/me/preferences", tags=["users"])
@router.patch("/users/me/preferences", tags=["users"])
def update_user_preferences(
    payload: UserPreferencesRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return ProfileService(db).update_preferences(user, payload)


@router.get("/patients/me", tags=["patients"])
def get_profile(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return ProfileService(db).get_patient_profile(user)


@router.put("/patients/me", tags=["patients"])
def update_profile(
    payload: ProfileRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return ProfileService(db).update_patient_profile(user, payload)


@router.get("/patients/me/dashboard", response_model=PatientDashboardResponse, tags=["patients"])
def patient_dashboard(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return ProfileService(db).get_dashboard(user)


# --- Providers ---


@router.get("/providers", dependencies=[Depends(rate_limit("api"))], tags=["providers"])
def list_providers(
    response: Response,
    search: str | None = Query(default=None, max_length=100),
    specialty: str | None = Query(default=None, max_length=100),
    location: str | None = Query(default=None, max_length=255),
    consultation_type: str | None = Query(default=None, max_length=32),
    language: str | None = Query(default=None, max_length=50),
    max_budget: float | None = Query(default=None, ge=0),
    min_experience: float | None = Query(default=None, ge=0),
    sort_by: Literal[
        "name",
        "specialty",
        "location",
        "experience_years",
        "consultation_fee_inr",
        "availability_score",
        "created_at",
    ] = Query(default="name"),
    sort_order: Literal["asc", "desc"] = Query(default="asc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=100),
    envelope: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    result = ProviderService(db).list_providers(
        search=search,
        specialty=specialty,
        location=location,
        consultation_type=consultation_type,
        language=language,
        max_budget=max_budget,
        min_experience=min_experience,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        page_size=page_size,
    )
    response.headers["X-Total-Count"] = str(result["total"])
    response.headers["X-Page"] = str(result["page"])
    response.headers["X-Page-Size"] = str(result["page_size"])
    response.headers["X-Total-Pages"] = str(result["total_pages"])
    return result if envelope else result["items"]


@router.get("/providers/saved", tags=["providers"])
def list_saved_providers(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return InteractionService(db).list_saved_providers(user)


@router.get("/specialties", tags=["providers"])
def list_specialties(db: Session = Depends(get_db)):
    return ProviderService(db).list_specialties()


@router.get("/providers/{provider_id}", tags=["providers"])
def provider_detail(
    provider_id: str,
    record_view: bool = Query(default=False),
    user: User | None = Depends(get_optional_current_user),
    db: Session = Depends(get_db),
):
    detail = ProviderService(db).get_provider(provider_id)
    if record_view and user is not None:
        InteractionService(db).record_interaction(
            user,
            InteractionCreateRequest(provider_id=provider_id, interaction_type="view"),
        )
    return detail


@router.post("/providers", status_code=status.HTTP_201_CREATED, tags=["providers"])
def create_provider(
    payload: ProviderCreateRequest,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    return ProviderService(db).create_provider(payload, admin.id)


@router.put("/providers/{provider_id}", tags=["providers"])
@router.patch("/providers/{provider_id}", tags=["providers"])
def update_provider(
    provider_id: str,
    payload: ProviderUpdateRequest,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    return ProviderService(db).update_provider(provider_id, payload, admin.id)


@router.delete("/providers/{provider_id}", tags=["providers"])
@router.post("/providers/{provider_id}/deactivate", tags=["providers"])
def deactivate_provider(
    provider_id: str,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    return ProviderService(db).deactivate_provider(provider_id, admin.id)


@router.post("/providers/{provider_id}/save", status_code=status.HTTP_201_CREATED, tags=["providers"])
def save_provider(
    provider_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return InteractionService(db).save_provider(user, provider_id)


@router.delete("/providers/{provider_id}/save", status_code=status.HTTP_204_NO_CONTENT, tags=["providers"])
def unsave_provider(
    provider_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    InteractionService(db).unsave_provider(user, provider_id)


# --- Interactions ---


@router.post(
    "/interactions",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit("api"))],
    tags=["interactions"],
)
def create_interaction(
    payload: InteractionCreateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return InteractionService(db).record_interaction(user, payload)


@router.get("/interactions", tags=["interactions"])
def list_interactions(
    interaction_type: Literal["view", "save", "unsave", "click"] | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=100),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return InteractionService(db).list_interactions(
        user, interaction_type=interaction_type, page=page, page_size=page_size
    )


# --- Symptoms & Recommendations ---


@router.post("/symptoms/assess", dependencies=[Depends(rate_limit("api"))], tags=["assessments"])
def assess_symptoms(
    payload: SymptomAssessmentRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return RecommendationService(db).assess_symptoms(user, payload)


@router.post("/recommendations", dependencies=[Depends(rate_limit("api"))], tags=["recommendations"])
def create_recommendations(
    payload: RecommendationRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return RecommendationService(db).recommend(user, payload, persist_history=True)


@router.get("/recommendations", dependencies=[Depends(rate_limit("api"))], tags=["recommendations"])
def get_recommendations_query(
    specialty: str | None = Query(default=None, min_length=2, max_length=100),
    location: str | None = Query(default=None, max_length=255),
    consultation_type: Literal["in-person", "video", "hybrid"] | None = Query(default=None),
    languages: list[str] | None = Query(default=None),
    max_budget_inr: float | None = Query(default=None, ge=0, le=100000),
    min_experience_years: float | None = Query(default=None, ge=0, le=80),
    availability_pattern: str | None = Query(default=None, max_length=64),
    top_k: int = Query(default=10, ge=1, le=50),
    exclude_saved: bool = Query(default=True),
    persist_history: bool = Query(default=True),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    payload = RecommendationRequest(
        requested_specialty=specialty,
        location=location,
        consultation_type=consultation_type,
        languages=languages,
        max_budget_inr=max_budget_inr,
        min_experience_years=min_experience_years,
        availability_pattern=availability_pattern,
        top_k=top_k,
        exclude_saved=exclude_saved,
    )
    return RecommendationService(db).recommend(user, payload, persist_history=persist_history)


@router.get("/recommendations/history", tags=["recommendations"])
def recommendation_history(
    specialty: str | None = Query(default=None, max_length=100),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return RecommendationService(db).list_history(user, page=page, page_size=page_size, specialty=specialty)


@router.get("/recommendations/{recommendation_id}", tags=["recommendations"])
def recommendation_detail(
    recommendation_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return RecommendationService(db).get_recommendation_detail(user, recommendation_id)


@router.post("/feedback", tags=["recommendations"])
def submit_feedback(
    payload: FeedbackRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return RecommendationService(db).submit_feedback(user, payload)


# --- Assistant, Knowledge & Analytics ---


@router.post("/assistant", dependencies=[Depends(rate_limit("api"))], tags=["knowledge"])
def assistant(
    payload: AssistantRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question is required")
    conversation = None
    context: dict[str, Any] = {}
    previous_messages: list[AssistantMessage] = []
    if payload.context_conversation_id:
        conversation = (
            db.query(AssistantConversation)
            .filter(
                AssistantConversation.id == payload.context_conversation_id,
                AssistantConversation.user_id == user.id,
            )
            .first()
        )
        if conversation is None:
            raise HTTPException(status_code=404, detail="Context conversation not found")
        try:
            context = json.loads(conversation.context_json or "{}")
        except (TypeError, ValueError):
            context = {}
        previous_messages = (
            db.query(AssistantMessage)
            .filter(AssistantMessage.conversation_id == conversation.id, AssistantMessage.user_id == user.id)
            .order_by(AssistantMessage.turn_index.desc(), AssistantMessage.created_at.desc())
            .limit(12)
            .all()
        )
        if not context.get("topic"):
            prior_user_message = next((item for item in previous_messages if item.role == "user"), None)
            if prior_user_message:
                context = resolve_follow_up(prior_user_message.content, {}).context
    resolution = resolve_follow_up(
        question,
        context,
        recent_messages=[
            {"turn_index": item.turn_index, "role": item.role, "content": item.content[:500]}
            for item in reversed(previous_messages)
        ],
    )
    resolution_context = dict(resolution.context)
    response = answer_from_sources(
        question,
        category=payload.category,
        source_id=payload.source_id,
        resolved_context_question=resolution.retrieval_question if resolution.resolved else question,
        follow_up_resolved=resolution.resolved,
    )
    response["conversation_resolution"] = {
        "classification": resolution.classification,
        "topic": resolution.topic,
        "topics": list(resolution.topics),
    }
    response["follow_up_resolved"] = resolution.resolved
    if conversation is None:
        conversation = AssistantConversation(
            user_id=user.id,
            question=question,
            answer=response["answer"],
            retrieval_status=response["retrieval_status"],
            generation=response["generation"],
        )
        db.add(conversation)
        db.flush()
        turn_index = 1
        conversation.title = question[:160]
        conversation.turn_count = 1
    else:
        turn_index = int(conversation.turn_count or 1) + 1
        conversation.turn_count = turn_index
    response["conversation_id"] = conversation.id
    updated_context = update_context_from_answer(
        resolution_context,
        source_ids=[str(source.get("id")) for source in response.get("sources", []) if source.get("id")],
        follow_up_questions=response.get("follow_up_questions", []),
    )
    conversation.context_json = json.dumps(updated_context, ensure_ascii=False)
    conversation.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
    # Keep the legacy snapshot columns current for existing clients and feedback.
    conversation.answer = response["answer"]
    conversation.explanation = response.get("explanation", "")
    conversation.common_causes_json = json.dumps(response.get("common_causes", []), ensure_ascii=False)
    conversation.self_care_json = json.dumps(response.get("self_care", []), ensure_ascii=False)
    conversation.warning_signs_json = json.dumps(response.get("warning_signs", []), ensure_ascii=False)
    conversation.follow_up_questions_json = json.dumps(response.get("follow_up_questions", []), ensure_ascii=False)
    conversation.limitations = response.get("limitations", "")
    conversation.professional_care = response.get("professional_care", "")
    conversation.caution = response.get("caution", "")
    conversation.sources_json = json.dumps(response.get("sources", []), ensure_ascii=False)
    conversation.retrieval_status = response["retrieval_status"]
    conversation.generation = response["generation"]
    conversation.retrieval_mode = response.get("retrieval_mode", "local_only")
    conversation.live_search_status = response.get("live_search_status", "disabled")
    timestamp = datetime.now(timezone.utc).replace(tzinfo=None)
    db.add_all(
        [
            AssistantMessage(
                conversation_id=conversation.id,
                user_id=user.id,
                turn_index=turn_index,
                role="user",
                content=question,
                created_at=timestamp,
            ),
            AssistantMessage(
                conversation_id=conversation.id,
                user_id=user.id,
                turn_index=turn_index,
                role="assistant",
                content=response["answer"],
                response_json=json.dumps(response, ensure_ascii=False),
                created_at=timestamp,
            ),
        ]
    )
    db.commit()
    return response


@router.get("/assistant/history", tags=["knowledge"])
def assistant_history(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(AssistantConversation).filter(AssistantConversation.user_id == user.id)
    total = query.count()
    records = (
        query.order_by(AssistantConversation.updated_at.desc()).offset((page - 1) * page_size).limit(page_size).all()
    )
    return {
        "items": [
            {
                "id": item.id,
                "title": item.title or item.question[:160],
                "question": item.question,
                "answer": item.answer,
                "explanation": item.explanation,
                "common_causes": json.loads(item.common_causes_json or "[]"),
                "self_care": json.loads(item.self_care_json or "[]"),
                "warning_signs": json.loads(item.warning_signs_json or "[]"),
                "follow_up_questions": json.loads(item.follow_up_questions_json or "[]"),
                "limitations": item.limitations,
                "professional_care": item.professional_care,
                "caution": item.caution,
                "sources": json.loads(item.sources_json),
                "retrieval_status": item.retrieval_status,
                "generation": item.generation,
                "retrieval_mode": item.retrieval_mode,
                "live_search_status": item.live_search_status,
                "created_at": item.created_at,
                "updated_at": item.updated_at,
                "turn_count": item.turn_count,
            }
            for item in records
        ],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": (total + page_size - 1) // page_size,
    }


@router.get("/assistant/history/{conversation_id}", tags=["knowledge"])
def assistant_history_detail(
    conversation_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    item = (
        db.query(AssistantConversation)
        .filter(
            AssistantConversation.id == conversation_id,
            AssistantConversation.user_id == user.id,
        )
        .first()
    )
    if item is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    messages = (
        db.query(AssistantMessage)
        .filter(AssistantMessage.conversation_id == item.id, AssistantMessage.user_id == user.id)
        .order_by(AssistantMessage.turn_index.desc(), AssistantMessage.created_at.desc())
        .limit(40)
        .all()
    )
    serialized_messages = []
    for message in reversed(messages):
        response = None
        if message.response_json:
            try:
                response = json.loads(message.response_json)
            except (TypeError, ValueError):
                response = None
        serialized_messages.append(
            {
                "id": message.id,
                "turn_index": message.turn_index,
                "role": message.role,
                "content": message.content,
                "response": response,
                "created_at": message.created_at,
            }
        )
    return {
        "id": item.id,
        "title": item.title or item.question[:160],
        "question": item.question,
        "answer": item.answer,
        "explanation": item.explanation,
        "common_causes": json.loads(item.common_causes_json or "[]"),
        "self_care": json.loads(item.self_care_json or "[]"),
        "warning_signs": json.loads(item.warning_signs_json or "[]"),
        "follow_up_questions": json.loads(item.follow_up_questions_json or "[]"),
        "limitations": item.limitations,
        "professional_care": item.professional_care,
        "caution": item.caution,
        "sources": json.loads(item.sources_json),
        "retrieval_status": item.retrieval_status,
        "generation": item.generation,
        "retrieval_mode": item.retrieval_mode,
        "live_search_status": item.live_search_status,
        "created_at": item.created_at,
        "updated_at": item.updated_at,
        "turn_count": item.turn_count,
        "messages": serialized_messages,
    }


@router.delete("/assistant/history/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["knowledge"])
def delete_assistant_conversation(
    conversation_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    item = (
        db.query(AssistantConversation)
        .filter(
            AssistantConversation.id == conversation_id,
            AssistantConversation.user_id == user.id,
        )
        .first()
    )
    if item is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    db.delete(item)
    db.commit()


@router.post("/assistant/feedback", status_code=status.HTTP_201_CREATED, tags=["knowledge"])
def assistant_feedback(
    payload: AssistantFeedbackRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conversation = (
        db.query(AssistantConversation)
        .filter(
            AssistantConversation.id == payload.conversation_id,
            AssistantConversation.user_id == user.id,
        )
        .first()
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    db.add(
        AssistantFeedback(
            conversation_id=conversation.id,
            user_id=user.id,
            helpful=payload.helpful,
            comment=payload.comment,
        )
    )
    db.commit()
    return {"status": "recorded"}


@router.get("/knowledge", tags=["knowledge"])
def knowledge(
    search: str | None = Query(default=None, max_length=200),
    category: str | None = Query(default=None, max_length=100),
):
    return list_articles(search, category)


@router.get("/knowledge/categories", tags=["knowledge"])
def knowledge_categories():
    return sorted({article["category"] for article in list_articles()})


@router.get("/knowledge/sources", tags=["knowledge"])
def knowledge_sources():
    return [source for source in list_sources() if source.get("active") and source.get("permissions_verified")]


@router.get("/knowledge/admin/sources", tags=["knowledge"])
def knowledge_admin_sources(admin: User = Depends(require_admin)):
    return list_sources()


@router.post("/knowledge/admin/medlineplus-cache/clear", tags=["knowledge", "admin"])
def clear_medlineplus_search_cache(admin: User = Depends(require_admin)):
    if get_settings().app_env.strip().casefold() not in {"dev", "development"}:
        raise HTTPException(status_code=404, detail="Development-only endpoint")
    return {"status": "cleared", "entries_removed": clear_medlineplus_cache()}


@router.post("/knowledge/admin/sources", status_code=status.HTTP_201_CREATED, tags=["knowledge"])
def knowledge_register_source(payload: SourceRecord, admin: User = Depends(require_admin)):
    return register_source(payload)


@router.post("/knowledge/admin/ingest/{source_id}", tags=["knowledge"])
async def knowledge_ingest_document(
    source_id: str,
    file: UploadFile = File(...),
    source_url: str | None = Form(default=None),
    title: str | None = Form(default=None),
    publication_date: str | None = Form(default=None),
    updated_date: str | None = Form(default=None),
    admin: User = Depends(require_admin),
):
    payload = await file.read(10 * 1024 * 1024 + 1)
    if len(payload) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Documents must be 10 MiB or smaller")
    try:
        content = load_document_bytes(file.filename or "document.txt", payload)
        extracted_metadata = extract_document_metadata(file.filename or "document.txt", payload)
        return ingest_document(
            source_id,
            content,
            source_url=source_url,
            title=title or extracted_metadata.get("title"),
            publication_date=publication_date or extracted_metadata.get("publication_date"),
            updated_date=updated_date or extracted_metadata.get("updated_date"),
            category=extracted_metadata.get("category"),
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/knowledge/admin/reindex", tags=["knowledge"])
def knowledge_reindex(admin: User = Depends(require_admin)):
    results = []
    for source in list_sources():
        if not source.get("active") or not source.get("permissions_verified"):
            continue
        try:
            results.append({"source_id": source["id"], **index_source(source["id"]), "status": "indexed"})
        except (RuntimeError, ValueError) as exc:
            results.append({"source_id": source["id"], "status": "failed", "error": str(exc)})
    return {"items": results}


@router.get("/knowledge/{article_id}", tags=["knowledge"])
def knowledge_article(article_id: str):
    article = get_article(article_id)
    if article is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge article not found")
    return {**article, "related_articles": related_articles(article_id)}


@router.get("/analytics", tags=["admin"])
def analytics(user: User = Depends(require_admin), db: Session = Depends(get_db)):
    return {
        "users": db.query(User).count(),
        "providers": db.query(Provider).filter(Provider.is_active.is_(True)).count(),
        "assessments": db.query(SymptomAssessment).count(),
        "recommendations": db.query(Recommendation).count(),
        "feedback": db.query(Feedback).count(),
        "demo_content": True,
    }
