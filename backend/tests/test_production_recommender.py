import uuid

from app.core.config import Settings
from app.core.security import hash_password
from app.database.session import SessionLocal
from app.models import Provider, ProviderInteraction, SavedProvider, User
from app.schemas import RecommendationRequest
from app.services.recommendation_service import RecommendationService


def _create_user(db, prefix: str) -> User:
    user = User(
        email=f"{prefix}.{uuid.uuid4().hex[:8]}@example.com",
        full_name=f"User {prefix}",
        hashed_password=hash_password("A-long-secure-password-123"),
        role="patient",
    )
    db.add(user)
    db.flush()
    return user


def _create_provider(
    db,
    pid: str,
    *,
    specialty: str = "Cardiology",
    location: str = "Mumbai",
    consultation_type: str = "video",
    languages: str = "English, Hindi",
    experience_years: float = 10.0,
    consultation_fee_inr: float = 800.0,
    availability_pattern: str = "Weekday mornings",
    availability_score: float = 0.80,
) -> Provider:
    provider = Provider(
        id=pid,
        name=f"Provider {pid}",
        specialty=specialty,
        location=location,
        consultation_type=consultation_type,
        languages=languages,
        experience_years=experience_years,
        consultation_fee_inr=consultation_fee_inr,
        availability_pattern=availability_pattern,
        availability_score=availability_score,
        is_demo=True,
        is_active=True,
    )
    db.add(provider)
    db.flush()
    return provider


def test_cold_start_user_with_and_without_preferences():
    with SessionLocal() as db:
        user_no_prefs = _create_user(db, "cold-nopref")
        user_with_prefs = _create_user(db, "cold-pref")
        db.commit()

        svc = RecommendationService(db)

        # Insufficient preferences -> transparent diverse fallback
        res_no_pref = svc.recommend(
            user_no_prefs,
            RecommendationRequest(requested_specialty="Cardiology", top_k=5),
            persist_history=False,
        )
        assert res_no_pref["items"]
        assert res_no_pref["strategy_metadata"]["strategy_used"] == "cold_start_diverse_fallback"
        assert res_no_pref["strategy_metadata"]["cf_signals_used"] is False

        # With onboarding/query preferences -> content-based matching
        res_pref = svc.recommend(
            user_with_prefs,
            RecommendationRequest(
                requested_specialty="Cardiology",
                location="Mumbai",
                consultation_type="video",
                languages=["English"],
                top_k=5,
            ),
            persist_history=False,
        )
        assert res_pref["items"]
        assert res_pref["strategy_metadata"]["strategy_used"] == "cold_start_content"
        top_item = res_pref["items"][0]
        assert any("location" in attr.lower() for attr in top_item["matched_attributes"])
        assert any("language" in attr.lower() for attr in top_item["matched_attributes"])


def test_limited_history_prioritizes_content_and_introduces_cf_safely():
    tag = uuid.uuid4().hex[:6]
    with SessionLocal() as db:
        target_user = _create_user(db, "limited")
        peer_user = _create_user(db, "peer")

        p_saved = _create_provider(db, f"lim-saved-{tag}", location="Mumbai", consultation_type="video")
        p_cf = _create_provider(db, f"lim-cf-{tag}", location="Mumbai", consultation_type="video")
        p_other = _create_provider(db, f"lim-other-{tag}", location="Pune", consultation_type="in-person")

        db.add_all(
            [
                SavedProvider(user_id=target_user.id, provider_id=p_saved.id),
                SavedProvider(user_id=peer_user.id, provider_id=p_saved.id),
                SavedProvider(user_id=peer_user.id, provider_id=p_cf.id),
            ]
        )
        db.commit()

        settings = Settings(app_env="test", database_url="sqlite://", rec_min_saves_for_full_hybrid=3)
        svc = RecommendationService(db, settings=settings)
        res = svc.recommend(
            target_user,
            RecommendationRequest(requested_specialty="Cardiology", location="Mumbai", top_k=10),
            persist_history=False,
        )
        meta = res["strategy_metadata"]
        assert meta["user_history_tier"] == "limited_history"
        assert meta["strategy_used"] == "limited_history_hybrid"
        assert meta["weights"]["content"] > meta["weights"]["collaborative"]
        ids = [item["provider_id"] for item in res["items"]]
        assert p_saved.id not in ids
        assert p_other.id in ids


def test_established_user_new_provider_and_missing_cf_not_penalized():
    tag = uuid.uuid4().hex[:6]
    with SessionLocal() as db:
        established = _create_user(db, "est")
        peer1 = _create_user(db, "peer1")
        peer2 = _create_user(db, "peer2")

        # Saved anchors (Dermatology so they don't eat all Cardiology slots, or Cardiology + other)
        s1 = _create_provider(db, f"est-s1-{tag}", specialty="General Medicine")
        s2 = _create_provider(db, f"est-s2-{tag}", specialty="General Medicine")
        s3 = _create_provider(db, f"est-s3-{tag}", specialty="General Medicine")

        # Two Cardiology providers with CF co-saves (weak content match: Pune / in-person / Tamil)
        cf_p1 = _create_provider(
            db,
            f"est-cf1-{tag}",
            specialty="Cardiology",
            location="Pune",
            consultation_type="in-person",
            languages="Tamil",
            availability_score=0.5,
        )
        cf_p2 = _create_provider(
            db,
            f"est-cf2-{tag}",
            specialty="Cardiology",
            location="Nagpur",
            consultation_type="in-person",
            languages="Tamil",
            availability_score=0.5,
        )

        # Brand new Cardiology provider with ZERO interaction history, exact content match
        new_prov = _create_provider(
            db,
            f"est-new-{tag}",
            specialty="Cardiology",
            location="Mumbai",
            consultation_type="video",
            languages="English, Marathi",
            availability_score=0.95,
        )

        # Established Cardiology provider with saves from an unrelated user (missing CF score for target user)
        unrelated_user = _create_user(db, "unrel")
        missing_cf_prov = _create_provider(
            db,
            f"est-nocf-{tag}",
            specialty="Cardiology",
            location="Mumbai",
            consultation_type="video",
            languages="English",
            availability_score=0.80,
        )

        for u in (established, peer1, peer2):
            for sp in (s1, s2, s3):
                db.add(SavedProvider(user_id=u.id, provider_id=sp.id))
        for u in (peer1, peer2):
            db.add(SavedProvider(user_id=u.id, provider_id=cf_p1.id))
            db.add(SavedProvider(user_id=u.id, provider_id=cf_p2.id))
        db.add(SavedProvider(user_id=unrelated_user.id, provider_id=missing_cf_prov.id))

        # Views on cf_p1 must not break or penalize anything
        db.add(ProviderInteraction(user_id=established.id, provider_id=new_prov.id, interaction_type="view"))
        db.commit()

        svc = RecommendationService(db)
        res = svc.recommend(
            established,
            RecommendationRequest(
                requested_specialty="Cardiology",
                location="Mumbai",
                consultation_type="video",
                languages=["English", "Marathi"],
                top_k=20,
            ),
            persist_history=False,
        )

        meta = res["strategy_metadata"]
        assert meta["user_history_tier"] == "established_user"
        assert meta["strategy_used"] == "hybrid_rrf"
        assert meta["cf_signals_used"] is True

        items_by_id = {item["provider_id"]: item for item in res["items"]}
        # Never discard providers with missing CF scores or zero interactions
        assert new_prov.id in items_by_id
        assert missing_cf_prov.id in items_by_id
        assert cf_p1.id in items_by_id

        # New provider with perfect content match must NOT be pushed below weak CF-only candidates
        assert items_by_id[new_prov.id]["rank"] < items_by_id[cf_p1.id]["rank"]
        assert items_by_id[new_prov.id]["score_breakdown"]["is_new_provider"] is True
        assert items_by_id[new_prov.id]["score_breakdown"]["cf_fallback_applied"] is True
        assert items_by_id[missing_cf_prov.id]["score_breakdown"]["cf_fallback_applied"] is True


def test_established_user_falls_back_cleanly_when_no_cf_candidates():
    tag = uuid.uuid4().hex[:6]
    with SessionLocal() as db:
        solo_user = _create_user(db, "solo")
        for i in range(3):
            p = _create_provider(db, f"solo-s{i}-{tag}", specialty="General Medicine")
            db.add(SavedProvider(user_id=solo_user.id, provider_id=p.id))
        db.commit()

        svc = RecommendationService(db)
        res = svc.recommend(
            solo_user,
            RecommendationRequest(requested_specialty="Dermatology", location="Bengaluru", top_k=5),
            persist_history=False,
        )
        assert res["items"]
        assert res["strategy_metadata"]["strategy_used"] == "content_fallback_no_cf"
        assert res["strategy_metadata"]["cf_signals_used"] is False
