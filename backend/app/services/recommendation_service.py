import json
import math
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from ai_engine.evaluation.diversity_metrics import intra_list_diversity
from ai_engine.recommendation.collaborative import CollaborativeFilteringRecommender
from ai_engine.recommendation.content_based import ContentBasedRecommender
from ai_engine.recommendation.hybrid_ranker import location_score
from ai_engine.recommendation.hybrid_recommender import HybridRecommender
from ai_engine.safety.safety_engine import assess_safety
from ai_engine.symptom_nlp.processor import process_description
from app.core.config import Settings, get_settings
from app.core.exceptions import NotFoundError, ValidationAppError
from app.core.logging import get_logger
from app.models import Feedback, Provider, Recommendation, SymptomAssessment, User
from app.repositories.interaction_repository import InteractionRepository
from app.repositories.profile_repository import ProfileRepository
from app.repositories.provider_repository import ProviderRepository
from app.repositories.recommendation_repository import RecommendationRepository
from app.schemas import FeedbackRequest, RecommendationRequest, SymptomAssessmentRequest
from app.services.profile_service import utc_datetime
from app.services.provider_service import parse_languages_list, provider_response

logger = get_logger("healthwise.recommendations")


class RecommendationService:
    """
    Production recommendation orchestrator integrating Content-Based Filtering,
    Item-Item Collaborative Filtering, Hybrid/RRF fusion, cold-start fallbacks,
    new-provider fairness, diversity re-ranking, and transparent explanations.
    """

    def __init__(self, db: Session, settings: Settings | None = None) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.providers = ProviderRepository(db)
        self.profiles = ProfileRepository(db)
        self.interactions = InteractionRepository(db)
        self.recommendations = RecommendationRepository(db)

    def assess_symptoms(self, user: User, payload: SymptomAssessmentRequest) -> dict[str, Any]:
        description = payload.description.strip()
        safety_text = " ".join([description, *payload.associated_symptoms])
        safety = assess_safety(safety_text, payload.severity)
        nlp = process_description(safety_text)
        assessment = SymptomAssessment(
            user_id=user.id,
            description=description,
            duration=payload.duration,
            severity=payload.severity,
            is_emergency=safety["emergency"],
            result_json=json.dumps(
                {
                    "safety": safety,
                    "symptom_processing": nlp,
                    "structured_context": {
                        "onset": payload.onset,
                        "associated_symptoms": payload.associated_symptoms,
                        "relevant_medical_history": payload.relevant_medical_history,
                        "additional_context": payload.additional_context,
                    },
                }
            ),
        )
        self.recommendations.create_assessment(assessment)
        self.db.commit()
        self.db.refresh(assessment)
        return {
            "assessment_id": assessment.id,
            "safety": safety,
            "symptom_processing": nlp,
            "needs_more_information": safety["status"] in {"incomplete", "ambiguous"},
            "follow_up": (
                "Add more detail about the concern and its duration before continuing."
                if safety["status"] in {"incomplete", "ambiguous"}
                else None
            ),
        }

    def submit_feedback(self, user: User, payload: FeedbackRequest) -> dict[str, str]:
        rec = self.recommendations.get_recommendation(payload.recommendation_id)
        if rec is None or rec.user_id != user.id:
            raise NotFoundError("Recommendation not found")
        feedback = Feedback(
            recommendation_id=payload.recommendation_id,
            useful=payload.useful,
            comment=payload.comment,
        )
        self.recommendations.create_feedback(feedback)
        self.db.commit()
        return {"status": "recorded"}

    def list_history(
        self,
        user: User,
        *,
        page: int = 1,
        page_size: int = 20,
        specialty: str | None = None,
    ) -> dict[str, Any]:
        records, total = self.recommendations.list_user_recommendations(
            user.id, page=page, page_size=page_size, specialty=specialty
        )
        total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 0
        items = [self._serialize_history_record(rec) for rec in records]
        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    def get_recommendation_detail(self, user: User, recommendation_id: str) -> dict[str, Any]:
        rec = self.recommendations.get_recommendation(recommendation_id)
        if rec is None or rec.user_id != user.id:
            raise NotFoundError("Recommendation not found")
        return self._serialize_history_record(rec)

    @staticmethod
    def _serialize_history_record(rec: Recommendation) -> dict[str, Any]:
        payload = json.loads(rec.result_json)
        return {
            "id": rec.id,
            "assessment_id": rec.assessment_id,
            "requested_specialty": rec.requested_specialty,
            "strategy_used": rec.strategy_used,
            "is_emergency": rec.is_emergency,
            "specialties": payload.get("specialties", []),
            "items": payload.get("items", []),
            "strategy_metadata": payload.get("strategy_metadata"),
            "safety": payload.get("safety"),
            "created_at": utc_datetime(rec.created_at).isoformat(),
        }

    @staticmethod
    def _providers_dataframe(active_providers: list[Provider]) -> pd.DataFrame:
        rows = []
        for p in active_providers:
            rows.append(
                {
                    "provider_id": p.id,
                    "name": p.name,
                    "specialty": p.specialty,
                    "location": p.location,
                    "consultation_type": p.consultation_type,
                    "languages": p.languages or "",
                    "availability_pattern": p.availability_pattern or "",
                    "experience_years": p.experience_years,
                    "consultation_fee_inr": p.consultation_fee_inr,
                    "availability_score": p.availability_score,
                    "is_demo": p.is_demo,
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _interactions_dataframe(positive_saves: list[tuple[str, str]]) -> pd.DataFrame:
        if not positive_saves:
            return pd.DataFrame(columns=["user_id", "provider_id", "interaction"])
        return pd.DataFrame(
            [{"user_id": uid, "provider_id": pid, "interaction": "save"} for uid, pid in positive_saves]
        )

    @staticmethod
    def _consultation_matches(provider_type: str, requested_type: str | None) -> tuple[bool, bool]:
        """Return (exact_match, hybrid_compatible_match)."""
        if not requested_type:
            return False, False
        p_norm = provider_type.strip().casefold()
        r_norm = requested_type.strip().casefold()
        if p_norm == r_norm:
            return True, False
        if p_norm in {"hybrid", "both"} and r_norm in {"in-person", "video"}:
            return False, True
        return False, False

    def _resolve_preferences(self, user: User, payload: RecommendationRequest) -> dict[str, Any]:
        profile = self.profiles.get_patient_profile(user.id)
        pref = self.profiles.get_preferences(user.id)

        pref_specialties = self.profiles.decode_list(pref.preferred_specialties_json) if pref else []
        pref_locations = self.profiles.decode_list(pref.preferred_locations_json) if pref else []
        pref_consults = self.profiles.decode_list(pref.preferred_consultation_types_json) if pref else []
        pref_languages = self.profiles.decode_list(pref.preferred_languages_json) if pref else []

        location = payload.location or (
            pref_locations[0] if pref_locations else (profile.location if profile else None)
        )
        consultation_type = payload.consultation_type or (pref_consults[0] if pref_consults else None)
        languages = payload.languages if payload.languages is not None else pref_languages
        max_budget = (
            payload.max_budget_inr if payload.max_budget_inr is not None else (pref.max_budget_inr if pref else None)
        )
        min_experience = (
            payload.min_experience_years
            if payload.min_experience_years is not None
            else (pref.min_experience_years if pref else None)
        )
        availability_pattern = payload.availability_pattern or (pref.preferred_availability if pref else None)

        return {
            "profile": profile,
            "pref": pref,
            "preferred_specialties": pref_specialties,
            "preferred_locations": pref_locations,
            "location": location,
            "consultation_type": consultation_type,
            "languages": languages,
            "max_budget_inr": max_budget,
            "min_experience_years": min_experience,
            "availability_pattern": availability_pattern,
            "profile_text_preferences": profile.preferences if profile else None,
        }

    def recommend(
        self,
        user: User,
        payload: RecommendationRequest,
        *,
        persist_history: bool = True,
    ) -> dict[str, Any]:
        assessment = None
        if payload.assessment_id:
            assessment = self.recommendations.get_assessment(payload.assessment_id)
            if assessment is None or assessment.user_id != user.id:
                raise NotFoundError("Assessment not found")
            description = assessment.description
            severity = assessment.severity
            assessment_result = json.loads(assessment.result_json)
            safety = assessment_result["safety"]
        else:
            description = (payload.description or "").strip()
            severity = payload.severity
            safety = (
                assess_safety(description, severity)
                if description or severity
                else {
                    "status": "review",
                    "emergency": False,
                    "guidance": "Use these suggestions as healthcare navigation, not a diagnosis.",
                    "normal_ranking_allowed": True,
                }
            )

        resolved_prefs = self._resolve_preferences(user, payload)

        # Require explicit specialty; never infer specialty from symptoms.
        if payload.requested_specialty and payload.requested_specialty.strip():
            specialties = [payload.requested_specialty.strip()]
        elif not description and resolved_prefs["preferred_specialties"]:
            specialties = resolved_prefs["preferred_specialties"][:3]
        else:
            specialties = []

        nlp = process_description(description, specialties[0] if specialties else None)

        if safety["emergency"]:
            return {
                "safety": safety,
                "items": [],
                "specialties": [],
                "emergency_override": True,
                "needs_more_information": False,
                "strategy_metadata": {"strategy_used": "emergency_override", "cf_signals_used": False},
            }

        if description and safety["status"] in {"incomplete", "ambiguous"}:
            return {
                "safety": safety,
                "items": [],
                "specialties": specialties,
                "emergency_override": False,
                "needs_more_information": True,
                "follow_up": "Please add more detail before requesting provider navigation.",
                "strategy_metadata": {"strategy_used": "safety_clarification_required", "cf_signals_used": False},
            }

        if not specialties:
            return {
                "safety": safety,
                "items": [],
                "specialties": [],
                "emergency_override": False,
                "needs_more_information": True,
                "follow_up": (
                    "HealthWise does not infer a specialty from symptoms. "
                    "Choose a specialty already suggested by your healthcare professional, "
                    "or set preferred specialties in your preferences."
                ),
                "strategy_metadata": {"strategy_used": "specialty_required", "cf_signals_used": False},
            }

        active_providers = self.providers.list_active()
        if not active_providers:
            return self._empty_result(specialties, safety, nlp, "No active providers available in catalog.")

        providers_by_id = {p.id: p for p in active_providers}
        providers_df = self._providers_dataframe(active_providers)

        # Load only explicit positive save signals; views are never negative/positive CF signals.
        all_positive_saves = self.interactions.list_all_positive_saves()
        active_provider_ids = set(providers_by_id.keys())
        filtered_saves = [(uid, pid) for uid, pid in all_positive_saves if pid in active_provider_ids]
        interactions_df = self._interactions_dataframe(filtered_saves)

        user_saved_ids = {pid for uid, pid in filtered_saves if uid == user.id}
        user_save_count = len(user_saved_ids)

        provider_save_counts: dict[str, int] = {}
        for _, pid in filtered_saves:
            provider_save_counts[pid] = provider_save_counts.get(pid, 0) + 1

        # Eligibility filtering across requested specialty/specialties and hard constraints
        normalized_specialties = {s.casefold() for s in specialties}
        eligible_providers = self._filter_eligible_providers(
            active_providers=active_providers,
            normalized_specialties=normalized_specialties,
            saved_ids=user_saved_ids if payload.exclude_saved else set(),
            min_experience_years=resolved_prefs["min_experience_years"],
            max_budget_inr=resolved_prefs["max_budget_inr"],
        )

        if not eligible_providers:
            return self._empty_result(
                specialties,
                safety,
                nlp,
                "No eligible providers match the selected specialty and hard eligibility filters.",
            )

        eligible_ids = [p.id for p in eligible_providers]

        # Fit ContentBasedRecommender (handles empty numeric columns safely if omitted)
        content_model = ContentBasedRecommender()
        content_model.fit(providers_df)

        # Compute content scores per specialty using ContentBasedRecommender + preference enrichment
        content_scores_raw: dict[str, float] = {}
        content_history_raw: dict[str, float] = {}
        content_query_raw: dict[str, float] = {}

        # Only pass numeric constraints to ContentBasedRecommender if active in fitted model
        cb_min_exp = (
            resolved_prefs["min_experience_years"]
            if "experience_years" in content_model.active_numeric_fields
            else None
        )
        cb_max_fee = (
            resolved_prefs["max_budget_inr"] if "consultation_fee_inr" in content_model.active_numeric_fields else None
        )

        for specialty in specialties:
            cb_results = content_model.recommend(
                user_id=user.id,
                interactions=interactions_df,
                specialty=specialty,
                location=resolved_prefs["location"],
                consultation_type=resolved_prefs["consultation_type"],
                languages=resolved_prefs["languages"] or None,
                min_experience_years=cb_min_exp,
                max_consultation_fee_inr=cb_max_fee,
                availability_pattern=resolved_prefs["availability_pattern"],
                top_k=len(active_providers),
                exclude_saved=payload.exclude_saved,
            )
            for item in cb_results:
                pid = str(item["provider_id"])
                if pid not in providers_by_id:
                    continue
                if pid not in content_scores_raw or item["content_score"] > content_scores_raw[pid]:
                    content_scores_raw[pid] = float(item["content_score"])
                    content_history_raw[pid] = float(item["history_similarity"])
                    content_query_raw[pid] = float(item["query_similarity"])

        # Supplement content scores with soft preference matching (location substring, hybrid consult, availability)
        enriched_content_scores = self._compute_enriched_content_scores(
            eligible_providers=eligible_providers,
            content_scores_raw=content_scores_raw,
            resolved_prefs=resolved_prefs,
        )

        has_explicit_preferences = self._has_preference_signals(resolved_prefs)

        # Fit CollaborativeFilteringRecommender only when positive save signals exist and user meets min saves
        cf_scores_raw: dict[str, float] = {}
        cf_contributing_names: dict[str, list[str]] = {}
        if not interactions_df.empty and user_save_count >= self.settings.rec_min_saves_for_cf:
            cf_model = CollaborativeFilteringRecommender()
            cf_model.fit(providers_df, interactions_df)
            cf_results = cf_model.recommend(
                user_id=user.id,
                top_k=len(active_providers),
                exclude_saved=payload.exclude_saved,
            )
            for item in cf_results:
                pid = str(item["provider_id"])
                if pid in set(eligible_ids):
                    cf_scores_raw[pid] = float(item["collaborative_score"])
                    cf_contributing_names[pid] = [
                        attr
                        for attr in item.get("matched_attributes", [])
                        if attr.startswith("Related to saved provider:")
                    ]

            # Demonstrate HybridRecommender contract compatibility when both models are fitted
            if len(specialties) == 1:
                _ = HybridRecommender(
                    content_recommender=content_model,
                    collaborative_recommender=cf_model,
                    content_weight=self.settings.rec_content_weight,
                    collaborative_weight=self.settings.rec_cf_weight,
                )

        # Select adaptive strategy and fuse scores safely
        strategy_mode = payload.strategy_override or self.settings.rec_strategy_mode
        ranking_result = self._select_strategy_and_rank(
            strategy_mode=strategy_mode,
            eligible_providers=eligible_providers,
            enriched_content_scores=enriched_content_scores,
            cf_scores_raw=cf_scores_raw,
            provider_save_counts=provider_save_counts,
            user_save_count=user_save_count,
            has_explicit_preferences=has_explicit_preferences,
            top_k=payload.top_k,
        )

        ranked_entries = ranking_result["entries"]
        strategy_metadata = ranking_result["metadata"]

        # Build API items with transparent explanations and non-clinical caveats
        result_items = []
        for rank_idx, entry in enumerate(ranked_entries, start=1):
            provider = entry["provider"]
            pid = provider.id
            is_new_provider = provider_save_counts.get(pid, 0) == 0
            matched_attributes = self._build_matched_attributes(
                provider=provider,
                resolved_prefs=resolved_prefs,
                history_sim=content_history_raw.get(pid, 0.0),
                cf_score=cf_scores_raw.get(pid, 0.0),
                cf_contributions=cf_contributing_names.get(pid, []),
                is_new_provider=is_new_provider,
            )
            explanation = self._build_explanation(
                provider=provider,
                matched_attributes=matched_attributes,
                strategy_used=strategy_metadata["strategy_used"],
                cf_used_for_item=entry["cf_used"],
                is_new_provider=is_new_provider,
            )
            base_payload = provider_response(provider)
            result_items.append(
                {
                    "rank": rank_idx,
                    "provider_id": pid,
                    "provider_name": provider.name,
                    "specialty": provider.specialty,
                    "location": provider.location,
                    "consultation_type": provider.consultation_type,
                    "languages": base_payload["languages"],
                    "experience_years": provider.experience_years,
                    "consultation_fee_inr": provider.consultation_fee_inr,
                    "availability_pattern": provider.availability_pattern,
                    "is_demo": provider.is_demo,
                    "verification_status": base_payload["verification_status"],
                    "qualification_information": base_payload["qualification_information"],
                    "availability": base_payload["availability"],
                    "ranking_score": round(entry["final_score"], 4),
                    "score_breakdown": {
                        "content_score": round(entry["content_score"], 4),
                        "collaborative_score": round(entry["collaborative_score"], 4),
                        "final_score": round(entry["final_score"], 4),
                        "cf_available": entry["cf_used"],
                        "cf_fallback_applied": entry["cf_fallback_applied"],
                        "is_new_provider": is_new_provider,
                    },
                    "matched_attributes": matched_attributes,
                    "explanation": explanation,
                    "data_completeness": (
                        "Synthetic demo provider data; not clinically validated."
                        if provider.is_demo
                        else "Catalog provider attributes; not clinically validated."
                    ),
                }
            )

        result_json = {
            "specialties": specialties,
            "items": result_items,
            "safety": safety,
            "strategy_metadata": strategy_metadata,
        }

        recommendation_id = None
        if persist_history:
            rec_record = Recommendation(
                user_id=user.id,
                assessment_id=assessment.id if assessment else None,
                requested_specialty=", ".join(specialties),
                strategy_used=strategy_metadata["strategy_used"],
                is_emergency=False,
                result_json=json.dumps(result_json),
            )
            self.recommendations.create_recommendation(rec_record)
            self.db.commit()
            self.db.refresh(rec_record)
            recommendation_id = rec_record.id

        return {
            "recommendation_id": recommendation_id,
            "specialties": specialties,
            "items": result_items,
            "safety": safety,
            "strategy_metadata": strategy_metadata,
            "emergency_override": False,
            "needs_more_information": not result_items,
            "follow_up": (
                "No matching providers are available for this explicitly selected specialty."
                if not result_items
                else None
            ),
            "limitations": nlp["uncertainty"],
        }

    def _empty_result(
        self, specialties: list[str], safety: dict[str, Any], nlp: dict[str, Any], follow_up: str
    ) -> dict[str, Any]:
        return {
            "recommendation_id": None,
            "specialties": specialties,
            "items": [],
            "safety": safety,
            "strategy_metadata": {
                "strategy_used": "no_eligible_candidates",
                "cf_signals_used": False,
            },
            "emergency_override": False,
            "needs_more_information": True,
            "follow_up": follow_up,
            "limitations": nlp["uncertainty"],
        }

    @staticmethod
    def _filter_eligible_providers(
        *,
        active_providers: list[Provider],
        normalized_specialties: set[str],
        saved_ids: set[str],
        min_experience_years: float | None,
        max_budget_inr: float | None,
    ) -> list[Provider]:
        if min_experience_years is not None and min_experience_years < 0:
            raise ValidationAppError("Minimum experience cannot be negative")
        if max_budget_inr is not None and max_budget_inr < 0:
            raise ValidationAppError("Maximum budget cannot be negative")

        eligible: list[Provider] = []
        for provider in active_providers:
            if provider.specialty.strip().casefold() not in normalized_specialties:
                continue
            if provider.id in saved_ids:
                continue
            if min_experience_years is not None:
                if provider.experience_years is None or provider.experience_years < min_experience_years:
                    continue
            if max_budget_inr is not None:
                if provider.consultation_fee_inr is None or provider.consultation_fee_inr > max_budget_inr:
                    continue
            eligible.append(provider)
        return eligible

    @staticmethod
    def _has_preference_signals(resolved_prefs: dict[str, Any]) -> bool:
        return bool(
            resolved_prefs["location"]
            or resolved_prefs["consultation_type"]
            or resolved_prefs["languages"]
            or resolved_prefs["availability_pattern"]
            or resolved_prefs["max_budget_inr"] is not None
            or resolved_prefs["min_experience_years"] is not None
            or resolved_prefs["profile_text_preferences"]
        )

    def _compute_enriched_content_scores(
        self,
        *,
        eligible_providers: list[Provider],
        content_scores_raw: dict[str, float],
        resolved_prefs: dict[str, Any],
    ) -> dict[str, float]:
        """
        Combine ContentBasedRecommender similarity with soft attribute signals
        (location substring matching, hybrid consultation compatibility, language overlap,
        and availability signal) so cold-start and partial-attribute providers are ranked transparently.
        """
        preferred_langs = {lang.casefold() for lang in resolved_prefs["languages"]}
        pref_text = (resolved_prefs["profile_text_preferences"] or "").casefold()
        scores: dict[str, float] = {}

        for provider in eligible_providers:
            pid = provider.id
            cb_score = content_scores_raw.get(pid, 0.0)
            loc_sig = location_score(resolved_prefs["location"], provider.location)

            exact_ct, hybrid_ct = self._consultation_matches(
                provider.consultation_type, resolved_prefs["consultation_type"]
            )
            if not resolved_prefs["consultation_type"]:
                ct_sig = 0.5
            elif exact_ct:
                ct_sig = 1.0
            elif hybrid_ct:
                ct_sig = 0.85
            else:
                ct_sig = 0.25

            prov_langs = {lang.casefold() for lang in parse_languages_list(provider.languages)}
            if preferred_langs:
                lang_sig = len(preferred_langs & prov_langs) / len(preferred_langs) if prov_langs else 0.0
            else:
                lang_sig = 0.5

            avail_sig = max(0.0, min(1.0, float(provider.availability_score or 0.5)))
            text_bonus = 0.05 if pref_text and provider.consultation_type.casefold() in pref_text else 0.0

            soft_score = 0.35 * loc_sig + 0.25 * ct_sig + 0.25 * lang_sig + 0.15 * avail_sig + text_bonus
            if cb_score > 0:
                scores[pid] = round(min(1.0, 0.65 * cb_score + 0.35 * soft_score), 6)
            else:
                scores[pid] = round(min(1.0, soft_score), 6)

        return scores

    @staticmethod
    def _normalize_score_map(scores: dict[str, float]) -> dict[str, float]:
        if not scores:
            return {}
        vals = list(scores.values())
        min_v, max_v = min(vals), max(vals)
        if max_v <= min_v:
            return {k: (1.0 if v > 0 else 0.0) for k, v in scores.items()}
        return {k: (v - min_v) / (max_v - min_v) for k, v in scores.items()}

    def _select_strategy_and_rank(
        self,
        *,
        strategy_mode: str,
        eligible_providers: list[Provider],
        enriched_content_scores: dict[str, float],
        cf_scores_raw: dict[str, float],
        provider_save_counts: dict[str, int],
        user_save_count: int,
        has_explicit_preferences: bool,
        top_k: int,
    ) -> dict[str, Any]:
        eligible_ids = [p.id for p in eligible_providers]
        provider_map = {p.id: p for p in eligible_providers}

        cf_covered_ids = [pid for pid in eligible_ids if cf_scores_raw.get(pid, 0.0) > 0.0]
        cf_covered_count = len(cf_covered_ids)
        new_providers_count = sum(1 for pid in eligible_ids if provider_save_counts.get(pid, 0) == 0)

        # Determine user tier
        if user_save_count == 0:
            user_tier = "new_user"
        elif user_save_count < self.settings.rec_min_saves_for_full_hybrid:
            user_tier = "limited_history"
        else:
            user_tier = "established_user"

        # Choose active strategy and weights
        fallback_reason: str | None = None
        if strategy_mode == "content_only":
            active_strategy = "content_only"
            w_content, w_cf = 1.0, 0.0
        elif user_tier == "new_user":
            w_content, w_cf = 1.0, 0.0
            if has_explicit_preferences:
                active_strategy = "cold_start_content"
                fallback_reason = "New user with zero interaction history; using onboarding/query preferences."
            else:
                active_strategy = "cold_start_diverse_fallback"
                fallback_reason = (
                    "New user with zero interaction history and insufficient explicit preferences; "
                    "using transparent availability and attribute-diversity fallback."
                )
        elif user_tier == "limited_history":
            if cf_covered_count >= 1 and strategy_mode != "content_only":
                active_strategy = "limited_history_hybrid"
                total_w = self.settings.rec_limited_content_weight + self.settings.rec_limited_cf_weight
                w_content = self.settings.rec_limited_content_weight / total_w
                w_cf = self.settings.rec_limited_cf_weight / total_w
            else:
                active_strategy = "limited_history_content_priority"
                w_content, w_cf = 1.0, 0.0
                fallback_reason = "Limited user history with insufficient collaborative coverage; prioritizing content."
        else:
            # Established user
            total_w = self.settings.rec_content_weight + self.settings.rec_cf_weight
            w_content = self.settings.rec_content_weight / total_w
            w_cf = self.settings.rec_cf_weight / total_w
            if strategy_mode in {"adaptive", "hybrid_rrf"} and cf_covered_count >= self.settings.rec_min_cf_candidates:
                active_strategy = "hybrid_rrf"
            elif cf_covered_count >= 1:
                active_strategy = "hybrid_weighted"
                if strategy_mode == "hybrid_rrf":
                    fallback_reason = (
                        "Fewer than minimum collaborative candidates available for RRF; "
                        "using normalized weighted hybrid."
                    )
            else:
                active_strategy = "content_fallback_no_cf"
                w_content, w_cf = 1.0, 0.0
                fallback_reason = "No collaborative signals available for eligible candidates; using content fallback."

        # Compute final per-item scores
        content_rank_order = sorted(
            eligible_ids,
            key=lambda pid: (-enriched_content_scores.get(pid, 0.0), provider_map[pid].name, pid),
        )
        content_pos = {pid: idx for idx, pid in enumerate(content_rank_order, start=1)}

        cf_rank_order = sorted(
            cf_covered_ids,
            key=lambda pid: (-cf_scores_raw.get(pid, 0.0), provider_map[pid].name, pid),
        )
        cf_pos = {pid: idx for idx, pid in enumerate(cf_rank_order, start=1)}

        norm_content = self._normalize_score_map({pid: enriched_content_scores.get(pid, 0.0) for pid in eligible_ids})
        norm_cf = self._normalize_score_map({pid: cf_scores_raw.get(pid, 0.0) for pid in cf_covered_ids})

        rrf_k = self.settings.rec_rrf_k
        max_rrf_unit = 1.0 / (rrf_k + 1)

        entries: list[dict[str, Any]] = []
        for pid in eligible_ids:
            provider = provider_map[pid]
            c_score = enriched_content_scores.get(pid, 0.0)
            cf_score = cf_scores_raw.get(pid, 0.0)
            is_new_provider = provider_save_counts.get(pid, 0) == 0
            cf_used = pid in cf_pos and w_cf > 0.0
            cf_fallback_applied = False

            if w_cf == 0.0:
                final_score = c_score
            elif active_strategy == "hybrid_rrf":
                content_rrf_norm = (1.0 / (rrf_k + content_pos[pid])) / max_rrf_unit
                if cf_used:
                    cf_rrf_norm = (1.0 / (rrf_k + cf_pos[pid])) / max_rrf_unit
                    final_score = w_content * content_rrf_norm + w_cf * cf_rrf_norm
                elif is_new_provider:
                    # Case D: New providers with 0 interactions are not penalized relative to content rank.
                    final_score = content_rrf_norm
                    cf_fallback_applied = True
                else:
                    # Case E: Missing CF score for established provider -> safe content fallback.
                    final_score = 0.95 * content_rrf_norm
                    cf_fallback_applied = True
            else:
                # Per-item normalized weighted hybrid (Case D/E safe fallback)
                c_norm = norm_content.get(pid, c_score)
                if cf_used:
                    final_score = w_content * c_norm + w_cf * norm_cf.get(pid, 0.0)
                elif is_new_provider:
                    final_score = c_norm
                    cf_fallback_applied = True
                else:
                    final_score = 0.95 * c_norm
                    cf_fallback_applied = True

            entries.append(
                {
                    "provider": provider,
                    "provider_id": pid,
                    "content_score": c_score,
                    "collaborative_score": cf_score,
                    "final_score": float(final_score),
                    "cf_used": cf_used,
                    "cf_fallback_applied": cf_fallback_applied,
                }
            )

        # Deterministic base sort
        entries.sort(key=lambda item: (-item["final_score"], item["provider"].name, item["provider_id"]))

        # Apply diversity controls (MMR attribute re-ranking) when enabled
        diversity_applied = False
        if self.settings.rec_diversity_enabled and len(entries) > 2:
            entries = self._apply_diversity_reranking(
                entries=entries,
                top_k=top_k,
                diversity_lambda=self.settings.rec_diversity_lambda,
            )
            diversity_applied = True
        else:
            entries = entries[:top_k]

        # Compute intra-list diversity metric via ai_engine.evaluation.diversity_metrics
        provider_feature_map = {
            e["provider_id"]: {
                "location": e["provider"].location,
                "consultation_type": e["provider"].consultation_type,
                "availability_pattern": e["provider"].availability_pattern or "",
                "languages": e["provider"].languages or "",
            }
            for e in entries
        }
        ild = intra_list_diversity(
            [e["provider_id"] for e in entries],
            provider_feature_map,
            ["location", "consultation_type", "availability_pattern", "languages"],
        )
        ild_value = None if np.isnan(ild) else round(float(ild), 4)

        return {
            "entries": entries,
            "metadata": {
                "strategy_used": active_strategy,
                "configured_mode": strategy_mode,
                "user_history_tier": user_tier,
                "user_save_count": user_save_count,
                "cf_signals_used": bool(w_cf > 0 and cf_covered_count > 0),
                "cf_covered_candidates": cf_covered_count,
                "eligible_candidates": len(eligible_ids),
                "new_providers_in_candidates": new_providers_count,
                "weights": {
                    "content": round(w_content, 4),
                    "collaborative": round(w_cf, 4),
                },
                "rrf_k": rrf_k if active_strategy == "hybrid_rrf" else None,
                "diversity_applied": diversity_applied,
                "intra_list_diversity": ild_value,
                "fallback_reason": fallback_reason,
            },
        }

    @staticmethod
    def _attribute_dissimilarity(first: Provider, second: Provider) -> float:
        diffs = [
            float(first.location.strip().casefold() != second.location.strip().casefold()),
            float(first.consultation_type.strip().casefold() != second.consultation_type.strip().casefold()),
            float(
                (first.availability_pattern or "").strip().casefold()
                != (second.availability_pattern or "").strip().casefold()
            ),
            float(
                set(x.casefold() for x in parse_languages_list(first.languages))
                != set(x.casefold() for x in parse_languages_list(second.languages))
            ),
        ]
        return sum(diffs) / len(diffs)

    def _apply_diversity_reranking(
        self,
        *,
        entries: list[dict[str, Any]],
        top_k: int,
        diversity_lambda: float,
    ) -> list[dict[str, Any]]:
        if not entries or top_k <= 0:
            return []
        selected = [entries[0]]
        remaining = list(entries[1:])
        max_rel = max(e["final_score"] for e in entries) or 1.0

        while remaining and len(selected) < top_k:
            best_idx = 0
            best_mmr = -float("inf")
            for idx, candidate in enumerate(remaining):
                rel = candidate["final_score"] / max_rel if max_rel > 0 else 0.0
                max_sim = max(
                    1.0 - self._attribute_dissimilarity(candidate["provider"], chosen["provider"])
                    for chosen in selected
                )
                mmr_score = diversity_lambda * rel - (1.0 - diversity_lambda) * max_sim
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx
            selected.append(remaining.pop(best_idx))
        return selected

    def _build_matched_attributes(
        self,
        *,
        provider: Provider,
        resolved_prefs: dict[str, Any],
        history_sim: float,
        cf_score: float,
        cf_contributions: list[str],
        is_new_provider: bool,
    ) -> list[str]:
        matched = [f"Matches selected specialty: {provider.specialty}"]

        if resolved_prefs["location"]:
            loc_sim = location_score(resolved_prefs["location"], provider.location)
            if loc_sim >= 0.75:
                matched.append(f"Matches preferred location: {provider.location}")

        exact_ct, hybrid_ct = self._consultation_matches(
            provider.consultation_type, resolved_prefs["consultation_type"]
        )
        if exact_ct:
            matched.append(f"Matches preferred consultation type: {provider.consultation_type}")
        elif hybrid_ct:
            pref_ct = resolved_prefs["consultation_type"]
            matched.append(f"Supports preferred {pref_ct} consultation via {provider.consultation_type}")

        if resolved_prefs["languages"]:
            pref_langs = {lang.casefold(): lang for lang in resolved_prefs["languages"]}
            prov_langs = {lang.casefold(): lang for lang in parse_languages_list(provider.languages)}
            common = [prov_langs[k] for k in pref_langs if k in prov_langs]
            if common:
                matched.append(f"Matches preferred language(s): {', '.join(common)}")

        if (
            resolved_prefs["max_budget_inr"] is not None
            and provider.consultation_fee_inr is not None
            and provider.consultation_fee_inr <= resolved_prefs["max_budget_inr"]
        ):
            fee_inr = int(provider.consultation_fee_inr)
            max_inr = int(resolved_prefs["max_budget_inr"])
            matched.append(f"Within budget preference (INR {fee_inr} <= INR {max_inr})")

        if (
            resolved_prefs["availability_pattern"]
            and provider.availability_pattern
            and provider.availability_pattern.strip().casefold()
            == resolved_prefs["availability_pattern"].strip().casefold()
        ):
            matched.append(f"Matches availability preference: {provider.availability_pattern}")

        if (
            resolved_prefs["min_experience_years"] is not None
            and provider.experience_years is not None
            and provider.experience_years >= resolved_prefs["min_experience_years"]
        ):
            matched.append(f"Meets minimum experience: {int(provider.experience_years)} years")

        if resolved_prefs["profile_text_preferences"]:
            if provider.consultation_type.casefold() in resolved_prefs["profile_text_preferences"].casefold():
                matched.append(f"{provider.consultation_type} matches stated profile preference")

        if history_sim > 0:
            matched.append("Shares attributes with your previously saved providers")

        if cf_score > 0:
            matched.append("Similar save patterns among users with overlapping saved providers")
            matched.extend(cf_contributions[:2])

        if is_new_provider:
            matched.append("New catalog provider ranked by attribute match without interaction penalty")

        return list(dict.fromkeys(matched))

    @staticmethod
    def _build_explanation(
        *,
        provider: Provider,
        matched_attributes: list[str],
        strategy_used: str,
        cf_used_for_item: bool,
        is_new_provider: bool,
    ) -> str:
        highlights = "; ".join(matched_attributes[:4])
        signal_note = (
            "using hybrid preference similarity and collaborative save patterns"
            if cf_used_for_item
            else (
                "using attribute-based matching without penalizing new-provider status"
                if is_new_provider
                else f"using {strategy_used.replace('_', ' ')} attribute matching"
            )
        )
        return (
            f"{provider.name} was ranked {signal_note} ({highlights}). "
            "This score reflects preference alignment only, not clinical suitability or verified provider quality."
        )
