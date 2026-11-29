from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Feedback, Recommendation, SymptomAssessment


class RecommendationRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_assessment(self, assessment_id: str) -> SymptomAssessment | None:
        return self.db.get(SymptomAssessment, assessment_id)

    def create_assessment(self, assessment: SymptomAssessment) -> SymptomAssessment:
        self.db.add(assessment)
        return assessment

    def get_recommendation(self, recommendation_id: str) -> Recommendation | None:
        return self.db.get(Recommendation, recommendation_id)

    def create_recommendation(self, recommendation: Recommendation) -> Recommendation:
        self.db.add(recommendation)
        return recommendation

    def list_user_recommendations(
        self,
        user_id: str,
        *,
        page: int = 1,
        page_size: int = 20,
        specialty: str | None = None,
    ) -> tuple[list[Recommendation], int]:
        stmt = select(Recommendation).where(Recommendation.user_id == user_id)
        if specialty and specialty.strip():
            stmt = stmt.where(Recommendation.requested_specialty.ilike(f"%{specialty.strip()}%"))

        total = int(
            self.db.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
        )
        offset = (page - 1) * page_size
        items = list(
            self.db.execute(
                stmt.order_by(Recommendation.created_at.desc()).offset(offset).limit(page_size)
            ).scalars()
        )
        return items, total

    def create_feedback(self, feedback: Feedback) -> Feedback:
        self.db.add(feedback)
        return feedback
