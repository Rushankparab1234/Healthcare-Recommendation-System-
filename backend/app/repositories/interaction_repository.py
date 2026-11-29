from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Provider, ProviderInteraction, SavedProvider


class InteractionRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_saved(self, user_id: str, provider_id: str) -> SavedProvider | None:
        return self.db.get(SavedProvider, {"user_id": user_id, "provider_id": provider_id})

    def list_saved_providers(self, user_id: str, limit: int = 100) -> list[tuple[SavedProvider, Provider]]:
        rows = self.db.execute(
            select(SavedProvider, Provider)
            .join(Provider, SavedProvider.provider_id == Provider.id)
            .where(SavedProvider.user_id == user_id)
            .order_by(SavedProvider.saved_at.desc())
            .limit(limit)
        ).all()
        return [(saved, provider) for saved, provider in rows]

    def list_saved_provider_ids(self, user_id: str) -> list[str]:
        return list(
            self.db.execute(
                select(SavedProvider.provider_id).where(SavedProvider.user_id == user_id)
            ).scalars()
        )

    def add_saved(self, user_id: str, provider_id: str) -> SavedProvider:
        existing = self.get_saved(user_id, provider_id)
        if existing is not None:
            return existing
        saved = SavedProvider(user_id=user_id, provider_id=provider_id)
        self.db.add(saved)
        return saved

    def remove_saved(self, user_id: str, provider_id: str) -> bool:
        existing = self.get_saved(user_id, provider_id)
        if existing is None:
            return False
        self.db.delete(existing)
        return True

    def record_interaction(
        self,
        *,
        user_id: str,
        provider_id: str,
        interaction_type: str,
        context_json: str | None = None,
    ) -> ProviderInteraction:
        interaction = ProviderInteraction(
            user_id=user_id,
            provider_id=provider_id,
            interaction_type=interaction_type,
            context_json=context_json,
        )
        self.db.add(interaction)
        return interaction

    def list_user_interactions(
        self,
        user_id: str,
        *,
        interaction_type: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> tuple[list[tuple[ProviderInteraction, Provider | None]], int]:
        stmt = (
            select(ProviderInteraction, Provider)
            .outerjoin(Provider, ProviderInteraction.provider_id == Provider.id)
            .where(ProviderInteraction.user_id == user_id)
        )
        if interaction_type:
            stmt = stmt.where(ProviderInteraction.interaction_type == interaction_type)

        count_stmt = select(func.count()).select_from(ProviderInteraction).where(ProviderInteraction.user_id == user_id)
        if interaction_type:
            count_stmt = count_stmt.where(ProviderInteraction.interaction_type == interaction_type)
        total = int(self.db.execute(count_stmt).scalar_one())

        offset = (page - 1) * page_size
        rows = self.db.execute(
            stmt.order_by(ProviderInteraction.created_at.desc()).offset(offset).limit(page_size)
        ).all()
        return [(interaction, provider) for interaction, provider in rows], total

    def list_all_positive_saves(self) -> list[tuple[str, str]]:
        """
        Return all (user_id, provider_id) positive save pairs across SavedProvider and
        active 'save' interactions. Views are explicitly excluded.
        """
        saved_pairs = {
            (row[0], row[1])
            for row in self.db.execute(
                select(SavedProvider.user_id, SavedProvider.provider_id)
            ).all()
        }
        return sorted(saved_pairs)
