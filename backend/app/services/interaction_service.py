import json
import math
from typing import Any

from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.models import ProviderInteraction, User
from app.repositories.interaction_repository import InteractionRepository
from app.repositories.provider_repository import ProviderRepository
from app.schemas import InteractionCreateRequest
from app.services.profile_service import utc_datetime
from app.services.provider_service import provider_response


class InteractionService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.interactions = InteractionRepository(db)
        self.providers = ProviderRepository(db)

    def _serialize_interaction(
        self, interaction: ProviderInteraction, provider_name: str | None = None, provider_specialty: str | None = None
    ) -> dict[str, Any]:
        context = None
        if interaction.context_json:
            try:
                context = json.loads(interaction.context_json)
            except (TypeError, ValueError):
                context = None
        return {
            "id": interaction.id,
            "user_id": interaction.user_id,
            "provider_id": interaction.provider_id,
            "provider_name": provider_name,
            "provider_specialty": provider_specialty,
            "interaction_type": interaction.interaction_type,
            "context": context,
            "created_at": utc_datetime(interaction.created_at).isoformat(),
        }

    def record_interaction(self, user: User, payload: InteractionCreateRequest) -> dict[str, Any]:
        provider = self.providers.get_by_id(payload.provider_id)
        if provider is None or not provider.is_active:
            raise NotFoundError("Provider not found")

        context_json = json.dumps(payload.context) if payload.context is not None else None
        interaction = self.interactions.record_interaction(
            user_id=user.id,
            provider_id=provider.id,
            interaction_type=payload.interaction_type,
            context_json=context_json,
        )

        # Views are recorded neutrally; saves/unsaves stay synchronized with SavedProvider.
        if payload.interaction_type == "save":
            self.interactions.add_saved(user.id, provider.id)
        elif payload.interaction_type == "unsave":
            self.interactions.remove_saved(user.id, provider.id)

        self.db.commit()
        self.db.refresh(interaction)
        return self._serialize_interaction(interaction, provider.name, provider.specialty)

    def list_interactions(
        self,
        user: User,
        *,
        interaction_type: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> dict[str, Any]:
        rows, total = self.interactions.list_user_interactions(
            user.id,
            interaction_type=interaction_type,
            page=page,
            page_size=page_size,
        )
        items = [
            self._serialize_interaction(
                interaction,
                provider.name if provider else None,
                provider.specialty if provider else None,
            )
            for interaction, provider in rows
        ]
        total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 0
        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    def save_provider(self, user: User, provider_id: str) -> dict[str, str]:
        provider = self.providers.get_by_id(provider_id)
        if provider is None or not provider.is_active:
            raise NotFoundError("Provider not found")
        existing = self.interactions.get_saved(user.id, provider_id)
        if existing is None:
            self.interactions.add_saved(user.id, provider_id)
            self.interactions.record_interaction(
                user_id=user.id,
                provider_id=provider_id,
                interaction_type="save",
            )
            self.db.commit()
        return {"status": "saved", "provider_id": provider_id}

    def unsave_provider(self, user: User, provider_id: str) -> None:
        removed = self.interactions.remove_saved(user.id, provider_id)
        if removed:
            self.interactions.record_interaction(
                user_id=user.id,
                provider_id=provider_id,
                interaction_type="unsave",
            )
            self.db.commit()

    def list_saved_providers(self, user: User) -> list[dict[str, Any]]:
        rows = self.interactions.list_saved_providers(user.id, limit=100)
        return [
            {
                **provider_response(provider),
                "saved_at": utc_datetime(saved.saved_at).isoformat(),
            }
            for saved, provider in rows
        ]
