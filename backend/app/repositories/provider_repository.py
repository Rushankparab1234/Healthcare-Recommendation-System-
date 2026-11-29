from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.models import Provider


class ProviderRepository:
    SORT_COLUMNS = {
        "name": Provider.name,
        "specialty": Provider.specialty,
        "location": Provider.location,
        "experience_years": Provider.experience_years,
        "consultation_fee_inr": Provider.consultation_fee_inr,
        "availability_score": Provider.availability_score,
        "created_at": Provider.created_at,
    }

    def __init__(self, db: Session) -> None:
        self.db = db

    def get_by_id(self, provider_id: str) -> Provider | None:
        return self.db.get(Provider, provider_id)

    def list_active(self) -> list[Provider]:
        return list(
            self.db.execute(
                select(Provider).where(Provider.is_active.is_(True)).order_by(Provider.name)
            ).scalars()
        )

    def search(
        self,
        *,
        search: str | None = None,
        specialty: str | None = None,
        location: str | None = None,
        consultation_type: str | None = None,
        language: str | None = None,
        max_budget: float | None = None,
        min_experience: float | None = None,
        include_inactive: bool = False,
        sort_by: str = "name",
        sort_order: str = "asc",
        page: int = 1,
        page_size: int = 50,
    ) -> tuple[list[Provider], int]:
        stmt = select(Provider)
        if not include_inactive:
            stmt = stmt.where(Provider.is_active.is_(True))
        if search and search.strip():
            term = f"%{search.strip()}%"
            stmt = stmt.where(
                or_(
                    Provider.name.ilike(term),
                    Provider.specialty.ilike(term),
                    Provider.location.ilike(term),
                    Provider.description.ilike(term),
                )
            )
        if specialty and specialty.strip():
            stmt = stmt.where(Provider.specialty.ilike(f"%{specialty.strip()}%"))
        if location and location.strip():
            stmt = stmt.where(Provider.location.ilike(f"%{location.strip()}%"))
        if consultation_type and consultation_type.strip():
            ct = consultation_type.strip().casefold()
            if ct in {"in-person", "video"}:
                stmt = stmt.where(
                    or_(
                        func.lower(Provider.consultation_type) == ct,
                        func.lower(Provider.consultation_type).in_(["hybrid", "both"]),
                    )
                )
            else:
                stmt = stmt.where(Provider.consultation_type.ilike(f"%{consultation_type.strip()}%"))
        if language and language.strip():
            stmt = stmt.where(Provider.languages.ilike(f"%{language.strip()}%"))
        if max_budget is not None:
            stmt = stmt.where(
                Provider.consultation_fee_inr.is_not(None),
                Provider.consultation_fee_inr <= max_budget,
            )
        if min_experience is not None:
            stmt = stmt.where(
                Provider.experience_years.is_not(None),
                Provider.experience_years >= min_experience,
            )

        total = int(
            self.db.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
        )

        sort_column = self.SORT_COLUMNS.get(sort_by, Provider.name)
        order_expr = sort_column.desc() if sort_order.casefold() == "desc" else sort_column.asc()
        offset = (page - 1) * page_size
        items = list(
            self.db.execute(
                stmt.order_by(order_expr, Provider.name.asc(), Provider.id.asc())
                .offset(offset)
                .limit(page_size)
            ).scalars()
        )
        return items, total

    def list_specialties(self) -> list[str]:
        rows = self.db.execute(
            select(Provider.specialty)
            .where(Provider.is_active.is_(True))
            .distinct()
            .order_by(Provider.specialty)
        ).scalars()
        return list(rows)

    def create(self, provider: Provider) -> Provider:
        self.db.add(provider)
        return provider
