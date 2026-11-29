import csv
import math
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError, NotFoundError
from app.core.logging import get_logger
from app.models import Provider
from app.repositories.provider_repository import ProviderRepository
from app.schemas import ProviderCreateRequest, ProviderUpdateRequest

logger = get_logger("healthwise.providers")
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SYNTHETIC_PROVIDERS_V2_PATH = REPOSITORY_ROOT / "data" / "synthetic" / "providers_v2.csv"


def parse_languages_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in str(raw).replace(";", ",").split(",") if part.strip()]


def normalize_consultation_type(raw: str) -> str:
    value = raw.strip().casefold()
    if value in {"online", "video"}:
        return "video"
    if value in {"both", "hybrid"}:
        return "hybrid"
    if value in {"in-person", "in person", "in_person"}:
        return "in-person"
    return raw.strip().casefold()


def provider_response(provider: Provider) -> dict[str, Any]:
    is_demo = provider.is_demo
    return {
        "id": provider.id,
        "name": provider.name,
        "specialty": provider.specialty,
        "location": provider.location,
        "consultation_type": provider.consultation_type,
        "languages": parse_languages_list(provider.languages),
        "experience_years": provider.experience_years,
        "consultation_fee_inr": provider.consultation_fee_inr,
        "availability_pattern": provider.availability_pattern,
        "description": provider.description,
        "is_active": provider.is_active,
        "is_demo": is_demo,
        "verification_status": "synthetic demo — not verified" if is_demo else "verification not recorded",
        "qualification_information": (
            "Not provided; this synthetic demo record has no verified qualifications."
            if is_demo
            else "No verified qualification details recorded."
        ),
        "availability": {
            "demo_signal": provider.availability_score,
            "is_bookable": False,
            "description": (
                "Synthetic ranking signal only; not real appointment availability."
                if is_demo
                else "Availability signal is informational only; booking is not supported."
            ),
        },
    }


DEMO_PROVIDERS_SEED: list[dict[str, Any]] = [
    {
        "id": "demo-general-1",
        "name": "Harbor General Clinic",
        "specialty": "General Medicine",
        "location": "Mumbai",
        "consultation_type": "in-person",
        "is_demo": True,
        "availability_score": 0.86,
        "languages": "English, Hindi, Marathi",
        "experience_years": 12.0,
        "consultation_fee_inr": 600.0,
        "availability_pattern": "Weekday mornings",
        "description": "Synthetic general medicine demo clinic record.",
    },
    {
        "id": "demo-cardio-1",
        "name": "Riverheart Demo Clinic",
        "specialty": "Cardiology",
        "location": "Mumbai",
        "consultation_type": "video",
        "is_demo": True,
        "availability_score": 0.78,
        "languages": "English, Hindi",
        "experience_years": 10.0,
        "consultation_fee_inr": 1000.0,
        "availability_pattern": "Weekday evenings",
        "description": "Synthetic cardiology demo clinic record.",
    },
    {
        "id": "demo-neuro-1",
        "name": "Clearview Neurology Demo",
        "specialty": "Neurology",
        "location": "Pune",
        "consultation_type": "in-person",
        "is_demo": True,
        "availability_score": 0.81,
        "languages": "English, Marathi",
        "experience_years": 9.0,
        "consultation_fee_inr": 1100.0,
        "availability_pattern": "Weekday afternoons",
        "description": "Synthetic neurology demo clinic record.",
    },
    {
        "id": "demo-ortho-1",
        "name": "MotionCare Demo Center",
        "specialty": "Orthopedics",
        "location": "Mumbai",
        "consultation_type": "in-person",
        "is_demo": True,
        "availability_score": 0.88,
        "languages": "English, Hindi, Gujarati",
        "experience_years": 14.0,
        "consultation_fee_inr": 900.0,
        "availability_pattern": "Weekend mornings",
        "description": "Synthetic orthopedics demo clinic record.",
    },
    {
        "id": "demo-derma-1",
        "name": "Dermacare Demo Practice",
        "specialty": "Dermatology",
        "location": "Bengaluru",
        "consultation_type": "video",
        "is_demo": True,
        "availability_score": 0.83,
        "languages": "English, Kannada",
        "experience_years": 7.0,
        "consultation_fee_inr": 750.0,
        "availability_pattern": "Weekday evenings",
        "description": "Synthetic dermatology demo clinic record.",
    },
    {
        "id": "demo-gastro-1",
        "name": "Digestive Health Demo",
        "specialty": "Gastroenterology",
        "location": "Mumbai",
        "consultation_type": "video",
        "is_demo": True,
        "availability_score": 0.77,
        "languages": "English, Hindi",
        "experience_years": 11.0,
        "consultation_fee_inr": 950.0,
        "availability_pattern": "Weekend afternoons",
        "description": "Synthetic gastroenterology demo clinic record.",
    },
    {
        "id": "demo-pulmo-1",
        "name": "LungCare Demo Practice",
        "specialty": "Pulmonology",
        "location": "Mumbai",
        "consultation_type": "in-person",
        "is_demo": True,
        "availability_score": 0.84,
        "languages": "English, Hindi, Marathi",
        "experience_years": 13.0,
        "consultation_fee_inr": 850.0,
        "availability_pattern": "Weekday mornings",
        "description": "Synthetic pulmonology demo clinic record.",
    },
]


def seed_providers_catalog(db: Session, include_v2_synthetic: bool = True) -> int:
    """Idempotently seed demo and synthetic providers without overwriting user/admin edits."""
    existing_map = {p.id: p for p in db.query(Provider).all()}
    added = 0

    for item in DEMO_PROVIDERS_SEED:
        existing = existing_map.get(item["id"])
        if existing is None:
            db.add(Provider(**item))
            added += 1
        else:
            # Backfill missing v2 columns on legacy demo rows cleanly
            for col in ("languages", "experience_years", "consultation_fee_inr", "availability_pattern", "description"):
                if getattr(existing, col) is None and item.get(col) is not None:
                    setattr(existing, col, item[col])

    if include_v2_synthetic and SYNTHETIC_PROVIDERS_V2_PATH.exists():
        with SYNTHETIC_PROVIDERS_V2_PATH.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for idx, row in enumerate(reader):
                pid = row["provider_id"].strip()
                if pid in existing_map:
                    continue
                exp = float(row["experience_years"]) if row.get("experience_years") else None
                fee = float(row["consultation_fee_inr"]) if row.get("consultation_fee_inr") else None
                avail_score = round(0.65 + ((idx % 7) * 0.04), 2)
                db.add(
                    Provider(
                        id=pid,
                        name=row["name"].strip(),
                        specialty=row["specialty"].strip(),
                        location=row["location"].strip(),
                        consultation_type=normalize_consultation_type(row["consultation_type"]),
                        is_demo=True,
                        availability_score=min(0.95, avail_score),
                        languages=row.get("languages", "").strip() or None,
                        experience_years=exp,
                        consultation_fee_inr=fee,
                        availability_pattern=row.get("availability_pattern", "").strip() or None,
                        description="Synthetic catalog provider; not clinically verified.",
                        is_active=True,
                    )
                )
                added += 1

    db.commit()
    return added


class ProviderService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.providers = ProviderRepository(db)

    def list_providers(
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
    ) -> dict[str, Any]:
        items, total = self.providers.search(
            search=search,
            specialty=specialty,
            location=location,
            consultation_type=consultation_type,
            language=language,
            max_budget=max_budget,
            min_experience=min_experience,
            include_inactive=include_inactive,
            sort_by=sort_by,
            sort_order=sort_order,
            page=page,
            page_size=page_size,
        )
        total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 0
        return {
            "items": [provider_response(p) for p in items],
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    def get_provider(self, provider_id: str, include_inactive: bool = False) -> dict[str, Any]:
        provider = self.providers.get_by_id(provider_id)
        if provider is None or (not include_inactive and not provider.is_active):
            raise NotFoundError("Provider not found")
        return provider_response(provider)

    def list_specialties(self) -> list[dict[str, str]]:
        return [
            {"name": name, "source": "demo provider catalogue"}
            for name in self.providers.list_specialties()
        ]

    def create_provider(self, payload: ProviderCreateRequest, admin_id: str) -> dict[str, Any]:
        provider_id = payload.id.strip() if payload.id else str(uuid.uuid4())
        if self.providers.get_by_id(provider_id) is not None:
            raise ConflictError("Provider ID already exists")

        provider = Provider(
            id=provider_id,
            name=payload.name.strip(),
            specialty=payload.specialty.strip(),
            location=payload.location.strip(),
            consultation_type=normalize_consultation_type(payload.consultation_type),
            languages=", ".join(payload.languages) if payload.languages else None,
            experience_years=payload.experience_years,
            consultation_fee_inr=payload.consultation_fee_inr,
            availability_pattern=(
                payload.availability_pattern.strip() if payload.availability_pattern else None
            ),
            availability_score=payload.availability_score,
            description=payload.description.strip() if payload.description else None,
            is_demo=payload.is_demo,
            is_active=True,
        )
        self.providers.create(provider)
        try:
            self.db.commit()
        except IntegrityError as exc:
            self.db.rollback()
            raise ConflictError("Provider could not be created due to conflict") from exc
        self.db.refresh(provider)
        logger.info("Admin %s created provider id=%s", admin_id, provider.id)
        return provider_response(provider)

    def update_provider(self, provider_id: str, payload: ProviderUpdateRequest, admin_id: str) -> dict[str, Any]:
        provider = self.providers.get_by_id(provider_id)
        if provider is None:
            raise NotFoundError("Provider not found")
        updates = payload.model_dump(exclude_unset=True)
        if "languages" in updates:
            langs = updates.pop("languages")
            provider.languages = ", ".join(langs) if langs else None
        if "consultation_type" in updates and updates["consultation_type"] is not None:
            updates["consultation_type"] = normalize_consultation_type(updates["consultation_type"])
        for field, value in updates.items():
            if isinstance(value, str):
                value = value.strip()
            setattr(provider, field, value)
        self.db.commit()
        self.db.refresh(provider)
        logger.info("Admin %s updated provider id=%s", admin_id, provider.id)
        return provider_response(provider)

    def deactivate_provider(self, provider_id: str, admin_id: str) -> dict[str, Any]:
        provider = self.providers.get_by_id(provider_id)
        if provider is None:
            raise NotFoundError("Provider not found")
        provider.is_active = False
        self.db.commit()
        self.db.refresh(provider)
        logger.info("Admin %s deactivated provider id=%s", admin_id, provider.id)
        return provider_response(provider)
