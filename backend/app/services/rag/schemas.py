from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, HttpUrl, model_validator


class SourceRecord(BaseModel):
    id: str = Field(min_length=2, max_length=120, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    title: str = Field(min_length=2, max_length=300)
    source_name: str = Field(min_length=2, max_length=200)
    source_url: HttpUrl
    publisher: str = Field(min_length=2, max_length=200)
    category: str = Field(min_length=2, max_length=100)
    publication_date: str | None = Field(default=None, max_length=40)
    updated_date: str | None = Field(default=None, max_length=40)
    permissions_verified: bool = False
    permission_basis: str | None = Field(default=None, max_length=500)
    allowed_url_prefixes: list[str] = Field(default_factory=list, max_length=20)
    supported_intents: list[str] = Field(default_factory=list, max_length=30)
    population_applicability: str = Field(default="general; not age-specific", max_length=200)
    extraction_method: str = Field(default="curated_document", max_length=100)
    attribution: str = Field(default="", max_length=500)
    active: bool = True

    @model_validator(mode="after")
    def permission_requires_basis(self):
        if self.source_url.scheme != "https":
            raise ValueError("Knowledge sources must use HTTPS URLs")
        if any(not url.startswith("https://") for url in self.allowed_url_prefixes):
            raise ValueError("Approved source URL prefixes must use HTTPS")
        if self.permissions_verified and not (self.permission_basis or "").strip():
            raise ValueError("Verified source reuse permissions require a documented permission basis")
        if self.permissions_verified and not self.attribution.strip():
            raise ValueError("Verified source reuse permissions require an attribution string")
        return self


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    source_id: str
    title: str
    source_name: str
    source_url: str
    publisher: str
    category: str
    publication_date: str | None = None
    updated_date: str | None = None
    retrieved_at: datetime
    content_hash: str
    document_version: int
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceStatement(BaseModel):
    id: str
    text: str
    citation_ids: list[str] = Field(default_factory=list)
    source_passage_ids: list[str] = Field(default_factory=list)
    support_status: Literal["source_linked_extractive", "assistant_prompt", "rejected"] = "source_linked_extractive"
    validation_note: str = "Linked to retrieved text; semantic entailment has not been independently validated."


class AnswerSection(BaseModel):
    key: str
    title: str
    statements: list[EvidenceStatement] = Field(default_factory=list)
    evidence_status: Literal["supported_passages", "no_relevant_evidence", "navigation_prompt"] = "supported_passages"


class GroundedAnswer(BaseModel):
    answer: str = Field(min_length=1, max_length=4000)
    explanation: str = Field(default="", max_length=4000)
    common_causes: list[str] = Field(default_factory=list, max_length=8)
    self_care: list[str] = Field(default_factory=list, max_length=8)
    warning_signs: list[str] = Field(default_factory=list, max_length=8)
    warning_signs_intro: str = Field(default="", max_length=500)
    follow_up_questions: list[str] = Field(default_factory=list, max_length=5)
    limitations: str = Field(default="", max_length=2000)
    professional_care: str = Field(default="", max_length=1000)
    citation_ids: list[str] = Field(default_factory=list, max_length=10)
    sections: list[AnswerSection] = Field(default_factory=list, max_length=16)
    validation_decisions: list[dict[str, object]] = Field(default_factory=list, max_length=40)


class AssistantAnswer(BaseModel):
    answer: str
    explanation: str
    common_causes: list[str] = Field(default_factory=list)
    self_care: list[str] = Field(default_factory=list)
    warning_signs: list[str] = Field(default_factory=list)
    warning_signs_intro: str = ""
    follow_up_questions: list[str] = Field(default_factory=list)
    limitations: str
    professional_care: str
    citations: list[dict[str, object]]
    sections: list[AnswerSection] = Field(default_factory=list)
    relevance_audit: list[dict[str, object]] = Field(default_factory=list)
    validation_decisions: list[dict[str, object]] = Field(default_factory=list)
    retrieval_status: Literal["sources_retrieved", "no_relevant_source", "emergency-safety"]
    generation: str
    intent: str = "unsupported"
    follow_up_resolved: bool = False
    retrieval_mode: Literal["live", "cached", "local_fallback", "local_only", "unavailable", "no_results"] = (
        "local_only"
    )
    live_search_status: Literal[
        "live_results", "cached_results", "unavailable", "disabled", "no_results", "filtered_results"
    ] = "disabled"
    conversation_id: str | None = None
    caution: str = "General health education only; not a diagnosis or treatment recommendation."
