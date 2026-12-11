from typing import Literal

from pydantic import BaseModel, Field


class DeterministicAnchors(BaseModel):
    """High-precision regex anchors extracted before neural inference."""

    care_of: str | None = Field(None, description="c/o, z. Hd., or 'bei' routing line")
    po_box: str | None = Field(None, description="e.g., 'Postfach 12 34 56'")
    packstation: str | None = Field(None, description="e.g., 'Packstation 142'")
    postnummer: str | None = Field(None, description="8-10 digit DHL Postnummer")
    unit_hint: str | None = Field(
        None, description="Floor, apartment, or building wing (e.g., '2. OG', 'Whg. 4')"
    )
    postal_code_candidates: list[str] = Field(
        default_factory=list, description="5-digit German PLZ candidates"
    )
    country_code_hint: str = "DE"


class GlinerHints(BaseModel):
    """Preliminary entity spans from GLiNER2.5 to guide Stage 2."""

    isolated_address_block: str | None = None
    street: str | None = None
    house_number: str | None = None
    unit: str | None = None
    postal_code: str | None = None
    city: str | None = None
    recipient_or_company: str | None = None
    distractors_found: list[str] = Field(default_factory=list)


class PreprocessedAddress(BaseModel):
    """Output of Stage 1 passed into Stage 2 (Local LLM)."""

    raw_text: str
    normalized_text: str
    refined_text: str = Field(
        ..., description="Noise-trimmed text block fed alongside raw_text to the LLM"
    )
    anchors: DeterministicAnchors
    gliner_hints: GlinerHints


class LLMExtractedAddress(BaseModel):
    """Structured address fields extracted by Stage 2 before gazetteer grounding."""

    recipient_or_co: str | None = Field(
        None, description="Recipient, company, or c/o / z. Hd. line"
    )
    street: str | None = Field(None, description="Street name without house number")
    house_number: str | None = Field(
        None, description="House number including suffix/range (e.g., 14b, 3-5)"
    )
    unit: str | None = Field(
        None, description="Floor, apartment, or wing (e.g., 2. OG, Whg. 4, Hinterhaus)"
    )
    po_box: str | None = Field(None, description="Postfach if present")
    packstation: str | None = Field(None, description="Packstation or Postfiliale if present")
    postnummer: str | None = Field(None, description="8-10 digit DHL Postnummer if present")
    postal_code: str | None = Field(None, description="5-digit German Postleitzahl (PLZ)")
    city: str | None = Field(None, description="City or municipality (Ort)")
    district: str | None = Field(None, description="Ortsteil or Stadtteil if explicitly stated")


class ParsedGermanAddress(BaseModel):
    """Canonical structured German address emitted after Stage 2 & Stage 3."""

    recipient_or_co: str | None = None
    street: str | None = None
    house_number: str | None = None
    unit: str | None = None
    po_box: str | None = None
    packstation: str | None = None
    postnummer: str | None = None
    postal_code: str | None = Field(None, pattern=r"^\d{5}$")
    city: str | None = None
    district: str | None = Field(None, description="Ortsteil / Stadtteil if present")
    state: str | None = Field(None, description="Bundesland populated by Stage 3 gazetteer")
    country_code: str = "DE"
    grounding_status: Literal[
        "verified_street", "verified_postal", "unverified", "needs_review"
    ] = "unverified"
    confidence: float = Field(0.0, ge=0.0, le=1.0)
