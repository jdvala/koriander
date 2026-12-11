import re
from pathlib import Path
from typing import Literal, Self

import duckdb
from rapidfuzz import fuzz, process

from koriander.schema import LLMExtractedAddress, ParsedGermanAddress
from koriander.settings import settings

PLZ_RE = re.compile(r"^\d{5}$")
GroundingStatus = Literal["verified_postal", "unverified", "needs_review"]


def normalize_de_street_display(street: str) -> str:
    """Expands common German 'Str.' / 'Str' abbreviations while preserving casing."""
    cleaned = re.sub(r"\s+", " ", street).strip()
    cleaned = re.sub(r"(?<=[a-zäöüß])str\.?\s*$", "straße", cleaned)
    cleaned = re.sub(r"\bStr\.?\s*$", "Straße", cleaned)
    return cleaned


class Stage3GazetteerGrounder:
    """Validates and repairs German PLZ, city, and state fields against GeoNames in DuckDB."""

    def __init__(
        self,
        db_path: Path = settings.gazetteer_db_path,
        city_threshold: int = settings.city_fuzzy_threshold,
    ) -> None:
        self.db_path = db_path
        self.city_threshold = city_threshold
        self.con: duckdb.DuckDBPyConnection | None = (
            duckdb.connect(str(db_path), read_only=True) if db_path.exists() else None
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self.con is not None:
            self.con.close()
            self.con = None

    def _lookup_by_plz(self, plz: str) -> list[tuple[str, str]]:
        if self.con is None:
            return []
        rows = self.con.execute(
            "SELECT DISTINCT city, state FROM postal_codes WHERE postal_code = ?",
            [plz],
        ).fetchall()
        return [(str(r[0]), str(r[1])) for r in rows]

    def _infer_plz_from_city(self, city: str) -> tuple[str | None, str | None, str | None]:
        """Backfills PLZ and state when a German municipality maps to a single unique PLZ."""
        if self.con is None:
            return None, None, None

        rows = self.con.execute(
            "SELECT DISTINCT postal_code, city, state FROM postal_codes WHERE city_norm = ?",
            [city.strip().lower()],
        ).fetchall()

        if len(rows) == 1:
            return str(rows[0][0]), str(rows[0][1]), str(rows[0][2])
        return None, None, None

    def ground(self, extracted: LLMExtractedAddress) -> ParsedGermanAddress:
        plz = extracted.postal_code.strip() if extracted.postal_code else None
        if plz and not PLZ_RE.match(plz):
            plz = None

        city = extracted.city.strip() if extracted.city else None
        street = normalize_de_street_display(extracted.street) if extracted.street else None
        state: str | None = None
        status: GroundingStatus = "unverified"
        confidence = 0.55

        # 1. Backfill missing PLZ when city maps to a single German postal code
        if not plz and city:
            inferred_plz, canonical_city, inferred_state = self._infer_plz_from_city(city)
            if inferred_plz:
                plz = inferred_plz
                city = canonical_city or city
                state = inferred_state
                status = "verified_postal"
                confidence = 0.85

        # 2. Verify PLZ <-> City against GeoNames
        if plz:
            plz_matches = self._lookup_by_plz(plz)
            if plz_matches:
                canonical_cities = [r[0] for r in plz_matches]
                city_to_state = {r[0]: r[1] for r in plz_matches}

                if not city:
                    city = canonical_cities[0]
                    state = city_to_state[city]
                    status = "verified_postal"
                    confidence = 0.88
                else:
                    best_city = process.extractOne(
                        city,
                        canonical_cities,
                        scorer=fuzz.WRatio,
                        score_cutoff=self.city_threshold,
                    )
                    if best_city is not None:
                        city = str(best_city[0])
                        state = city_to_state[city]
                        status = "verified_postal"
                        confidence = 0.94
                    else:
                        status = "needs_review"
                        confidence = 0.45

        return ParsedGermanAddress(
            recipient_or_co=extracted.recipient_or_co,
            street=street,
            house_number=extracted.house_number,
            unit=extracted.unit,
            po_box=extracted.po_box,
            packstation=extracted.packstation,
            postnummer=extracted.postnummer,
            postal_code=plz,
            city=city,
            district=extracted.district,
            state=state,
            country_code="DE",
            grounding_status=status,
            confidence=confidence,
        )
