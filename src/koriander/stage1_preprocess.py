import re
import unicodedata

from gliner2 import AutoExtractor

from koriander.schema import DeterministicAnchors, GlinerHints, PreprocessedAddress

# German deterministic regex patterns
RE_CARE_OF = re.compile(r"(?im)^(?:c/o|z\.\s*hd\.?|zu\s+h[äa]nden(?:\s+von)?|bei)\s*[:\-]?\s*(.+)$")
RE_POSTFACH = re.compile(r"(?i)\b(postfach[ \t]+\d[0-9 \t]{1,12}\d)\b")
RE_PACKSTATION = re.compile(r"(?i)\b((?:packstation|postfiliale|paketshop)\s+\d{1,4})\b")
RE_POSTNUMMER = re.compile(r"(?i)\b(?:postnummer\s*[:#]?\s*)?(\d{8,10})\b")
RE_DE_PLZ = re.compile(r"(?i)(?:\b(?:D|DE)\s*[-\u2013]\s*)?\b(\d{5})\b")
RE_UNIT = re.compile(
    r"(?i)\b((?:\d+\.\s*(?:OG|Stock|Etage)|EG|DG|UG|Whg\.?\s*\w+|App\.?\s*\w+|"
    r"Hinterhaus|Vorderhaus|Seitenfl[üu]gel|Aufgang\s*[A-Z0-9]+))\b"
)

# Entity schema with explicit descriptions for GLiNER2.5 multilingual extraction
DE_ENTITY_SCHEMA = {
    "postal_address": "Complete German street, postal code, and city address block",
    "street": "German street name without house number (e.g., Hauptstraße, Berliner Str., Am Markt)",
    "house_number": "Building or house number including letter suffix or range (e.g., 14, 12a, 3-5)",
    "unit": "Apartment, floor, staircase, or building wing marker (e.g., 2. OG, Whg. 4, Hinterhaus)",
    "postal_code": "Five-digit German Postleitzahl (PLZ)",
    "city": "German city, town, or municipality name",
    "recipient_or_company": "Person or company name receiving mail",
    "phone_number": "Telephone or mobile number",
    "email": "Email address",
    "tax_or_reference_id": "Customer number, invoice ID, IBAN, or VAT number (USt-IdNr.)",
}


def normalize_text(raw: str) -> str:
    """Applies NFKC normalization and collapses horizontal whitespace while preserving line breaks."""
    text = unicodedata.normalize("NFKC", raw).strip()
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def extract_deterministic_anchors(text: str) -> DeterministicAnchors:
    co_match = RE_CARE_OF.search(text)
    pf_match = RE_POSTFACH.search(text)
    ps_match = RE_PACKSTATION.search(text)
    unit_match = RE_UNIT.search(text)

    # Extract 8-10 digit Postnummer only when Packstation/Postfiliale context exists
    postnummer = None
    if ps_match or re.search(r"(?i)\bpostnummer\b", text):
        pn_match = RE_POSTNUMMER.search(text)
        if pn_match:
            postnummer = pn_match.group(1)

    # Filter out 5-digit numbers that belong to Postfach numbers
    pf_digits = re.sub(r"\D", "", pf_match.group(1)) if pf_match else ""
    plz_candidates = [m.group(1) for m in RE_DE_PLZ.finditer(text) if m.group(1) != pf_digits]
    # Preserve order while deduplicating
    plz_candidates = list(dict.fromkeys(plz_candidates))

    return DeterministicAnchors(
        care_of=co_match.group(1).strip() if co_match else None,
        po_box=re.sub(r"\s+", " ", pf_match.group(1)).strip() if pf_match else None,
        packstation=re.sub(r"\s+", " ", ps_match.group(1)).strip() if ps_match else None,
        postnummer=postnummer,
        unit_hint=unit_match.group(1).strip() if unit_match else None,
        postal_code_candidates=plz_candidates,
        country_code_hint="DE",
    )


class Stage1Preprocessor:
    """Combines deterministic German regex anchors with GLiNER2.5 span pre-annotation."""

    def __init__(self, model_name: str = "fastino/gliner2.5-multi-v1", device: str = "cpu") -> None:
        self.extractor = AutoExtractor.from_pretrained(model_name, map_location=device)

    @staticmethod
    def _first_entity(entities: dict[str, list[str]], key: str) -> str | None:
        vals = entities.get(key) or []
        return vals[0].strip() if vals else None

    def run(self, raw_text: str) -> PreprocessedAddress:
        norm_text = normalize_text(raw_text)
        raw_out = self.extractor.extract_entities(norm_text, DE_ENTITY_SCHEMA)
        entities: dict[str, list[str]] = raw_out.get("entities", {})

        distractors: list[str] = []
        for label in ("phone_number", "email", "tax_or_reference_id"):
            distractors.extend(entities.get(label, []))

        isolated_block = self._first_entity(entities, "postal_address")
        hints = GlinerHints(
            isolated_address_block=isolated_block,
            street=self._first_entity(entities, "street"),
            house_number=self._first_entity(entities, "house_number"),
            unit=self._first_entity(entities, "unit"),
            postal_code=self._first_entity(entities, "postal_code"),
            city=self._first_entity(entities, "city"),
            recipient_or_company=self._first_entity(entities, "recipient_or_company"),
            distractors_found=distractors,
        )

        # Strip detected distractor strings from normalized text for a clean LLM input view
        refined = norm_text
        for item in distractors:
            if item and len(item) >= 4:
                refined = refined.replace(item, " ")
        refined = normalize_text(refined)

        # If GLiNER2.5 isolated a clean multi-token address block, prefer it as refined_text
        if isolated_block and len(isolated_block) >= 10:
            refined = normalize_text(isolated_block)

        anchors = extract_deterministic_anchors(norm_text)

        return PreprocessedAddress(
            raw_text=raw_text,
            normalized_text=norm_text,
            refined_text=refined,
            anchors=anchors,
            gliner_hints=hints,
        )
