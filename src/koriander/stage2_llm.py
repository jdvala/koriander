import json

from pydantic_ai import Agent, PromptedOutput
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from koriander.schema import LLMExtractedAddress, PreprocessedAddress
from koriander.settings import settings

COMPACT_DE_INSTRUCTIONS = """
Extract German postal address fields as raw JSON only (no markdown, no explanation).
Return null for missing fields.
- Split street and house_number (e.g., "Hauptstr. 14b" -> street="Hauptstr.", house_number="14b").
- Keep postal_code as 5 digits (preserve leading zeros, strip "D-"/"DE-").
- Put c/o, z. Hd., or company/person name in recipient_or_co.
- Put floor/apartment/wing (e.g., "2. OG", "Whg. 4") in unit.
- Prefer Stage 1 anchors and hints when consistent with the address text.
""".strip()


class Stage2LLMExtractor:
    """Schema-validated local LLM extractor tuned for sub-1B MLX models."""

    def __init__(
        self,
        model_name: str = settings.llm_model_name,
        base_url: str = settings.llm_base_url,
        api_key: str = settings.llm_api_key,
        temperature: float = settings.llm_temperature,
    ) -> None:
        provider = OpenAIProvider(base_url=base_url, api_key=api_key)
        model = OpenAIChatModel(model_name, provider=provider)
        self.agent = Agent(
            model=model,
            output_type=PromptedOutput(LLMExtractedAddress),
            instructions=COMPACT_DE_INSTRUCTIONS,
            model_settings=ModelSettings(temperature=temperature, max_tokens=256),
            retries=2,
        )

    @staticmethod
    def build_fast_path_candidate(prep: PreprocessedAddress) -> LLMExtractedAddress | None:
        h = prep.gliner_hints
        a = prep.anchors
        plz = h.postal_code or (
            a.postal_code_candidates[0] if len(a.postal_code_candidates) == 1 else None
        )

        has_street_addr = bool(h.street and h.house_number and plz and h.city)
        has_special_delivery = bool((a.po_box or a.packstation) and plz and h.city)

        if not (has_street_addr or has_special_delivery):
            return None

        return LLMExtractedAddress(
            recipient_or_co=a.care_of or h.recipient_or_company,
            street=h.street,
            house_number=h.house_number,
            unit=a.unit_hint or h.unit,
            po_box=a.po_box,
            packstation=a.packstation,
            postnummer=a.postnummer,
            postal_code=plz,
            district=None,
            city=h.city,
        )

    def _format_prompt(self, prep: PreprocessedAddress) -> str:
        payload = {
            "text": prep.refined_text,
            "anchors": prep.anchors.model_dump(exclude_none=True),
            "hints": prep.gliner_hints.model_dump(exclude_none=True),
        }
        return json.dumps({k: v for k, v in payload.items() if v}, ensure_ascii=False)

    def run(self, prep: PreprocessedAddress) -> LLMExtractedAddress:
        result = self.agent.run_sync(self._format_prompt(prep))
        return result.output
