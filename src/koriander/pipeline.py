from koriander.schema import ParsedGermanAddress
from koriander.settings import Settings, get_settings
from koriander.stage1_preprocess import Stage1Preprocessor
from koriander.stage2_llm import Stage2LLMExtractor
from koriander.stage3_grounding import Stage3GazetteerGrounder


class KorianderPipeline:
    """Three-stage German address parser: GLiNER2.5 + Anchors -> Local LLM -> DuckDB Gazetteer."""

    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or get_settings()
        self.stage1 = Stage1Preprocessor(
            model_name=self.cfg.gliner_model_name,
            device=self.cfg.gliner_device,
        )
        self.stage2 = Stage2LLMExtractor(
            model_name=self.cfg.llm_model_name,
            base_url=self.cfg.llm_base_url,
            api_key=self.cfg.llm_api_key,
            temperature=self.cfg.llm_temperature,
        )
        self.stage3 = Stage3GazetteerGrounder(
            db_path=self.cfg.gazetteer_db_path,
            city_threshold=self.cfg.city_fuzzy_threshold,
        )

    def parse(self, raw_address: str) -> ParsedGermanAddress:
        preprocessed = self.stage1.run(raw_address)

        if self.cfg.enable_fast_path:
            fast_candidate = self.stage2.build_fast_path_candidate(preprocessed)
            if fast_candidate is not None:
                grounded = self.stage3.ground(fast_candidate)
                if grounded.grounding_status == "verified_postal":
                    return grounded

        llm_extracted = self.stage2.run(preprocessed)
        return self.stage3.ground(llm_extracted)

    def close(self) -> None:
        self.stage3.close()
