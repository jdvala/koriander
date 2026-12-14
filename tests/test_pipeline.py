from pathlib import Path

import duckdb
import pytest

from koriander.pipeline import KorianderPipeline
from koriander.schema import (
    DeterministicAnchors,
    GlinerHints,
    LLMExtractedAddress,
    PreprocessedAddress,
)
from koriander.settings import Settings
from koriander.stage1_preprocess import extract_deterministic_anchors, normalize_text
from koriander.stage3_grounding import Stage3GazetteerGrounder


@pytest.fixture
def sample_gazetteer(tmp_path: Path) -> Path:
    db_path = tmp_path / "test_gazetteer.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE postal_codes (
            postal_code VARCHAR,
            city        VARCHAR,
            state       VARCHAR,
            city_norm   VARCHAR
        );
        """
    )
    con.executemany(
        "INSERT INTO postal_codes VALUES (?, ?, ?, ?);",
        [
            ("97209", "Veitshöchheim", "Bavaria", "veitshöchheim"),
            ("97769", "Bad Brückenau", "Bavaria", "bad brückenau"),
            ("80331", "München", "Bavaria", "münchen"),
        ],
    )
    con.close()
    return db_path


def test_stage1_deterministic_anchors() -> None:
    raw = "Rechnung #99\nc/o Müller GmbH\nHauptstr. 14b, 2. OG\nD-97209 Veitshöchheim"
    norm = normalize_text(raw)
    anchors = extract_deterministic_anchors(norm)

    assert anchors.care_of == "Müller GmbH"
    assert anchors.unit_hint == "2. OG"
    assert anchors.postal_code_candidates == ["97209"]


def test_stage1_packstation_and_postfach() -> None:
    ps_text = normalize_text("Max Mustermann\nPostnummer 123456789\nPackstation 142\n80331 München")
    ps_anchors = extract_deterministic_anchors(ps_text)
    assert ps_anchors.packstation == "Packstation 142"
    assert ps_anchors.postnummer == "123456789"
    assert ps_anchors.postal_code_candidates == ["80331"]

    pf_text = normalize_text("Amt Würzburg\nPostfach 11 03 41\n97030 Würzburg")
    pf_anchors = extract_deterministic_anchors(pf_text)
    assert pf_anchors.po_box == "Postfach 11 03 41"
    assert pf_anchors.postal_code_candidates == ["97030"]


def test_stage3_grounding_repair_backfill_and_mismatch(sample_gazetteer: Path) -> None:
    with Stage3GazetteerGrounder(db_path=sample_gazetteer) as grounder:
        repaired = grounder.ground(
            LLMExtractedAddress(
                street="Kirchstr.",
                house_number="8",
                postal_code="97209",
                city="Veitshochheim",
            )
        )
        assert repaired.street == "Kirchstraße"
        assert repaired.city == "Veitshöchheim"
        assert repaired.state == "Bavaria"
        assert repaired.grounding_status == "verified_postal"

        backfilled = grounder.ground(
            LLMExtractedAddress(
                street="Ludwigstr.",
                house_number="1",
                city="Bad Brückenau",
            )
        )
        assert backfilled.postal_code == "97769"
        assert backfilled.state == "Bavaria"

        mismatch = grounder.ground(
            LLMExtractedAddress(
                street="Reeperbahn",
                house_number="1",
                postal_code="80331",
                city="Hamburg",
            )
        )
        assert mismatch.grounding_status == "needs_review"


def test_pipeline_fast_path_skips_llm(
    sample_gazetteer: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Settings(gazetteer_db_path=sample_gazetteer, enable_fast_path=True)
    pipe = KorianderPipeline.__new__(KorianderPipeline)
    pipe.cfg = cfg
    pipe.stage3 = Stage3GazetteerGrounder(db_path=sample_gazetteer)

    class StubStage1:
        def run(self, raw_text: str) -> PreprocessedAddress:
            return PreprocessedAddress(
                raw_text=raw_text,
                normalized_text=raw_text,
                refined_text=raw_text,
                anchors=DeterministicAnchors(postal_code_candidates=["97209"]),
                gliner_hints=GlinerHints(
                    street="Kirchstr.",
                    house_number="8",
                    postal_code="97209",
                    city="Veitshöchheim",
                ),
            )

    class FailIfCalledStage2:
        @staticmethod
        def build_fast_path_candidate(prep: PreprocessedAddress) -> LLMExtractedAddress | None:
            from koriander.stage2_llm import Stage2LLMExtractor

            return Stage2LLMExtractor.build_fast_path_candidate(prep)

        def run(self, _prep: PreprocessedAddress) -> LLMExtractedAddress:
            raise AssertionError("Stage 2 LLM should not be invoked on clean fast-path input")

    monkeypatch.setattr(pipe, "stage1", StubStage1(), raising=False)
    monkeypatch.setattr(pipe, "stage2", FailIfCalledStage2(), raising=False)

    try:
        result = pipe.parse("Kirchstr. 8, 97209 Veitshöchheim")
        assert result.street == "Kirchstraße"
        assert result.city == "Veitshöchheim"
        assert result.grounding_status == "verified_postal"
    finally:
        pipe.close()
