# koriander

**koriander** is a local-first, three-stage German postal address parser built for high field-level accuracy on noisy real-world text (invoices, email footers, CRM exports, and OCR blocks) without heavy C/C++ build dependencies.

Instead of relying on a single statistical tagger or an ungrounded LLM, koriander combines deterministic German rules, neural span isolation, schema-constrained LLM extraction, and offline geographic verification:

1. **Stage 1 — Deterministic Anchors + GLiNER2.5 Preprocessing (`stage1_preprocess.py`):** Normalizes Unicode (`NFKC`), extracts high-precision German routing and delivery patterns (`c/o`, `z. Hd.`, `Postfach`, `Packstation`, `Postnummer`, `D-`/`DE-` PLZ prefixes, floor/unit markers), and runs `fastino/gliner2.5-multi-v1` to isolate the address block from surrounding distractors (phone numbers, emails, invoice/VAT IDs).
2. **Stage 2 — Constrained Local LLM Extraction (`stage2_llm.py`):** Uses `pydantic-ai` at `temperature=0.0` against any OpenAI-compatible local server (`Ollama`, `llama.cpp`, `mlx_lm.server`, `vLLM`) to emit validated JSON. Includes an optional fast-path gate that routes unambiguous Stage 1 extractions straight to Stage 3.
3. **Stage 3 — Offline DuckDB Gazetteer Grounding (`stage3_grounding.py`):** Cross-checks extracted `postal_code`, `city`, and `street` fields against a local DuckDB database built from **GeoNames** and **OpenStreetMap**, backfilling missing postal codes, populating the *Bundesland* (`state`), fuzzy-snapping abbreviated streets (e.g., `Hauptstr.` to `Hauptstraße`) within the matched PLZ, and flagging contradictions as `needs_review`.

---

## Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline Build Pipeline (src/koriander/scripts/build_gazetteer_de.py)"]
        GeoNames["GeoNames DE.zip<br/>(PLZ, Ort, Bundesland)"]
        OSM["Geofabrik OSM .osm.pbf<br/>(PLZ, City, Street)"]
        DuckDB[("data/gazetteer.duckdb<br/>Tables: postal_codes, streets")]
        GeoNames --> DuckDB
        OSM --> DuckDB
    end

    subgraph Entry["Entry & Configuration"]
        Settings["settings.py<br/>(pydantic-settings / .env)"]
        Main["main.py<br/>(CLI parse / FastAPI POST /parse)"]
        Settings -.-> Main
    end

    subgraph S1["Stage 1: Preprocessing (stage1_preprocess.py)"]
        Regex["NFKC Normalization &<br/>Deterministic German Regex Anchors<br/>(c/o, Postfach, Packstation, PLZ, Unit)"]
        Gliner["GLiNER2.5 (fastino/gliner2.5-multi-v1)<br/>Address Block Isolation & Distractor Stripping"]
        PrepOut(["PreprocessedAddress<br/>(refined_text + anchors + gliner_hints)"])
        Regex --> Gliner --> PrepOut
    end

    FastGate{"Fast-Path Gate<br/>(enable_fast_path &<br/>core fields present?)"}

    subgraph S2["Stage 2: Constrained Extraction (stage2_llm.py)"]
        Agent["Pydantic-AI Agent (temp=0.0)<br/>Local OpenAI-Compatible Runtime<br/>(Ollama / llama.cpp / MLX / vLLM)"]
        LLMOut(["LLMExtractedAddress"])
        Agent --> LLMOut
    end

    subgraph S3["Stage 3: Gazetteer Grounding (stage3_grounding.py)"]
        PLZVerify["PLZ <-> City & State Verification<br/>+ Missing PLZ Backfill"]
        StreetSnap["Bounded RapidFuzz Street Snapping<br/>(within resolved PLZ)"]
        GroundGate{"Fast-Path<br/>Verified?"}
        FinalOut(["ParsedGermanAddress<br/>(grounding_status + confidence)"])
        PLZVerify --> StreetSnap --> GroundGate
    end

    Main -->|"raw_address"| Regex
    PrepOut --> FastGate

    FastGate -->|"Yes (Fast Candidate)"| PLZVerify
    FastGate -->|"No (Ambiguous / Incomplete)"| Agent

    LLMOut --> PLZVerify
    DuckDB -.->|"Read-Only SQL"| PLZVerify
    DuckDB -.->|"Read-Only SQL"| StreetSnap

    GroundGate -->|"Yes / Final Pass"| FinalOut
    GroundGate -->|"No (Escalate Fast Candidate)"| Agent
    FinalOut --> Main
```

---

## Project Structure

```text
.
├── .env.example
├── .pre-commit-config.yaml
├── main.py                              # CLI (`parse`) and FastAPI (`serve`) entry point
├── pyproject.toml                       # uv dependencies, Ruff, and ty configuration
├── README.md
├── uv.lock
└── src
    └── koriander
        ├── __init__.py
        ├── pipeline.py                  # End-to-end 3-stage orchestrator
        ├── schema.py                   # Stage 1, Stage 2, and final Pydantic models
        ├── settings.py                  # Typed settings via pydantic-settings
        ├── stage1_preprocess.py         # German regex anchors + GLiNER2.5 extractor
        ├── stage2_llm.py                # Pydantic-AI constrained LLM + fast-path gate
        ├── stage3_grounding.py          # DuckDB PLZ/city verification & RapidFuzz street snap
        ├── data
        │   ├── gazetteer.duckdb         # Generated offline German gazetteer
        │   └── raw                      # Cached GeoNames & Geofabrik OSM downloads
        └── scripts
            └── build_gazetteer_de.py    # Offline GeoNames + OSM -> DuckDB ETL script
```

---

## Prerequisites & Installation

- **Python 3.12+** managed with [`uv`](https://docs.astral.sh/uv/)
- **A local OpenAI-compatible LLM server** (such as [Ollama](https://ollama.com/), `llama.cpp` `llama-server`, `mlx_lm.server`, or `vLLM`) running a quantized 3B–8B instruction model (e.g., `qwen2.5:7b-instruct`)

Install dependencies and set up Git hooks:

```bash
uv sync
uv run pre-commit install
```

Copy `.env.example` to `.env` and adjust model/endpoint values if needed:

```bash
cp .env.example .env
```

---

## Building the German Gazetteer

Before running koriander, build `src/koriande/data/gazetteer.duckdb`. The ETL script downloads GeoNames `DE.zip` and streams OpenStreetMap extracts via `pyosmium` to index German 5-digit postal codes (*PLZ*), municipalities (*Ort*), federal states (*Bundesland*), and deduplicated street names.

**Quick test build (Bremen only, ~5 seconds):**

```bash
uv run src/koriander/scripts/build_gazetteer_de.py --region bremen
```

**Full nationwide build (all of Germany, ~4.3 GB OSM download, ~45 seconds):**

```bash
uv run src/koriander/scripts/build_gazetteer_de.py --region germany
```

You can also target any individual German federal state slug supported by Geofabrik (e.g., `--region bayern`, `--region berlin`, `--region hessen`).

---

## Configuration

All settings are managed in `src/koriander/settings.py` via `pydantic-settings` and can be overridden in `.env` or environment variables using the `KORIANDE_` prefix:

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `koriander_GAZETTEER_DB_PATH` | `src/koriande/data/gazetteer.duckdb` | Path to the compiled DuckDB gazetteer |
| `koriander_GLINER_MODEL_NAME` | `fastino/gliner2.5-multi-v1` | Hugging Face model ID for Stage 1 span extraction |
| `koriander_GLINER_DEVICE` | `cpu` | Inference device for GLiNER2.5 (`cpu`, `cuda`, `mps`) |
| `koriander_LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible base URL for Stage 2 |
| `koriander_LLM_MODEL_NAME` | `qwen2.5:7b-instruct` | Model identifier served at `LLM_BASE_URL` |
| `koriander_LLM_API_KEY` | `local` | API key passed to the OpenAI-compatible provider |
| `koriander_LLM_TEMPERATURE` | `0.0` | Sampling temperature for structured extraction |
| `koriander_ENABLE_FAST_PATH` | `true` | Bypass Stage 2 LLM when Stage 1 + Stage 3 verify cleanly |
| `koriander_CITY_FUZZY_THRESHOLD` | `80` | Minimum RapidFuzz score (`0–100`) for city matching |
| `koriander_STREET_FUZZY_THRESHOLD` | `86` | Minimum RapidFuzz score (`0–100`) for street snapping |
| `koriander_API_HOST` | `0.0.0.0` | FastAPI bind host |
| `koriander_API_PORT` | `8000` | FastAPI bind port |

---

## Usage

### 1. CLI

Parse a single raw or noisy address string directly from the command line:

```bash
uv run main.py parse "Rechnung #9012
c/o Weser Logistik GmbH
Am Wall 113, 2. OG
D-28195 Bremen
Tel: +49 421 555010"
```

Example output (`ParsedGermanAddress`):

```json
{
  "recipient_or_co": "Weser Logistik GmbH",
  "street": "Am Wall",
  "house_number": "113",
  "unit": "2. OG",
  "po_box": null,
  "packstation": null,
  "postnummer": null,
  "postal_code": "28195",
  "city": "Bremen",
  "district": null,
  "state": "Bremen",
  "country_code": "DE",
  "grounding_status": "verified_street",
  "confidence": 0.99
}
```

#### Grounding Status Values

- `verified_street`: Both the 5-digit PLZ/city pair and the street name matched in `gazetteer.duckdb`.
- `verified_postal`: The 5-digit PLZ and city (or `Postfach` / `Packstation` destination) matched GeoNames, while the street could not be matched.
- `needs_review`: The extracted PLZ exists in Germany, but the extracted city contradicts it (e.g., `"80331 Hamburg"`).
- `unverified`: No matching PLZ or city record was found in the local gazetteer.

### 2. REST API

Start the FastAPI server:

```bash
uv run main.py serve
```

Send a `POST` request to `/parse`:

```bash
curl -X POST http://localhost:8000/parse \
  -H "Content-Type: application/json" \
  -d '{"address": "Max Mustermann\nPostnummer 123456789\nPackstation 142\n28195 Bremen"}'
```

### 3. Python API

```python
from koriander.pipeline import KoriandePipeline

pipeline = korianderPipeline()
try:
    parsed = pipeline.parse("Kirchstr. 8, 97209 Veitshöchheim")
    print(parsed.model_dump())
finally:
    pipeline.close()
```

---

## Development, Linting & Type Checking

koriander uses **Ruff** for linting/formatting and **ty** for static type checking, enforced via `pre-commit`:

```bash
# Lint and auto-fix
uv run ruff check --fix

# Format code
uv run ruff format

# Run static type checks
uv run ty check

# Run all pre-commit hooks manually
uv run pre-commit run --all-files
```
