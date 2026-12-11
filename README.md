# koriander

![koriander banner](assets/koriander-banner.jpg)

**koriander** is a local-first, three-stage German postal address parser built for high field-level accuracy on noisy real-world text (invoices, email footers, CRM exports, and OCR blocks) without heavy C/C++ build dependencies.

Instead of relying on a single statistical tagger or an ungrounded LLM, koriander combines deterministic German rules, neural span isolation, schema-constrained LLM extraction, and offline geographic verification:

1. **Stage 1 — Deterministic Anchors + GLiNER2.5 Preprocessing (`stage1_preprocess.py`):** Normalizes Unicode (`NFKC`), extracts high-precision German routing and delivery patterns (`c/o`, `z. Hd.`, `zu Händen`, `bei`, `Postfach`, `Packstation`/`Postfiliale`/`Paketshop`, `Postnummer`, `D-`/`DE-` PLZ prefixes, floor/unit markers), and runs `fastino/gliner2.5-multi-v1` to isolate the address block and strip surrounding distractors (phone numbers, emails, invoice/tax/reference IDs).
2. **Stage 2 — Constrained Local LLM Extraction (`stage2_llm.py`):** Uses `pydantic-ai` (`PromptedOutput`) at `temperature=0.0` against any OpenAI-compatible local server (`mlx_lm.server`, Ollama, `llama.cpp`, `vLLM`) to emit validated `LLMExtractedAddress` JSON. Includes an optional fast-path gate that bypasses the LLM when Stage 1 hints and Stage 3 grounding verify cleanly.
3. **Stage 3 — Offline DuckDB Gazetteer Grounding (`stage3_grounding.py`):** Normalizes common German street abbreviations (e.g., `Str.` → `Straße`), cross-checks `postal_code` and `city` against a local GeoNames DuckDB database using RapidFuzz (`WRatio`), backfills missing postal codes for unique city matches, populates the *Bundesland* (`state`), and flags PLZ/city contradictions as `needs_review`.

---

## Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline Build Pipeline (src/koriander/scripts/build_gazetteer_de.py)"]
        GeoNames["GeoNames DE.zip<br/>(PLZ, Ort, Bundesland)"]
        DuckDB[("src/koriander/data/gazetteer.duckdb<br/>Table: postal_codes")]
        GeoNames --> DuckDB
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
        Agent["Pydantic-AI Agent (temp=0.0)<br/>Local OpenAI-Compatible Runtime<br/>(mlx_lm.server / Ollama / llama.cpp / vLLM)"]
        LLMOut(["LLMExtractedAddress"])
        Agent --> LLMOut
    end

    subgraph S3["Stage 3: Gazetteer Grounding (stage3_grounding.py)"]
        Ground["Street Abbreviation Expansion +<br/>PLZ <-> City & State Verification<br/>+ Missing PLZ Backfill"]
        GroundGate{"Fast-Path<br/>verified_postal?"}
        FinalOut(["ParsedGermanAddress<br/>(grounding_status + confidence)"])
        Ground --> GroundGate
    end

    Main -->|"raw_address"| S1
    PrepOut --> FastGate

    FastGate -->|"Yes (Fast Candidate)"| Ground
    FastGate -->|"No (Ambiguous / Incomplete)"| Agent

    LLMOut --> Ground
    DuckDB -.->|"Read-Only SQL"| Ground

    GroundGate -->|"Yes / Final Pass"| FinalOut
    GroundGate -->|"No (Escalate Fast Candidate)"| Agent
    FinalOut --> Main
```

---

## Project Structure

```text
.
├── Makefile                                  # Lint, format, and type-check targets
├── .pre-commit-config.yaml                   # Pre-commit hooks (ruff, ty, uv-lock)
├── main.py                                   # CLI (`parse`) and FastAPI (`serve`) entry point
├── pyproject.toml                            # uv dependencies, Ruff, and ty configuration
├── README.md
├── uv.lock
├── tests
│   └── test_pipeline.py                      # Unit tests for Stage 1, Stage 3, and fast-path
└── src
    └── koriander
        ├── __init__.py
        ├── pipeline.py                       # End-to-end 3-stage orchestrator (KorianderPipeline)
        ├── schema.py                         # Stage 1, Stage 2, and final Pydantic models
        ├── settings.py                       # Typed settings via pydantic-settings (KORIANDER_*)
        ├── stage1_preprocess.py              # German regex anchors + GLiNER2.5 extractor
        ├── stage2_llm.py                     # Pydantic-AI constrained LLM + fast-path gate
        ├── stage3_grounding.py               # DuckDB PLZ/city verification & street formatting
        ├── data
        │   ├── gazetteer.duckdb              # Generated offline German gazetteer
        │   └── raw                           # Cached GeoNames DE.zip / DE.txt downloads
        └── scripts
            ├── build_gazetteer_de.py         # Offline GeoNames -> DuckDB ETL script
            └── eval_benchmarks.py            # Benchmark script on deepparse/worldwide-addresses
```

---

## Prerequisites & Installation

- **Python 3.13+** managed with [`uv`](https://docs.astral.sh/uv/)
- **A local OpenAI-compatible LLM server** (such as `mlx_lm.server`, [Ollama](https://ollama.com/), `llama.cpp` `llama-server`, or `vLLM`) serving an instruction model (default: `mlx-community/Qwen2.5-0.5B-Instruct-4bit` at `http://127.0.0.1:8081/v1`)

Install dependencies and set up Git hooks:

```bash
uv sync
uv run pre-commit install
```

---

## Building the German Gazetteer

Before running koriander, build `src/koriander/data/gazetteer.duckdb`. The ETL script downloads GeoNames `DE.zip` and indexes German 5-digit postal codes (*PLZ*), municipalities (*Ort*), and federal states (*Bundesland*) into the `postal_codes` table:

```bash
uv run src/koriander/scripts/build_gazetteer_de.py
```

Optional flags:

- `--db <path>`: Output DuckDB path (defaults to `KORIANDER_GAZETTEER_DB_PATH`).
- `--raw-dir <path>`: Cache directory for `DE.zip` / `DE.txt` (defaults to `KORIANDER_RAW_DATA_DIR`).

---

## Configuration

All settings are managed in `src/koriander/settings.py` via `pydantic-settings` and can be overridden in `.env` or environment variables using the `KORIANDER_` prefix:

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `KORIANDER_DATA_DIR` | `src/koriander/data` | Base data directory |
| `KORIANDER_RAW_DATA_DIR` | `src/koriander/data/raw` | Cache directory for raw GeoNames downloads |
| `KORIANDER_GAZETTEER_DB_PATH` | `src/koriander/data/gazetteer.duckdb` | Path to the compiled DuckDB gazetteer |
| `KORIANDER_GLINER_MODEL_NAME` | `fastino/gliner2.5-multi-v1` | Hugging Face model ID for Stage 1 span extraction |
| `KORIANDER_GLINER_DEVICE` | `cpu` | Inference device for GLiNER2.5 (`cpu`, `cuda`, `mps`) |
| `KORIANDER_LLM_BASE_URL` | `http://127.0.0.1:8081/v1` | OpenAI-compatible base URL for Stage 2 |
| `KORIANDER_LLM_MODEL_NAME` | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | Model identifier served at `LLM_BASE_URL` |
| `KORIANDER_LLM_API_KEY` | `local` | API key passed to the OpenAI-compatible provider |
| `KORIANDER_LLM_TEMPERATURE` | `0.0` | Sampling temperature for structured extraction (`0.0–2.0`) |
| `KORIANDER_ENABLE_FAST_PATH` | `true` | Bypass Stage 2 LLM when Stage 1 + Stage 3 verify cleanly |
| `KORIANDER_CITY_FUZZY_THRESHOLD` | `80` | Minimum RapidFuzz score (`0–100`) for city matching |
| `KORIANDER_API_HOST` | `0.0.0.0` | FastAPI bind host |
| `KORIANDER_API_PORT` | `8000` | FastAPI bind port |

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
  "grounding_status": "verified_postal",
  "confidence": 0.94
}
```

#### Grounding Status Values

- `verified_postal`: The 5-digit PLZ and city (or a unique city-to-PLZ backfill) matched GeoNames in `gazetteer.duckdb`.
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
from koriander.pipeline import KorianderPipeline

pipeline = KorianderPipeline()
try:
    parsed = pipeline.parse("Kirchstr. 8, 97209 Veitshöchheim")
    print(parsed.model_dump())
finally:
    pipeline.close()
```

---

## Testing & Benchmarking

Run the unit test suite:

```bash
uv run pytest
```

Run the benchmark script against German addresses from `deepparse/worldwide-addresses` (requires a running LLM server for non-fast-path cases):

```bash
uv run src/koriander/scripts/eval_benchmarks.py --limit 50
```

---

## Development, Linting & Type Checking

koriander uses **Ruff** for linting/formatting and **ty** for static type checking, enforced via `pre-commit` and `Makefile`:

```bash
# Lint and auto-fix
make lint

# Format code
make format

# Run static type checks
make ty

# Run lint, format, and type checks together
make check

# Run all pre-commit hooks manually
uv run pre-commit run --all-files
```
