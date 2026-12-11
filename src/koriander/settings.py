from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Typed application settings for Koriander loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_prefix="KORIANDER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage & Gazetteer Paths
    data_dir: Path = Field(default=PACKAGE_DIR / "data")
    raw_data_dir: Path = Field(default=PACKAGE_DIR / "data" / "raw")
    gazetteer_db_path: Path = Field(default=PACKAGE_DIR / "data" / "gazetteer.duckdb")

    # Stage 1: GLiNER2.5 Preprocessor
    gliner_model_name: str = Field(default="fastino/gliner2.5-multi-v1")
    gliner_device: str = Field(default="cpu")

    # Stage 2: Local LLM Extractor (OpenAI-compatible endpoint)
    llm_base_url: str = Field(default="http://127.0.0.1:8081/v1")
    llm_model_name: str = Field(default="mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    llm_api_key: str = Field(default="local")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    enable_fast_path: bool = Field(default=True)

    # Stage 3: Gazetteer Grounding Thresholds
    city_fuzzy_threshold: int = Field(default=80, ge=0, le=100)

    # FastAPI Server
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000, ge=1, le=65535)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
