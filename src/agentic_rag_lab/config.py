from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    deepseek_api_key: str = Field(alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(default="https://api.deepseek.com", alias="DEEPSEEK_BASE_URL")
    deepseek_chat_model: str = Field(default="deepseek-flash", alias="DEEPSEEK_CHAT_MODEL")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_timeout_seconds: float = Field(default=60.0, alias="LLM_TIMEOUT_SECONDS")
    llm_max_retries: int = Field(default=2, alias="LLM_MAX_RETRIES")

    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2", alias="RERANKER_MODEL"
    )
    hf_home: Path = Field(default=PROJECT_ROOT / ".cache" / "huggingface", alias="HF_HOME")
    data_dir: Path = Field(default=PROJECT_ROOT / "data", alias="RAG_DATA_DIR")
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts", alias="RAG_ARTIFACTS_DIR")
    index_dir: Path = Field(default=PROJECT_ROOT / "artifacts" / "index", alias="RAG_INDEX_DIR")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
