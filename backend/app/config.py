from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parents[2] / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_url: str = "http://localhost:11434"
    qdrant_url: str = "http://localhost:6333"
    database_url: str = "postgresql://postgres:langchain@localhost:5432/langgraph"

    ollama_plan_model: str = "qwen2.5:7b"
    ollama_eval_model: str = "qwen2.5:1.5b"
    embedding_model: str = "BAAI/bge-m3"

    qdrant_collection: str = "is_kanunu"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retrieval_k: int = 5

    app_host: str = "0.0.0.0"
    app_port: int = 8000


settings = Settings()
