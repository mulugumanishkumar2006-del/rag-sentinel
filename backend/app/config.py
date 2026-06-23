import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    APP_ENV: str = Field(default="development", validation_alias="APP_ENV")
    API_KEY: str = Field(default="sentinel-secure-secret-key-12345", validation_alias="API_KEY")
    
    # Ports
    BACKEND_PORT: int = Field(default=8000, validation_alias="BACKEND_PORT")
    FRONTEND_PORT: int = Field(default=8501, validation_alias="FRONTEND_PORT")

    # PostgreSQL Configuration
    POSTGRES_USER: str = Field(default="postgres", validation_alias="POSTGRES_USER")
    POSTGRES_PASSWORD: str = Field(default="postgres", validation_alias="POSTGRES_PASSWORD")
    POSTGRES_DB: str = Field(default="rag_sentinel", validation_alias="POSTGRES_DB")
    POSTGRES_HOST: str = Field(default="localhost", validation_alias="POSTGRES_HOST")
    POSTGRES_PORT: int = Field(default=5432, validation_alias="POSTGRES_PORT")
    DATABASE_URL: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/rag_sentinel",
        validation_alias="DATABASE_URL"
    )

    # Redis Configuration
    REDIS_HOST: str = Field(default="localhost", validation_alias="REDIS_HOST")
    REDIS_PORT: int = Field(default=6379, validation_alias="REDIS_PORT")
    REDIS_URL: str = Field(default="redis://localhost:6379/0", validation_alias="REDIS_URL")
    RATE_LIMIT_PER_MINUTE: int = Field(default=60, validation_alias="RATE_LIMIT_PER_MINUTE")

    # ChromaDB Configuration
    CHROMADB_HOST: str = Field(default="localhost", validation_alias="CHROMADB_HOST")
    CHROMADB_PORT: int = Field(default=8000, validation_alias="CHROMADB_PORT")

    # LLM Settings
    OPENAI_API_KEY: str = Field(default="", validation_alias="OPENAI_API_KEY")
    GOOGLE_API_KEY: str = Field(default="", validation_alias="GOOGLE_API_KEY")
    LLM_PROVIDER: str = Field(default="openai", validation_alias="LLM_PROVIDER")
    LLM_MODEL: str = Field(default="gpt-4o-mini", validation_alias="LLM_MODEL")
    JUDGE_MODEL: str = Field(default="gpt-4o-mini", validation_alias="JUDGE_MODEL")
    GEMINI_MODEL: str = Field(default="gemini-1.5-flash", validation_alias="GEMINI_MODEL")

    # Optional Langfuse Settings
    LANGFUSE_PUBLIC_KEY: str = Field(default="", validation_alias="LANGFUSE_PUBLIC_KEY")
    LANGFUSE_SECRET_KEY: str = Field(default="", validation_alias="LANGFUSE_SECRET_KEY")
    LANGFUSE_HOST: str = Field(default="https://cloud.langfuse.com", validation_alias="LANGFUSE_HOST")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

# Instantiate settings
settings = Settings()
