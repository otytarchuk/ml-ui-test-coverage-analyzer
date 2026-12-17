from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TCA_", env_file=".env", extra="ignore")

    database_url: str = f"sqlite:///{PROJECT_ROOT / 'data' / 'tca.db'}"
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:8700"]
    demo_dir: Path = PROJECT_ROOT / "demo-app"
    # Where the demo app is reachable from the runner (e.g. http://demo-app inside Docker).
    demo_base_url: str = ""
    artifacts_dir: Path = PROJECT_ROOT / "data" / "artifacts"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    parser_model_dir: Path = PROJECT_ROOT / "data" / "models" / "step-parser"
    ranker_model_dir: Path = PROJECT_ROOT / "data" / "models" / "grounding-ranker"
    linker_model_dir: Path = PROJECT_ROOT / "data" / "models" / "trace-linker"
    risk_model_dir: Path = PROJECT_ROOT / "data" / "models" / "risk"
    failure_model_dir: Path = PROJECT_ROOT / "data" / "models" / "failure-clusterer"
    # Set -> runs are queued to the arq worker; unset -> runs execute in the API process.
    redis_url: str = ""


settings = Settings()
